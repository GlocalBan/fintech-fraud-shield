-- KEYS are the card history, optional device history and transaction receipt.
-- All scores are integral UTC microseconds. IDs cannot contain the | separator.
local tx, card, device = ARGV[1], ARGV[2], ARGV[3]
local now, current = tonumber(ARGV[4]), tonumber(ARGV[5])
local hour, day, week = tonumber(ARGV[6]), tonumber(ARGV[7]), tonumber(ARGV[8])
local floor_usd, read_only = tonumber(ARGV[9]), ARGV[10] == '1'
-- KEYS[5] is present for a scoring probe or the projection of a committed
-- action. History-only backfill has no queue side effects.
local price, ewma, target, step, cap
if ARGV[13] and ARGV[13] ~= '' then
    target, step, cap = tonumber(ARGV[13]), tonumber(ARGV[14]), tonumber(ARGV[15])
    local state = redis.call('HMGET', KEYS[5], 'lambda', 'ewma')
    price = math.min(cap, math.max(0, tonumber(state[1]) or 0))
    ewma = tonumber(state[2]) or 0
end
local mail, edge_limit = ARGV[11], tonumber(ARGV[12])
-- A per-card lease covers the speculative read through committed projection.
-- It never serializes unrelated cards that share a domain or device.
local repairing = ARGV[18] == '1'
local owner = ARGV[17]
if owner and owner ~= '' then
    local prior = redis.call("GET", KEYS[7])
    if read_only then
        if prior and prior ~= owner then return {"busy"} end
        redis.call("SET", KEYS[7], owner, "PX", 30000)
    elseif prior == owner then
        redis.call("DEL", KEYS[7])
    end
end
local function reply(snapshot)
    if read_only then
        -- Count retained edges as well as eligible visits. Peers at t can
        -- displace older valid history without appearing in the range.
        local mask = 0
        if redis.call('ZCARD', KEYS[1]) >= edge_limit then mask = 1 end
        if device ~= '' and redis.call('ZCARD', KEYS[2]) >= edge_limit then mask = mask + 2 end
        if mail ~= '' and redis.call('ZCARD', KEYS[4]) >= edge_limit then mask = mask + 4 end
        snapshot[17] = price and string.format('%.17g', price) or 0
        snapshot[18] = mask
        local config = redis.call("GET", KEYS[6]) or ""
        local epoch, token = string.match(config, "^(%d+):(.+)$")
        snapshot[19] = token or ""
        snapshot[20] = epoch or "-1"
    end
    return snapshot
end
local fingerprint = table.concat({card, device, ARGV[4], ARGV[5], mail}, '|')
local receipt = redis.call('GET', KEYS[3])
if receipt then
    -- A later event may already have pruned the original inclusive lower bound.
    local saved = cmsgpack.unpack(receipt)
    if saved[1] == fingerprint then
        -- Preserve the first writer's provenance across retries and competing sweepers.
        if repairing then saved[2][17] = saved[3] or 0 end
        return reply(saved[2])
    end
    if not read_only then
        return redis.error_reply('ERR conflicting external_tx_id')
    end
end

-- Lua's default number-to-string conversion loses low digits of epoch microseconds.
local upper = '(' .. ARGV[4]
local lower = string.format('%.0f', now - week)
local rows = redis.call('ZRANGEBYSCORE', KEYS[1], lower, upper, 'WITHSCORES')
local n, total = #rows / 2, 0
local count_h, count_d, sum_h, sum_d = 0, 0, 0, 0
local devices, emails, device_count, mail_count = n > 0 and {}, n > 0 and {}, 0, 0
local function add(seen, value)
    if not value or value == '' or seen[value] then return 0 end
    seen[value] = true
    return 1
end
local elapsed = -1
for i = 1, #rows, 2 do
    local prior_device, prior_mail = string.match(rows[i], '^[^|]+|([^|]*)|([^|]*)|')
    device_count = device_count + add(devices, prior_device)
    mail_count = mail_count + add(emails, prior_mail)
    local cents = tonumber(string.match(rows[i], '|(%d+)$'))
    rows[i] = cents
    total = total + cents
    local age = now - tonumber(rows[i + 1])
    elapsed = age / 1000000
    if age <= day then
        count_d, sum_d = count_d + 1, sum_d + cents
        if age <= hour then
            count_h, sum_h = count_h + 1, sum_h + cents
        end
    end
end

local mean, z = 0, 0
if n > 0 then mean = total / n / 100 end
if n >= 2 then
    -- Center on a whole cent to avoid cancellation for nearly identical large amounts.
    local center, squares = math.floor(total / n), 0
    for i = 1, #rows, 2 do
        local delta = rows[i] - center
        squares = squares + delta * delta
    end
    local remainder = total - n * center
    local scaled_std = math.sqrt(n * squares - remainder * remainder)
    if scaled_std > n * 100 * floor_usd then
        z = ((current - center) * n - remainder) / scaled_std
    end
end

-- Keep one edge per transaction. Overwriting the last score for each member
-- would erase an earlier visit when a sibling shares the probe timestamp.
local day_start = string.format('%.0f', now - day)
local device_h, device_d, distinct, distinct_h = 0, 0, 0, 0
local mail_cards, mail_visits = 0, 0
if mail ~= '' then
    local visits = redis.call('ZRANGEBYSCORE', KEYS[4], day_start, upper)
    mail_visits = #visits
    local seen = mail_visits > 0 and {}
    for _, edge in ipairs(visits) do
        mail_cards = mail_cards + add(seen, string.match(edge, '|(.+)$'))
    end
end
if device ~= '' then
    local visits = redis.call('ZRANGEBYSCORE', KEYS[2], day_start, upper, 'WITHSCORES')
    device_d = #visits / 2
    local cards, recent = device_d > 0 and {}, device_d > 0 and {}
    for i = 1, #visits, 2 do
        local uid = string.match(visits[i], '|(.+)$')
        distinct = distinct + add(cards, uid)
        if tonumber(visits[i + 1]) >= now - hour then
            device_h = device_h + 1
            distinct_h = distinct_h + add(recent, uid)
        end
    end
end

-- Redis converts Lua numeric replies to integers. Preserve fractional results explicitly.
local result = {count_h, count_d, sum_h, sum_d, device_h, device_d, distinct,
        device_count, mail_cards, distinct_h, mail_count,
        string.format('%.17g', mean), string.format('%.17g', z), string.format('%.17g', elapsed), n, mail_visits}

if not read_only then
    -- Expire idle entities one second beyond the inclusive retention boundary.
    local ttl = week / 1000000 + 1
    local function ingest(key, payload, start)
        redis.call('ZREMRANGEBYSCORE', key, '-inf', '(' .. start)
        redis.call('ZADD', key, 'NX', ARGV[4], tx .. '|' .. payload)
        redis.call('ZREMRANGEBYRANK', key, 0, -edge_limit - 1)
        redis.call('EXPIRE', key, ttl)
    end
    ingest(KEYS[1], device .. '|' .. mail .. '|' .. ARGV[5], lower)
    if device ~= '' then ingest(KEYS[2], card, day_start) end
    if mail ~= '' then ingest(KEYS[4], card, day_start) end
    if price then
        -- Lua runs atomically. Use the latest price at projection, never the stale read snapshot.
        ewma = 0.9 * ewma + 0.1 * tonumber(ARGV[16])
        local next_price = math.min(cap, math.max(0, price + step * (ewma - target)))
        redis.call('HSET', KEYS[5], 'ewma', string.format('%.17g', ewma),
                   'lambda', string.format('%.17g', next_price))
    end
    redis.call('SET', KEYS[3], cmsgpack.pack({fingerprint, result, repairing and 1 or 0}), 'EX', ttl)
    if repairing then result[17] = 1 end
end

return reply(result)
