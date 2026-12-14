-- KEYS are the card history, optional device history and transaction receipt.
-- All scores are integral UTC microseconds. IDs cannot contain the | separator.
local tx, card, device = ARGV[1], ARGV[2], ARGV[3]
local now, current = tonumber(ARGV[4]), tonumber(ARGV[5])
local hour, day, week = tonumber(ARGV[6]), tonumber(ARGV[7]), tonumber(ARGV[8])
local floor_usd, read_only = tonumber(ARGV[9]), ARGV[10] == '1'
local fingerprint = table.concat({card, device, ARGV[4], ARGV[5]}, '|')
local receipt = redis.call('GET', KEYS[3])
if receipt then
    -- A later event may already have pruned the original inclusive lower bound.
    local saved = cmsgpack.unpack(receipt)
    if saved[1] ~= fingerprint then
        return redis.error_reply('ERR conflicting external_tx_id')
    end
    return saved[2]
end

-- Lua's default number-to-string conversion loses low digits of epoch microseconds.
local upper = '(' .. ARGV[4]
local lower = string.format('%.0f', now - week)
local rows = redis.call('ZRANGEBYSCORE', KEYS[1], lower, upper, 'WITHSCORES')
local n, total = #rows / 2, 0
local count_h, count_d, sum_h, sum_d = 0, 0, 0, 0
local elapsed = -1
for i = 1, #rows, 2 do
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

local device_h, device_d, distinct = 0, 0, 0
if device ~= '' then
    local visits = redis.call('ZRANGEBYSCORE', KEYS[2], string.format('%.0f', now - day), upper, 'WITHSCORES')
    device_d = #visits / 2
    local cards = {}
    for i = 1, #visits, 2 do
        local uid = string.match(visits[i], '|(.+)$')
        if not cards[uid] then
            cards[uid] = true
            distinct = distinct + 1
        end
        if tonumber(visits[i + 1]) >= now - hour then device_h = device_h + 1 end
    end
end

-- Redis converts Lua numeric replies to integers. Preserve fractional results explicitly.
local result = {count_h, count_d, sum_h, sum_d, device_h, device_d, distinct,
        string.format('%.17g', mean), string.format('%.17g', z), string.format('%.17g', elapsed)}

if not read_only then
    -- Expire idle entities one second beyond the inclusive retention boundary.
    local ttl = week / 1000000 + 1
    local function ingest(key, payload)
        redis.call('ZREMRANGEBYSCORE', key, '-inf', '(' .. lower)
        redis.call('ZADD', key, 'NX', ARGV[4], tx .. '|' .. payload)
        redis.call('EXPIRE', key, ttl)
    end
    ingest(KEYS[1], ARGV[5])
    if device ~= '' then ingest(KEYS[2], card) end
    redis.call('SET', KEYS[3], cmsgpack.pack({fingerprint, result}), 'EX', ttl)
end

return result
