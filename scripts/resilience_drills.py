"""Defensive recovery checks against disposable release services only."""

import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

if __package__:
    from scripts.benchmark_soak import Stack, metrics, save
else:
    from benchmark_soak import Stack, metrics, save


@contextmanager
def interrupt(stack, name, stop=False):
    try:
        stack.compose("stop" if stop else "pause", name)
        yield
    finally:
        stack.compose("start" if stop else "unpause", name)


# One serial producer fixes commit order. All event times lie within one hour.
HISTORY = """WITH events AS (
    SELECT id,card_uid,tx_timestamp,split_part(external_tx_id,'-',2)::integer AS seq
    FROM transactions WHERE external_tx_id LIKE 'h18-%'
), history AS (
    SELECT a.id,count(b.id) AS n FROM events a LEFT JOIN events b
    ON a.card_uid=b.card_uid AND b.seq<a.seq AND b.tx_timestamp<a.tx_timestamp GROUP BY a.id
)
SELECT count(*) FROM history h JOIN fraud_predictions p ON p.transaction_id=h.id
WHERE (feature_vector->>5)::numeric=n AND (feature_vector->>6)::numeric=n
AND (feature_vector->>7)::numeric=n*250 AND (feature_vector->>8)::numeric=n*250"""
DEVICE = """SELECT json_build_array(feature_vector->9,feature_vector->10,feature_vector->11,feature_vector->14),
(SELECT count(DISTINCT prior.card_uid) FROM transactions prior WHERE prior.device_id=t.device_id
AND prior.tx_timestamp<t.tx_timestamp)
FROM transactions t JOIN fraud_predictions p ON p.transaction_id=t.id WHERE t.external_tx_id='h19-"""

OFFSETS = """
import asyncio,json
from aiokafka import AIOKafkaConsumer,TopicPartition
from aiokafka.admin import AIOKafkaAdminClient
async def check():
    topic="transactions.scored"
    # The unsubscribed offset reader has no local partition metadata.
    admin=AIOKafkaAdminClient(bootstrap_servers='redpanda:9092')
    try:
        await admin.start()
        description,=await admin.describe_topics([topic])
        partitions=[TopicPartition(topic,p["partition"]) for p in description["partitions"]]
    finally:
        await admin.close()
    async with AIOKafkaConsumer(bootstrap_servers='redpanda:9092',group_id='scored-sink-v1',
                               enable_auto_commit=False) as client:
        end=await client.end_offsets(partitions)
        print(json.dumps([[await client.committed(tp) or 0,end[tp]] for tp in partitions]))
asyncio.run(asyncio.wait_for(check(),30))
"""


def h18(stack):
    result = stack.load("h18", 1000, 1)
    result["drain"] = stack.drain(1000)
    result["matching_history"] = int(stack.sql(HISTORY))
    result["pass"] = result["matching_history"] == result["ok"] == 1000 and result["identical_retries"] == 70
    return result


def h19(stack):

    before = stack.counts()["tx"]
    result = stack.load("h19", 502, 1)
    result["drain"] = stack.drain(before + 502)
    result["zcard"] = int(
        stack.run("exec", stack.ids["redis"], "redis-cli", "ZCARD", "{fraud:config:token}:device:shared")
    )
    result["pass"] = result["ok"] == 502 and result["zcard"] == 500
    for i in (500, 501):
        vector, sql = stack.sql(DEVICE + str(i) + "'").split("|")
        result[str(i + 1)] = {"features": json.loads(vector), "sql": int(sql)}
        result["pass"] &= json.loads(vector) == [i] * 4 and int(sql) == i
    return result


def breaker(before, recovery, probe):
    states = ("velocity_open", "velocity_half_open", "velocity_recovered")

    def events(log):
        for line in log.splitlines():
            if line.startswith("{"):
                record = json.loads(line)
                if record.get("event") in states:
                    yield record["event"], record.get("pid", record.get("process"))

    pre, post, final = (list(events(log)) for log in (before, recovery, probe))
    after = post + final
    all_events = pre + after
    opened = {pid for event, pid in all_events if event == states[0]}
    restored = {pid for event, pid in after if event == states[2]}
    has_pid = any(pid is not None for _, pid in all_events)
    names = [event for event, _ in all_events]
    ordered = False
    if any(event == states[0] for event, _ in pre):
        tail = names[names.index(states[0]) + 1 :]
        if states[1] in tail:
            ordered = states[2] in tail[tail.index(states[1]) + 1 :]

    def totals(rows):
        return {name: sum(event == name for event, _ in rows) for name in states}

    valid = ordered and bool(restored) and not totals(final)[states[0]]
    if has_pid:
        valid &= None not in opened and opened <= restored
    return {
        "valid": valid,
        "pid": has_pid,
        "before": totals(pre),
        "after": totals(after),
        "final": totals(final),
        "transitions": totals(all_events),
    }


def outage(stack, service, label, seconds, stop=False):
    before = stack.counts()

    def logs():
        return stack.run("logs", stack.ids["backend"])

    initial = logs() if service == "redis" else ""
    with interrupt(stack, service, stop):
        start = time.monotonic()
        result = stack.load(label, 48, 6, 8, 6)
        result["during"] = stack.counts()
        time.sleep(max(0, seconds + start - time.monotonic()))
        if service == "redis":
            paused = logs()
        result["seconds"] = round(time.monotonic() - start, 3)
    expected = before["tx"] + 48
    result["pass"] = result["ok"] == 48
    if service == "redis":
        recovery = stack.load("recovery", 80, 10, 10, 8)
        recovered = logs()
        probe = stack.load("healthy", 36, 6, close_conn=True)
        final = logs()
        if not (paused.startswith(initial) and recovered.startswith(paused) and final.startswith(recovered)):
            raise RuntimeError("Backend logs changed across phase boundaries")
        result.update(breaker(paused[len(initial) :], recovered[len(paused) :], final[len(recovered) :]))
        expected += 116
        result.update(recovery=recovery, probe=probe)
        result["pass"] &= (
            result["valid"]
            and result["degraded"] > 0
            and recovery["ok"] == 80
            and probe["ok"] == 36
            and probe["degraded"] == 0
        )
        result["aof"] = stack.sample()["aof"]
        result["pass"] &= result["aof"] > 0
    else:
        key = "consumed" if service == "stream-consumer" else "published"
        result["backlog"] = result["during"]["tx"] - result["during"][key]
        result["pass"] &= result["backlog"] == 48
    result["drain"] = stack.drain(expected)
    if stack.stream:
        for _ in range(5):
            offsets = stack.python(OFFSETS, "stream-consumer")
            if offsets and sum(b for _, b in offsets) >= expected and all(a == b for a, b in offsets):
                break
            time.sleep(1)
        else:
            result["pass"] = False
        result["offsets"] = offsets
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=["all", "h18", "h19", "h20a", "h20b", "h20c"], default="all")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args(argv)
    data = metrics(args.out_json)
    cases = {
        "h18": h18,
        "h19": h19,
        "h20a": lambda s: outage(s, "redis", "outage", 10),
        "h20b": lambda s: outage(s, "redpanda", "broker", 15),
        "h20c-relay": lambda s: outage(s, "outbox-relay", "relay", 15, True),
        "h20c-consumer": lambda s: outage(s, "stream-consumer", "consumer", 15, True),
    }
    passed = True
    for stream in (False, True):
        selected = [
            k
            for k in cases
            if k.startswith(("h20b", "h20c")) == stream and (args.scenario == "all" or k.startswith(args.scenario))
        ]
        if not selected:
            continue
        with Stack() as stack:
            images = stack.images()
            roles = ("backend",) if args.scenario == "h20a" else ("backend", "worker")
            if any(images[role] != data.get("images", {}).get(role) for role in roles):
                raise RuntimeError("Run benchmark_soak.py --build first")
            stack.start(stream)
            if stream:
                if stack.load("warm", 1, 1)["ok"] != 1:
                    raise RuntimeError("Stream warmup failed")
                stack.drain(1)
            for key in selected:
                row = data[key] = cases[key](stack)
                passed &= row["pass"]
                print(key, {k: v for k, v in row.items() if k not in ("buckets", "recovery", "probe")}, flush=True)
        data.setdefault("runs", []).append(stack.meta)
        save(args.out_json, data)
    if not passed:
        raise SystemExit("Incomplete drill evidence")


if __name__ == "__main__":
    main()
