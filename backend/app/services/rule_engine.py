import operator
from decimal import Decimal

OPS = {"lt": operator.lt, "lte": operator.le, "eq": operator.eq, "gte": operator.ge, "gt": operator.gt}


def matches(condition, fields):
    value = fields.get(condition["field"])
    target = condition["value"]
    if type(value) not in (int, float, Decimal) or type(target) not in (int, float, Decimal):
        return False
    return OPS[condition["op"]](value, target)


def guard_reason(amount, history, degraded):
    """Safety floors can escalate an approval but never downgrade a block."""
    if degraded:
        return "DEGRADED_HIGH_AMOUNT" if amount >= 200 else None
    count = history["card_tx_count_1h"]
    if amount >= 1500 and not history["card_tx_count_24h"]:
        return "HIGH_DOLLAR_COLD_START"
    if amount <= 6.66 and count >= 5 and history["card_amount_sum_1h"] + amount >= 30:
        return "SMALL_CARD_BURST"
    if count >= 10:
        return "CARD_VELOCITY"
    return None


def match_rule(fields, rules):
    for rule in sorted(rules, key=lambda item: (item["priority"], item["rule_id"])):
        if rule["enabled"] and all(matches(c, fields) for c in rule["all"]):
            return rule
    return None
