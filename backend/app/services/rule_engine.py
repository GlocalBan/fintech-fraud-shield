import operator
from decimal import Decimal

OPS = {"lt": operator.lt, "lte": operator.le, "eq": operator.eq, "gte": operator.ge, "gt": operator.gt}


def matches(condition, fields):
    value = fields.get(condition["field"])
    target = condition["value"]
    if type(value) not in (int, float, Decimal) or type(target) not in (int, float, Decimal):
        return False
    return OPS[condition["op"]](value, target)


def match_rule(fields, rules):
    for rule in sorted(rules, key=lambda item: (item["priority"], item["rule_id"])):
        if rule["enabled"] and all(matches(c, fields) for c in rule["all"]):
            return rule
    return None
