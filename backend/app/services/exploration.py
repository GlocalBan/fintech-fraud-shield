"""Stable assignment. Propensity here is the probability of the action actually served."""

import hashlib
import hmac
from typing import NamedTuple

from backend.app.core.config import Settings


class Assignment(NamedTuple):
    decision: str
    is_explored: bool
    logged_propensity: float


def evaluate_exploration(
    external_tx_id: str, amount: float, raw_decision: str, decision_source: str, settings: Settings
) -> Assignment:
    rate = settings.exploration_rate
    if rate <= 0 or raw_decision != "BLOCK" or decision_source != "model" or amount > settings.exploration_max_amount:
        return Assignment(raw_decision, False, 1.0)
    salt = settings.exploration_salt.get_secret_value().encode("utf-8")
    digest = hmac.new(salt, external_tx_id.encode("utf-8"), hashlib.sha256).digest()
    if int.from_bytes(digest[:8], "big") / (1 << 64) < rate:
        return Assignment("REVIEW", True, rate)
    return Assignment("BLOCK", False, 1.0 - rate)
