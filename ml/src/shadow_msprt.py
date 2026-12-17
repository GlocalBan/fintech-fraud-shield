"""One-sided mixture sequential test for a fixed, predeclared shadow pair. Read-only advice."""

import argparse
import asyncio
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime
from functools import lru_cache
from typing import Literal

from scipy.special import erfcx  # type: ignore[import-untyped]
from sqlalchemy import func, select

from backend.app.db.models import ConsumedScoringEvent, FraudPrediction, ScoringOutbox, ShadowPrediction, Transaction
from ml.src.label_maturity import horizon, utc
from shared.decision_policy import evaluate_decision
from shared.feature_spec import SCHEMA_HASH


@dataclass(frozen=True)
class Evidence:
    n: int
    mean_savings: float
    log_lambda: float
    p_value: float
    lower_bound: float | None
    verdict: Literal["INSUFFICIENT_EVIDENCE", "KEEP_CHAMPION", "PROMOTE_READY"]


@lru_cache(maxsize=2048)
def _loss_pair(champion: str, challenger: str, amount: float) -> tuple[float, float]:
    # The queue price affects decisions, never realized v1.1 dollar costs.
    values = []
    for y in (0, 1):
        losses = evaluate_decision(y, amount).expected_losses
        values.append(losses[champion.lower()] - losses[challenger.lower()])
    return values[0], values[1]


class MSPRT:
    """Half-normal mixture of one-sided exponential tests.

    The Gaussian likelihood ratio is a supermartingale under the conditional
    no-gain null for bounded paired losses. Before revealing each label, the
    two possible savings give a predictable Hoeffding variance proxy.
    """

    def __init__(self, *, alpha: float = 0.05, tau_sq: float = 0.0025, min_samples: int = 50):
        if not (
            0 < alpha < 1
            and math.isfinite(tau_sq)
            and tau_sq > 0
            and math.isfinite(1 / tau_sq)
            and type(min_samples) is int
            and min_samples > 0
        ):
            raise ValueError("Invalid sequential design")
        self.alpha = alpha
        self.min_samples = min_samples
        self.rho = 1 / tau_sq
        self.n = 0
        self.total = 0.0
        self.variance_proxy = 0.0

    def update(self, champion: str, challenger: str, label: int, amount: float) -> None:
        actions = ("APPROVE", "REVIEW", "BLOCK")
        if champion not in actions or challenger not in actions or label not in (0, 1) or not 0 <= amount <= 1_000_000:
            raise ValueError("Invalid paired observation")
        d0, d1 = _loss_pair(champion, challenger, amount)
        self.total += d1 if label else d0
        self.variance_proxy += ((d1 - d0) / 2) ** 2
        self.n += 1

    def _log_ratio(self, centered_sum: float) -> float:
        # Integrate exp(b*S - b^2*V/2), b >= 0, with half-normal scale sqrt(tau_sq).
        z = centered_sum / math.sqrt(self.variance_proxy + self.rho)
        normalizer = -0.5 * math.log1p(self.variance_proxy / self.rho)
        if z < 0:
            return normalizer + math.log(erfcx(-z / math.sqrt(2)))
        return normalizer + z * z / 2 + math.log1p(math.erf(z / math.sqrt(2)))

    def result(self) -> Evidence:
        if not self.n:
            return Evidence(0, 0.0, 0.0, 1.0, None, "INSUFFICIENT_EVIDENCE")
        log_ratio = self._log_ratio(self.total)
        p = math.exp(-max(0.0, log_ratio))
        # Invert the same monotone mixture at 1/alpha for a time-uniform
        # lower bound on average conditional savings, in dollars per pair.
        target = -math.log(self.alpha)
        low = 0.0
        high = math.sqrt((self.variance_proxy + self.rho) * (2 * target + math.log1p(self.variance_proxy / self.rho)))
        for _ in range(56):
            mid = (low + high) / 2
            if self._log_ratio(mid) < target:
                low = mid
            else:
                high = mid
        bound = (self.total - high) / self.n
        verdict: Literal["INSUFFICIENT_EVIDENCE", "KEEP_CHAMPION", "PROMOTE_READY"] = "KEEP_CHAMPION"
        if self.n < self.min_samples:
            verdict = "INSUFFICIENT_EVIDENCE"
        elif p < self.alpha and bound > 0:
            verdict = "PROMOTE_READY"
        return Evidence(self.n, self.total / self.n, log_ratio, p, bound, verdict)


async def evaluate_shadow(
    db,
    champion: str,
    challenger: str,
    reference_time: datetime,
    *,
    psmt_days: int = 30,
    alpha: float = 0.05,
    tau_sq: float = 0.0025,
    min_samples: int = 50,
) -> Evidence:
    """Read a fixed model pair in maturity order with labels frozen at the PSMT boundary."""
    if not champion or not challenger or champion == challenger:
        raise ValueError("Expected two distinct version identities")
    ref, window = utc(reference_time), horizon(psmt_days)
    trial = MSPRT(alpha=alpha, tau_sq=tau_sq, min_samples=min_samples)
    sink, pred, shadow, tx = ConsumedScoringEvent, FraudPrediction, ShadowPrediction, Transaction
    # A late sink/score becomes eligible on arrival, so it cannot precede a previous look.
    available = func.greatest(tx.tx_timestamp + window, sink.consumed_at, pred.created_at, shadow.created_at)
    query = (
        select(
            tx.tx_timestamp,
            tx.amount,
            pred.raw_decision,
            pred.queue_lambda,
            shadow.calibrated_prob,
            sink.observed_label,
            sink.label_observed_at,
            ScoringOutbox.payload["_policy"],
            sink.payload["schema_hash"].astext,
        )
        .select_from(sink)
        .join(tx, tx.id == sink.transaction_id)
        .join(pred, pred.transaction_id == tx.id)
        .join(shadow, shadow.transaction_id == tx.id)
        .join(ScoringOutbox, ScoringOutbox.transaction_id == tx.id)
        .where(pred.model_version == champion, shadow.model_version == challenger, available <= ref)
        .order_by(available, tx.id)
    )
    async with db.session() as session:
        async for event, amount, action, penalty, prob, label, observed, audit, schema in await session.stream(query):
            if (
                schema != SCHEMA_HASH
                or not audit
                or audit.get("policy_version") != "1.1"
                or (observed is not None and observed < event)
            ):
                raise ValueError("Invalid pair or missing policy audit")
            # Do not selectively admit early positives into sequential inference.
            y = int(bool(label) and observed is not None and observed <= event + window)
            usd = float(amount)
            alternative = evaluate_decision(prob, usd, lambda_queue_penalty=penalty).action
            if audit.get("rule_id") is not None:
                alternative = audit.get("rule_action") or action
            if audit.get("guard") and alternative == "APPROVE":
                alternative = "REVIEW"
            trial.update(action, alternative, y, usd)
    return trial.result()


async def main():
    from backend.app.workers import database

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--champion", required=True)
    parser.add_argument("--challenger", required=True)
    parser.add_argument("--reference-time", required=True, type=datetime.fromisoformat)
    parser.add_argument("--psmt-days", type=int, default=30)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--tau-sq", type=float, default=0.0025)
    parser.add_argument("--min-samples", type=int, default=50)
    args = vars(parser.parse_args())
    db = database()
    try:
        result = await evaluate_shadow(db, **args)
        print(json.dumps({**args, **asdict(result)}, default=str, allow_nan=False))
    finally:
        await db.dispose()


if __name__ == "__main__":
    asyncio.run(main())
