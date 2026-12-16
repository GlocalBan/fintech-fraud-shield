"""As-of training cohorts from immutable scoring-time features and delayed settlements."""

from bisect import bisect_right
from collections.abc import Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from math import fsum, isfinite
from typing import Literal

from sqlalchemy import select

from backend.app.db.models import ConsumedScoringEvent, FraudPrediction, Transaction
from shared.feature_spec import SCHEMA_HASH, load_feature_spec

Mode = Literal["strict_cohort", "inverse_maturity_weighted", "selective_ips"]


@dataclass(frozen=True)
class Observation:
    transaction_id: str
    event_time: datetime
    observed_label: bool | None
    label_observed_at: datetime | None
    features: tuple[float, ...] = ()
    decision: str = "APPROVE"
    propensity: float | None = None


@dataclass(frozen=True)
class Sample:
    transaction_id: str
    event_time: datetime
    label: int
    features: tuple[float, ...]
    weight: float
    early: bool
    delay_cdf: float


@dataclass(frozen=True)
class Cohort:
    reference_time: datetime
    psmt_days: int
    mode: Mode
    samples: tuple[Sample, ...]
    mature_count: int
    mature_positives: int
    quarantined: int

    @property
    def baseline(self) -> float:
        return self.mature_positives / self.mature_count if self.mature_count else 0.0

    @property
    def prevalence(self) -> float:
        if not self.samples:
            return 0.0
        return fsum(s.weight for s in self.samples if s.label) / fsum(s.weight for s in self.samples)


def utc(value: datetime) -> datetime:
    if value.utcoffset() is None:
        raise ValueError("Timezone-aware timestamp required")
    return value.astimezone(UTC)


def horizon(psmt_days: int) -> timedelta:
    if type(psmt_days) is not int or psmt_days <= 0:
        raise ValueError("PSMT must be a positive number of whole days")
    return timedelta(days=psmt_days)


def build_dataset(
    rows: Iterable[Observation],
    reference_time: datetime,
    *,
    psmt_days: int = 30,
    mode: Mode = "strict_cohort",
) -> Cohort:
    """Treat absence as a negative only after PSMT. Never expose future labels in returned samples.

    Selective IPS requires positivity (overlap). A deterministic BLOCK can leave a group
    with zero observation probability. Recovering its outcomes requires exploration traffic.
    """
    ref = utc(reference_time)
    window = horizon(psmt_days)
    if mode not in ("strict_cohort", "inverse_maturity_weighted", "selective_ips"):
        raise ValueError("Invalid feedback settings")
    seen = set()
    mature = []
    early = []
    delays = []
    for row in rows:
        if row.transaction_id in seen:
            raise ValueError("Duplicate transaction")
        seen.add(row.transaction_id)
        event = utc(row.event_time)
        observed = utc(row.label_observed_at) if row.label_observed_at is not None else None
        if (
            (row.observed_label is None) != (observed is None)
            or row.observed_label not in (None, 0, 1)
            or (observed is not None and observed < event)
        ):
            raise ValueError("Inconsistent settlement")
        age = ref - event
        if age < timedelta(0):
            continue
        if row.decision not in ("APPROVE", "REVIEW", "BLOCK"):
            raise ValueError("Unknown authorization decision")
        # An authorization denied before settlement is censored even after PSMT.
        if row.decision == "BLOCK":
            continue
        weight = 1.0
        if mode == "selective_ips":
            if age < window or observed is None or observed > ref:
                continue
            p = row.propensity
            if p is None or isinstance(p, bool) or not isfinite(p) or not 0 < p <= 1:
                raise ValueError("Missing or invalid authorization propensity")
            weight = min(20.0, 1 / max(0.05, p))
        positive = bool(row.observed_label and observed is not None and observed <= ref)
        if age >= window:
            mature.append(Sample(row.transaction_id, event, int(positive), row.features, weight, False, 1.0))
            if positive and observed is not None:
                delays.append(observed - event)
        elif positive and mode == "inverse_maturity_weighted":
            early.append((row, age))

    samples = mature
    if mode == "selective_ips" and mature:
        # Hájek normalization preserves the observed sample size.
        scale = len(mature) / fsum(s.weight for s in mature)
        samples = [replace(s, weight=s.weight * scale) for s in mature]
    n, k = len(mature), len(delays)
    # Calibrate inverse weights within the positive class. Preserve the mature
    # positive mass k and negative mass n-k exactly, with no synthetic negatives.
    if early and k:
        delays.sort()
        weighted = []
        for row, age in early:
            # One observed delay is the empirical resolution. Bound 1/F by k.
            cdf = max(1, bisect_right(delays, age)) / k
            weighted.append((row, cdf))
        scale = k / (k + fsum(1 / cdf for _, cdf in weighted))
        samples = [replace(s, weight=scale) if s.label else s for s in mature]
        for row, cdf in weighted:
            samples.append(Sample(row.transaction_id, utc(row.event_time), 1, row.features, scale / cdf, True, cdf))
    samples.sort(key=lambda s: (s.event_time, s.transaction_id))
    return Cohort(ref, psmt_days, mode, tuple(samples), n, k, len(seen) - len(samples))


async def load_dataset(
    db,
    reference_time: datetime,
    *,
    psmt_days: int = 30,
    mode: Mode = "strict_cohort",
    authorization_propensities: dict[str, float] | None = None,
) -> Cohort:
    """Join at transaction identity. Use order time, never consumer arrival time, to compute age."""
    ref = utc(reference_time)
    sink, pred = ConsumedScoringEvent, FraudPrediction
    query = (
        select(
            sink.transaction_id,
            Transaction.tx_timestamp,
            sink.observed_label,
            sink.label_observed_at,
            sink.payload["schema_hash"].astext,
            pred.feature_vector,
            pred.decision,
        )
        .select_from(sink)
        .join(Transaction, Transaction.id == sink.transaction_id)
        .join(pred, pred.transaction_id == sink.transaction_id)
        .where(sink.consumed_at <= ref, Transaction.tx_timestamp <= ref, pred.created_at <= ref)
    )
    width = len(load_feature_spec().contract["x-model-feature-order"])
    rows = []
    async with db.session() as session:
        async for uid, event, label, seen, schema, features, decision in await session.stream(query):
            if schema != SCHEMA_HASH or not features or len(features) != width or not all(map(isfinite, features)):
                raise ValueError("Expected a frozen scoring-time feature vector")
            # Only logged as-of propensities are eligible. A fraud score is not an authorization probability.
            propensity = (authorization_propensities or {}).get(str(uid))
            rows.append(Observation(str(uid), event, label, seen, tuple(features), decision, propensity))
    return build_dataset(rows, ref, psmt_days=psmt_days, mode=mode)
