from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger,
    CheckConstraint,
    DateTime,
    FetchedValue,
    ForeignKey,
    Index,
    Numeric,
    String,
    UniqueConstraint,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    pass


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        CheckConstraint("state IN ('CANDIDATE', 'CHALLENGER', 'CHAMPION', 'RETIRED')", name="ck_model_state"),
        CheckConstraint("schema_hash ~ '^[a-f0-9]{64}$'", name="ck_model_schema_hash"),
        CheckConstraint(
            "(threshold_review IS NULL AND threshold_block IS NULL) OR "
            "(threshold_review IS NOT NULL AND threshold_block IS NOT NULL AND 0 < threshold_review "
            "AND threshold_review < threshold_block AND threshold_block < 1)",
            name="ck_model_thresholds",
        ),
        Index("model_one_champion", "state", unique=True, postgresql_where=text("state = 'CHAMPION'")),
        Index("model_one_challenger", "state", unique=True, postgresql_where=text("state = 'CHALLENGER'")),
    )

    config_epoch: Mapped[int] = mapped_column(BigInteger, server_default=text("0"))
    model_version: Mapped[str] = mapped_column(String(128), primary_key=True)
    state: Mapped[str] = mapped_column(String(16), server_default="CANDIDATE")
    schema_hash: Mapped[str] = mapped_column(String(64))
    threshold_review: Mapped[float | None]
    threshold_block: Mapped[float | None]
    artifact_uri: Mapped[str] = mapped_column(String(2048))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class RiskRule(Base):
    __tablename__ = "risk_rules"
    __table_args__ = (
        CheckConstraint("priority >= 0", name="ck_rule_priority"),
        CheckConstraint("action IN ('APPROVE', 'REVIEW', 'BLOCK')", name="ck_rule_action"),
    )

    rule_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    priority: Mapped[int]
    enabled: Mapped[bool]
    predicates: Mapped[list[dict[str, object]]] = mapped_column(JSONB)
    action: Mapped[str] = mapped_column(String(8))


class Transaction(Base):
    __tablename__ = "transactions"
    __table_args__ = (
        UniqueConstraint("external_tx_id", name="uq_transactions_external_tx_id"),
        UniqueConstraint("idempotency_key", name="uq_transactions_idempotency_key"),
        CheckConstraint("amount BETWEEN 0 AND 1000000", name="ck_transaction_amount"),
        Index("ix_transactions_card_time", "card_uid", "tx_timestamp"),
        Index("ix_transactions_device_time", "device_id", "tx_timestamp"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    external_tx_id: Mapped[str] = mapped_column(String(128))
    idempotency_key: Mapped[str] = mapped_column(String(128))
    card_uid: Mapped[str] = mapped_column(String(128))
    device_id: Mapped[str | None] = mapped_column(String(128))
    amount: Mapped[Decimal] = mapped_column(Numeric(9, 2))
    tx_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    features: Mapped[dict[str, object]] = mapped_column(JSONB, server_default=text("'{}'::jsonb"))


class QueueSnapshot:
    queue_lambda: Mapped[float] = mapped_column(server_default=text("0.0"))
    effective_review_ops_cost: Mapped[float] = mapped_column(server_default=text("4.0"))


def queue_constraint(table):
    return CheckConstraint(
        "queue_lambda >= 0 AND queue_lambda < 'Infinity'::float8 AND effective_review_ops_cost = 4.0 + queue_lambda",
        name=f"ck_{table}_queue_cost",
    )


class FraudPrediction(QueueSnapshot, Base):
    __tablename__ = "fraud_predictions"
    __table_args__ = (
        queue_constraint(__tablename__),
        CheckConstraint(
            "raw_decision IN ('APPROVE','REVIEW','BLOCK') AND logged_propensity > 0 AND logged_propensity <= 1 AND "
            "((is_explored AND raw_decision='BLOCK' AND decision='REVIEW' AND logged_propensity <= 0.05 AND exploration_policy_version IS NOT NULL) "
            "OR (NOT is_explored AND raw_decision=decision))",
            name="ck_prediction_exploration",
        ),
        CheckConstraint("calibrated_prob BETWEEN 0 AND 1", name="ck_fraud_probability"),
        CheckConstraint("decision IN ('APPROVE', 'REVIEW', 'BLOCK')", name="ck_fraud_decision"),
        CheckConstraint("latency_ms > 0 AND latency_ms < 'Infinity'::float8", name="ck_fraud_latency"),
    )

    transaction_id: Mapped[UUID] = mapped_column(ForeignKey("transactions.id"), primary_key=True)
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.model_version"))
    calibrated_prob: Mapped[float]
    feature_vector: Mapped[list[float] | None] = mapped_column(JSONB)
    top_reasons: Mapped[list[dict[str, object]]] = mapped_column(JSONB, server_default=text("'[]'::jsonb"))
    decision: Mapped[str] = mapped_column(String(8))
    raw_decision: Mapped[str] = mapped_column(String(16), server_default=FetchedValue())
    is_explored: Mapped[bool] = mapped_column(server_default=text("false"))
    logged_propensity: Mapped[float] = mapped_column(server_default=text("1.0"))
    exploration_policy_version: Mapped[str | None] = mapped_column(String(32))
    latency_ms: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ShadowPrediction(Base):
    __tablename__ = "shadow_predictions"
    __table_args__ = (CheckConstraint("calibrated_prob BETWEEN 0 AND 1", name="ck_shadow_probability"),)

    transaction_id: Mapped[UUID] = mapped_column(ForeignKey("transactions.id"), primary_key=True)
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.model_version"), primary_key=True)
    calibrated_prob: Mapped[float]
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ReviewCase(Base):
    __tablename__ = "review_cases"
    __table_args__ = (
        UniqueConstraint("transaction_id", name="uq_review_cases_transaction_id"),
        CheckConstraint("case_source IN ('policy','exploration')", name="ck_review_source"),
        CheckConstraint("version >= 1", name="ck_review_case_version"),
        CheckConstraint("state IN ('OPEN', 'IN_REVIEW', 'RESOLVED')", name="ck_review_case_state"),
        Index("ix_review_cases_state_created", "state", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    transaction_id: Mapped[UUID] = mapped_column(ForeignKey("transactions.id"))
    case_source: Mapped[str] = mapped_column(String(32), server_default="policy")
    state: Mapped[str] = mapped_column(String(16), server_default="OPEN")
    version: Mapped[int] = mapped_column(server_default="1")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class DriftReport(Base):
    __tablename__ = "drift_reports"
    __table_args__ = (CheckConstraint("window_start < window_end", name="ck_drift_window"),)

    id: Mapped[UUID] = mapped_column(primary_key=True, default=uuid4)
    model_version: Mapped[str] = mapped_column(ForeignKey("model_versions.model_version"))
    window_start: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    window_end: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    metrics: Mapped[dict[str, object]] = mapped_column(JSONB)


class ConsumedScoringEvent(Base):
    __tablename__ = "consumed_scoring_events"
    __table_args__ = (
        Index("ix_consumed_scoring_events_consumed_at_event_id_desc", text("consumed_at DESC"), text("event_id DESC")),
        CheckConstraint("(observed_label IS NULL) = (label_observed_at IS NULL)", name="ck_label_timestamp"),
    )

    event_id: Mapped[UUID] = mapped_column(primary_key=True)
    transaction_id: Mapped[UUID] = mapped_column(unique=True)
    payload: Mapped[dict[str, object]] = mapped_column(JSONB)
    consumed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    observed_label: Mapped[bool | None]
    label_observed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class ScoringOutbox(QueueSnapshot, Base):
    __tablename__ = "scoring_outbox"
    __table_args__ = (
        queue_constraint(__tablename__),
        Index("ix_scoring_pending", "transaction_id", postgresql_where=text("NOT projected")),
        Index("ix_scoring_pending_created_at", "created_at", postgresql_where=text("NOT projected")),
        Index(
            "ix_scoring_lease", "lease_until", "created_at", "transaction_id", postgresql_where=text("NOT published")
        ),
        Index("ix_scoring_unpublished", "created_at", "transaction_id", postgresql_where=text("NOT published")),
    )
    transaction_id: Mapped[UUID] = mapped_column(ForeignKey("transactions.id"), primary_key=True)
    request_hash: Mapped[str] = mapped_column(String(64))
    payload: Mapped[dict[str, object]] = mapped_column(JSONB)
    traceparent: Mapped[str | None] = mapped_column(String(64))
    chronon_snapshot: Mapped[dict[str, object] | None] = mapped_column(JSONB(none_as_null=True))
    projected: Mapped[bool] = mapped_column(server_default=text("false"))
    lease_token: Mapped[str | None] = mapped_column(String(64))
    lease_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    published: Mapped[bool] = mapped_column(server_default=text("false"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
