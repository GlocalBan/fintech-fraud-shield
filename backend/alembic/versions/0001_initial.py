"""Create the seven PostgreSQL tables and their initial constraints."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "model_versions",
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("state", sa.String(length=16), server_default="CANDIDATE", nullable=False),
        sa.Column("schema_hash", sa.String(length=64), nullable=False),
        sa.Column("artifact_uri", sa.String(length=2048), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("schema_hash ~ '^[a-f0-9]{64}$'", name="ck_model_schema_hash"),
        sa.CheckConstraint("state IN ('CANDIDATE', 'CHALLENGER', 'CHAMPION', 'RETIRED')", name="ck_model_state"),
        sa.PrimaryKeyConstraint("model_version"),
    )
    op.create_index(
        "model_one_challenger",
        "model_versions",
        ["state"],
        unique=True,
        postgresql_where=sa.text("state = 'CHALLENGER'"),
    )
    op.create_index(
        "model_one_champion", "model_versions", ["state"], unique=True, postgresql_where=sa.text("state = 'CHAMPION'")
    )
    op.create_table(
        "risk_rules",
        sa.Column("rule_id", sa.String(length=64), nullable=False),
        sa.Column("priority", sa.Integer(), nullable=False),
        sa.Column("enabled", sa.Boolean(), nullable=False),
        sa.Column("predicates", postgresql.JSONB(), nullable=False),
        sa.Column("action", sa.String(length=8), nullable=False),
        sa.CheckConstraint("action IN ('APPROVE', 'REVIEW', 'BLOCK')", name="ck_rule_action"),
        sa.CheckConstraint("priority >= 0", name="ck_rule_priority"),
        sa.PrimaryKeyConstraint("rule_id"),
    )
    op.create_table(
        "transactions",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("external_tx_id", sa.String(length=128), nullable=False),
        sa.Column("idempotency_key", sa.String(length=128), nullable=False),
        sa.Column("card_uid", sa.String(length=128), nullable=False),
        sa.Column("device_id", sa.String(length=128), nullable=True),
        sa.Column("amount", sa.Numeric(precision=9, scale=2), nullable=False),
        sa.Column("tx_timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("features", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.CheckConstraint("amount BETWEEN 0 AND 1000000", name="ck_transaction_amount"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("external_tx_id", name="uq_transactions_external_tx_id"),
        sa.UniqueConstraint("idempotency_key", name="uq_transactions_idempotency_key"),
    )
    op.create_index("ix_transactions_card_time", "transactions", ["card_uid", "tx_timestamp"], unique=False)
    op.create_index("ix_transactions_device_time", "transactions", ["device_id", "tx_timestamp"], unique=False)
    op.create_table(
        "drift_reports",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("window_start", sa.DateTime(timezone=True), nullable=False),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("metrics", postgresql.JSONB(), nullable=False),
        sa.CheckConstraint("window_start < window_end", name="ck_drift_window"),
        sa.ForeignKeyConstraint(
            ["model_version"],
            ["model_versions.model_version"],
        ),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_table(
        "fraud_predictions",
        sa.Column("transaction_id", sa.Uuid(), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("calibrated_prob", sa.Float(), nullable=False),
        sa.Column("decision", sa.String(length=8), nullable=False),
        sa.Column("latency_ms", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("decision IN ('APPROVE', 'REVIEW', 'BLOCK')", name="ck_fraud_decision"),
        sa.CheckConstraint("latency_ms > 0 AND latency_ms < 'Infinity'::float8", name="ck_fraud_latency"),
        sa.CheckConstraint("calibrated_prob BETWEEN 0 AND 1", name="ck_fraud_probability"),
        sa.ForeignKeyConstraint(
            ["model_version"],
            ["model_versions.model_version"],
        ),
        sa.ForeignKeyConstraint(
            ["transaction_id"],
            ["transactions.id"],
        ),
        sa.PrimaryKeyConstraint("transaction_id"),
    )
    op.create_table(
        "review_cases",
        sa.Column("id", sa.Uuid(), nullable=False),
        sa.Column("transaction_id", sa.Uuid(), nullable=False),
        sa.Column("state", sa.String(length=16), server_default="OPEN", nullable=False),
        sa.Column("version", sa.Integer(), server_default="1", nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("state IN ('OPEN', 'IN_REVIEW', 'RESOLVED')", name="ck_review_case_state"),
        sa.CheckConstraint("version >= 1", name="ck_review_case_version"),
        sa.ForeignKeyConstraint(
            ["transaction_id"],
            ["transactions.id"],
        ),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("transaction_id", name="uq_review_cases_transaction_id"),
    )
    op.create_index("ix_review_cases_state_created", "review_cases", ["state", "created_at", "id"], unique=False)
    op.create_table(
        "shadow_predictions",
        sa.Column("transaction_id", sa.Uuid(), nullable=False),
        sa.Column("model_version", sa.String(length=128), nullable=False),
        sa.Column("calibrated_prob", sa.Float(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("calibrated_prob BETWEEN 0 AND 1", name="ck_shadow_probability"),
        sa.ForeignKeyConstraint(
            ["model_version"],
            ["model_versions.model_version"],
        ),
        sa.ForeignKeyConstraint(
            ["transaction_id"],
            ["transactions.id"],
        ),
        sa.PrimaryKeyConstraint("transaction_id", "model_version"),
    )


def downgrade() -> None:
    op.drop_table("shadow_predictions")
    op.drop_index("ix_review_cases_state_created", table_name="review_cases")
    op.drop_table("review_cases")
    op.drop_table("fraud_predictions")
    op.drop_table("drift_reports")
    op.drop_index("ix_transactions_device_time", table_name="transactions")
    op.drop_index("ix_transactions_card_time", table_name="transactions")
    op.drop_table("transactions")
    op.drop_table("risk_rules")
    op.drop_index("model_one_champion", table_name="model_versions", postgresql_where=sa.text("state = 'CHAMPION'"))
    op.drop_index("model_one_challenger", table_name="model_versions", postgresql_where=sa.text("state = 'CHALLENGER'"))
    op.drop_table("model_versions")
