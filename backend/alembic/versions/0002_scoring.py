"""Persist thresholds, selective explanations and the committed projection outbox."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0002_scoring"
down_revision = "0001_initial"
branch_labels = None
depends_on = None


def upgrade():
    for name in ("threshold_review", "threshold_block"):
        op.add_column("model_versions", sa.Column(name, sa.Float()))
    op.create_check_constraint(
        "ck_model_thresholds",
        "model_versions",
        "(threshold_review IS NULL AND threshold_block IS NULL) OR "
        "(threshold_review IS NOT NULL AND threshold_block IS NOT NULL AND 0 < threshold_review "
        "AND threshold_review < threshold_block AND threshold_block < 1)",
    )
    op.add_column(
        "fraud_predictions", sa.Column("top_reasons", JSONB, nullable=False, server_default=sa.text("'[]'::jsonb"))
    )
    op.create_table(
        "scoring_outbox",
        sa.Column("transaction_id", sa.Uuid(), sa.ForeignKey("transactions.id"), primary_key=True),
        sa.Column("request_hash", sa.String(64), nullable=False),
        sa.Column("payload", JSONB, nullable=False),
        sa.Column("projected", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    op.create_index(
        "ix_scoring_pending", "scoring_outbox", ["transaction_id"], postgresql_where=sa.text("NOT projected")
    )


def downgrade():
    op.drop_table("scoring_outbox")
    op.drop_column("fraud_predictions", "top_reasons")
    op.drop_constraint("ck_model_thresholds", "model_versions", type_="check")
    for name in ("threshold_review", "threshold_block"):
        op.drop_column("model_versions", name)
