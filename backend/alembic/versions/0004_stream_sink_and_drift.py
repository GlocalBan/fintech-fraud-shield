"""Independent scored-event inbox and local point-in-time drift inputs."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0004_stream_sink_and_drift"
down_revision = "0003_outbox_publish"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("fraud_predictions", sa.Column("feature_vector", JSONB))
    op.create_table(
        "consumed_scoring_events",
        sa.Column("event_id", sa.Uuid(), primary_key=True),
        sa.Column("transaction_id", sa.Uuid(), nullable=False, unique=True),
        sa.Column("payload", JSONB, nullable=False),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("observed_label", sa.Boolean()),
        sa.Column("label_observed_at", sa.DateTime(timezone=True)),
        sa.CheckConstraint("(observed_label IS NULL) = (label_observed_at IS NULL)", name="ck_label_timestamp"),
    )


def downgrade():
    op.drop_table("consumed_scoring_events")
    op.drop_column("fraud_predictions", "feature_vector")
