"""Fence outbox deliveries and support the latest consumed-event window."""

import sqlalchemy as sa
from alembic import op

revision = "0005_outbox_lease_and_sink_index"
down_revision = "0004_stream_sink_and_drift"
branch_labels = None
depends_on = None

SINK_INDEX = "ix_consumed_scoring_events_consumed_at_event_id_desc"


def upgrade():
    op.add_column("scoring_outbox", sa.Column("lease_token", sa.String(64)))
    for column in ("lease_until", "published_at"):
        op.add_column("scoring_outbox", sa.Column(column, sa.DateTime(timezone=True)))
    op.create_index(
        "ix_scoring_lease",
        "scoring_outbox",
        ["lease_until", "created_at", "transaction_id"],
        postgresql_where=sa.text("NOT published"),
    )
    op.create_index(SINK_INDEX, "consumed_scoring_events", [sa.text("consumed_at DESC"), sa.text("event_id DESC")])


def downgrade():
    op.drop_index(SINK_INDEX, table_name="consumed_scoring_events")
    op.drop_index("ix_scoring_lease", table_name="scoring_outbox")
    for column in ("published_at", "lease_until", "lease_token"):
        op.drop_column("scoring_outbox", column)
