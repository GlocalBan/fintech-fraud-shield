"""Isolate optional metadata from the stable v2.2.1 scoring document."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0009_outbox_isolated_columns"
down_revision = "0008_exploration_propensity"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("scoring_outbox", sa.Column("traceparent", sa.String(64)))
    op.add_column("scoring_outbox", sa.Column("chronon_snapshot", JSONB()))
    # Also normalize writes from a PR-17 process during rolling deployment.
    op.execute("""CREATE FUNCTION split_outbox_metadata() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        NEW.traceparent := COALESCE(NEW.traceparent,NEW.payload->>'_traceparent');
        NEW.chronon_snapshot := COALESCE(NEW.chronon_snapshot,NEW.payload->'_chronon_snapshot');
        NEW.payload := NEW.payload - '_traceparent' - '_chronon_snapshot';
        RETURN NEW;
    END $$""")
    op.execute("""CREATE TRIGGER separate_outbox_metadata BEFORE INSERT OR UPDATE OF payload
        ON scoring_outbox FOR EACH ROW
        WHEN (NEW.payload ?| ARRAY['_traceparent','_chronon_snapshot'])
        EXECUTE FUNCTION split_outbox_metadata()""")
    op.execute("""UPDATE scoring_outbox SET payload=payload
        WHERE payload ?| ARRAY['_traceparent','_chronon_snapshot']""")


def downgrade():
    # Never re-introduce private keys for a legacy reader. Archive telemetry before downgrade.
    op.execute("DROP TRIGGER separate_outbox_metadata ON scoring_outbox")
    op.execute("DROP FUNCTION split_outbox_metadata()")
    op.drop_column("scoring_outbox", "chronon_snapshot")
    op.drop_column("scoring_outbox", "traceparent")
