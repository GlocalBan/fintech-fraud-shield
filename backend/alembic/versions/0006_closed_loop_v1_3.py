"""Persist the queue price used by the decision, with historical v1.1 defaults."""

import sqlalchemy as sa
from alembic import op

revision = "0006_closed_loop_v1_3"
down_revision = "0005_outbox_lease_and_sink_index"
branch_labels = None
depends_on = None

TABLES = ("fraud_predictions", "scoring_outbox")


def upgrade():
    for table in TABLES:
        op.add_column(table, sa.Column("queue_lambda", sa.Float(), nullable=False, server_default=sa.text("0.0")))
        op.add_column(
            table, sa.Column("effective_review_ops_cost", sa.Float(), nullable=False, server_default=sa.text("4.0"))
        )
        op.create_check_constraint(
            f"ck_{table}_queue_cost",
            table,
            "queue_lambda >= 0 AND queue_lambda < 'Infinity'::float8 AND effective_review_ops_cost = 4.0 + queue_lambda",
        )


def downgrade():
    for table in reversed(TABLES):
        op.drop_constraint(f"ck_{table}_queue_cost", table, type_="check")
        op.drop_column(table, "effective_review_ops_cost")
        op.drop_column(table, "queue_lambda")
