"""Index the oldest unprojected event without blocking normal outbox writes."""

import sqlalchemy as sa
from alembic import op

revision = "0010_outbox_pending_age"
down_revision = "0009_outbox_isolated_columns"
branch_labels = None
depends_on = None

INDEX = "ix_scoring_pending_created_at"


def upgrade():
    with op.get_context().autocommit_block():
        op.create_index(
            INDEX,
            "scoring_outbox",
            ["created_at"],
            unique=False,
            postgresql_where=sa.text("NOT projected"),
            postgresql_concurrently=True,
        )


def downgrade():
    with op.get_context().autocommit_block():
        op.drop_index(INDEX, table_name="scoring_outbox", postgresql_concurrently=True)
