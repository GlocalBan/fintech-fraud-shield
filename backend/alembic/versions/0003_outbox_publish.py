"""Track transactions.scored delivery independently of Redis projection."""

import sqlalchemy as sa
from alembic import op

revision = "0003_outbox_publish"
down_revision = "0002_scoring"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("scoring_outbox", sa.Column("published", sa.Boolean(), nullable=False, server_default=sa.false()))
    op.add_column(
        "scoring_outbox",
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index(
        "ix_scoring_unpublished",
        "scoring_outbox",
        ["created_at", "transaction_id"],
        postgresql_where=sa.text("NOT published"),
    )


def downgrade():
    op.drop_index("ix_scoring_unpublished", table_name="scoring_outbox")
    op.drop_column("scoring_outbox", "created_at")
    op.drop_column("scoring_outbox", "published")
