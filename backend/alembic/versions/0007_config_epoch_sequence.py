"""Stamp each committed control-plane change on its active champion."""

import sqlalchemy as sa
from alembic import op

revision = "0007_config_epoch_sequence"
down_revision = "0006_closed_loop_v1_3"
branch_labels = None
depends_on = None


def upgrade():
    op.execute("CREATE SEQUENCE fraud_config_epoch_seq")
    op.add_column(
        "model_versions", sa.Column("config_epoch", sa.BigInteger(), nullable=False, server_default=sa.text("0"))
    )


def downgrade():
    op.drop_column("model_versions", "config_epoch")
    op.execute("DROP SEQUENCE fraud_config_epoch_seq")
