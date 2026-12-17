"""Backfill pre-exploration rows and retain compatibility with older TX1 writers."""

import sqlalchemy as sa
from alembic import op

revision = "0008_exploration_propensity"
down_revision = "0007_config_epoch_sequence"
branch_labels = None
depends_on = None


def upgrade():
    table = "fraud_predictions"
    op.add_column(table, sa.Column("raw_decision", sa.String(16)))
    op.add_column(table, sa.Column("is_explored", sa.Boolean, nullable=False, server_default=sa.false()))
    op.add_column(table, sa.Column("logged_propensity", sa.Float, nullable=False, server_default="1.0"))
    op.add_column(table, sa.Column("exploration_policy_version", sa.String(32)))
    op.execute("UPDATE fraud_predictions SET raw_decision=decision WHERE raw_decision IS NULL")
    # PostgreSQL column DEFAULT expressions cannot refer to another column.
    op.execute("""CREATE FUNCTION default_raw_decision() RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN NEW.raw_decision := NEW.decision; RETURN NEW; END $$""")
    op.execute("""CREATE TRIGGER fill_raw_decision BEFORE INSERT ON fraud_predictions
       FOR EACH ROW WHEN (NEW.raw_decision IS NULL) EXECUTE FUNCTION default_raw_decision()""")
    op.alter_column(table, "raw_decision", nullable=False)
    op.create_check_constraint(
        "ck_prediction_exploration",
        table,
        "raw_decision IN ('APPROVE','REVIEW','BLOCK') AND logged_propensity > 0 AND logged_propensity <= 1 AND "
        "((is_explored AND raw_decision='BLOCK' AND decision='REVIEW' AND logged_propensity <= 0.05 AND exploration_policy_version IS NOT NULL) "
        "OR (NOT is_explored AND raw_decision=decision))",
    )
    op.add_column("review_cases", sa.Column("case_source", sa.String(32), nullable=False, server_default="policy"))
    op.create_check_constraint("ck_review_source", "review_cases", "case_source IN ('policy','exploration')")


def downgrade():
    op.drop_constraint("ck_review_source", "review_cases", type_="check")
    op.drop_column("review_cases", "case_source")
    op.drop_constraint("ck_prediction_exploration", "fraud_predictions", type_="check")
    op.execute("DROP TRIGGER fill_raw_decision ON fraud_predictions")
    op.execute("DROP FUNCTION default_raw_decision()")
    for column in ("exploration_policy_version", "logged_propensity", "is_explored", "raw_decision"):
        op.drop_column("fraud_predictions", column)
