"""Evidencia cifrada de voz con caducidad por tipo."""
from alembic import op

revision = "aba01c5ed918"
down_revision = "b3f8d2a61c07"
branch_labels = depends_on = None


def upgrade():
    op.execute("""
        CREATE TABLE ai.vita_evidence (
            id char(64) PRIMARY KEY,
            category text NOT NULL CHECK (category IN ('turn', 'audio')),
            failed boolean NOT NULL,
            recorded_at timestamptz NOT NULL DEFAULT now(),
            expires_at timestamptz NOT NULL,
            ciphertext bytea NOT NULL,
            CHECK (expires_at <= recorded_at +
               CASE category WHEN 'audio' THEN interval '720 hours' ELSE interval '2160 hours' END)
        )
    """)
    op.execute("CREATE INDEX ix_vita_evidence_expiry ON ai.vita_evidence(expires_at)")
    op.execute("REVOKE ALL ON ai.vita_evidence FROM PUBLIC")


def downgrade():
    op.drop_table("vita_evidence", schema="ai")
