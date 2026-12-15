"""Eventos técnicos de Vita por voz: ai.vita_voice_events.

Recibe lo que el event log por turno no admite: etapas de la API y del teléfono,
que llegan después del cierre, y turnos rechazados antes de generar. Solo
códigos, nombres de listas cerradas y números. Sin paciente, usuario ni hilo.

El downgrade elimina la tabla y sus datos.
"""

import sqlalchemy as sa

from alembic import op

revision = "c4e81b7d2f90"
down_revision = "aba01c5ed918"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "vita_voice_events",
        sa.Column("id", sa.Uuid(as_uuid=False), primary_key=True),
        sa.Column(
            "session_id",
            sa.String(36),
            sa.ForeignKey("ai.vita_voice_sessions.id", ondelete="CASCADE"),
        ),
        sa.Column("ordinal", sa.Integer),
        sa.Column("provider_turn", sa.Integer),
        sa.Column("source", sa.String(8), nullable=False),
        sa.Column("stage", sa.String(32), nullable=False),
        sa.Column("code", sa.String(64), nullable=False),
        sa.Column("reason", sa.String(64)),
        sa.Column("seq", sa.Integer, nullable=False),
        sa.Column("elapsed_ms", sa.Integer),
        sa.Column("screen", sa.String(64)),
        sa.Column("tool", sa.String(64)),
        sa.Column("amount", sa.Integer),
        sa.Column("language", sa.String(2)),
        sa.Column("release", sa.String(40)),
        sa.Column("qa", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column(
            "recorded_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("now()"),
        ),
        sa.CheckConstraint("source IN ('ai', 'api', 'app')", name="ck_vita_voice_events_source"),
        sa.CheckConstraint("elapsed_ms >= 0", name="ck_vita_voice_events_elapsed"),
        sa.CheckConstraint("amount > 0", name="ck_vita_voice_events_amount"),
        schema="ai",
    )
    op.create_index(
        "ix_vita_voice_events_session_recorded",
        "vita_voice_events",
        ["session_id", "recorded_at"],
        schema="ai",
    )
    op.create_index(
        "ix_vita_voice_events_recorded", "vita_voice_events", ["recorded_at"], schema="ai"
    )
    # Un reintento del proveedor o un reenvío del teléfono no duplica. Los turnos
    # rechazados no tienen ordinal: los distingue el contador del proveedor, en negativo.
    op.create_index(
        "uq_vita_voice_events_natural",
        "vita_voice_events",
        [
            "session_id",
            "source",
            "stage",
            "seq",
            "code",
            sa.text("COALESCE(reason, '')"),
            sa.text("COALESCE(ordinal, -1 - provider_turn, 0)"),
        ],
        unique=True,
        schema="ai",
    )
    op.execute("REVOKE ALL ON ai.vita_voice_events FROM PUBLIC")
    # Misma regla que el event log por turno: se inserta o se borra, no se corrige.
    op.execute(
        "CREATE TRIGGER trg_vita_voice_events_append_only BEFORE UPDATE ON ai.vita_voice_events "
        "FOR EACH ROW EXECUTE FUNCTION ai.vita_event_log_append_only()"
    )


def downgrade() -> None:
    op.drop_table("vita_voice_events", schema="ai")
