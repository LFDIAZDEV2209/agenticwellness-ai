"""Duración real de cada llamada de voz, para el límite mensual de minutos.

Sólo agrega una columna nullable: compatible con lectores/escritores anteriores y sin
reescribir la tabla. Downgrade no destructivo salvo por los segundos conciliados.
"""

import sqlalchemy as sa

from alembic import op

revision = "e5b2a7c19d34"
down_revision = "c4e81b7d2f90"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "vita_voice_sessions",
        sa.Column("duration_seconds", sa.Integer(), nullable=True),
        schema="ai",
    )


def downgrade() -> None:
    op.drop_column("vita_voice_sessions", "duration_seconds", schema="ai")
