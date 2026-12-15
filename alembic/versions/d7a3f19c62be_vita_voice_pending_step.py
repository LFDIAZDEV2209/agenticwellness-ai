"""Paso de pantalla pendiente por turno de voz.

Columna opcional: las instancias anteriores la ignoran y siguen funcionando.
"""

import sqlalchemy as sa

from alembic import op

revision = "d7a3f19c62be"
down_revision = "aba01c5ed918"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "vita_voice_turns", sa.Column("pending_step", sa.String(64), nullable=True), schema="ai"
    )


def downgrade() -> None:
    op.drop_column("vita_voice_turns", "pending_step", schema="ai")
