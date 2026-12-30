import os
from pathlib import Path
from typing import Literal

from alembic import context
from sqlalchemy import create_engine

from app.db.models import Base, UtcDateTime

# Read directly so migrations do not need API keys.
data_dir = Path(os.getenv("DATA_DIR", "data"))
data_dir.mkdir(parents=True, exist_ok=True)
engine = create_engine(f"sqlite:///{data_dir / 'tutor.db'}")


def render_item(kind: str, item: object, _: object) -> str | Literal[False]:
    """Write our column types as plain ones, so migrations do not depend on app code."""
    return "sa.DateTime()" if kind == "type" and isinstance(item, UtcDateTime) else False


with engine.connect() as connection:
    context.configure(
        connection=connection,
        target_metadata=Base.metadata,
        render_as_batch=True,
        render_item=render_item,
    )
    with context.begin_transaction():
        context.run_migrations()
