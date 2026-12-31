import os
from typing import Any, Literal

from alembic import context
from pgvector.sqlalchemy import VECTOR
from sqlalchemy import create_engine, text

from app.db.models import REQUIRED_EXTENSIONS, Base

# Read directly so migrations do not need API keys.
engine = create_engine(os.environ["DATABASE_URL"])


def render_item(kind: str, item: object, autogen_context: Any) -> Literal[False]:
    """Keep the default output, and add the import that vector columns need."""
    if kind == "type" and isinstance(item, VECTOR):
        autogen_context.imports.add(f"import {VECTOR.__module__}")
    return False


with engine.connect() as connection:
    for extension in REQUIRED_EXTENSIONS:
        connection.execute(text(f"CREATE EXTENSION IF NOT EXISTS {extension}"))
    connection.commit()
    context.configure(connection=connection, target_metadata=Base.metadata, render_item=render_item)
    with context.begin_transaction():
        context.run_migrations()
