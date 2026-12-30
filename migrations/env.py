import os
from pathlib import Path

from alembic import context
from sqlalchemy import create_engine

from app.db.models import Base

# Read directly so migrations do not need API keys.
data_dir = Path(os.getenv("DATA_DIR", "data"))
data_dir.mkdir(parents=True, exist_ok=True)
engine = create_engine(f"sqlite:///{data_dir / 'tutor.db'}")

with engine.connect() as connection:
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()
