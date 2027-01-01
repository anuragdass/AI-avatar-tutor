# Speech recognition for uploads and voice sessions: https://github.com/dkaraush/tinyasr (Apache-2.0)
FROM rust:1-slim-trixie AS tinyasr
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git
WORKDIR /src
ARG TINYASR_COMMIT=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
RUN git init -q \
    && git remote add origin https://github.com/dkaraush/tinyasr.git \
    && git sparse-checkout set --no-cone /src /include /Cargo.toml /LICENSE \
    && git fetch -q --depth 1 --filter=blob:none origin $TINYASR_COMMIT \
    && git checkout -q FETCH_HEAD \
    && cargo rustc --release --lib --features c-api --crate-type cdylib
# Each is about 30 MB and covers the languages in its name. All of them:
# https://github.com/dkaraush/tinyasr/tree/main/models
ARG TINYASR_MODELS="en-es-it-pt hi-mr-ur"
RUN mkdir -p /tinyasr/models \
    && cp target/release/libtinyasr.so LICENSE /tinyasr/ \
    && for file in silero_vad.onnx tinylid.bin $(printf '%s.tzf ' $TINYASR_MODELS); do \
        git show "FETCH_HEAD:models/$file.gz" | gunzip > "/tinyasr/models/$file" || exit 1; \
    done

FROM python:3.13-slim-trixie AS base
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 app \
    && mkdir /data && chown app:app /data
COPY --from=tinyasr /tinyasr /opt/tinyasr
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /bin/uv
ENV UV_PROJECT_ENVIRONMENT=/opt/venv \
    UV_PYTHON_DOWNLOADS=never \
    UV_LINK_MODE=copy \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1
WORKDIR /srv
COPY pyproject.toml uv.lock ./

FROM base AS dev
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --compile-bytecode
ENV PYTHONDONTWRITEBYTECODE=1 \
    RUFF_CACHE_DIR=/tmp/ruff \
    MYPY_CACHE_DIR=/tmp/mypy \
    COVERAGE_FILE=/tmp/.coverage \
    PYTEST_ADDOPTS="-o cache_dir=/tmp/pytest"
COPY . .
USER app
CMD ["pytest"]

FROM base AS builder
RUN --mount=type=cache,target=/root/.cache/uv uv sync --locked --no-dev --compile-bytecode

FROM base AS runtime
RUN rm /bin/uv
COPY --from=builder /opt/venv /opt/venv
COPY alembic.ini ./
COPY migrations ./migrations
COPY app ./app
ENV DATA_DIR=/data
USER app
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s \
    CMD ["python", "-c", "import urllib.request as r; r.urlopen('http://localhost:8000/health', timeout=4)"]
# One process only: rate limits are kept in its memory.
CMD ["sh", "-c", "alembic upgrade head && exec uvicorn --factory app.main:create_app --host 0.0.0.0 --port 8000"]
