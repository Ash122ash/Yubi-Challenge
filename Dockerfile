# syntax=docker/dockerfile:1

FROM python:3.11.9-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN pip install --no-cache-dir uv==0.13.13

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY tests ./tests

RUN uv sync --frozen --no-dev
RUN /app/.venv/bin/python -m src.engine.train_tier2


FROM python:3.11.9-slim AS runtime

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY --from=builder /app/artifacts /app/artifacts
COPY pyproject.toml README.md ./
COPY src ./src
COPY tests ./tests

EXPOSE 8000

CMD ["python", "-m", "src.main", "run-all"]
