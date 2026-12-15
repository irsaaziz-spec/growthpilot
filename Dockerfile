# syntax=docker/dockerfile:1.7
# One image for both the pipeline (one-shot job) and the decision API.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# LightGBM needs the OpenMP runtime (unpinned: it tracks the base image's Debian release).
# hadolint ignore=DL3008
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.11 /uv /uvx /bin/

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv uv sync --frozen --no-dev

RUN groupadd --gid 10001 growthpilot \
    && useradd --create-home --uid 10001 --gid 10001 growthpilot \
    && mkdir -p data artifacts reports docs/images dashboard/public/data \
    && chown -R 10001:10001 /app
USER 10001:10001

EXPOSE 8000
CMD ["uvicorn", "growthpilot.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
