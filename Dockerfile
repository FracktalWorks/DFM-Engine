FROM python:3.11-slim

# Install uv
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy dependency files first for Docker layer caching
COPY pyproject.toml uv.lock ./

# Install dependencies (frozen = exact versions from uv.lock)
RUN uv sync --frozen

# Copy source code (build context = this repo's root, see railway.json)
COPY main.py models.py scoring.py analysis_cache.py material_thresholds.py rate_limit.py storage_source.py ./
COPY checks/ ./checks/

# Railway provides the PORT env var dynamically
EXPOSE 8006

# Entrypoint — reads $PORT with a fallback to 8006.
# Client address for the rate limiter: Cloud Run's front end APPENDS the real
# client to X-Forwarded-For and reaches us from 169.254.0.0/16. Trusting only
# that range makes uvicorn take the last non-proxy entry (the real client).
# Without it every caller was 169.254.169.126 (one shared limit); trusting '*'
# would take the LEFTMOST entry instead, which the caller can set to anything.
CMD uv run uvicorn main:app --host 0.0.0.0 --port ${PORT:-8006} --proxy-headers --forwarded-allow-ips=169.254.0.0/16
