# DFM Engine

FastAPI service that performs Design-for-Manufacturing analysis on uploaded
STL/3MF files (trimesh-based geometry checks: mesh integrity, wall thickness,
overhang, cavity access, trapped overhang, bridge span, build volume, warping
risk, sharp corners) and returns a weighted 0–100 printability score. Serves
both `fracktal-ops`'s backend (server-to-server) and its public `/dfm-check`
tool directly from the browser.

Extracted from the `fracktal-ops` monorepo (`apps/dfm`) into its own repo —
the two services were already decoupled at the code level (HTTP + JSON wire
shape only, no shared imports), so this is a deployment/repo-boundary change,
not a re-architecture. History from the original monorepo commits is
preserved.

**`HOW_IT_WORKS.md` is the living, line-by-line technical reference** — read
it first for anything about how a specific check or the scoring model works.

## Run

```bash
uv sync
uv run uvicorn main:app --port 8006
```

## Test

```bash
uv run python -m unittest test_dfm.py -v
```

## Configuration

See `.env.example` — `DFM_INTERNAL_KEY` is a shared secret that exempts
`fracktal-ops`'s backend server-to-server calls from the public per-IP rate
limit; it must match the same value configured in `fracktal-ops`'s backend
`.env`. Unset, every caller (including the backend) falls back to normal IP
rate limiting.

## Deploy

Deployed to Railway via `.github/workflows/deploy.yml` on push to `main`
(`railway.json` — Dockerfile build, `GET /health` healthcheck). Requires
`RAILWAY_TOKEN`/`RAILWAY_PROJECT_ID` repo secrets.

## Consumers

- `fracktal-ops/apps/backend` — server-to-server calls via `DFM_SERVICE_URL`
  (prefer Railway private networking when both are deployed there).
- `fracktal-ops/apps/frontend` — the public `/dfm-check` tool calls this
  service directly from the browser via `VITE_DFM_API` (must be a public
  URL, not a private-networking hostname).

No shared code path with either — integration is HTTP + JSON only.
