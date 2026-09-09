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

Deployed to GCP Cloud Run (build+push to Artifact Registry, `gcloud run
deploy dfm`, `GET /health` healthcheck) — see `FracktalWorks/fracktal-ops`'s
`docs/GCP-CLOUD-RUN-DEPLOY.md` for the full runbook (this repo's build
context is pulled in via `fracktal-ops`'s pinned submodule SHA, not
deployed directly from here — bump the pin in `fracktal-ops` after
pushing here, then redeploy from there). `.github/workflows/tests.yml`
runs `test_dfm.py` on push/PR to `main`; there is no auto-deploy-on-push
today, a Cloud Run redeploy is a deliberate manual step.

## Consumers

- `fracktal-ops/apps/backend` — server-to-server calls via
  `DFM_SERVICE_URL` (a public Cloud Run URL — no private networking
  configured between the two services today).
- `fracktal-ops/apps/frontend` — the public `/dfm-check` tool calls this
  service directly from the browser via `VITE_DFM_API` (must be a public
  URL, not a private-networking hostname).

No shared code path with either — integration is HTTP + JSON only.
