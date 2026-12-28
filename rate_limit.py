"""
Simple in-memory per-IP rate limiter.
================================================================================
This is a public, unauthenticated, anonymous-upload service — needs *some*
abuse protection before it's linked anywhere. Deliberately not Redis-backed:
this in-process sliding window only gives a correct, GLOBAL limit as long as
this service runs a single replica/process. That assumption used to be
pinned in code (`numReplicas: 1` in this repo's old railway.json, from when
the deploy target was Railway, then Render) — neither of those exists
anymore (this service now runs on GCP Cloud Run, see the parent
fracktal-ops repo's docs/GCP-CLOUD-RUN-DEPLOY.md), and there is currently
NO version-controlled, checkable guarantee of single-replica-ness here.
Cloud Run's own `--min-instances`/`--max-instances` on the `dfm` service is
the actual source of truth today; if `--max-instances` ever goes above 1,
this limit becomes per-instance rather than global (an attacker could get
MAX_REQUESTS_PER_WINDOW per instance, not overall) — worth revisiting
then, or moving to a shared store, not before.

Since apps/backend now calls this service as the live DFM engine for every
real customer/internal upload (DFM Checker Phase 2 consolidation), that
traffic needs to bypass the per-IP limit — otherwise every real upload shares
apps/backend's one server IP and the whole company trips the anonymous-abuse
limit after ~10 uploads/minute. Trusted callers send a shared-secret header
instead of relying on IP allowlisting (the deploy platform's outbound IPs for
service-to-service calls aren't stable enough to allowlist reliably across
local/staging/prod).
"""

import hmac
import os
import time
from collections import defaultdict, deque
from threading import Lock

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

# 10 requests per 60 seconds per IP is generous for a human clicking through
# a checker tool, and restrictive enough to blunt naive scripted abuse.
WINDOW_SECONDS = 60
MAX_REQUESTS_PER_WINDOW = 10

# Every POST is an upload that runs mesh analysis, so every POST is limited
# unless listed here. Limiting by default (not by an allow-list of paths) is
# deliberate: the old allow-list silently missed /support-risk,
# /warping-risk and /sharp-corners when they were added. GET /health is
# never limited, so uptime checks always get through.
# test_dfm.TestRateLimitCoverage fails if a POST route escapes this.
_EXEMPT_POST_PATHS: frozenset[str] = frozenset()


def is_limited(method: str, path: str) -> bool:
    """True when a request to this route counts against the per-IP limit."""
    return method.upper() == "POST" and path not in _EXEMPT_POST_PATHS

# Unset by default — fails closed. If this is ever unset on a deployed
# instance (e.g. a misconfigured Railway env), every caller falls through to
# normal IP-based limiting rather than accidentally exempting everyone.
_INTERNAL_KEY = os.environ.get("DFM_INTERNAL_KEY")


def is_internal_caller(header_value: str | None) -> bool:
    """True when the x-internal-key header matches DFM_INTERNAL_KEY.

    Compared in constant time (hmac.compare_digest) so response timing does
    not reveal how much of a guessed key was right. A missing or empty
    configured key, or a missing or empty header, is never a match -- an
    empty key must not exempt a caller that sends an empty header. Both
    sides are compared as UTF-8 bytes: compare_digest raises TypeError on a
    str with non-ASCII characters, which a client can put in a header.
    """
    if not _INTERNAL_KEY or not header_value:
        return False
    return hmac.compare_digest(header_value.encode("utf-8"), _INTERNAL_KEY.encode("utf-8"))


class RateLimitMiddleware(BaseHTTPMiddleware):
    def __init__(self, app):
        super().__init__(app)
        self._hits: dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    async def dispatch(self, request: Request, call_next):
        if not is_limited(request.method, request.url.path):
            return await call_next(request)

        if is_internal_caller(request.headers.get("x-internal-key")):
            return await call_next(request)

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()

        with self._lock:
            hits = self._hits[client_ip]
            while hits and now - hits[0] > WINDOW_SECONDS:
                hits.popleft()
            if len(hits) >= MAX_REQUESTS_PER_WINDOW:
                return JSONResponse(
                    status_code=429,
                    content={"detail": f"Rate limit exceeded — max {MAX_REQUESTS_PER_WINDOW} requests per {WINDOW_SECONDS}s. Try again shortly."},
                )
            hits.append(now)

        return await call_next(request)
