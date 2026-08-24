"""
Analysis Cache — skip re-work when only materialKey changes
================================================================================
A common UX flow (both the public /dfm-check tool and, indirectly, the
customer portal) is: upload a file once, then toggle through several
materials to see how the score changes. Every one of those toggles was
re-running the ENTIRE analysis -- re-parsing the STL and, worst of all,
re-running auto-orient's full candidate search (up to ~43 rotations, each
doing real ray-casting work) -- even though only the material-dependent
THRESHOLDS changed, not the mesh itself. NOTE: auto-orient here is
geometry-only and makes no network calls at all (see
checks/orientation.py's own docstring and HOW_IT_WORKS.md §3.9) -- an
earlier version of this docstring incorrectly claimed it called out to
slicer-service; that's true of the live-quoting-flow's version of
auto-orient, not this one.

This is an in-memory, TTL + size-bounded cache keyed by the uploaded file's
SHA-256 hash. On a cache hit, /analyze in main.py reuses the parsed mesh and
the material-INDEPENDENT check results (mesh integrity, cavity, sharp
corners, auto-orient) and only recomputes the threshold-dependent checks
(overhang, wall thickness, support risk, warping) fresh -- cheap in-process
vector ops, unlike auto-orient's candidate search.

Deliberately in-process (not Redis/a DB) -- apps/dfm is intentionally
stateless/DB-less (see HOW_IT_WORKS.md — it serves anonymous public
traffic). This is a soft, best-effort cache, not a durable store: a service
restart or hitting MAX_CACHE_ENTRIES just means the next request re-does the
full analysis, same as before this existed. Bounded size + TTL + the
existing per-IP rate limit (rate_limit.py, 10 req/min) together keep memory
use and cache-poisoning-by-upload-spam in check.

Stampede protection (coalesced_compute): the cache-miss check in main.py
(analysis_cache.get()) and the eventual analysis_cache.put() are separated
by real `await` points (uploading/hashing the file, then the analysis
itself) -- the event loop yields in between, so two near-simultaneous
uploads of the SAME file both see a cache miss and would otherwise both pay
the full analysis cost independently, with the second one's work wasted the
moment the first finishes. coalesced_compute() closes that gap: whichever
request gets there first becomes the "leader" and actually computes (then
writes to the real cache as before); any other concurrent request for the
same key awaits the leader's in-flight asyncio.Future instead of starting
its own duplicate work.
"""

import asyncio
import hashlib
import time
from dataclasses import dataclass
from threading import Lock
from typing import Awaitable, Callable, Optional, TypeVar

import trimesh

from models import AutoOrientResult, CavityResult, MeshIntegrityResult, SharpCornerResult

T = TypeVar("T")

CACHE_TTL_SECONDS = 15 * 60  # long enough to try several materials in one sitting
MAX_CACHE_ENTRIES = 50  # bound memory on this public, anonymous-upload service


@dataclass
class CachedAnalysis:
    mesh: trimesh.Trimesh
    mesh_integrity: MeshIntegrityResult
    cavity: CavityResult
    sharp_corners: SharpCornerResult
    # None until some request actually asks for autoOrient=True -- computed
    # lazily so a caller who never wants it never pays for it, and a later
    # caller who does want it doesn't miss out just because an earlier
    # request for the same file didn't ask.
    auto_orient: Optional[AutoOrientResult]
    inserted_at: float


_cache: dict[str, CachedAnalysis] = {}
_lock = Lock()


def hash_file(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def get(key: str) -> Optional[CachedAnalysis]:
    with _lock:
        entry = _cache.get(key)
        if entry is None:
            return None
        if time.time() - entry.inserted_at > CACHE_TTL_SECONDS:
            del _cache[key]
            return None
        return entry


def put(
    key: str,
    mesh: trimesh.Trimesh,
    mesh_integrity: MeshIntegrityResult,
    cavity: CavityResult,
    sharp_corners: SharpCornerResult,
    auto_orient: Optional[AutoOrientResult] = None,
) -> None:
    entry = CachedAnalysis(
        mesh=mesh, mesh_integrity=mesh_integrity, cavity=cavity, sharp_corners=sharp_corners,
        auto_orient=auto_orient, inserted_at=time.time(),
    )
    with _lock:
        if key not in _cache and len(_cache) >= MAX_CACHE_ENTRIES:
            oldest_key = min(_cache, key=lambda k: _cache[k].inserted_at)
            del _cache[oldest_key]
        _cache[key] = entry


def set_auto_orient(key: str, result: AutoOrientResult) -> None:
    with _lock:
        entry = _cache.get(key)
        if entry is not None:
            entry.auto_orient = result


# ── Stampede protection ─────────────────────────────────────────────────
# One in-flight asyncio.Future per cache key currently being computed by
# some request's "leader" -- a plain dict/Lock (not asyncio.Lock) is fine
# here since the critical section is a couple of dict operations, never an
# `await`.
_inflight: dict[str, "asyncio.Future"] = {}
_inflight_lock = Lock()


async def coalesced_compute(key: str, compute: Callable[[], Awaitable[T]]) -> T:
    """Ensure at most one concurrent computation runs per cache key.

    `compute` should perform the real (expensive) analysis and write its own
    result to the cache via put(), exactly as callers already do -- this
    function doesn't touch the real cache itself, it only makes sure a
    second concurrent request for the same key awaits the first's result
    instead of redundantly starting the same work. If another request
    already finished and wrote to the real cache while this one was
    deciding whether to become the leader, `compute` is expected to notice
    that itself (main.py's compute closure re-checks get() first) -- this
    function's only job is coalescing concurrent *in-flight* work, not
    re-implementing cache-hit detection.
    """
    loop = asyncio.get_running_loop()
    with _inflight_lock:
        future = _inflight.get(key)
        is_leader = future is None
        if is_leader:
            future = loop.create_future()
            _inflight[key] = future

    if not is_leader:
        return await future

    try:
        result = await compute()
    except BaseException as exc:
        if not future.done():
            future.set_exception(exc)
        raise
    else:
        if not future.done():
            future.set_result(result)
        return result
    finally:
        with _inflight_lock:
            if _inflight.get(key) is future:
                del _inflight[key]
