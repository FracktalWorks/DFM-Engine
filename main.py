"""
DFM Engine — FastAPI Application
====================================
Standalone printability analysis service — serves both the public /dfm-check
tool and, via apps/backend's proxy routes, the live quoting flow's DFM checks
(the one-time consolidation is documented in docs plan "DFM Checker — standalone
public product + quote-system integration", Phase 2). Previously ran alongside
a separate, now-retired "apps/dfm" service during a shadow-mode evaluation
period; this service (formerly apps/dfm-v2) is what apps/dfm was consolidated
into, not the other way around.

Endpoints:
  POST /analyze       — Full DFM report (all checks + composite score)
  POST /overhang       — Overhang detection only
  POST /thin-walls      — Thin wall check only
  POST /manifold         — Mesh integrity check only
  POST /cavity            — Trapped-volume check only
  POST /support-risk        — Bridge span (O3) + trapped overhang (O4) only
  POST /warping-risk         — Warping/flat-base risk (S3) only
  POST /sharp-corners           — Sharp/unfilleted concave corner check only
  POST /build-volume              — Build-volume-fit check only
  POST /auto-orient           — Auto-orient analysis only
  GET  /health                  — Health check
"""

from dotenv import load_dotenv
load_dotenv()  # must run before any import reads os.environ (rate_limit.py captures DFM_INTERNAL_KEY at import time)

import hashlib
import logging
import os
import tempfile
from typing import Annotated, Optional

import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from checks.mesh_integrity import check_mesh_integrity
from checks.wall_thickness import MAX_SAMPLE_COUNT, check_thin_walls
from checks.overhang import analyze_overhangs
from checks.cavity import check_cavities
from checks.sharp_corners import check_sharp_corners
from checks.support_risk import check_support_risk
from checks.warping import check_warping_risk
from checks.build_volume import check_build_volume
from checks.orientation import auto_orient, rotation_matrix
from checks.checks_powder_bed import check_powder_escape
from checks.checks_sla import check_drain_holes, check_cupping_risk
from material_thresholds import resolve_thresholds, resolve_support_thresholds
from models import DFMReport
from scoring import build_report_summary, build_powder_bed_report_summary, build_sla_report_summary
from rate_limit import RateLimitMiddleware, is_internal_caller
import analysis_cache
import storage_source

logger = logging.getLogger(__name__)

# ── Sentry (error tracking, fracktal-ops#201) ────────────────────────────
# No-op unless SENTRY_DSN is set (local dev, tests). On Cloud Run the DSN is
# attached once by fracktal-ops' scripts/ops/setup_sentry.sh; deploys only
# swap the image, so it survives every release. Unhandled exceptions and
# every logger.error() become Sentry events.
if os.getenv("SENTRY_DSN"):
    import logging

    import sentry_sdk
    from sentry_sdk.integrations.logging import LoggingIntegration

    sentry_sdk.init(
        dsn=os.environ["SENTRY_DSN"],
        environment=os.getenv("SENTRY_ENVIRONMENT", "development"),
        # Cloud Run sets K_REVISION per deploy, so each release is told apart.
        release=os.getenv("SENTRY_RELEASE") or os.getenv("K_REVISION"),
        traces_sample_rate=float(os.getenv("SENTRY_TRACES_SAMPLE_RATE", "0.0")),
        integrations=[LoggingIntegration(level=logging.INFO, event_level=logging.ERROR)],
    )
    sentry_sdk.set_tag("service", os.getenv("K_SERVICE", "dfm"))

app = FastAPI(
    title="Fracktal DFM Checker",
    description="Standalone public Design-for-Manufacturing printability analysis for FDM 3D printing.",
    version="1.0.0",
)

# Public, unauthenticated, anonymous-upload endpoints — rate limit before CORS
# so an over-limit caller gets a fast 429 without doing any real work.
app.add_middleware(RateLimitMiddleware)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Public, unauthenticated upload endpoint — cap file size so an anonymous
# caller can't push arbitrarily large files at this service.
MAX_UPLOAD_BYTES = 50 * 1000 * 1000  # 50MB (decimal) — must match apps/backend's dfm.py/upload.py and every frontend client-side cap, all of which tie to Supabase's real bucket file_size_limit (also 50MB decimal). Was raised to 100MB here, then found live that the app-wide 100MB was never actually deliverable -- Supabase itself has always capped uploads well below that, so files between 50-100MB passed every check up to this one and then 413'd invisibly at the one layer that actually enforced a real limit. Reverted back to the number that's actually true everywhere.


async def _save_upload_to_temp(file: UploadFile) -> tuple[str, str]:
    """Returns (temp_path, sha256_hex) -- the hash is computed in the same
    streaming pass as the size-capped write, so callers get a cache key for
    free instead of re-reading the file to hash it separately."""
    if not file.filename.lower().endswith(".stl"):
        raise HTTPException(status_code=400, detail="Only STL files are supported.")
    fd, temp_path = tempfile.mkstemp(suffix=".stl")
    hasher = hashlib.sha256()
    # Callers only remove temp_path in their own `finally`, which runs after
    # this function returns. Any failure here (413, read error, a client
    # disconnect cancelling the await) must remove the partial file itself,
    # or it leaks -- and on Cloud Run /tmp is RAM, so each leaked upload
    # holds up to MAX_UPLOAD_BYTES of instance memory until it restarts.
    try:
        try:
            try:
                f = os.fdopen(fd, "wb")
            except BaseException:
                # fdopen never took ownership of fd, so close it here (it
                # must be closed before os.remove works on Windows).
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            size = 0
            with f:
                while chunk := await file.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=413, detail="File exceeds the 50MB limit.")
                    hasher.update(chunk)
                    f.write(chunk)
        except HTTPException:
            raise
        except Exception:
            raise HTTPException(status_code=400, detail="Failed to read uploaded file.")
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
    return temp_path, hasher.hexdigest()


class StorageRequestError(Exception):
    """A storageKey request refused or failed for a storage reason. The
    response carries error_code so the backend can tell it from a DFM fault:
    it sends the part to staff and does not count it as a DFM outage."""

    def __init__(self, status_code: int, error_code: str, message: str):
        super().__init__(message)
        self.status_code, self.error_code, self.message = status_code, error_code, message


@app.exception_handler(StorageRequestError)
async def _storage_request_error(_request, exc: StorageRequestError):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.message, "error_code": exc.error_code})


async def _save_storage_object_to_temp(storage_key: str) -> tuple[str, str]:
    """The /analyze `storageKey` path: stream the backend's stored model from
    the uploads bucket to a temp file (storage_source.py). Same return value,
    size cap and temp-file cleanup as _save_upload_to_temp."""
    fd, temp_path = tempfile.mkstemp(suffix=".stl")
    try:
        try:
            f = os.fdopen(fd, "wb")
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        try:
            with f:
                _, sha256_hex = await run_in_threadpool(
                    storage_source.fetch_to_file, storage_key, f, MAX_UPLOAD_BYTES
                )
        except storage_source.StorageObjectTooLarge:
            raise HTTPException(status_code=413, detail="File exceeds the 50MB limit.")
        except storage_source.StorageObjectMissing:
            raise StorageRequestError(404, "STORAGE_OBJECT_MISSING", "No stored file under that storageKey.")
        except storage_source.StorageUnavailable as e:
            # The cause (bucket, permission, outage) goes to the log only.
            logger.error("Could not read %s from storage: %s", storage_key, e)
            raise StorageRequestError(503, "STORAGE_UNAVAILABLE", "Could not read the file from storage. Try again shortly.")
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
    return temp_path, sha256_hex


async def _model_to_temp(
    file: Optional[UploadFile], storage_key: Optional[str], internal_key: Optional[str]
) -> tuple[str, str]:
    """The model for /analyze: an uploaded `file` (anyone), or a `storageKey`
    in the uploads bucket -- only from the backend, which sends the internal
    key. This service is public: without that check an anonymous caller
    could make it read (and spend memory on) objects in the bucket."""
    if storage_key is not None:
        if file is not None:
            raise HTTPException(status_code=400, detail="Send either file or storageKey, not both.")
        if not is_internal_caller(internal_key):
            raise StorageRequestError(403, "STORAGE_KEY_FORBIDDEN", "storageKey is accepted only from the Fracktal backend.")
        if not storage_source.is_valid_storage_key(storage_key):
            raise StorageRequestError(400, "STORAGE_KEY_INVALID", "Invalid storageKey.")
        return await _save_storage_object_to_temp(storage_key)
    if file is None:
        raise HTTPException(status_code=422, detail="file or storageKey is required.")
    return await _save_upload_to_temp(file)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "dfm-checker", "version": "1.0.0"}


# ── Pose-aware scoring (rotationXDeg/Y/Z on /analyze) ────────────────────────
# Added 2026-09-10 (issue #176): every pose-dependent check (overhang,
# thin-wall, support-risk/bridge/trapped-overhang, warping-risk, build-volume
# -- exactly the five main.py already recomputes fresh on every call, never
# cached, since the four topology-only checks above them ARE cached and are
# genuinely orientation-independent) used to always score the as-uploaded
# pose, with no way to ask "score this at the pose you just recommended."
# A customer applying auto-orient's recommendation rotated the 3D viewer but
# never re-triggered analysis, so the score and every defect marker kept
# describing the ORIGINAL pose while the model on screen showed a different
# one -- markers correctly placed on their real geometry, describing the
# wrong orientation's classification.
#
# Implementation: rotate a COPY of the mesh for scoring (mesh identity/face
# indices are unaffected by a rigid rotation, so nothing about caching or
# the topology-only checks changes), then INVERSE-rotate every returned
# [x,y,z] coordinate back into the original, as-uploaded frame before
# returning it. That's what apps/frontend's ModelViewer.tsx already expects
# -- raw mesh geometry never mutates there either, a single render-time
# rotation transform is applied to a group containing the mesh AND every
# marker together (see its own rotation-order comment) -- so a marker
# reported in the original frame lands correctly once that same transform
# is applied, with zero frontend rendering changes needed beyond sending
# the rotation and re-triggering /analyze when it changes. Scalar
# pose-relative quantities (a bridge's span_mm, a trapped overhang's
# blocked_at_z_mm) are deliberately left describing the ROTATED pose --
# those numbers are only meaningful for a specific orientation, unlike a
# marker's on-screen position.
def _pose_mesh_and_inverse(mesh, rx_deg: float, ry_deg: float, rz_deg: float):
    """Returns (mesh_to_score, inverse_matrix_or_None). Omitted/all-zero
    rotation (every existing caller, before this feature existed) returns
    the original mesh unchanged and None -- byte-for-byte the old
    behavior, no copy, no matrix work, when no rotation is requested."""
    if not (rx_deg or ry_deg or rz_deg):
        return mesh, None
    matrix = rotation_matrix(rx_deg, ry_deg, rz_deg)
    rotated = mesh.copy()
    rotated.apply_transform(matrix)
    return rotated, np.linalg.inv(matrix)


def _inverse_rotate_point(point: list[float], inv_matrix) -> list[float]:
    p = np.array([point[0], point[1], point[2], 1.0])
    return [round(float(v), 2) for v in (inv_matrix @ p)[:3]]


def _remap_pose_dependent_locations(overhang, thin_wall, support_risk, warping_risk, inv_matrix) -> None:
    """Mutates the four pose-dependent results in place, converting every
    on-screen marker coordinate back into the original mesh's frame. No-op
    when inv_matrix is None (no rotation was requested -- the results
    already came from the original mesh untouched).

    support_risk and warping_risk may be None on non-FDM paths (SLS/MJF/SLA
    skip these checks entirely). The None guards below make this safe without
    any changes to the FDM code path."""
    if inv_matrix is None:
        return
    overhang.overhang_face_centroids = [
        _inverse_rotate_point(p, inv_matrix) for p in overhang.overhang_face_centroids
    ]
    for region in thin_wall.thin_regions:
        region.location = _inverse_rotate_point(region.location, inv_matrix)
    if support_risk is not None:
        for bridge in support_risk.bridges:
            bridge.location = _inverse_rotate_point(bridge.location, inv_matrix)
        for trapped in support_risk.trapped_overhangs:
            trapped.location = _inverse_rotate_point(trapped.location, inv_matrix)
    if warping_risk is not None and warping_risk.location:
        warping_risk.location = _inverse_rotate_point(warping_risk.location, inv_matrix)


@app.post("/analyze", response_model=DFMReport)
async def analyze_full(
    # Exactly one of these two. Annotated defaults (real None) so a direct
    # Python call that passes only `file` still works.
    file: Annotated[Optional[UploadFile], File(description="STL file to analyze")] = None,
    storageKey: Annotated[Optional[str], Form(
        description="Instead of file, from the Fracktal backend only (needs X-Internal-Key): "
                    "the model's key in the uploads bucket, quote/<sha256>.stl or order/<sha256>.stl."
    )] = None,
    x_internal_key: Annotated[Optional[str], Header(include_in_schema=False)] = None,
    overhangThreshold: Optional[float] = Form(None, description="Explicit override — takes precedence over materialKey"),
    thinWallLimit: Optional[float] = Form(None, description="Explicit override — takes precedence over materialKey"),
    thinWallSamples: int = Form(1000, ge=1, le=MAX_SAMPLE_COUNT),
    bedX: float = Form(None, description="Optional — bed X dimension in mm, enables the build-volume check"),
    bedY: float = Form(None),
    bedZ: float = Form(None),
    autoOrient: bool = Form(False),
    materialKey: Optional[str] = Form(None, description="e.g. 'pla', 'tpu', 'cf-nylon' — resolves material-specific thin-wall/overhang thresholds when explicit values aren't given"),
    processFamily: Optional[str] = Form(
        None,
        description="e.g. 'fdm', 'sla', 'sls', 'mjf' — defaults to 'fdm' for full backward compatibility. "
                    "Resolves process-appropriate thin-wall/overhang/bridge-span/warp-area defaults when no "
                    "materialKey match is found (Phase 1 of docs/DFM-SEQUENCING-AND-PROCESS-PLAN.md — "
                    "numbers only, every check still runs the same FDM-shaped logic regardless of process).",
    ),
    rotationXDeg: float = Form(0.0, description="Score the pose-dependent checks (overhang/thin-wall/support-risk/warping/build-volume) as if the mesh were rotated by this many degrees first -- e.g. after the customer applies auto-orient's recommendation. Omit/0 for every axis to score the as-uploaded pose (existing behavior, unchanged)."),
    rotationYDeg: float = Form(0.0),
    rotationZDeg: float = Form(0.0),
):
    """Full DFM report — mesh integrity, overhang, wall thickness, cavity,
    bridging/trapped-overhang risk, warping risk, sharp corners, optional
    build-volume fit, optional auto-orient, and a composite score."""
    _pf = (processFamily or "fdm").lower()
    if _pf != "fdm":
        autoOrient = False

    thinWallLimit, overhangThreshold = resolve_thresholds(materialKey, thinWallLimit, overhangThreshold, processFamily)
    maxBridgeSpan, warpSafeArea = resolve_support_thresholds(materialKey, process_family=processFamily)
    temp_path, cache_key = await _model_to_temp(file, storageKey, x_internal_key)
    try:
        # Same file re-analyzed with only a different materialKey (the common
        # "toggle through materials" flow) skips STL re-parsing and, most
        # importantly, auto-orient's expensive candidate search (geometry-only,
        # no network calls -- see checks/orientation.py) -- see
        # analysis_cache.py. Only the threshold-dependent checks below get
        # recomputed fresh every time.
        cached = analysis_cache.get(cache_key)
        if cached is not None:
            mesh = cached.mesh
            mesh_integrity = cached.mesh_integrity
            cavity = cached.cavity
            sharp_corners = cached.sharp_corners
            orient_result = cached.auto_orient
            if autoOrient and orient_result is None:
                orient_result = await run_in_threadpool(auto_orient, mesh, overhangThreshold)
                analysis_cache.set_auto_orient(cache_key, orient_result)
        else:
            # Stampede protection: two near-simultaneous uploads of the same
            # file both reach here as a cache miss (the real `await` above
            # yields the event loop between the get() check and this point)
            # -- coalesced_compute() ensures only one of them actually runs
            # this expensive block; a concurrent second request awaits the
            # first's result instead of redundantly recomputing it.
            async def _compute_material_independent_results():
                # Re-check the real cache first -- another request may have
                # already finished and written to it while this request was
                # deciding whether to become the coalescing leader.
                already_cached = analysis_cache.get(cache_key)
                if already_cached is not None:
                    return (
                        already_cached.mesh_integrity, already_cached.mesh,
                        already_cached.cavity, already_cached.sharp_corners, already_cached.auto_orient,
                    )
                mesh_integrity_, mesh_ = await run_in_threadpool(check_mesh_integrity, temp_path)
                if mesh_ is None:
                    return mesh_integrity_, None, None, None, None
                cavity_ = await run_in_threadpool(check_cavities, mesh_)
                sharp_corners_ = await run_in_threadpool(check_sharp_corners, mesh_)
                orient_result_ = await run_in_threadpool(auto_orient, mesh_, overhangThreshold) if autoOrient else None
                analysis_cache.put(cache_key, mesh_, mesh_integrity_, cavity_, sharp_corners_, orient_result_)
                return mesh_integrity_, mesh_, cavity_, sharp_corners_, orient_result_

            mesh_integrity, mesh, cavity, sharp_corners, orient_result = await analysis_cache.coalesced_compute(
                cache_key, _compute_material_independent_results
            )
            if mesh is None:
                score, checks, recommendations = build_report_summary(
                    mesh_integrity, None, None, None, None, None, None, None, thinWallLimit  # type: ignore[arg-type]
                )
                return DFMReport(
                    score=score, checks=checks, mesh_integrity=mesh_integrity,
                    wall_thickness=_empty_thin_wall(thinWallLimit), overhang=_empty_overhang(overhangThreshold),
                    cavity=_empty_cavity(), support_risk=_empty_support_risk(),
                    warping_risk=_empty_warping_risk(warpSafeArea), sharp_corners=_empty_sharp_corners(),
                    build_volume=None, auto_orient=None, recommendations=recommendations,
                )
            # A follower may have been handed a result computed for autoOrient=False
            # by a leader that started slightly earlier -- top up auto-orient the
            # same way the cache-hit branch above does, rather than silently
            # returning a report without it.
            if autoOrient and orient_result is None:
                orient_result = await run_in_threadpool(auto_orient, mesh, overhangThreshold)
                analysis_cache.set_auto_orient(cache_key, orient_result)

        # Score the requested pose, not always the as-uploaded one -- see
        # the module-level comment above _pose_mesh_and_inverse for why.
        # pose_mesh IS mesh (no copy) when rotation is 0/omitted, so this
        # is a no-op for every caller that predates this parameter.
        pose_mesh, inv_matrix = _pose_mesh_and_inverse(mesh, rotationXDeg, rotationYDeg, rotationZDeg)

        # ── Process-family routing ────────────────────────────────────────────
        # Thin-wall and build-volume checks run for every process. All other
        # checks are gated on _pf — FDM path is byte-identical to pre-routing.

        if _pf != "fdm":
            orient_result = None

        thin_wall = await run_in_threadpool(check_thin_walls, pose_mesh, thinWallLimit, thinWallSamples)

        if _pf in ("sls", "mjf"):
            # Powder bed: overhang, support risk, and warping do not apply.
            # Powder escape check uses the already-computed cavity result.
            overhang = _empty_overhang(overhangThreshold)
            support_risk = None
            warping_risk = None
            powder_escape = await run_in_threadpool(
                check_powder_escape, pose_mesh, cavity
            )
            drain_holes = None
            cupping_risk = None
        elif _pf == "sla":
            # Resin: FDM overhang/bridge/warping do not apply.
            # Drain holes and cupping risk use the already-computed cavity result.
            overhang = _empty_overhang(overhangThreshold)
            support_risk = None
            warping_risk = None
            powder_escape = None
            drain_holes = await run_in_threadpool(check_drain_holes, pose_mesh, cavity)
            cupping_risk = await run_in_threadpool(check_cupping_risk, pose_mesh, cavity)
        else:
            # FDM (default) — exact current behavior, zero change.
            overhang = await run_in_threadpool(analyze_overhangs, pose_mesh, overhangThreshold)
            support_risk = await run_in_threadpool(
                check_support_risk, pose_mesh,
                overhang_angle_limit_deg=overhangThreshold, max_bridge_span_mm=maxBridgeSpan
            )
            warping_risk = await run_in_threadpool(check_warping_risk, pose_mesh, warp_safe_area_mm2=warpSafeArea)
            powder_escape = None
            drain_holes = None
            cupping_risk = None

        build_volume = None
        if bedX and bedY and bedZ:
            build_volume = await run_in_threadpool(check_build_volume, pose_mesh, bedX, bedY, bedZ)

        # Bring every reported marker coordinate back into the ORIGINAL,
        # as-uploaded frame -- the one apps/frontend's raw (never-mutated)
        # geometry is in. No-op when inv_matrix is None.
        # support_risk and warping_risk are None on non-FDM paths; the
        # remap function guards against this.
        _remap_pose_dependent_locations(overhang, thin_wall, support_risk, warping_risk, inv_matrix)

        # ── Scoring — routed by process family ───────────────────────────────
        if _pf in ("sls", "mjf"):
            score, checks, recommendations = build_powder_bed_report_summary(
                mesh_integrity, overhang, thin_wall, cavity, powder_escape,
                sharp_corners, build_volume, thinWallLimit, process_family=_pf,
            )
        elif _pf == "sla":
            score, checks, recommendations = build_sla_report_summary(
                mesh_integrity, overhang, thin_wall, cavity, drain_holes, cupping_risk,
                sharp_corners, build_volume, thinWallLimit,
            )
        else:
            # FDM — exact current call
            score, checks, recommendations = build_report_summary(
                mesh_integrity, overhang, thin_wall, cavity, support_risk, warping_risk,
                sharp_corners, build_volume, thinWallLimit,
            )

        # Process-family disclaimer for non-FDM reports
        if _pf in ("sls", "mjf"):
            recommendations.append(
                f"ℹ️ Overhang, bridge-span, and warping checks are FDM-specific and do not apply to "
                f"{_pf.upper()} (powder self-supports all geometry). Powder escape hole check is active."
            )
        elif _pf == "sla":
            recommendations.append(
                "ℹ️ FDM overhang, bridge-span, and warping checks are not applicable for SLA resin. "
                "Drain hole and cupping risk checks are active. "
                "Full SLA island-support analysis is a planned roadmap item."
            )

        if mesh_integrity.simplified_for_analysis:
            recommendations.append(
                f"ℹ️ This model is very detailed ({mesh_integrity.triangle_count:,} triangles), so it was checked "
                f"on a simplified copy ({mesh_integrity.analysis_triangle_count:,} triangles). Holes and mesh "
                "integrity were checked on the full model; thin-wall and sharp-corner results are approximate. "
                "Printing always uses the full-detail file."
            )

        if orient_result and orient_result.improvement_percent > 10:
            recommendations.append(
                f"💡 A better orientation reduces overhang by {orient_result.improvement_percent:.1f}% "
                f"(rotate X={orient_result.best_orientation.rotation_x_deg}°, "
                f"Y={orient_result.best_orientation.rotation_y_deg}°)."
            )

        # FDM: support_risk/warping_risk are real results; non-FDM: use
        # empty sentinels so the DFMReport schema stays non-Optional and
        # the frontend receives consistent field shapes across all processes.
        return DFMReport(
            score=score, checks=checks, mesh_integrity=mesh_integrity, wall_thickness=thin_wall,
            overhang=overhang, cavity=cavity,
            support_risk=support_risk or _empty_support_risk(),
            warping_risk=warping_risk or _empty_warping_risk(warpSafeArea),
            sharp_corners=sharp_corners, build_volume=build_volume, auto_orient=orient_result,
            recommendations=recommendations,
            # Per-process fields
            powder_escape=powder_escape,
            drain_holes=drain_holes,
            cupping_risk=cupping_risk,
            process_family=_pf,
            fdm_approximation_note=(
                None if _pf == "fdm" else
                f"Overhang, bridge-span, and warping checks are FDM-specific and were not run for "
                f"{_pf.upper()}. See process-specific check results above."
            ),
        )
    except HTTPException:
        raise
    except Exception:
        # Full error goes to the log (and Sentry, via LoggingIntegration);
        # this is a public endpoint, so the caller gets a fixed message.
        logger.exception("DFM analysis failed")
        raise HTTPException(status_code=500, detail="DFM analysis failed. Try again, or contact support if it keeps happening.")
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def _empty_overhang(threshold: float):
    from models import OverhangResult
    return OverhangResult(
        overhang_percentage=0.0, total_surface_area_mm2=0.0, overhang_surface_area_mm2=0.0,
        threshold_angle_deg=threshold, total_face_count=0, overhang_face_count=0,
        overhang_face_centroids=[],
    )


def _empty_thin_wall(limit: float):
    from models import ThinWallResult
    return ThinWallResult(
        has_thin_walls=False, min_wall_thickness_mm=0.0, thin_wall_percentage=0.0,
        limit_mm=limit, sample_count=0, thin_sample_count=0, thin_regions=[],
    )


def _empty_cavity():
    from models import CavityResult
    return CavityResult(
        has_trapped_cavity=False, cavity_count=0, total_trapped_volume_mm3=0.0,
        cavities=[], narrow_openings=[],
    )


def _empty_sharp_corners():
    from models import SharpCornerResult
    return SharpCornerResult(has_sharp_corners=False, sharp_corner_percentage=0.0, corner_count=0, corners=[])


def _empty_support_risk():
    from models import SupportRiskResult
    return SupportRiskResult(has_bridge_risk=False, has_trapped_overhang=False, bridges=[], trapped_overhangs=[])


def _empty_warping_risk(warp_safe_area_mm2: float):
    from models import WarpingRiskResult
    return WarpingRiskResult(
        has_warping_risk=False, largest_flat_base_area_mm2=0.0,
        safe_area_threshold_mm2=warp_safe_area_mm2, location=None,
    )


@app.post("/overhang")
async def endpoint_overhang(file: UploadFile = File(...), threshold: float = Form(45.0)):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(analyze_overhangs, mesh, threshold)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/thin-walls")
async def endpoint_thin_walls(file: UploadFile = File(...), limit: float = Form(0.4), samples: int = Form(1000, ge=1, le=MAX_SAMPLE_COUNT)):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(check_thin_walls, mesh, limit, samples)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/manifold")
async def endpoint_manifold(file: UploadFile = File(...)):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        result, _ = await run_in_threadpool(check_mesh_integrity, temp_path)
        return result
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/cavity")
async def endpoint_cavity(file: UploadFile = File(...)):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(check_cavities, mesh)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/support-risk")
async def endpoint_support_risk(
    file: UploadFile = File(...),
    overhangThreshold: float = Form(45.0),
    maxBridgeSpan: float = Form(30.0),
):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(
            check_support_risk, mesh, overhang_angle_limit_deg=overhangThreshold, max_bridge_span_mm=maxBridgeSpan
        )
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/warping-risk")
async def endpoint_warping_risk(file: UploadFile = File(...), warpSafeArea: float = Form(5000.0)):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(check_warping_risk, mesh, warp_safe_area_mm2=warpSafeArea)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/sharp-corners")
async def endpoint_sharp_corners(file: UploadFile = File(...)):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(check_sharp_corners, mesh)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/build-volume")
async def endpoint_build_volume(
    file: UploadFile = File(...), bedX: float = Form(...), bedY: float = Form(...), bedZ: float = Form(...)
):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(check_build_volume, mesh, bedX, bedY, bedZ)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/auto-orient")
async def endpoint_auto_orient(file: UploadFile = File(...), threshold: float = Form(45.0)):
    temp_path, _ = await _save_upload_to_temp(file)
    try:
        _, mesh = await run_in_threadpool(check_mesh_integrity, temp_path)
        if mesh is None:
            raise HTTPException(status_code=400, detail="Invalid or unparseable STL file.")
        return await run_in_threadpool(auto_orient, mesh, threshold)
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8006, reload=True)
