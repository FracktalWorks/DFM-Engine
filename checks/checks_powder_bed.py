"""
Powder Bed DFM Checks — SLS and MJF
=====================================
Powder bed fusion processes (SLS nylon, MJF fusing agent) are self-supporting:
unsintered powder fills every cavity and supports every overhang angle without
any printed support structure. The only geometric manufacturing concerns are:

  P1 — Powder Escape: any fully sealed internal void, or an opening too narrow
       for unsintered powder to flow out, traps a permanent heavy mass inside
       the final sintered part. The trapped powder cannot be removed and adds
       dead weight + unpredictable structural variation.

  P2 — Thin Wall: still applies. The minimum resolvable wall thickness for
       powder-bed processes is driven by powder grain size and laser spot /
       fusing-agent spread rather than a nozzle diameter — thinner than FDM's
       0.4mm generic default, coarser than SLA's light-cured 0.5mm resolution.
       See material_thresholds.PROCESS_DEFAULT_THRESHOLDS['sls'] for the value.

Checks that do NOT run for powder bed (routing decision lives in main.py):
  - analyze_overhangs:  powder self-supports all overhang angles.
  - check_support_risk: no bridge/trapped-overhang concern.
  - check_warping_risk: the heated powder chamber prevents FDM-style thermal
                        gradients; corner-lifting is not a powder-bed failure mode.
  - auto_orient:        overhang minimization is irrelevant. Part orientation
                        for nesting density is a separate (future) capability.
"""

import trimesh

from models import CavityResult, NarrowOpening, PowderEscapeResult, TrappedCavity
from checks.cavity import classify_openings_by_diameter

# Matches seed_config.py's (ProcessFamily.sls, "powder_escape", 3.0) seeded rule
# and apps/backend/app/services/dfm_engine.py's powder_escape_limit default.
DEFAULT_ESCAPE_HOLE_MIN_MM = 3.0


def check_powder_escape(
    mesh: trimesh.Trimesh,
    cavity_result: CavityResult,
    min_escape_diameter_mm: float = DEFAULT_ESCAPE_HOLE_MIN_MM,
) -> PowderEscapeResult:
    """P1: identifies internal cavities where unsintered powder cannot escape.

    Two risk cases:
    - Sealed cavity (CavityResult.has_trapped_cavity): no opening at all —
      powder is permanently trapped regardless of post-processing method.
    - Opening too narrow (diameter < min_escape_diameter_mm): an opening exists
      but powder grains cannot flow out through it under gravity or vibration.

    Receives the already-computed CavityResult from main.py's pipeline to avoid
    re-running cavity detection (which is the expensive mesh-split step).
    Uses classify_openings_by_diameter() which re-uses the mesh's boundary-loop
    geometry — no new mesh traversal, no network calls.
    """
    opening_counts = classify_openings_by_diameter(
        mesh, min_adequate_diameter_mm=min_escape_diameter_mm
    )

    sealed_count = cavity_result.cavity_count          # fully sealed voids
    inadequate_count = opening_counts["inadequate"]    # openings too narrow

    has_risk = sealed_count > 0 or inadequate_count > 0

    # Surface the sealed cavities (from cavity_result — already capped/sorted)
    at_risk_cavities: list[TrappedCavity] = list(cavity_result.cavities)

    # Surface narrow openings: narrow_openings from cavity_result are filtered
    # by depth/diameter ratio, but we additionally filter for those whose
    # diameter is below the escape threshold (a wide-but-deep opening is still
    # adequate for powder escape if it's wide enough; only the diameter matters).
    at_risk_openings: list[NarrowOpening] = [
        o for o in cavity_result.narrow_openings
        if o.estimated_diameter_mm < min_escape_diameter_mm
    ]

    return PowderEscapeResult(
        has_escape_risk=has_risk,
        sealed_cavity_count=sealed_count,
        inadequate_opening_count=inadequate_count,
        min_escape_hole_diameter_mm=min_escape_diameter_mm,
        at_risk_cavities=at_risk_cavities,
        at_risk_openings=at_risk_openings,
    )
