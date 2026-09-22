"""
SLA Resin DFM Checks
======================
Vat photopolymerization (laser SLA) builds parts upside-down by peeling
successive cured layers from a FEP film. The physical forces involved —
peel force, surface tension, UV-cure shrinkage — are entirely different
from FDM's gravity-driven extrusion. The manufacturing concerns are:

  R1 — Drain Holes: uncured liquid resin trapped in sealed or under-vented
       hollow cavities cannot escape after printing. As the part post-cures
       under UV, the trapped liquid continues to polymerize, expands, and
       cracks the surrounding shell from the inside. Every hollow cavity
       needs at minimum one adequate drain hole (ideally two: one for liquid
       out, one for air in).

  R2 — Cupping Risk: a hollow concave geometry whose opening faces the build
       plate (e.g. a cup with its mouth pointing down) acts like a suction
       cup against the FEP film during layer separation. The peel force must
       overcome both adhesion and the vacuum created inside the cup — this
       can delaminate the cured layer or rip the print off the build plate.

  R3 — Thin Wall: still applies. SLA's light-cured resolution allows thinner
       walls than FDM (0.5mm process default vs FDM's 0.4-2mm depending on
       material), but very thin features can under-cure or over-cure depending
       on resin type and exposure settings.

Checks that do NOT run for SLA (routing decision lives in main.py):
  - check_support_risk (bridge span / trapped overhang): SLA's support
    strategy is determined by island topology and peel-force modelling,
    not a gravity-up angle threshold. A future SLA island-detection
    check is a separate roadmap item.
  - check_warping_risk: FDM's flat-base thermal-differential warping does
    not apply to vat photopolymerization (no large temperature gradients;
    cure-shrinkage distortion is a different mechanism modelled separately).
  - auto_orient: the FDM auto_orient function (minimize overhangs) is kept
    as a best-effort proxy for SLA until a real peel-force optimizer exists.
    Its result is flagged with a caveat in recommendations. See open question
    Q4 in the implementation plan.

NOTE on overhang (analyze_overhangs):
  SLA's real support requirement is driven by island topology and peel force,
  NOT a simple angle-from-vertical threshold. The FDM overhang check is NOT
  run for SLA to avoid incorrectly flagging normal SLA geometry. R1 and R2
  replace it for the geometric concerns that actually matter at print time.
"""

from typing import List

import numpy as np
import trimesh

from models import CavityResult, CuppingRegion, CuppingRiskResult, DrainHoleResult, TrappedCavity
from checks.cavity import classify_openings_by_diameter, _boundary_loops

# OPEN QUESTION Q1: confirm this number with the team.
# Used 4mm as placeholder — typical for standard resin drain holes.
DEFAULT_DRAIN_MIN_MM = 4.0

# SLA builds upside-down: each layer is pulled away from the FEP in -Z.
# An opening whose outward normal points in this direction faces the plate.
_PULL_DIRECTION = np.array([0.0, 0.0, -1.0], dtype=float)

# Dot-product alignment threshold for cupping detection.
# A value of 0.7 corresponds to ~45° — openings pointing more than 45°
# toward the pull direction are cupping candidates.
_CUPPING_ALIGNMENT_THRESHOLD = 0.7


def check_drain_holes(
    mesh: trimesh.Trimesh,
    cavity_result: CavityResult,
    min_drain_diameter_mm: float = DEFAULT_DRAIN_MIN_MM,
) -> DrainHoleResult:
    """R1: evaluates whether hollow cavities are adequately vented for resin drainage.

    Severity tiers (mapped to scoring in build_sla_report_summary):
    - sealed_cavity_count > 0: block (has_drain_risk=True, sealed_cavity_count > 0)
    - single_opening_count > 0: warn (one adequate hole, but no air vent)
    - all cavities adequately multi-vented: pass (has_drain_risk=False)

    Receives the already-computed CavityResult from main.py's pipeline — does NOT
    recompute cavity detection.
    """
    opening_counts = classify_openings_by_diameter(
        mesh, min_adequate_diameter_mm=min_drain_diameter_mm
    )

    sealed_count = cavity_result.cavity_count
    adequate = opening_counts["adequate"]
    inadequate = opening_counts["inadequate"]

    # Single-opening risk: the part has internal geometry (either sealed or
    # with inadequate openings) AND only one adequate drain hole.
    # With exactly one hole, liquid resin can exit but surface tension and
    # the resulting suction makes drainage slow and incomplete without a
    # second vent. Two+ adequate holes (one drain, one vent) is the pass case.
    single_opening_count = 0
    has_hollow_geometry = sealed_count > 0 or inadequate > 0
    if has_hollow_geometry and adequate == 1:
        single_opening_count = 1

    has_drain_risk = sealed_count > 0 or inadequate > 0 or single_opening_count > 0

    at_risk_cavities: list[TrappedCavity] = list(cavity_result.cavities)

    return DrainHoleResult(
        has_drain_risk=has_drain_risk,
        sealed_cavity_count=sealed_count,
        single_opening_count=single_opening_count,
        min_drain_diameter_mm=min_drain_diameter_mm,
        at_risk_cavities=at_risk_cavities,
    )


def check_cupping_risk(
    mesh: trimesh.Trimesh,
    cavity_result: CavityResult,
    pull_direction: np.ndarray = _PULL_DIRECTION,
    alignment_threshold: float = _CUPPING_ALIGNMENT_THRESHOLD,
    max_reported: int = 10,
) -> CuppingRiskResult:
    """R2: finds hollow concave regions whose opening faces the build plate.

    Detection: for each boundary-loop opening in the mesh, computes the average
    outward normal of its incident faces. If that normal aligns with pull_direction
    (dot product > alignment_threshold), the opening faces the plate — this is
    the cupping geometry that creates FEP suction during layer separation.

    Reuses _boundary_loops() and the same loop-traversal as check_cavity_access()
    in cavity.py (internal import, same module boundary). Does NOT recompute the
    cavity result.

    The cavity_result parameter is accepted for future use (e.g. filtering by
    whether the opening leads to a known cavity) but is not currently used in
    the detection loop — detection is purely geometric from the boundary loops.
    """
    loops = _boundary_loops(mesh)
    cupping_regions: List[CuppingRegion] = []

    for loop in loops:
        if len(loop) < 3:
            continue

        loop_vertices = mesh.vertices[loop]
        centroid = loop_vertices.mean(axis=0)

        # Find faces incident to this loop's vertices — same approach as
        # check_cavity_access()'s vertex_to_faces lookup but simplified:
        # we need only the average normal, not the full incident set.
        loop_set = set(int(v) for v in loop)
        incident_face_indices = [
            int(i) for i, face in enumerate(mesh.faces)
            if any(int(v) in loop_set for v in face)
        ]
        if not incident_face_indices:
            continue

        avg_normal = mesh.face_normals[incident_face_indices].mean(axis=0)
        norm = float(np.linalg.norm(avg_normal))
        if norm < 1e-9:
            continue
        outward_normal = avg_normal / norm

        # Does this opening's outward normal align with the pull direction?
        # A cup-shaped cavity facing down has its opening's faces pointing down
        # (outward = away from solid = toward build plate = pull direction).
        alignment = float(np.dot(outward_normal, pull_direction))
        if alignment > alignment_threshold:
            # Estimate the opening area from the loop polygon (triangle fan
            # from centroid — simple approximation for a convex loop).
            area = 0.0
            for k in range(len(loop_vertices) - 1):
                v0 = loop_vertices[k] - centroid
                v1 = loop_vertices[k + 1] - centroid
                area += float(np.linalg.norm(np.cross(v0, v1))) * 0.5

            cupping_regions.append(CuppingRegion(
                location=[round(float(c), 2) for c in centroid],
                area_mm2=round(max(area, 0.0), 2),
            ))

    # Sort largest cupping area first (most severe risk)
    cupping_regions.sort(key=lambda r: r.area_mm2, reverse=True)
    true_count = len(cupping_regions)

    return CuppingRiskResult(
        has_cupping_risk=true_count > 0,
        cupping_region_count=true_count,
        cupping_regions=cupping_regions[:max_reported],
    )
