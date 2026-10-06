"""
Composite scoring — combines all check results into a single 0-100 score,
a Pass/Warn/Fail verdict per check, and a plain-English recommendation list.

Partitioned by priority category, not a flat point-per-check tally: each
category gets a fixed weight of the 100-point budget, and each check inside
a category contributes a 0-1 severity fraction. A category's total severity
is the SUM of its checks' fractions, capped at 1.0 (full budget) -- so a
category's contribution can never exceed its own weight no matter how many
checks inside it fire, which matters because several checks correlate on
the same underlying geometry (e.g. Overhang, Trapped Overhang, and Bridge
Span can all fire on the same overhanging feature -- see HOW_IT_WORKS.md
§5 for the concrete example that motivated this design: one physical defect
was previously counted 3 times, nearly crossing the DFM<50 auto-quote gate
in apps/backend/app/api/routes/projects.py on its own).

Category weights (sum to 100, ordered by priority):
  Structural Integrity (40) -- Mesh Integrity, Trapped Cavities. An absolute
    print blocker: nothing else matters if the geometry itself isn't sound.
  Printability / Support Risk (30) -- Overhang, Trapped Overhang, Bridge
    Span, Cavity Access. Whether this can actually be printed/finished with
    a real support strategy.
  Dimensional (20) -- Wall Thickness, Build Volume. Physical constraints
    independent of support strategy.
  Advisory / Durability (10) -- Sharp Corners, Warping Risk. Doesn't block
    printing; affects long-term part quality/strength only.

Every check's `detail` follows a "Found: ... / Limit: ... / Action: ..."
format (adopted from a parallel PR merged into main) so a user can see the
measured value, the threshold it's judged against, and what to do about it
in one line, not just a bare number.
"""

from checks.mesh_limits import MAX_TRIANGLE_COUNT
from typing import List, Optional

from models import (
    BuildVolumeResult,
    CavityResult,
    CheckSummary,
    MeshIntegrityResult,
    OverhangResult,
    SharpCornerResult,
    SupportRiskResult,
    ThinWallResult,
    WarpingRiskResult,
)

WEIGHT_STRUCTURAL = 40.0
WEIGHT_SUPPORT = 30.0
WEIGHT_DIMENSIONAL = 20.0
WEIGHT_ADVISORY = 10.0



def _unloadable_mesh_summary(mesh_integrity: MeshIntegrityResult) -> tuple[int, List[CheckSummary], List[str]]:
    """The early return when the mesh could not be loaded, saying WHY.

    A mesh over the triangle cap is a perfectly valid STL: telling its owner
    "could not be parsed, re-export" sends them round in circles (found with a
    309,223-triangle sculpted model, 2026-10-06). Only a genuine parse failure
    gets the re-export advice.
    """
    reason = (mesh_integrity.issues or ["File could not be parsed."])[0]
    if "-triangle limit" in reason:
        return 0, [CheckSummary(
            name="Mesh Integrity", verdict="fail",
            detail=f"Found: {reason}\nRequired: at most {MAX_TRIANGLE_COUNT:,} triangles for automatic analysis.",
        )], [
            f"⛔ This model is too detailed for automatic analysis. Simplify (decimate) it to under "
            f"{MAX_TRIANGLE_COUNT:,} triangles in your CAD or mesh tool and upload it again, "
            "or use Get Help so our team can quote it."
        ]
    return 0, [CheckSummary(
        name="Mesh Integrity", verdict="fail",
        detail=f"Found: File could not be parsed as STL ({reason}).\nRequired: A valid binary or ASCII STL file.",
    )], ["⛔ CRITICAL: The uploaded file could not be read as a valid STL. Re-export and try again."]


def build_report_summary(
    mesh_integrity: MeshIntegrityResult,
    overhang: OverhangResult,
    thin_wall: ThinWallResult,
    cavity: CavityResult,
    support_risk: Optional[SupportRiskResult],
    warping_risk: Optional[WarpingRiskResult],
    sharp_corners: Optional[SharpCornerResult],
    build_volume: Optional[BuildVolumeResult],
    thin_wall_limit_mm: float,
) -> tuple[int, List[CheckSummary], List[str]]:
    checks: List[CheckSummary] = []
    recommendations: List[str] = []

    if not mesh_integrity.is_valid_format:
        return _unloadable_mesh_summary(mesh_integrity)

    structural_severity = 0.0
    support_severity = 0.0
    dimensional_severity = 0.0
    advisory_severity = 0.0

    # ══ STRUCTURAL (40) ══════════════════════════════════════════════════════

    # ── Mesh integrity ──
    # Proportional to real extent, not a flat maximum penalty regardless of
    # scale -- a mesh with a couple of small holes/non-manifold edges out of
    # thousands (the classic Stanford Bunny is the textbook example) is
    # routinely auto-healed by any slicer and doesn't print any worse for it;
    # a mesh that's structurally shredded (thousands of bad edges) genuinely
    # is unprintable. hole_count/non_manifold_edge_count/degenerate_face_count
    # are each weighted against the mesh's own scale (triangle_count as a
    # proxy for total edge count) so the same absolute defect count means
    # less on a dense mesh and more on a sparse one.
    if not mesh_integrity.is_manifold:
        total_edges_estimate = max(1, mesh_integrity.triangle_count * 3 // 2)
        boundary_ratio = mesh_integrity.boundary_edge_count / total_edges_estimate
        non_manifold_ratio = mesh_integrity.non_manifold_edge_count / total_edges_estimate
        degenerate_ratio = mesh_integrity.degenerate_face_count / max(1, mesh_integrity.triangle_count)

        hole_severity = min(1.0, boundary_ratio * 8.0)
        non_manifold_severity = min(0.6, non_manifold_ratio * 15.0)
        winding_severity = 0.3 if mesh_integrity.has_inverted_normals else 0.0
        degenerate_severity = min(0.3, degenerate_ratio * 10.0)
        structural_severity += min(1.0, hole_severity + non_manifold_severity + winding_severity + degenerate_severity)

        found_parts = []
        if not mesh_integrity.is_watertight:
            found_parts.append(f"{mesh_integrity.hole_count} hole(s)")
        if mesh_integrity.non_manifold_edge_count > 0:
            found_parts.append(f"{mesh_integrity.non_manifold_edge_count} non-manifold edge(s)")
        if mesh_integrity.has_inverted_normals:
            found_parts.append("inverted face normals")
        if mesh_integrity.degenerate_face_count > 0:
            found_parts.append(f"{mesh_integrity.degenerate_face_count} degenerate triangle(s)")
        found_str = ", ".join(found_parts) if found_parts else "topology issues"

        verdict = "fail" if (hole_severity + non_manifold_severity + winding_severity + degenerate_severity) > 0.5 else "warn"
        checks.append(CheckSummary(
            name="Mesh Integrity", verdict=verdict,
            detail=f"Found: {found_str} (out of {mesh_integrity.triangle_count} triangles).\n"
                   "Required: The model must be perfectly watertight (0 holes, 0 non-manifold edges).\n"
                   "Action: Repair the model using Netfabb, MeshMixer, or your slicer's repair feature.",
        ))
        if verdict == "fail":
            recommendations.append(
                f"⛔ Mesh has {found_str}. Repair the model before printing "
                "(Netfabb, MeshMixer, or your slicer's repair feature)."
            )
        else:
            recommendations.append(
                f"⚠️ Minor mesh topology issues found ({found_str}) — small enough that most slicers "
                "auto-repair this, but worth fixing if you see printing artifacts."
            )
    else:
        detail = "Found: Watertight, consistent winding, no degenerate faces."
        verdict = "pass"
        if mesh_integrity.has_inverted_normals:
            structural_severity += 0.25
            verdict = "warn"
            detail = (
                "Found: Some face normals are inverted (pointing inwards).\n"
                "Required: All surface normals must point outwards.\n"
                "Action: Recalculate normals in your CAD software."
            )
            recommendations.append("⚠️ Face normals are inconsistent. Recalculate normals in your CAD software.")
        if mesh_integrity.degenerate_face_count > 0:
            structural_severity += 0.15
            verdict = "warn"
            detail = (
                f"Found: {mesh_integrity.degenerate_face_count} degenerate (zero-area) triangle(s).\n"
                "Required: 0 degenerate triangles for a clean mesh.\n"
                "Action: Clean up the mesh in your CAD/mesh editor."
            )
            recommendations.append(
                f"⚠️ Found {mesh_integrity.degenerate_face_count} degenerate triangles. Clean up the mesh."
            )
        checks.append(CheckSummary(name="Mesh Integrity", verdict=verdict, detail=detail))

    # Info-level nudge only -- doesn't affect score or verdict.
    if mesh_integrity.unit_scale_warning:
        recommendations.append(f"ℹ️ {mesh_integrity.unit_scale_warning}")

    # ── Trapped Cavities (fully sealed void -- a geometric soundness issue,
    # not a support-strategy one) ──
    # Proportional to real extent, not a flat per-cavity count -- the same
    # raw-count bug class already fixed for Mesh Integrity (boundary/non-
    # manifold ratios above) and Trapped Overhang (trapped_ratio below): the
    # old formula (min(1.0, 0.4 + 0.1*(cavity_count-1))) cost 16 of
    # Structural's 40 points for a SINGLE cavity regardless of whether it was
    # a 1mm3 pinhole void or half the part's own volume, and saturated the
    # entire category at 7 cavities on a mesh where that might be a trivial
    # fraction of its total volume. volume_ratio compares the true total
    # trapped volume against the part's OWN volume (mesh_integrity.volume_mm3,
    # already computed once for the whole mesh) -- a large sound part with a
    # few small deliberate/incidental sealed voids now costs far less than a
    # badly broken one where the trapped volume is a real fraction of the
    # part.
    if cavity.has_trapped_cavity:
        volume_ratio = cavity.total_trapped_volume_mm3 / max(1.0, mesh_integrity.volume_mm3)
        structural_severity += min(1.0, 0.12 + volume_ratio * 6.0)
        checks.append(CheckSummary(
            name="Trapped Cavities", verdict="fail",
            detail=f"Found: {cavity.cavity_count} fully-enclosed cavity(ies) totaling {cavity.total_trapped_volume_mm3:.0f}mm³.\n"
                   "Required: 0 enclosed cavities with no escape hole.\n"
                   "Action: Add a drain/escape hole or fill the cavity.",
        ))
        recommendations.append(
            f"⛔ Found {cavity.cavity_count} fully-enclosed hollow section(s) with no escape hole "
            f"({cavity.total_trapped_volume_mm3:.0f}mm³ trapped). Add a drain/escape hole or fill the cavity."
        )
    else:
        checks.append(CheckSummary(name="Trapped Cavities", verdict="pass", detail="Found: 0 enclosed cavities."))

    # ══ PRINTABILITY / SUPPORT RISK (30) ═════════════════════════════════════

    # ── Overhang ──
    if overhang.overhang_percentage > 50:
        support_severity += 0.7
        checks.append(CheckSummary(
            name="Overhang", verdict="fail",
            detail=f"Found: {overhang.overhang_percentage:.1f}% of surface needs support (angles > {overhang.threshold_angle_deg}°).\n"
                   "Limit: Under 50.0% overhang recommended without heavy support use.\n"
                   "Action: Enable support structures or re-orient the model.",
        ))
        recommendations.append(
            f"⚠️ High overhang detected ({overhang.overhang_percentage:.1f}% of surface). "
            "Enable support structures or re-orient the model."
        )
    elif overhang.overhang_percentage > 25:
        support_severity += 0.3
        checks.append(CheckSummary(
            name="Overhang", verdict="warn",
            detail=f"Found: {overhang.overhang_percentage:.1f}% of surface needs support (angles > {overhang.threshold_angle_deg}°).\n"
                   "Limit: Under 25.0% overhang recommended.\n"
                   "Action: Consider adding supports or re-orienting.",
        ))
        recommendations.append(f"ℹ️ Moderate overhang detected ({overhang.overhang_percentage:.1f}%). Consider supports.")
    else:
        checks.append(CheckSummary(
            name="Overhang", verdict="pass",
            detail=f"Found: {overhang.overhang_percentage:.1f}% of surface needs support.",
        ))

    # ── Cavity access (a real opening exists, but it's too narrow to use).
    # Uses narrow_opening_count (the TRUE total), NOT len(narrow_openings) --
    # that list is capped at 20 for payload size, so a mesh with 200 narrow
    # openings would otherwise score identically to one with 20. Growth rate
    # softened (0.05/opening instead of 0.1) so it takes 7 openings to
    # saturate instead of 4 -- consistent with the Trapped Overhang fix below,
    # a raw per-item count shouldn't cliff-saturate a whole category budget
    # regardless of how large or complex the mesh is. ──
    if cavity.narrow_openings:
        count = cavity.narrow_opening_count
        support_severity += min(0.6, 0.2 + 0.05 * (count - 1))
        worst = cavity.narrow_openings[0]
        checks.append(CheckSummary(
            name="Cavity Access", verdict="warn",
            detail=f"Found: {count} narrow opening(s) — e.g. {worst.estimated_diameter_mm:.1f}mm wide into a "
                   f"{worst.estimated_depth_mm:.0f}mm-deep cavity.\n"
                   "Required: Openings should be wide enough to drain material and admit a support-removal tool.\n"
                   "Action: Widen the opening or add another.",
        ))
        recommendations.append(
            f"⚠️ Found {count} opening(s) too narrow for their cavity depth "
            "(can't drain resin/powder or fit a support-removal tool through). Widen the opening or add another."
        )
    else:
        checks.append(CheckSummary(name="Cavity Access", verdict="pass", detail="Found: No narrow/inaccessible openings detected."))

    # ── Trapped/unsupportable overhang (O4) -- a support column can never
    # reach this face from below in this orientation, regardless of how much
    # support material is used. The single most severe printability issue in
    # this category. Uses trapped_overhang_count (the TRUE total), NOT
    # len(trapped_overhangs) -- same capped-list pitfall as Cavity Access.
    #
    # Severity is proportional to what fraction of THIS PART'S OWN overhanging
    # surface is additionally unreachable, not a flat per-face count -- the
    # old formula (0.6 + 0.15*(count-1)) saturated the ENTIRE 30-point Support
    # Risk budget at just 4 trapped faces, regardless of whether the mesh had
    # 100 faces or 100,000. A real fixture (Stanford Bunny, 112k triangles,
    # organic/self-occluding geometry) reported 1412 trapped faces and maxed
    # out this category on the raw count alone, even though that's a much
    # more modest fraction once compared against how much of the model
    # actually overhangs in the first place. ──
    if support_risk is not None and support_risk.has_trapped_overhang:
        count = support_risk.trapped_overhang_count
        trapped_ratio = count / max(1, overhang.overhang_face_count)
        support_severity += min(1.0, 0.3 + trapped_ratio * 2.5)
        checks.append(CheckSummary(
            name="Trapped Overhang", verdict="fail",
            detail=f"Found: {count} overhang face(s) ({trapped_ratio * 100:.0f}% of this part's overhanging "
                   "surface) blocked from the build plate by other geometry.\n"
                   "Required: Every overhang must be reachable by a support column in this orientation.\n"
                   "Action: Re-orient the part or redesign this feature.",
        ))
        recommendations.append(
            f"⛔ {count} overhang region(s) ({trapped_ratio * 100:.0f}% of the overhanging surface) can't be "
            "reached by a support column in this orientation (other solid geometry is in the way). "
            "Re-orient the part or redesign this feature."
        )
    elif support_risk is not None:
        checks.append(CheckSummary(name="Trapped Overhang", verdict="pass", detail="Found: Every overhang can be reached by a support column."))

    # ── Bridge span (O3) -- many bridges print fine with good cooling, so
    # this contributes less severity than a fully trapped overhang. Uses
    # bridge_count (the TRUE total), NOT len(bridges). Growth rate softened
    # (0.05/bridge instead of 0.1) for the same reason as Trapped Overhang and
    # Cavity Access above -- a raw count shouldn't cliff-saturate regardless
    # of mesh scale. ──
    if support_risk is not None and support_risk.has_bridge_risk:
        count = support_risk.bridge_count
        worst = support_risk.bridges[0]
        support_severity += min(0.5, 0.2 + 0.05 * (count - 1))
        checks.append(CheckSummary(
            name="Bridge Span", verdict="warn",
            detail=f"Found: {count} bridge(s) — longest spans {worst.span_mm:.0f}mm unsupported.\n"
                   "Limit: Spans beyond this material's bridging distance sag without support.\n"
                   "Action: Add supports, split the model, or re-orient to shorten the span.",
        ))
        recommendations.append(
            f"⚠️ {count} unsupported horizontal span(s) found (longest {worst.span_mm:.0f}mm). "
            "Add supports, split the model, or re-orient to shorten the span."
        )
    elif support_risk is not None:
        checks.append(CheckSummary(name="Bridge Span", verdict="pass", detail="Found: No unsupported spans beyond this material's bridging limit."))

    # ══ DIMENSIONAL (20) ══════════════════════════════════════════════════════

    # ── Thin wall ──
    if thin_wall.has_thin_walls:
        if thin_wall.thin_wall_percentage > 20:
            dimensional_severity += 0.8
            checks.append(CheckSummary(
                name="Wall Thickness", verdict="fail",
                detail=f"Found: Minimum wall thickness {thin_wall.min_wall_thickness_mm:.2f}mm "
                       f"({thin_wall.thin_wall_percentage:.1f}% of sampled points too thin).\n"
                       f"Limit: Minimum {thin_wall_limit_mm}mm required.\n"
                       "Action: Thicken walls to at least the nozzle diameter.",
            ))
            recommendations.append(
                f"⛔ Significant thin walls ({thin_wall.thin_wall_percentage:.1f}% of sampled points below "
                f"{thin_wall_limit_mm}mm). Thicken walls to at least the nozzle diameter."
            )
        elif thin_wall.thin_wall_percentage > 5:
            dimensional_severity += 0.4
            checks.append(CheckSummary(
                name="Wall Thickness", verdict="warn",
                detail=f"Found: Minimum wall thickness {thin_wall.min_wall_thickness_mm:.2f}mm "
                       f"({thin_wall.thin_wall_percentage:.1f}% of sampled points too thin).\n"
                       f"Limit: Minimum {thin_wall_limit_mm}mm recommended.\n"
                       "Action: These areas may be fragile or fail to print cleanly.",
            ))
            recommendations.append(f"⚠️ Some thin wall features found (min {thin_wall.min_wall_thickness_mm:.2f}mm).")
        else:
            dimensional_severity += 0.15
            checks.append(CheckSummary(
                name="Wall Thickness", verdict="warn",
                detail=f"Found: Minimum wall thickness {thin_wall.min_wall_thickness_mm:.2f}mm "
                       f"({thin_wall.thin_wall_percentage:.1f}% of sampled points marginally thin).\n"
                       f"Limit: Minimum {thin_wall_limit_mm}mm recommended.",
            ))
            recommendations.append(f"ℹ️ Minor thin wall features (min {thin_wall.min_wall_thickness_mm:.2f}mm).")
    else:
        checks.append(CheckSummary(name="Wall Thickness", verdict="pass", detail=f"Found: Minimum wall thickness {thin_wall.min_wall_thickness_mm:.2f}mm."))

    # ── Build volume (only if bed dimensions were supplied) ──
    if build_volume is not None:
        if not build_volume.fits:
            dimensional_severity += 1.0
            checks.append(CheckSummary(
                name="Build Volume", verdict="fail",
                detail=f"Found: Part dimensions {build_volume.part_dimensions_mm}mm.\n"
                       f"Limit: Bed size {build_volume.bed_dimensions_mm}mm (no orientation fits).\n"
                       "Action: Scale the model, split it, or use a larger printer.",
            ))
            recommendations.append(
                "⛔ Part does not fit the build volume on any orientation. Split the model or choose a larger printer."
            )
        else:
            checks.append(CheckSummary(
                name="Build Volume", verdict="pass",
                detail=f"Found: Part fits within bed size {build_volume.bed_dimensions_mm}mm.",
            ))

    # ══ ADVISORY / DURABILITY (10) ═══════════════════════════════════════════

    # ── Warping risk (S3) ──
    if warping_risk is not None and warping_risk.has_warping_risk:
        advisory_severity += 0.4
        checks.append(CheckSummary(
            name="Warping Risk", verdict="warn",
            detail=f"Found: Largest flat base {warping_risk.largest_flat_base_area_mm2:.0f}mm².\n"
                   f"Limit: {warping_risk.safe_area_threshold_mm2:.0f}mm² safe threshold for this material.\n"
                   "Action: Use a brim/raft, an enclosure, or add mouse-ear anchors to reduce corner lifting.",
        ))
        recommendations.append(
            f"⚠️ Large flat base ({warping_risk.largest_flat_base_area_mm2:.0f}mm²) on a shrinkage-prone "
            "material — use a brim/raft, an enclosure, or add mouse-ear anchors to reduce corner lifting."
        )
    elif warping_risk is not None:
        checks.append(CheckSummary(name="Warping Risk", verdict="pass", detail="Found: Flat base area is within a safe range for this material."))

    # ── Sharp corners / fillets ──
    if sharp_corners is not None and sharp_corners.has_sharp_corners:
        if sharp_corners.sharp_corner_percentage > 15:
            advisory_severity += 0.6
            checks.append(CheckSummary(
                name="Sharp Corners", verdict="warn",
                detail=f"Found: {sharp_corners.corner_count} unfilleted internal corner(s).\n"
                       "Required: Internal corners should carry a fillet to avoid stress concentration.\n"
                       "Action: Add fillets to reduce crack-initiation risk.",
            ))
            recommendations.append(
                f"⚠️ {sharp_corners.corner_count} sharp internal corner(s) detected — these are stress "
                "concentration points. Add fillets to reduce crack-initiation risk."
            )
        else:
            advisory_severity += 0.25
            checks.append(CheckSummary(
                name="Sharp Corners", verdict="warn",
                detail=f"Found: {sharp_corners.corner_count} minor unfilleted internal corner(s).\n"
                       "Action: Consider a fillet if this part will see mechanical load.",
            ))
            recommendations.append(
                f"ℹ️ {sharp_corners.corner_count} minor sharp internal corner(s) found — consider a fillet "
                "if this part will see mechanical load."
            )
    elif sharp_corners is not None:
        checks.append(CheckSummary(name="Sharp Corners", verdict="pass", detail="Found: No unfilleted sharp internal corners detected."))

    # ══ Composite ═════════════════════════════════════════════════════════════
    # Each category's severity is capped at 1.0 (its full budget) BEFORE being
    # weighted -- this is what stops several correlated checks (e.g. Overhang +
    # Trapped Overhang + Bridge Span all firing on the same feature) from
    # stacking past what that category could ever fairly contribute.
    score = 100.0
    score -= min(1.0, structural_severity) * WEIGHT_STRUCTURAL
    score -= min(1.0, support_severity) * WEIGHT_SUPPORT
    score -= min(1.0, dimensional_severity) * WEIGHT_DIMENSIONAL
    score -= min(1.0, advisory_severity) * WEIGHT_ADVISORY

    score_int = max(round(score), 0)
    if not recommendations:
        recommendations.append("✅ Model looks great — ready for 3D printing!")

    return score_int, checks, recommendations


# ── Per-process scoring ──────────────────────────────────────────────────────
#
# Category weights are identical to FDM's budget (sum to 100). The Support
# Risk category (30pt) is re-assigned to the process-specific printability
# concern for each family:
#   SLS/MJF → Powder Escape Risk (30pt)
#   SLA/DLP → Drain + Cupping Risk (30pt)
# The Advisory category (10pt) drops Warping Risk for all non-FDM processes
# (the thermal mechanism doesn't apply) — Sharp Corners still scores there.
# All other categories (Structural 40pt, Dimensional 20pt) are unchanged.

def build_powder_bed_report_summary(
    mesh_integrity: MeshIntegrityResult,
    overhang: OverhangResult,   # _empty_overhang sentinel — not scored, kept for schema compat
    thin_wall: ThinWallResult,
    cavity: CavityResult,
    powder_escape,              # PowderEscapeResult
    sharp_corners: Optional[SharpCornerResult],
    build_volume: Optional[BuildVolumeResult],
    thin_wall_limit_mm: float,
    process_family: str = "sls",
) -> tuple[int, List[CheckSummary], List[str]]:
    """Scoring for SLS / MJF powder-bed processes.

    Structural (40): Mesh Integrity + Trapped Cavities — same as FDM.
    Powder Escape (30): replaces FDM's Support Risk category.
    Dimensional (20): Wall Thickness + Build Volume — same as FDM.
    Advisory (10): Sharp Corners only (Warping Risk not applicable).
    """
    from models import PowderEscapeResult  # local import to avoid circular at module level

    checks: List[CheckSummary] = []
    recommendations: List[str] = []

    if not mesh_integrity.is_valid_format:
        return _unloadable_mesh_summary(mesh_integrity)

    structural_severity = 0.0
    escape_severity = 0.0
    dimensional_severity = 0.0
    advisory_severity = 0.0

    # ══ STRUCTURAL (40) — identical to FDM ════════════════════════════════════

    if not mesh_integrity.is_manifold:
        total_edges_estimate = max(1, mesh_integrity.triangle_count * 3 // 2)
        boundary_ratio = mesh_integrity.boundary_edge_count / total_edges_estimate
        non_manifold_ratio = mesh_integrity.non_manifold_edge_count / total_edges_estimate
        degenerate_ratio = mesh_integrity.degenerate_face_count / max(1, mesh_integrity.triangle_count)
        hole_severity = min(1.0, boundary_ratio * 8.0)
        non_manifold_severity = min(0.6, non_manifold_ratio * 15.0)
        winding_severity = 0.3 if mesh_integrity.has_inverted_normals else 0.0
        degenerate_severity = min(0.3, degenerate_ratio * 10.0)
        structural_severity += min(1.0, hole_severity + non_manifold_severity + winding_severity + degenerate_severity)
        found_parts = []
        if not mesh_integrity.is_watertight:
            found_parts.append(f"{mesh_integrity.hole_count} hole(s)")
        if mesh_integrity.non_manifold_edge_count > 0:
            found_parts.append(f"{mesh_integrity.non_manifold_edge_count} non-manifold edge(s)")
        if mesh_integrity.has_inverted_normals:
            found_parts.append("inverted face normals")
        if mesh_integrity.degenerate_face_count > 0:
            found_parts.append(f"{mesh_integrity.degenerate_face_count} degenerate triangle(s)")
        found_str = ", ".join(found_parts) if found_parts else "topology issues"
        verdict = "fail" if (hole_severity + non_manifold_severity + winding_severity + degenerate_severity) > 0.5 else "warn"
        checks.append(CheckSummary(
            name="Mesh Integrity", verdict=verdict,
            detail=f"Found: {found_str} (out of {mesh_integrity.triangle_count} triangles).\n"
                   "Required: The model must be perfectly watertight (0 holes, 0 non-manifold edges).\n"
                   "Action: Repair the model using Netfabb, MeshMixer, or your slicer's repair feature.",
        ))
        recommendations.append(
            f"{'⛔' if verdict == 'fail' else '⚠️'} Mesh has {found_str}. Repair before printing."
        )
    else:
        detail = "Found: Watertight, consistent winding, no degenerate faces."
        verdict = "pass"
        if mesh_integrity.has_inverted_normals:
            structural_severity += 0.25
            verdict = "warn"
            detail = "Found: Some face normals are inverted.\nAction: Recalculate normals in your CAD software."
            recommendations.append("⚠️ Face normals are inconsistent. Recalculate normals in your CAD software.")
        if mesh_integrity.degenerate_face_count > 0:
            structural_severity += 0.15
            verdict = "warn"
            detail = f"Found: {mesh_integrity.degenerate_face_count} degenerate (zero-area) triangle(s).\nAction: Clean up the mesh."
            recommendations.append(f"⚠️ Found {mesh_integrity.degenerate_face_count} degenerate triangles.")
        checks.append(CheckSummary(name="Mesh Integrity", verdict=verdict, detail=detail))

    if mesh_integrity.unit_scale_warning:
        recommendations.append(f"ℹ️ {mesh_integrity.unit_scale_warning}")

    if cavity.has_trapped_cavity:
        volume_ratio = cavity.total_trapped_volume_mm3 / max(1.0, mesh_integrity.volume_mm3)
        structural_severity += min(1.0, 0.12 + volume_ratio * 6.0)
        checks.append(CheckSummary(
            name="Trapped Cavities", verdict="fail",
            detail=f"Found: {cavity.cavity_count} fully-enclosed cavity(ies) totaling {cavity.total_trapped_volume_mm3:.0f}mm³.\n"
                   "Required: 0 enclosed cavities — sealed voids trap unsintered powder permanently.\n"
                   "Action: Add an escape hole or fill the cavity.",
        ))
        recommendations.append(
            f"⛔ Found {cavity.cavity_count} sealed hollow section(s) ({cavity.total_trapped_volume_mm3:.0f}mm³). "
            f"{process_family.upper()} cannot remove trapped powder — add an escape hole or fill the cavity."
        )
    else:
        checks.append(CheckSummary(name="Trapped Cavities", verdict="pass", detail="Found: 0 enclosed cavities."))

    # ══ POWDER ESCAPE RISK (30) ════════════════════════════════════════════════

    if powder_escape is not None and powder_escape.has_escape_risk:
        sealed = powder_escape.sealed_cavity_count
        narrow = powder_escape.inadequate_opening_count
        if sealed > 0:
            escape_severity += 0.8
        if narrow > 0:
            escape_severity += min(0.5, 0.3 + 0.05 * (narrow - 1))
        escape_severity = min(1.0, escape_severity)

        detail_parts = []
        if sealed > 0:
            detail_parts.append(f"{sealed} fully sealed void(s)")
        if narrow > 0:
            detail_parts.append(f"{narrow} opening(s) narrower than {powder_escape.min_escape_hole_diameter_mm}mm")
        found_str = " + ".join(detail_parts)

        checks.append(CheckSummary(
            name="Powder Escape", verdict="fail",
            detail=f"Found: {found_str}.\n"
                   f"Required: All internal voids must have ≥1 opening ≥{powder_escape.min_escape_hole_diameter_mm}mm diameter.\n"
                   "Action: Add an escape hole or fill the cavity.",
        ))
        recommendations.append(
            f"⛔ Unsintered powder cannot escape: {found_str}. "
            f"Add an escape hole ≥{powder_escape.min_escape_hole_diameter_mm}mm diameter."
        )
    elif powder_escape is not None:
        checks.append(CheckSummary(
            name="Powder Escape", verdict="pass",
            detail=f"Found: All cavities have adequate escape openings (≥{powder_escape.min_escape_hole_diameter_mm}mm).",
        ))
    else:
        checks.append(CheckSummary(name="Powder Escape", verdict="pass", detail="Found: No internal cavities detected."))

    # Cavity access check (narrow openings) — reuse the FDM version's scoring
    if cavity.narrow_openings:
        count = cavity.narrow_opening_count
        escape_severity += min(0.4, 0.15 + 0.05 * (count - 1))
        worst = cavity.narrow_openings[0]
        checks.append(CheckSummary(
            name="Cavity Access", verdict="warn",
            detail=f"Found: {count} opening(s) too narrow for their cavity depth "
                   f"(e.g. {worst.estimated_diameter_mm:.1f}mm wide into {worst.estimated_depth_mm:.0f}mm deep).\n"
                   "Action: Widen the opening or add another to allow post-processing access.",
        ))
        recommendations.append(
            f"⚠️ {count} narrow opening(s) found. Post-processing tools can't reach inside — widen or add another hole."
        )

    # ══ DIMENSIONAL (20) ══════════════════════════════════════════════════════

    if thin_wall.has_thin_walls:
        if thin_wall.thin_wall_percentage > 20:
            dimensional_severity += 0.8
            verdict = "fail"
        elif thin_wall.thin_wall_percentage > 5:
            dimensional_severity += 0.4
            verdict = "warn"
        else:
            dimensional_severity += 0.15
            verdict = "warn"
        checks.append(CheckSummary(
            name="Wall Thickness", verdict=verdict,
            detail=f"Found: Minimum wall {thin_wall.min_wall_thickness_mm:.2f}mm "
                   f"({thin_wall.thin_wall_percentage:.1f}% of sampled points too thin).\n"
                   f"Limit: Minimum {thin_wall_limit_mm}mm for {process_family.upper()}.\n"
                   "Action: Thicken walls to at least the process minimum resolution.",
        ))
        recommendations.append(
            f"{'⛔' if verdict == 'fail' else '⚠️'} Thin walls found (min {thin_wall.min_wall_thickness_mm:.2f}mm). "
            f"{process_family.upper()} minimum is {thin_wall_limit_mm}mm."
        )
    else:
        checks.append(CheckSummary(
            name="Wall Thickness", verdict="pass",
            detail=f"Found: Minimum wall thickness {thin_wall.min_wall_thickness_mm:.2f}mm.",
        ))

    if build_volume is not None:
        if not build_volume.fits:
            dimensional_severity += 1.0
            checks.append(CheckSummary(
                name="Build Volume", verdict="fail",
                detail=f"Found: Part dimensions {build_volume.part_dimensions_mm}mm.\n"
                       f"Limit: Bed size {build_volume.bed_dimensions_mm}mm.\n"
                       "Action: Scale the model, split it, or use a larger machine.",
            ))
            recommendations.append("⛔ Part does not fit the build volume. Split or scale the model.")
        else:
            checks.append(CheckSummary(
                name="Build Volume", verdict="pass",
                detail=f"Found: Part fits within bed size {build_volume.bed_dimensions_mm}mm.",
            ))

    # ══ ADVISORY (10) — Sharp Corners only (Warping Risk not applicable) ══════

    if sharp_corners is not None and sharp_corners.has_sharp_corners:
        if sharp_corners.sharp_corner_percentage > 15:
            advisory_severity += 0.6
            checks.append(CheckSummary(
                name="Sharp Corners", verdict="warn",
                detail=f"Found: {sharp_corners.corner_count} unfilleted internal corner(s).\n"
                       "Action: Add fillets to reduce stress-concentration and crack-initiation risk.",
            ))
            recommendations.append(
                f"⚠️ {sharp_corners.corner_count} sharp internal corner(s) — add fillets to improve part strength."
            )
        else:
            advisory_severity += 0.25
            checks.append(CheckSummary(
                name="Sharp Corners", verdict="warn",
                detail=f"Found: {sharp_corners.corner_count} minor unfilleted internal corner(s).\n"
                       "Action: Consider a fillet if this part will see mechanical load.",
            ))
            recommendations.append(f"ℹ️ {sharp_corners.corner_count} minor sharp corner(s) found.")
    elif sharp_corners is not None:
        checks.append(CheckSummary(name="Sharp Corners", verdict="pass", detail="Found: No unfilleted sharp internal corners."))

    # ══ Composite ══════════════════════════════════════════════════════════════

    score = 100.0
    score -= min(1.0, structural_severity) * WEIGHT_STRUCTURAL
    score -= min(1.0, escape_severity) * WEIGHT_SUPPORT    # 30pt budget, same weight
    score -= min(1.0, dimensional_severity) * WEIGHT_DIMENSIONAL
    score -= min(1.0, advisory_severity) * WEIGHT_ADVISORY

    score_int = max(round(score), 0)
    if not recommendations:
        recommendations.append(f"✅ Model looks good for {process_family.upper()} powder-bed printing!")
    return score_int, checks, recommendations


def build_sla_report_summary(
    mesh_integrity: MeshIntegrityResult,
    overhang: OverhangResult,   # _empty_overhang sentinel — not scored
    thin_wall: ThinWallResult,
    cavity: CavityResult,
    drain_holes,                # DrainHoleResult
    cupping_risk,               # CuppingRiskResult
    sharp_corners: Optional[SharpCornerResult],
    build_volume: Optional[BuildVolumeResult],
    thin_wall_limit_mm: float,
) -> tuple[int, List[CheckSummary], List[str]]:
    """Scoring for SLA / DLP resin processes.

    Structural (40): Mesh Integrity + Trapped Cavities — same as FDM.
    Drain + Cupping (30): replaces FDM's Support Risk category.
      - Drain Holes (R1): sealed/single-opening cavity severity.
      - Cupping Risk (R2): build-plate-facing hollow geometry severity.
    Dimensional (20): Wall Thickness + Build Volume — same as FDM.
    Advisory (10): Sharp Corners only (Warping Risk not applicable).
    """
    checks: List[CheckSummary] = []
    recommendations: List[str] = []

    if not mesh_integrity.is_valid_format:
        return _unloadable_mesh_summary(mesh_integrity)

    structural_severity = 0.0
    resin_risk_severity = 0.0
    dimensional_severity = 0.0
    advisory_severity = 0.0

    # ══ STRUCTURAL (40) — identical to FDM ════════════════════════════════════

    if not mesh_integrity.is_manifold:
        total_edges_estimate = max(1, mesh_integrity.triangle_count * 3 // 2)
        boundary_ratio = mesh_integrity.boundary_edge_count / total_edges_estimate
        non_manifold_ratio = mesh_integrity.non_manifold_edge_count / total_edges_estimate
        degenerate_ratio = mesh_integrity.degenerate_face_count / max(1, mesh_integrity.triangle_count)
        hole_severity = min(1.0, boundary_ratio * 8.0)
        non_manifold_severity = min(0.6, non_manifold_ratio * 15.0)
        winding_severity = 0.3 if mesh_integrity.has_inverted_normals else 0.0
        degenerate_severity = min(0.3, degenerate_ratio * 10.0)
        structural_severity += min(1.0, hole_severity + non_manifold_severity + winding_severity + degenerate_severity)
        found_parts = []
        if not mesh_integrity.is_watertight:
            found_parts.append(f"{mesh_integrity.hole_count} hole(s)")
        if mesh_integrity.non_manifold_edge_count > 0:
            found_parts.append(f"{mesh_integrity.non_manifold_edge_count} non-manifold edge(s)")
        if mesh_integrity.has_inverted_normals:
            found_parts.append("inverted face normals")
        if mesh_integrity.degenerate_face_count > 0:
            found_parts.append(f"{mesh_integrity.degenerate_face_count} degenerate triangle(s)")
        found_str = ", ".join(found_parts) if found_parts else "topology issues"
        verdict = "fail" if (hole_severity + non_manifold_severity + winding_severity + degenerate_severity) > 0.5 else "warn"
        checks.append(CheckSummary(
            name="Mesh Integrity", verdict=verdict,
            detail=f"Found: {found_str} (out of {mesh_integrity.triangle_count} triangles).\n"
                   "Required: The model must be perfectly watertight.\n"
                   "Action: Repair the model using Netfabb, MeshMixer, or your CAD tool.",
        ))
        recommendations.append(
            f"{'⛔' if verdict == 'fail' else '⚠️'} Mesh has {found_str}. Repair before printing."
        )
    else:
        detail = "Found: Watertight, consistent winding, no degenerate faces."
        verdict = "pass"
        if mesh_integrity.has_inverted_normals:
            structural_severity += 0.25
            verdict = "warn"
            detail = "Found: Some face normals are inverted.\nAction: Recalculate normals in your CAD software."
            recommendations.append("⚠️ Face normals are inconsistent.")
        if mesh_integrity.degenerate_face_count > 0:
            structural_severity += 0.15
            verdict = "warn"
            detail = f"Found: {mesh_integrity.degenerate_face_count} degenerate triangle(s).\nAction: Clean up the mesh."
            recommendations.append(f"⚠️ {mesh_integrity.degenerate_face_count} degenerate triangles.")
        checks.append(CheckSummary(name="Mesh Integrity", verdict=verdict, detail=detail))

    if mesh_integrity.unit_scale_warning:
        recommendations.append(f"ℹ️ {mesh_integrity.unit_scale_warning}")

    if cavity.has_trapped_cavity:
        volume_ratio = cavity.total_trapped_volume_mm3 / max(1.0, mesh_integrity.volume_mm3)
        structural_severity += min(1.0, 0.12 + volume_ratio * 6.0)
        checks.append(CheckSummary(
            name="Trapped Cavities", verdict="fail",
            detail=f"Found: {cavity.cavity_count} sealed cavity(ies) totaling {cavity.total_trapped_volume_mm3:.0f}mm³.\n"
                   "Required: 0 enclosed cavities without drain holes.\n"
                   "Action: Add drain holes or fill the cavity.",
        ))
        recommendations.append(
            f"⛔ {cavity.cavity_count} sealed hollow section(s) trap uncured resin ({cavity.total_trapped_volume_mm3:.0f}mm³). "
            "Add drain + vent holes or fill the cavity."
        )
    else:
        checks.append(CheckSummary(name="Trapped Cavities", verdict="pass", detail="Found: 0 enclosed cavities."))

    # ══ DRAIN + CUPPING RISK (30) — replaces FDM Support Risk ═════════════════

    # ── Drain Holes (R1) ──
    if drain_holes is not None and drain_holes.has_drain_risk:
        if drain_holes.sealed_cavity_count > 0:
            resin_risk_severity += 0.7
            verdict_dr = "fail"
            detail_dr = (
                f"Found: {drain_holes.sealed_cavity_count} sealed cavity(ies) with no drain hole.\n"
                f"Required: ≥2 openings ≥{drain_holes.min_drain_diameter_mm}mm each (one drain, one vent).\n"
                "Action: Add a drain hole and a vent hole to every hollow section."
            )
            recommendations.append(
                f"⛔ {drain_holes.sealed_cavity_count} sealed hollow(s) with no drain — uncured resin trapped. "
                f"Add 2 holes ≥{drain_holes.min_drain_diameter_mm}mm per cavity (one drain + one vent)."
            )
        else:
            # single_opening_count > 0
            resin_risk_severity += 0.35
            verdict_dr = "warn"
            detail_dr = (
                f"Found: Cavities with only 1 adequate drain hole (≥{drain_holes.min_drain_diameter_mm}mm).\n"
                "Required: 2 openings per cavity — one for resin out, one for air in.\n"
                "Action: Add a second (vent) hole to allow full drainage."
            )
            recommendations.append(
                "⚠️ Hollow cavities have only one drain hole — surface tension may prevent full drainage. "
                "Add a second vent hole per cavity."
            )
        checks.append(CheckSummary(name="Drain Holes", verdict=verdict_dr, detail=detail_dr))
    elif drain_holes is not None:
        checks.append(CheckSummary(
            name="Drain Holes", verdict="pass",
            detail=f"Found: All cavities have adequate drain holes (≥{drain_holes.min_drain_diameter_mm}mm).",
        ))
    else:
        checks.append(CheckSummary(name="Drain Holes", verdict="pass", detail="Found: No hollow cavities requiring drain holes."))

    # ── Cupping Risk (R2) ──
    if cupping_risk is not None and cupping_risk.has_cupping_risk:
        count = cupping_risk.cupping_region_count
        resin_risk_severity += min(0.6, 0.2 + 0.1 * (count - 1))
        checks.append(CheckSummary(
            name="Cupping Risk", verdict="warn",
            detail=f"Found: {count} hollow opening(s) facing the build plate — suction against FEP film.\n"
                   "Required: Hollow regions should not open directly toward the build plate.\n"
                   "Action: Re-orient the part or add a relief hole in the cavity wall.",
        ))
        recommendations.append(
            f"⚠️ {count} hollow geometry region(s) face the build plate — creates FEP suction that "
            "can delaminate or rip off the print. Re-orient the part or add a relief hole."
        )
    elif cupping_risk is not None:
        checks.append(CheckSummary(name="Cupping Risk", verdict="pass", detail="Found: No build-plate-facing hollow geometries."))

    # ══ DIMENSIONAL (20) ══════════════════════════════════════════════════════

    if thin_wall.has_thin_walls:
        if thin_wall.thin_wall_percentage > 20:
            dimensional_severity += 0.8
            verdict = "fail"
        elif thin_wall.thin_wall_percentage > 5:
            dimensional_severity += 0.4
            verdict = "warn"
        else:
            dimensional_severity += 0.15
            verdict = "warn"
        checks.append(CheckSummary(
            name="Wall Thickness", verdict=verdict,
            detail=f"Found: Minimum wall {thin_wall.min_wall_thickness_mm:.2f}mm "
                   f"({thin_wall.thin_wall_percentage:.1f}% of sampled points too thin).\n"
                   f"Limit: Minimum {thin_wall_limit_mm}mm for SLA.\n"
                   "Action: Thicken walls — thin features may under-cure or crack during post-processing.",
        ))
        recommendations.append(
            f"{'⛔' if verdict == 'fail' else '⚠️'} Thin walls (min {thin_wall.min_wall_thickness_mm:.2f}mm). "
            f"SLA minimum is {thin_wall_limit_mm}mm."
        )
    else:
        checks.append(CheckSummary(
            name="Wall Thickness", verdict="pass",
            detail=f"Found: Minimum wall thickness {thin_wall.min_wall_thickness_mm:.2f}mm.",
        ))

    if build_volume is not None:
        if not build_volume.fits:
            dimensional_severity += 1.0
            checks.append(CheckSummary(
                name="Build Volume", verdict="fail",
                detail=f"Found: Part dimensions {build_volume.part_dimensions_mm}mm.\n"
                       f"Limit: Bed size {build_volume.bed_dimensions_mm}mm.\n"
                       "Action: Scale the model, split it, or use a larger machine.",
            ))
            recommendations.append("⛔ Part does not fit the build volume.")
        else:
            checks.append(CheckSummary(
                name="Build Volume", verdict="pass",
                detail=f"Found: Part fits within bed size {build_volume.bed_dimensions_mm}mm.",
            ))

    # ══ ADVISORY (10) — Sharp Corners only ════════════════════════════════════

    if sharp_corners is not None and sharp_corners.has_sharp_corners:
        if sharp_corners.sharp_corner_percentage > 15:
            advisory_severity += 0.6
            checks.append(CheckSummary(
                name="Sharp Corners", verdict="warn",
                detail=f"Found: {sharp_corners.corner_count} unfilleted internal corner(s).\n"
                       "Action: Add fillets to reduce stress-concentration and crack-initiation risk.",
            ))
            recommendations.append(f"⚠️ {sharp_corners.corner_count} sharp internal corner(s) — add fillets.")
        else:
            advisory_severity += 0.25
            checks.append(CheckSummary(
                name="Sharp Corners", verdict="warn",
                detail=f"Found: {sharp_corners.corner_count} minor unfilleted internal corner(s).",
            ))
            recommendations.append(f"ℹ️ {sharp_corners.corner_count} minor sharp corner(s).")
    elif sharp_corners is not None:
        checks.append(CheckSummary(name="Sharp Corners", verdict="pass", detail="Found: No unfilleted sharp internal corners."))

    # ══ Composite ══════════════════════════════════════════════════════════════

    score = 100.0
    score -= min(1.0, structural_severity) * WEIGHT_STRUCTURAL
    score -= min(1.0, resin_risk_severity) * WEIGHT_SUPPORT
    score -= min(1.0, dimensional_severity) * WEIGHT_DIMENSIONAL
    score -= min(1.0, advisory_severity) * WEIGHT_ADVISORY

    score_int = max(round(score), 0)
    if not recommendations:
        recommendations.append("✅ Model looks good for SLA resin printing!")
    return score_int, checks, recommendations

