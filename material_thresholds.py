"""
Material-Aware DFM Thresholds
================================================================================
apps/dfm has no material concept today -- /analyze takes flat global
thinWallLimit/overhangThreshold form params (2mm/45deg is what both live
callers, DfmCheckPage.tsx and InlinePartCard.tsx's Full DFM Report, happen to
use). Different materials have genuinely different printability limits (TPU
needs a much thicker minimum wall than PLA and tolerates far less overhang
before drooping) -- this module is a small, self-contained lookup so those
differences can be honored without apps/dfm gaining a database dependency.

Deliberately NOT backed by the backend's Material table or its DfmRule table
(apps/backend/prisma/schema.prisma) -- both require a DB connection, which
apps/dfm intentionally doesn't have, since it also serves anonymous public
/dfm-check traffic. DfmRule also answers a different question (pricing-gate
surcharge/block decisions), not "what wall thickness can this material
actually print" -- conflating the two would be a scope mismatch, not a reuse.

Keys match apps/slicer-service/materials.py's materialKey convention (pla,
abs, petg, tpu, nylon, cf-nylon, ...) purely for consistency across the two
services -- this table is NOT read by slicer-service and carries no slicing
physics (temperatures, density), only the two geometric limits relevant here.

Process-family awareness (Phase 1 of the parent repo's
docs/DFM-SEQUENCING-AND-PROCESS-PLAN.md -- numbers only, no new check
logic, no checks disabled): every check in this service still runs FDM
physics-shaped logic regardless of destination process; this module adds
a `process_family` dimension to threshold RESOLUTION only, so a caller
that says "this part is going to SLA/SLS/MJF" gets numbers appropriate to
that process instead of FDM's. Precedence (unchanged in spirit, one tier
added): explicit param (always wins) -> the resolved material's own
thresholds, if materialKey is recognized (unchanged -- MATERIAL_THRESHOLDS
is not process-scoped, since today's entries are all FDM filaments; a
materialKey match there is assumed to imply FDM-ish values regardless of
the declared process_family, same as before this change) -> the declared
process_family's own defaults (NEW) -> the global FDM-shaped default
(unchanged, and also what "fdm" itself resolves to, so behavior for every
caller that omits process_family -- i.e. every caller before this change
existed -- is byte-for-byte identical).
"""

from dataclasses import dataclass
from typing import Optional

# Global defaults -- used when no materialKey is given, or an unrecognized one,
# and no process_family is given (or it's "fdm"/unrecognized). Matches what
# every live caller already sends today, so omitting both materialKey and
# process_family entirely is byte-for-byte identical to pre-this-change
# behavior.
DEFAULT_MIN_WALL_THICKNESS_MM = 2.0
DEFAULT_MAX_OVERHANG_ANGLE_DEG = 45.0
DEFAULT_MAX_BRIDGE_SPAN_MM = 30.0
DEFAULT_WARP_SAFE_AREA_MM2 = 5000.0

DEFAULT_PROCESS_FAMILY = "fdm"


@dataclass(frozen=True)
class MaterialDfmThresholds:
    min_wall_thickness_mm: float
    max_overhang_angle_deg: float
    # How far this material can span unsupported (O3) before sagging --
    # driven mainly by cooling behavior (PLA cools fast and bridges well;
    # ABS/ASA need an enclosure and sag more; TPU is too flexible to bridge
    # meaningfully at all).
    max_bridge_span_mm: float = DEFAULT_MAX_BRIDGE_SPAN_MM
    # Largest flat build-plate contact area this material can hold down
    # before corner-lifting/warping becomes a real risk (S3) -- driven by
    # shrinkage-on-cooling, not bridging behavior. PLA barely shrinks and
    # tolerates huge flat bases; ABS/ASA/Nylon/PC shrink much more and warp
    # at far smaller areas; TPU is flexible enough that it doesn't build up
    # the same corner-lifting stress.
    warp_safe_area_mm2: float = DEFAULT_WARP_SAFE_AREA_MM2


# Values are engineering estimates (typical FDM guidance per material family),
# not lab-measured -- reasonable defaults to replace a one-size-fits-all
# 2mm/45deg, tunable later without an API shape change.
MATERIAL_THRESHOLDS: dict[str, MaterialDfmThresholds] = {
    "pla":            MaterialDfmThresholds(min_wall_thickness_mm=0.8, max_overhang_angle_deg=45.0, max_bridge_span_mm=40.0, warp_safe_area_mm2=10000.0),
    "abs":            MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=45.0, max_bridge_span_mm=20.0, warp_safe_area_mm2=2500.0),
    "petg":           MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=40.0, max_bridge_span_mm=30.0, warp_safe_area_mm2=6000.0),
    "asa":            MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=45.0, max_bridge_span_mm=20.0, warp_safe_area_mm2=2500.0),
    "tpu":            MaterialDfmThresholds(min_wall_thickness_mm=1.2, max_overhang_angle_deg=30.0, max_bridge_span_mm=10.0, warp_safe_area_mm2=15000.0),
    "tpu85a":         MaterialDfmThresholds(min_wall_thickness_mm=1.2, max_overhang_angle_deg=30.0, max_bridge_span_mm=10.0, warp_safe_area_mm2=15000.0),
    "tpu95a":         MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=35.0, max_bridge_span_mm=15.0, warp_safe_area_mm2=12000.0),
    "nylon":          MaterialDfmThresholds(min_wall_thickness_mm=1.2, max_overhang_angle_deg=40.0, max_bridge_span_mm=20.0, warp_safe_area_mm2=3000.0),
    "cf-nylon":       MaterialDfmThresholds(min_wall_thickness_mm=1.5, max_overhang_angle_deg=40.0, max_bridge_span_mm=25.0, warp_safe_area_mm2=3500.0),
    "pc":             MaterialDfmThresholds(min_wall_thickness_mm=1.2, max_overhang_angle_deg=40.0, max_bridge_span_mm=20.0, warp_safe_area_mm2=2500.0),
    "cpe":            MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=40.0, max_bridge_span_mm=25.0, warp_safe_area_mm2=5000.0),
    "hips":           MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=45.0, max_bridge_span_mm=25.0, warp_safe_area_mm2=4000.0),
    "pva":            MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=45.0, max_bridge_span_mm=20.0, warp_safe_area_mm2=5000.0),
    "aquatek-bvoh":   MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=45.0, max_bridge_span_mm=20.0, warp_safe_area_mm2=5000.0),
    "breakaway":      MaterialDfmThresholds(min_wall_thickness_mm=1.0, max_overhang_angle_deg=45.0, max_bridge_span_mm=25.0, warp_safe_area_mm2=5000.0),
}


@dataclass(frozen=True)
class ProcessDfmDefaults:
    """Process-family-level fallback thresholds -- consulted only when no
    materialKey match exists in MATERIAL_THRESHOLDS above (see
    resolve_thresholds()'s precedence). This is Phase 1 of the parent
    repo's docs/DFM-SEQUENCING-AND-PROCESS-PLAN.md: numbers only, for the
    fields that genuinely differ by manufacturing PROCESS rather than by
    material within a process.

    min_wall_thickness_mm differs by process because it's a physical
    resolution limit of the machine, not the material: SLA's laser/DLP
    light engine resolves much finer features than FDM's nozzle diameter;
    powder-bed sintering (SLS/MJF) sits in between, limited by powder
    grain size and fusing-agent spread rather than a nozzle.

    max_overhang_angle_deg/max_bridge_span_mm differ for SLA because resin
    printing's real constraint during an unsupported overhang isn't
    "drooping while molten" (FDM's mechanism) -- it's peel-force against
    the vat/film during layer separation and UV-cure shrinkage, which
    behaves differently enough that FDM's 45°-from-vertical convention
    isn't a good proxy. SLS/MJF's overhang/bridge/warp numbers are left
    equal to the FDM/global default here deliberately, NOT because that's
    correct: loose powder supports every surface (these checks likely
    shouldn't apply to powder-bed processes at all), but PROPERLY
    disabling them without silently shrinking Support Risk's effective
    point budget is Phase 1.5 (explicit "N/A" reporting), out of scope for
    this numbers-only phase -- see the plan doc's scoring-model trap
    writeup for why a silent disable would be worse than this placeholder.

    Every value here is a reasoned engineering estimate, not lab-measured,
    same caveat as MATERIAL_THRESHOLDS above."""
    min_wall_thickness_mm: float
    max_overhang_angle_deg: float
    max_bridge_span_mm: float
    warp_safe_area_mm2: float


PROCESS_DEFAULT_THRESHOLDS: dict[str, ProcessDfmDefaults] = {
    # Equal to the global defaults by construction -- "fdm" (or an
    # unrecognized/omitted process_family) must be byte-for-byte identical
    # to every caller's behavior before process_family existed.
    "fdm": ProcessDfmDefaults(
        min_wall_thickness_mm=DEFAULT_MIN_WALL_THICKNESS_MM,
        max_overhang_angle_deg=DEFAULT_MAX_OVERHANG_ANGLE_DEG,
        max_bridge_span_mm=DEFAULT_MAX_BRIDGE_SPAN_MM,
        warp_safe_area_mm2=DEFAULT_WARP_SAFE_AREA_MM2,
    ),
    # Vat photopolymerization (laser SLA or DLP/LCD resin). Finer minimum
    # wall (~0.5mm, light-cured resolution) than any FDM material; a
    # tighter (more conservative) overhang/bridge convention since resin
    # bridges and shallow overhangs are prone to peel-force failure and
    # cure-shrinkage warping, not drooping.
    "sla": ProcessDfmDefaults(
        min_wall_thickness_mm=0.5, max_overhang_angle_deg=30.0,
        max_bridge_span_mm=15.0, warp_safe_area_mm2=4000.0,
    ),
    "dlp": ProcessDfmDefaults(  # same vat-photopolymerization family as SLA, same numbers
        min_wall_thickness_mm=0.5, max_overhang_angle_deg=30.0,
        max_bridge_span_mm=15.0, warp_safe_area_mm2=4000.0,
    ),
    # Powder-bed fusion (SLS nylon powder). Minimum wall driven by powder
    # grain size/laser spot rather than a nozzle -- thinner than FDM's
    # generic default, coarser than SLA's light-cured resolution.
    # Overhang/bridge/warp intentionally left at the FDM/global numbers --
    # see the class docstring above for why (Phase 1.5, not this phase).
    "sls": ProcessDfmDefaults(
        min_wall_thickness_mm=0.7, max_overhang_angle_deg=DEFAULT_MAX_OVERHANG_ANGLE_DEG,
        max_bridge_span_mm=DEFAULT_MAX_BRIDGE_SPAN_MM, warp_safe_area_mm2=DEFAULT_WARP_SAFE_AREA_MM2,
    ),
    # Powder-bed fusion (MJF, fusing agent + heat rather than a laser) --
    # same support-free characteristics and minimum-wall order of
    # magnitude as SLS; same Phase-1.5 placeholder reasoning for the rest.
    "mjf": ProcessDfmDefaults(
        min_wall_thickness_mm=0.7, max_overhang_angle_deg=DEFAULT_MAX_OVERHANG_ANGLE_DEG,
        max_bridge_span_mm=DEFAULT_MAX_BRIDGE_SPAN_MM, warp_safe_area_mm2=DEFAULT_WARP_SAFE_AREA_MM2,
    ),
}


def normalize_key(material_key: str) -> str:
    return material_key.strip().lower().replace(" ", "-")


def _resolve_process_defaults(process_family: Optional[str]) -> ProcessDfmDefaults:
    if not process_family:
        return PROCESS_DEFAULT_THRESHOLDS[DEFAULT_PROCESS_FAMILY]
    return PROCESS_DEFAULT_THRESHOLDS.get(normalize_key(process_family), PROCESS_DEFAULT_THRESHOLDS[DEFAULT_PROCESS_FAMILY])


def resolve_thresholds(
    material_key: Optional[str],
    explicit_thin_wall_limit_mm: Optional[float],
    explicit_overhang_threshold_deg: Optional[float],
    process_family: Optional[str] = None,
) -> tuple[float, float]:
    """
    Precedence: explicit param (caller knows exactly what they want) -> the
    material's own thresholds (if materialKey is recognized) -> the declared
    process_family's own defaults -> the global default (which IS what
    process_family="fdm"/omitted resolves to, so a caller that never heard
    of process_family gets byte-identical behavior to before it existed).
    Returns (thin_wall_limit_mm, overhang_threshold_deg).
    """
    material = MATERIAL_THRESHOLDS.get(normalize_key(material_key)) if material_key else None
    process_defaults = _resolve_process_defaults(process_family)

    thin_wall_limit_mm = (
        explicit_thin_wall_limit_mm
        if explicit_thin_wall_limit_mm is not None
        else (material.min_wall_thickness_mm if material else process_defaults.min_wall_thickness_mm)
    )
    overhang_threshold_deg = (
        explicit_overhang_threshold_deg
        if explicit_overhang_threshold_deg is not None
        else (material.max_overhang_angle_deg if material else process_defaults.max_overhang_angle_deg)
    )
    return thin_wall_limit_mm, overhang_threshold_deg


def resolve_support_thresholds(
    material_key: Optional[str],
    explicit_max_bridge_span_mm: Optional[float] = None,
    explicit_warp_safe_area_mm2: Optional[float] = None,
    process_family: Optional[str] = None,
) -> tuple[float, float]:
    """Same explicit-wins-over-material-wins-over-process-wins-over-global
    precedence as resolve_thresholds(), for the two support-risk thresholds
    (O3 bridge span, S3 warping area). Kept as a separate function rather
    than folding into resolve_thresholds() so existing callers of that
    function are unaffected."""
    material = MATERIAL_THRESHOLDS.get(normalize_key(material_key)) if material_key else None
    process_defaults = _resolve_process_defaults(process_family)

    max_bridge_span_mm = (
        explicit_max_bridge_span_mm
        if explicit_max_bridge_span_mm is not None
        else (material.max_bridge_span_mm if material else process_defaults.max_bridge_span_mm)
    )
    warp_safe_area_mm2 = (
        explicit_warp_safe_area_mm2
        if explicit_warp_safe_area_mm2 is not None
        else (material.warp_safe_area_mm2 if material else process_defaults.warp_safe_area_mm2)
    )
    return max_bridge_span_mm, warp_safe_area_mm2
