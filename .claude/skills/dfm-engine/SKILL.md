---
name: dfm-engine
description: Reference knowledge for this repo (the DFM Checker — mesh integrity, overhang, wall thickness, cavity, support-risk, warping, sharp-corner checks, composite scoring, auto-orient, material thresholds, analysis caching). Load before reading, editing, or answering questions about DFM scoring/severity, printability checks, or the public /dfm-check tool. Also load when asked how DFM correlates with fracktal-ops pricing.
---

# DFM Engine — reference skill

This repo was extracted from the `fracktal-ops` monorepo (`apps/dfm`) on
2026-07-29 via `git subtree split` — commit history from the original
monorepo is preserved. The two services were already decoupled at the code
level before the split (HTTP + JSON wire shape only, no shared imports), so
this was a repo-boundary/deployment change, not a re-architecture.

This packages what's been learned about this engine across a multi-round
hardening pass (2026-07-25 to 2026-07-27, while still in `fracktal-ops`) so
it doesn't have to be rediscovered from scratch. **Deep technical detail
lives in `HOW_IT_WORKS.md` — read that file directly for exact algorithms,
parameters, and code-level reasoning.** This skill is the fast-recall layer:
what's true, what's fixed, what's still open, and where to look.

For how `fracktal-ops` (the consumer) integrates with this service —
the adapter that reshapes responses into its legacy shape, the internal-key
rate-limit exemption, env vars — see `fracktal-ops`'s own `docs/DFM.md` and
its slimmed `dfm-engine` skill. That's a different concern from this file,
which is about the engine's own internals.

## What this service actually is

Standalone FastAPI service (`main.py`, port 8006). One STL in, one
`DFMReport` out: a 0–100 score, per-check pass/warn/fail verdicts, plain-
English recommendations, optional auto-orient suggestion. No DB, no auth —
serves both the public anonymous `/dfm-check` tool AND, via a
`fracktal-ops` backend proxy, the real customer/internal quoting flow.

Core libs: `trimesh` (all geometry — parsing, ray casting, face adjacency,
mesh splitting), `numpy` (vectorized per-face math, never a Python loop per
face), `rtree`/`embreex` (ray-intersection performance), `networkx`
(required transitively by `trimesh.fill_holes()` for cavity detection —
was missing once and silently broke `check_cavities`), `pydantic` (every
check result is a typed model; the schema IS the contract with both
`fracktal-ops` frontends).

## Scoring model — the one thing to get right before touching severity

NOT flat per-check deductions. 4 weighted categories, each check
contributes a 0–1 severity fraction, summed and **capped at 1.0** before
weighting:

```
score = 100 − Σ min(1.0, category_severity) × category_weight
Structural (40): Mesh Integrity, Trapped Cavities
Support Risk (30): Overhang, Trapped Overhang, Bridge Span, Cavity Access
Dimensional (20): Wall Thickness, Build Volume
Advisory (10): Sharp Corners, Warping Risk
```

**Severity must be proportional to real extent, never a flat/raw-count
formula.** This was the exact bug pattern found and fixed twice during the
hardening pass: Mesh Integrity used to be a flat `+= 1.0` for any
non-manifold mesh regardless of scale; Trapped Overhang/Bridge Span/Cavity
Access used raw-count formulas that saturated their entire category budget
at ~4 items regardless of whether the mesh had 100 faces or 100,000. If
you're adding or editing a severity formula, ask: **does this scale with
the size of the mesh/defect, or does a fixed small count always max it
out?** If the latter, that's the bug class to avoid — express severity as a
ratio (defect count / some meaningful total: `triangle_count`,
`overhang.overhang_face_count`, etc.), not an absolute count.

Read the actual current formulas in `scoring.py` before changing anything
— don't assume a check's severity is still raw-count-based just because it
was once; verify against the file.

## Score attribution gotcha (a real user confusion, twice)

**The verdict label (warn/fail) does not indicate the point cost.** A "1
degenerate triangle" Mesh Integrity warning can cost ~0.004 points post-fix
while a "1412 trapped overhang faces" Support Risk fail eats the full 30.
When a score looks wrong, compute which CATEGORY lost budget, not which
check has the scariest-looking text.

## Known-fixed bug classes (won't recur, but know the shape)

- **Capped-list-vs-true-count**: every check with a marker list (cavities,
  trapped overhangs, sharp corners, narrow openings, bridges) caps the
  *returned* list at ~20 for payload size, but severity/scoring/recommendation
  text must use the TRUE total count field, never `len(list)`. If a report
  ever shows a suspiciously round "20", check this.
- **Non-watertight `.volume` is garbage** (trimesh's own docs say so) —
  `check_cavities` requires BOTH sides of a containment pair to be
  watertight plus a 1mm³ floor, or a badly non-manifold mesh split into
  hundreds of fragments produces false "0mm³ trapped cavity" results.
- **Geometrically-blocked ≠ genuinely unsupportable**: `check_trapped_overhang`
  requires a minimum 3mm vertical gap (`min_gap_mm`) before counting a
  blocked downward ray as a real trap — any small hole's top-inner surface
  ray-casts onto the opposite side of the same hole a few mm below, which
  is normal self-bridging, not a defect.
- **Overhang% alone can't detect an unstable pose**: `auto_orient` excludes
  any candidate below a 2% `base_contact_ratio` (footprint vs. that pose's
  OWN bounding-box shadow, not total surface area) from ever being
  recommended — a part tipped up and balanced on one corner reads as ~0%
  overhang (near-vertical surfaces have almost no downward-facing area) but
  physically can't stand like that.
- **Rotation composition convention**: `orientation.py`'s `_rotation_matrix`
  composes `Rz · Ry · Rx` — every `fracktal-ops` frontend consumer
  (`ModelViewer.tsx`, `ModelThumbnail.tsx`) must apply rotations with
  Three.js Euler order `'ZYX'`, NOT the default `'XYZ'`, or multi-axis
  rotations render a genuinely different (wrong) pose.

## Material-aware thresholds

`material_thresholds.py` — self-contained lookup, deliberately NOT backed
by a database (this service stays DB-less by design). Precedence: explicit
param > resolved material > global default (2.0mm wall / 45° overhang).
**The score legitimately changes per selected material** — this is
intentional, not a bug (e.g. PLA min wall 0.8mm vs. "Generic" profile's
conservative 2.0mm). Only the public `/dfm-check` tool (`fracktal-ops`'s
`DfmCheckPage.tsx`) currently wires `materialKey` through; `fracktal-ops`'s
`InlinePartCard.tsx` (customer portal) does not yet (open item, tracked in
`fracktal-ops`'s `CLAUDE.md` #22).

## Analysis cache (`analysis_cache.py`)

Toggling materials on an already-uploaded file used to re-run the ENTIRE
analysis, including auto-orient's candidate search (the expensive part,
even though it's geometry-only/no slicer calls). Fixed with an in-memory,
SHA-256-keyed, TTL(15min)+size(50 entries)-bounded cache: on a hit, reuse
the parsed mesh + mesh integrity/cavity/sharp-corners/auto-orient, only
recompute the threshold-dependent checks (overhang, wall thickness, support
risk, warping). Deliberately in-process, not Redis — soft/best-effort,
matches the service's stateless-by-design posture.

## Testing guidance

- Synthetic primitives (boxes, spheres) pass almost everything by
  construction — they miss the bug classes above entirely. Test against
  real, messy STLs: scanned/organic meshes, small hardware (rings, washers)
  where absolute-mm thresholds interact oddly with small parts, anything
  with visible holes/overlapping shells.
- Confirm auto-orient's recommendation visually rests flat, not
  balanced on a point/edge/corner.
- Confirm material toggling changes the score when it should, and is fast
  on the 2nd+ toggle for the same file (cache hit).
- `uv run python -m unittest test_dfm.py` — 58 tests as of the last
  hardening pass, each fix has a permanent regression test reproducing the
  exact reported bug shape.

## Status / what's next

The hardening pass (2026-07-25 to 2026-07-27) is complete and paused, not
abandoned. Open items inherited from `fracktal-ops`'s old backlog, now
tracked here: FDM-only (no SLS/SLA/MJF/Vacuum Casting-specific
manufacturability checks yet — different processes have different
wall-thickness/clearance constraints), per-process DFM rules. Anything
about wiring this engine into `fracktal-ops`'s pricing/quoting flow is
tracked in that repo instead, not here.
