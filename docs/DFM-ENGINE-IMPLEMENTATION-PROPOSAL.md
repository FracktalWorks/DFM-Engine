# DFM Engine — Implementation Proposal

**Status:** Proposal for engineering review  
**Target repository:** `FracktalWorks/DFM-Engine`  
**Target base:** `main`  
**Scope:** Incremental evolution of the existing DFM service; this document does not claim that proposed changes have been implemented or physically validated.

## 1. Executive proposal

Evolve DFM Engine from a deterministic geometry-checking service into a **process-aware, evidence-backed manufacturing decision service** without replacing the current FastAPI/Trimesh foundation.

The existing engine already provides substantial value: mesh integrity, overhang, wall-thickness, cavity/accessibility, bridge-span, trapped-overhang, warping, sharp-corner and build-volume checks; material-resolved thresholds; geometry-only orientation candidates; a weighted report; upload limits; and an in-process analysis cache. The next increment should improve the reliability and explainability of those decisions before introducing ML or an LLM.

**Recommended sequence**

1. Establish a measurable baseline and preserve current API behaviour.
2. Improve geometric measurement confidence and explicitly expose uncertainty.
3. Introduce versioned machine/process profiles and threshold provenance.
4. Add an optional, isolated slicer-evidence adapter for qualified internal workflows.
5. Capture build outcomes and metrology as structured feedback.
6. Calibrate predictive models only after sufficient labelled data exists.
7. Add natural-language explanations only as a presentation layer over validated findings.

This is a staged proposal. It is not a request to merge a large rewrite or to make the public anonymous endpoint call a slicer.

## 2. Current architecture and constraints

The implementation reference is the repository's living technical guide, [HOW_IT_WORKS.md](../HOW_IT_WORKS.md), together with the source modules linked below.

| Area | Current behaviour | Engineering implication |
|---|---|---|
| API | Synchronous FastAPI `POST /analyze`; one report per request | Preserve the existing endpoint and response contract while introducing a separately versioned contract only when needed. |
| Geometry | Trimesh + NumPy; mesh loaded once and passed to independent checks | Keep deterministic geometry checks as the authority for measured geometry. |
| Wall thickness | Seeded surface sampling (currently 1,000 samples) and inward ray intersections | Deterministic, but finite sampling can miss small/localised thin regions. Add adaptive coverage and confidence metadata behind a compatibility boundary. |
| Overhang | Face-normal angle, build-plate exclusion, area weighting | Keep existing semantics; test against orientation-specific and tessellation-specific fixtures. |
| Bridge span | Connected near-horizontal regions; XY bounding-box diagonal | Documented proxy can overestimate the unsupported gap. Do not silently reinterpret it as true anchor-to-anchor span. |
| Orientation | Geometry-only candidate search; ray-cast support-volume proxy; cached ray mesh | Retain isolation from external services. Benchmark candidate pruning and preserve the current result as a baseline. |
| Scoring | Weighted 0–100 heuristic | Explicitly label as a heuristic index, not probability of successful manufacture. Do not train against the aggregate score as if it were ground truth. |
| Cache | In-process SHA-256 keyed cache with TTL/cap and coalesced computation | Keep as a best-effort optimisation; cache keys must include every input that can change a result. |
| Runtime | Upload/triangle limits and Cloud Run deployment | Any expensive operation must have bounded input, time, memory and concurrency. |

### 2.1 Known limitations to address

- Surface sampling is not a proof of minimum wall thickness. A finite sample set may miss a narrow local feature.
- Bridge span currently measures the footprint diagonal of a qualifying connected region, not necessarily the unsupported gap between supported anchors.
- Geometry-only orientation is a candidate-ranking heuristic; it is not a validated prediction of print success or slicer support volume.
- Material thresholds are only as defensible as their source, material grade, machine, process, nozzle/layer settings and validation context.
- A single composite score can hide trade-offs. Consumers need the individual findings, measurements, limitations and provenance.
- The current report should not imply that a warning is a guaranteed defect or that a pass is a guarantee of successful printing.

## 3. Product and engineering goals

### Goals

- Make every actionable finding traceable to a rule version, measured value, threshold, units, method and applicable process profile.
- Distinguish `PASS`, `FAIL`, `WARNING`, `NOT_EVALUATED` and `INDETERMINATE`.
- Improve local geometric coverage without unbounded compute.
- Make process assumptions explicit: printer/build envelope, process, material grade, nozzle, layer height and relevant settings.
- Preserve deterministic reproducibility for the same mesh, engine version and complete context.
- Capture actual manufacturing outcomes so future thresholds and models can be calibrated from evidence.
- Keep public analysis safe and resource-bounded.

### Non-goals for the first increment

- No greenfield rewrite or replacement of Trimesh.
- No immediate ML-based pass/fail authority.
- No LLM-generated geometry measurements or thresholds.
- No mandatory external slicer invocation from the public endpoint.
- No claim of universal manufacturability from a geometry-only score.
- No transfer of metal PBF or SLA-specific limits into material-extrusion/FDM profiles.

## 4. Proposed target architecture

```text
Client / fracktal-ops
        |
        v
Existing FastAPI API (/analyze remains compatible)
        |
        +--> Input validation + file/resource limits
        |
        +--> Context resolver (process + machine + material profile)
        |
        +--> Geometry core (deterministic checks)
        |       +--> mesh integrity
        |       +--> wall thickness + coverage
        |       +--> overhang / support / bridge
        |       +--> cavity / accessibility
        |       +--> build volume / orientation
        |
        +--> Optional slicer adapter (internal/qualified workflow only)
        |
        +--> Finding normalizer + provenance
        |
        +--> Existing heuristic score (clearly labelled)
        |
        +--> Report/API response
                    |
                    +--> Outcome event store (later phase)
                    +--> Offline calibration pipeline (later phase)
```

**Boundary rule:** geometry checks return measurements and evidence. Policy/profile resolution supplies context and thresholds. Scoring consumes findings but must not mutate them. Slicer evidence is additional evidence, not a hidden replacement for geometry checks.

## 5. Workstream A — Findings, provenance and API evolution

### A1. Normalised finding model

Introduce a new internal finding representation and map it to the current response during migration.

Suggested fields:

| Field | Type / meaning |
|---|---|
| `rule_id` | Stable identifier, e.g. `FDM.WALL.MIN_THICKNESS` |
| `rule_version` | Semantic rule version |
| `status` | PASS / FAIL / WARNING / NOT_EVALUATED / INDETERMINATE |
| `severity` | INFO / LOW / MEDIUM / HIGH / CRITICAL |
| `measured_value` | Numeric or structured measurement |
| `unit` | Explicit unit, e.g. mm, mm², degree, % |
| `threshold` | Applied threshold and comparator |
| `method` | Algorithm identifier and parameters |
| `coverage` | Samples attempted/valid, regions evaluated, or applicable faces |
| `locations` | Bounded mesh coordinates and/or face indices |
| `profile_id` | Immutable process-profile version |
| `source_ref` | Reference to threshold source or validation record |
| `limitations` | Known caveat for interpreting this finding |

A finding must not be marked PASS merely because a check was skipped. Use NOT_EVALUATED or INDETERMINATE where inputs or coverage are insufficient.

### A2. Versioned endpoint

Keep `POST /analyze` unchanged for existing consumers. Add a versioned endpoint (proposed: `POST /v2/analyze`) only after an API contract test and consumer review.

Example request (illustrative):

```json
{
  "process": "FDM",
  "machine_profile_id": "machine-profile-version-id",
  "material_profile_id": "material-profile-version-id",
  "part_context": {
    "functional_requirements": ["dimensional_fit"],
    "critical_features": []
  },
  "analysis_options": {
    "orientation_candidates": true,
    "slicer_evidence": false
  }
}
```

Example response envelope (illustrative; exact Pydantic names to be agreed):

```json
{
  "schema_version": "2.0",
  "analysis_id": "uuid",
  "engine_version": "git-sha-or-release",
  "mesh_sha256": "hex",
  "context_snapshot": {},
  "score": {
    "value": 82,
    "kind": "heuristic_index",
    "calibrated_probability": false
  },
  "findings": [],
  "recommendations": [],
  "unknowns": [],
  "provenance": {}
}
```

Do not expose a fabricated `calibrated_probability`. The field above explicitly says false to prevent consumers from interpreting the existing score probabilistically.

### A3. Compatibility

- Preserve existing field names and meanings in `/analyze`.
- Add contract tests using representative historical requests and responses.
- Keep the new response behind a versioned route or explicit opt-in.
- Record schema version, engine release/commit and threshold-profile version in every analysis.
- Avoid changing scoring weights and measurement semantics in the same release as schema migration.

## 6. Workstream B — Geometry measurement quality

### B1. Adaptive wall-thickness sampling

**Current baseline:** seeded surface sampling followed by inward ray casting.

**Proposal:**
1. Retain the current deterministic 1,000-sample path as baseline mode.
2. Add a deterministic adaptive mode that prioritises high-curvature regions, thin-feature candidates and regions with high local sampling variance.
3. Use a fixed seed derived from mesh hash + algorithm version, not runtime randomness.
4. Stop at a configurable maximum ray budget and wall-clock budget.
5. Report attempted samples, valid intersections, invalid/ambiguous rays, spatial coverage and convergence delta.
6. Return INDETERMINATE if coverage is insufficient to support a confident pass.
7. Preserve the minimum measured thickness as an observed minimum, not a mathematical global minimum.

**Efficiency:** use a reusable ray acceleration structure, batch ray queries, vectorised masks and early termination when the budget is exhausted. Profile first; do not increase sample count globally without a latency/memory benchmark.

**Acceptance criteria:**
- Same input + same engine/profile yields repeatable output.
- Adaptive mode detects seeded synthetic thin-wall defects missed by baseline sampling.
- False-positive rate is measured on nominal fixtures.
- p50/p95 latency and peak memory are recorded for mesh-size buckets.
- A hard ray budget and timeout are enforced.

### B2. Bridge-span correction path

The existing region XY diagonal is a conservative geometric proxy, not a true unsupported span. Implement a staged path:

1. Rename/document the current measurement as `region_footprint_diagonal_mm` in the new finding schema.
2. Add a candidate support-anchor analysis using local contact/proximity geometry.
3. Estimate unsupported gaps only where anchor regions can be identified robustly.
4. If anchor inference is ambiguous, retain the proxy and mark the true span INDETERMINATE.
5. Compare both measurements on a labelled fixture corpus before changing score behaviour.

Do not present a guessed anchor gap as exact. A later implementation may use voxel/contact analysis or mesh proximity, but should justify resolution and cost with benchmark data.

### B3. Orientation search

Keep geometry-only orientation as the first-stage candidate generator. Improve it with:

- Pareto output for support proxy, height, footprint and overhang rather than only one opaque weighted winner.
- Candidate deduplication by canonical quaternion/rotation tolerance.
- Early rejection when a candidate violates machine build volume.
- Reuse of immutable mesh acceleration structures where mathematically valid.
- A bounded candidate/ray budget and explicit search completeness metadata.

Do not claim the geometry support-volume proxy equals slicer-generated support volume. Compare rankings against slicer output and physical builds before changing its role.

### B4. Geometry test corpus

Create deterministic fixtures for:
- thin ribs, local wall minima and curved walls;
- bridges with known anchors and false proxy overestimation;
- cavities, drain openings and inaccessible channels;
- non-manifold, degenerate and self-intersecting meshes;
- tessellation density changes that preserve nominal geometry;
- rotated and translated copies of identical parts;
- units/scaling mistakes;
- near-threshold cases.

For every fixture, store expected qualitative outcome and measurement tolerance. Avoid overfitting tests to one tessellation.

## 7. Workstream C — Machine, material and process profiles

Create immutable, versioned profile records. Initial storage may be configuration-backed; a database is not a prerequisite.

### Machine profile

- machine identifier and revision;
- process family;
- build volume and coordinate convention;
- nozzle/toolhead constraints where relevant;
- validated material/process combinations;
- profile source and approver.

### Material profile

- polymer family and commercial grade;
- supplier and material revision/lot where available;
- validated process window;
- minimum wall and bridge guidance with source;
- shrinkage/warpage evidence and test conditions;
- uncertainty/range and source quality.

### Process profile

- nozzle diameter;
- layer height;
- line width;
- orientation/build direction;
- temperatures, speed and cooling where relevant;
- infill/perimeter assumptions;
- slicer name/version and settings hash, if used.

**Resolution precedence:** explicit approved profile > validated material/process record > conservative documented default. Every fallback must be visible in the response. Do not silently substitute a generic PLA threshold for an unknown grade or machine.

### Profile governance

- immutable profile versions;
- effective date and supersession link;
- source URL/document and page/section;
- test method, specimen geometry, sample count and observed range;
- approver and review date;
- no production threshold update without review and regression tests.

## 8. Workstream D — Slicer evidence adapter

Slicer integration should be optional and isolated. The current public API deliberately avoids external slicer calls; preserve that property.

**Proposed adapter contract:**

```python
class SlicerAdapter(Protocol):
    def analyze(self, mesh_path: str, profile: ProcessProfile) -> SlicerEvidence:
        ...
```

Evidence may include estimated build time, material usage, generated support volume, toolpath-derived bridge/support regions and slicer warnings, subject to the selected slicer's actual capabilities.

**Execution controls:**
- internal/authorised callers only in the first release;
- separate worker/process or service boundary;
- no arbitrary command arguments from clients;
- pinned slicer binary/container digest and settings profile;
- CPU, memory, wall-time, output-size and concurrency caps;
- temporary-directory isolation and cleanup;
- structured timeout/crash/unsupported-profile errors;
- no shell interpolation of user-controlled strings;
- cache key includes mesh hash + slicer version + profile/settings hash.

**Acceptance criteria:** deterministic adapter contract tests, reproducibility checks for pinned slicer builds, load tests, failure isolation and explicit NOT_EVALUATED when the adapter is unavailable. Never convert slicer failure into a PASS.

## 9. Workstream E — Task-aware material screening

Material recommendations must begin with the part's requirements, not a generic material ranking.

Proposed two-stage decision:
1. **Hard constraints:** process compatibility, machine compatibility, temperature exposure, chemical exposure, required strength/stiffness, dimensional constraints, regulatory/customer constraints.
2. **Trade-off ranking:** printability evidence, mechanical properties, cost, availability, post-processing and sustainability.

For every criterion, show whether it is measured, sourced from a datasheet, inferred or unknown. Do not collapse missing values into zero. Keep mechanical properties tied to print orientation, specimen geometry, infill, layer height and test method; bulk datasheet values are not interchangeable with printed-part values.

## 10. Workstream F — Outcome capture and calibration

Add an outcome record only after an analysis is associated with a real build or inspection.

Suggested event:
- analysis ID and mesh hash;
- engine/rule/profile versions;
- machine ID and process settings snapshot;
- material grade and lot;
- chosen orientation and slicer version/settings hash;
- build result and defect taxonomy;
- dimensional/metrology measurements;
- mechanical-test references and test standard;
- operator/inspection provenance and timestamp.

Do not treat a cancelled job, missing inspection or customer silence as a successful print. Missing labels must remain missing.

### Model-readiness gate

Only consider predictive ML when the dataset has sufficient representative, labelled builds and leakage-resistant splits.

- Split by part family/customer/time or other grouping that prevents near-duplicate mesh leakage.
- Compare against transparent rule-based baselines.
- Report precision, recall, F1, PR-AUC/ROC-AUC as appropriate, calibration/Brier score for probability outputs, and confidence intervals.
- Measure performance by material, machine, geometry class and process profile.
- Calibrate probability outputs on held-out data.
- Monitor input and outcome drift; define rollback criteria.
- Keep the deterministic checks visible and preserve human review for high-impact decisions.

## 11. Scoring and recommendation design

Retain the existing weighted score during the first phases. Improve its presentation:

- label it `heuristic_index`;
- expose component scores and their weights;
- list hard blockers separately from advisory findings;
- do not allow a good aggregate score to mask a critical failed constraint;
- show missing/unknown evidence;
- keep recommendation text tied to one or more finding IDs.

Later, recalibrate weights using labelled outcome data. A model must not be promoted solely because it improves aggregate accuracy; evaluate false-safe outcomes and subgroup performance.

## 12. Performance and reliability plan

### Baseline first

Measure current behaviour before optimisation. Benchmark by triangle-count buckets and representative topology classes. Record:
- p50/p95 end-to-end latency;
- per-check CPU time;
- peak resident memory;
- ray count and acceleration-structure build time;
- cache hit/miss latency;
- concurrent request behaviour;
- timeout, failure and OOM rates.

### Candidate efficiencies

- Continue reusing the parsed mesh across checks.
- Preserve the existing SHA-256 cache and coalesced computation; verify all context-sensitive inputs are included in relevant cache keys.
- Reuse ray acceleration structures only where transform invariance is demonstrated and tested.
- Batch ray queries and vectorise per-face/per-sample work.
- Avoid repeated mesh copies and repeated topology derivation.
- Use cheap broad-phase filters before expensive containment/contact tests.
- Bound diagnostic locations and response payload size.
- Use a bounded worker pool for optional slicer work; never run unbounded expensive CPU work on the async event loop.
- Keep hard upload, triangle, time, memory and concurrency ceilings.

Performance changes require correctness equivalence tests and before/after benchmark evidence. An optimisation that changes a finding must be reviewed as an algorithm change, not described as a pure performance improvement.

## 13. Security and operational requirements

- Keep the public endpoint's upload and mesh complexity limits.
- Validate content and parse results; do not trust filename or extension alone.
- Keep internal-key checks fail-closed and avoid exposing storage paths or secrets.
- Enforce request size, rate limits, CPU/memory/time budgets and bounded concurrency.
- Treat uploaded meshes as untrusted inputs; test malformed and adversarial geometry.
- Isolate slicer execution and clean temporary files on success, failure and timeout.
- Emit structured logs with analysis ID, engine version, rule IDs and duration; do not log secrets or raw customer geometry.
- Preserve health checks and deployment through the existing fracktal-ops pin/runbook flow.

## 14. Delivery plan and release gates

| Phase | Deliverable | Exit gate |
|---|---|---|
| P0 — Baseline | Benchmark harness, compatibility fixtures, rule inventory | Existing test suite and API contract baseline recorded |
| P1 — Evidence model | Normalised findings, provenance, explicit unknown states | Old endpoint remains compatible; new schema tests pass |
| P2 — Geometry quality | Adaptive wall sampling, bridge-span semantics, orientation Pareto evidence | Synthetic + representative corpus results and performance budget reviewed |
| P3 — Profiles | Versioned machine/material/process profile resolution | Every applied threshold has source/version/fallback trace |
| P4 — Slicer | Isolated adapter and pinned execution environment | Failure isolation, resource caps and reproducibility pass |
| P5 — Outcomes | Build/inspection event capture | Required label completeness and governance established |
| P6 — Calibration | Offline baseline/model evaluation | Held-out, leakage-resistant metrics and calibration reviewed |
| P7 — Explanation | Finding-grounded explanation layer | No unsupported claims; explanation references finding IDs |

**Release policy:** dark launch → shadow comparison → opt-in internal beta → qualified profile rollout. Do not automatically promote a new threshold or model to production based only on offline synthetic fixtures.

## 15. Proposed implementation breakdown

| ID | Work item | Primary output | Dependency |
|---|---|---|---|
| DFM-001 | Baseline performance + response snapshots | Benchmark and compatibility report | None |
| DFM-002 | Finding/provenance Pydantic models | Internal schema + mapping | DFM-001 |
| DFM-003 | Rule IDs and threshold source registry | Rule catalogue | DFM-002 |
| DFM-004 | Adaptive wall sampling prototype | New optional algorithm mode | DFM-001 |
| DFM-005 | Bridge-span evidence semantics | Proxy + confidence/unknown handling | DFM-001 |
| DFM-006 | Orientation Pareto and candidate budgets | Multi-objective result | DFM-001 |
| DFM-007 | Profile schema and resolver | Immutable profile resolution | DFM-002 |
| DFM-008 | Versioned API contract | `/v2/analyze` + tests | DFM-002, DFM-007 |
| DFM-009 | Slicer adapter spike | Isolated adapter prototype | DFM-001, DFM-007 |
| DFM-010 | Outcome event schema | Build/inspection event | DFM-008 |
| DFM-011 | Offline calibration pipeline | Evaluation report | DFM-010 |
| DFM-012 | Grounded explanation layer | Finding-linked explanation | DFM-008 |

## 16. Test and validation matrix

| Layer | Required tests |
|---|---|
| Unit | Boundary values, units, numerical stability, deterministic sampling, malformed meshes |
| Geometry regression | Synthetic primitives, localised defects, tessellation variants, transformed copies |
| Property-based | Rotation/translation invariance where expected; monotonicity around thresholds |
| API contract | Legacy request/response compatibility; v2 schema validation; explicit status semantics |
| Profile | Precedence, unknown grade, expired profile, immutable version, provenance completeness |
| Slicer | Timeout, crash, malformed output, unsupported profile, concurrency cap, reproducibility |
| Performance | p50/p95, memory, ray budget, cache hit/miss, concurrent requests |
| Security | Oversized uploads, adversarial topology, path/key validation, temp cleanup |
| Physical validation | Printed coupons/parts, measured dimensions, defect labels, repeat builds and documented process settings |

**Important:** a passing unit test is not physical validation. Physical validation requires controlled builds, documented machine/material/process settings and measured outcomes.

## 17. Open decisions for review

1. Which machine models and material grades are in the first qualified profile matrix?
2. Should profiles initially be versioned YAML/configuration or persisted records?
3. Which slicer is the approved source of toolpath evidence, and what is its licensing/deployment model?
4. Which geometry corpus can be shared internally and used for regression?
5. What physical coupon plan and metrology method will establish wall/bridge/warping thresholds?
6. Which team owns approval of threshold changes and profile release?
7. What data retention and access policy applies to customer meshes and build outcomes?
8. Which consumers need the v2 API first, and what migration window is acceptable?

## 18. Research and technical references

The sources below inform design principles and validation methodology. They do **not** supply universal numeric thresholds for every machine/material combination.

### Standards and design guidance

1. **ISO/ASTM 52910:2018**, *Additive manufacturing — Design — Requirements, guidelines and recommendations*. General AM design guidance; use the relevant process-specific material rather than treating it as a universal threshold table. [ISO catalogue](https://www.iso.org/standard/67289.html).
2. **ISO/ASTM 52900:2021**, *Additive manufacturing — General principles — Fundamentals and vocabulary*. Terminology and process classification. [ISO catalogue](https://www.iso.org/standard/74514.html).
3. **ISO/ASTM 52911-2:2019**, *Additive manufacturing — Design — Part 2: Laser-based powder bed fusion of polymers*. Relevant only to polymer PBF design considerations; do not directly apply its process guidance to FDM/material extrusion. [ISO catalogue](https://www.iso.org/standard/729ರ್ಜ.html).

### Peer-reviewed research

4. Shen et al. (2020), **“Building Orientation Determination Based on Multi-Objective Optimization for Additive Manufacturing.”** *3D Printing and Additive Manufacturing*. DOI: [10.1089/3dp.2019.0106](https://doi.org/10.1089/3dp.2019.0106). Supports treating orientation as a multi-objective decision rather than a single opaque score.
5. Langelaar (2018), **“Combined optimization of part topology, support structure layout and build orientation for additive manufacturing.”** *Structural and Multidisciplinary Optimization*. DOI: [10.1007/s00158-017-1877-z](https://doi.org/10.1007/s00158-017-1877-z). Supports coupled consideration of orientation and support.
6. Somireddy & Czekanski (2020), **“Anisotropic material behavior of 3D printed composite structures — Material extrusion additive manufacturing.”** *Materials & Design*. DOI: [10.1016/j.matdes.2020.108953](https://doi.org/10.1016/j.matdes.2020.108953). Supports recording orientation/process context when interpreting mechanical properties.
7. Bouzaglou, Golan & Lachman (2023), **“Process Design and Parameters Interaction in Material Extrusion 3D Printing: A Review.”** *Polymers*. DOI: [10.3390/polym15102280](https://doi.org/10.3390/polym15102280). Supports process-parameter-aware material-extrusion evaluation.
8. Doshi et al. (2022), **“Printing parameters and materials affecting mechanical properties of FDM-3D printed Parts.”** *Materials Today: Proceedings*. DOI: [10.1016/j.matpr.2021.10.003](https://doi.org/10.1016/j.matpr.2021.10.003). Background for material/process-dependent mechanical-property evaluation.

### Implementation and validation resources

9. [Trimesh documentation](https://trimesh.org/) — mesh processing, sampling, ray queries and geometry utilities. Pin and test the actual dependency version used by the service.
10. [FastAPI documentation](https://fastapi.tiangolo.com/) — request validation, dependency boundaries and API schema generation.
11. [Pydantic documentation](https://docs.pydantic.dev/) — typed request/response models and schema validation.
12. [Google Cloud Run container contract](https://cloud.google.com/run/docs/container-contract) — runtime constraints and operational behaviour relevant to bounded execution.
13. [ASTM D638](https://www.astm.org/d0638-22.html) and [ASTM D790](https://www.astm.org/d0790-17.html) — potential tensile/flexural test-method references. Confirm current editions, specimen suitability and applicability before adopting in a validation protocol.

## 19. Repository implementation references

The following current source files are the starting points for the work items. Review against the target branch before implementation; links point to the repository's `main` branch and should be pinned to the reviewed commit in implementation PRs.

- [README.md](../README.md) — service purpose, run/test/deploy and consumer boundaries.
- [HOW_IT_WORKS.md](../HOW_IT_WORKS.md) — detailed current request lifecycle, check algorithms, cache and known limitations.
- [main.py](../main.py) — API lifecycle, upload handling and orchestration.
- [models.py](../models.py) — response/result Pydantic models.
- [scoring.py](../scoring.py) — current weighted score and verdict construction.
- [material_thresholds.py](../material_thresholds.py) — threshold resolution.
- [checks/wall_thickness.py](../checks/wall_thickness.py) — deterministic sampling and ray-based wall measurement.
- [checks/overhang.py](../checks/overhang.py) — face-normal and area-weighted overhang calculation.
- [checks/support_risk.py](../checks/support_risk.py) — bridge-span and trapped-overhang checks.
- [checks/orientation.py](../checks/orientation.py) — candidate generation and geometry-only orientation scoring.
- [analysis_cache.py](../analysis_cache.py) — in-process cache and coalesced computation.
- [test_dfm.py](../test_dfm.py) — existing unit/regression test suite.

## 20. Definition of done for the proposal phase

This proposal is ready to move into implementation planning when reviewers agree on:
- first machine/material/process profile matrix;
- finding schema and compatibility strategy;
- baseline benchmark corpus and performance budget;
- wall-thickness and bridge-span acceptance methodology;
- slicer adapter boundary and security model;
- outcome data ownership and physical-validation plan;
- release gates and named owners.

**No production algorithm, threshold, score weight or API behaviour should change merely by merging this proposal document.** Each implementation workstream should land in a separately reviewable PR with tests, benchmark evidence and explicit migration notes.
