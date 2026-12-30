"""
DFM Checker — Unit Tests
==========================
Synthetic trimesh primitives with known expected verdicts, same style as
apps/dfm/test_dfm.py.
"""

import unittest
import tempfile
import os
import math
import time
import asyncio
import io
import hashlib
import json

import numpy as np
import trimesh

from checks.mesh_integrity import check_mesh_integrity
from checks.overhang import analyze_overhangs
from checks.wall_thickness import check_thin_walls
from checks.cavity import check_cavities, check_cavity_access
from checks.sharp_corners import check_sharp_corners
from checks.support_risk import check_bridge_span, check_trapped_overhang, check_support_risk
from checks.warping import check_warping_risk
from checks.build_volume import check_build_volume
from checks.orientation import auto_orient
from scoring import build_report_summary
from material_thresholds import (
    resolve_thresholds, resolve_support_thresholds,
    DEFAULT_MIN_WALL_THICKNESS_MM, DEFAULT_MAX_OVERHANG_ANGLE_DEG,
    DEFAULT_MAX_BRIDGE_SPAN_MM, DEFAULT_WARP_SAFE_AREA_MM2,
)
import analysis_cache
import storage_source
import main
from starlette.datastructures import UploadFile
from models import MeshIntegrityResult, OverhangResult, ThinWallResult, CavityResult, SupportRiskResult, WarpingRiskResult, SharpCornerResult, TrappedOverhang, TrappedCavity


def _write_stl(mesh: trimesh.Trimesh) -> str:
    fd, path = tempfile.mkstemp(suffix=".stl")
    os.close(fd)
    mesh.export(path, file_type="stl")
    return path


class TestMeshIntegrity(unittest.TestCase):
    def test_valid_box_is_manifold(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        path = _write_stl(mesh)
        try:
            result, loaded = check_mesh_integrity(path)
            self.assertTrue(result.is_valid_format)
            self.assertTrue(result.is_watertight)
            self.assertTrue(result.is_manifold)
            self.assertIsNotNone(loaded)
            self.assertIsNone(result.unit_scale_warning)
        finally:
            os.remove(path)

    def test_oversized_part_gets_unit_scale_warning(self):
        """A 20mm cube mistakenly exported as if 1 unit = 1 meter (so it
        becomes a 20,000mm cube) should trigger the units nudge."""
        mesh = trimesh.creation.box(extents=[20000, 20000, 20000])
        path = _write_stl(mesh)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertIsNotNone(result.unit_scale_warning)
            self.assertIn("large", result.unit_scale_warning.lower())
        finally:
            os.remove(path)

    def test_undersized_part_gets_unit_scale_warning(self):
        """A part under 0.5mm on its largest side is more likely an inches-
        as-mm mistake than a genuinely microscopic real part."""
        mesh = trimesh.creation.box(extents=[0.2, 0.2, 0.2])
        path = _write_stl(mesh)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertIsNotNone(result.unit_scale_warning)
            self.assertIn("small", result.unit_scale_warning.lower())
        finally:
            os.remove(path)

    def test_normal_sized_part_has_no_unit_scale_warning(self):
        mesh = trimesh.creation.box(extents=[50, 30, 20])
        path = _write_stl(mesh)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertIsNone(result.unit_scale_warning)
        finally:
            os.remove(path)

    def test_garbage_file_fails_format_check(self):
        fd, path = tempfile.mkstemp(suffix=".stl")
        with os.fdopen(fd, "wb") as f:
            f.write(b"this is not a real stl file at all")
        try:
            result, loaded = check_mesh_integrity(path)
            self.assertFalse(result.is_valid_format)
            self.assertIsNone(loaded)
        finally:
            os.remove(path)

    def test_oversized_mesh_is_rejected_preload(self):
        """One past the hard LOAD ceiling is rejected before trimesh parses it
        (#203: a legal 996k-triangle upload OOM-killed the 4 GiB service).
        Over the per-face budget alone is no longer refused -- see
        TestLargeMeshSimplification."""
        import struct
        from unittest.mock import patch
        raw_count = 1001
        expected_size = 84 + raw_count * 50

        fd, path = tempfile.mkstemp(suffix=".stl")
        with os.fdopen(fd, "wb") as f:
            header = b"\x00" * 80 + struct.pack("<I", raw_count)
            f.write(header)
            f.seek(expected_size - 1)
            f.write(b"\x00")

        try:
            with patch("checks.mesh_integrity.MAX_LOAD_TRIANGLE_COUNT", 1000),                  patch("checks.mesh_integrity.trimesh.load") as load:
                result, loaded = check_mesh_integrity(path)
            load.assert_not_called()
            self.assertFalse(result.is_valid_format)
            self.assertIsNone(loaded)
            self.assertIn(f"{raw_count:,} triangles", result.issues[0])
            self.assertIn("limit", result.issues[0])
        finally:
            os.remove(path)

    def test_load_ceiling_admits_any_legal_upload(self):
        """A 50 MB binary STL (~1M triangles) is loaded and simplified, not refused."""
        from checks.mesh_limits import MAX_LOAD_TRIANGLE_COUNT
        self.assertGreaterEqual(MAX_LOAD_TRIANGLE_COUNT, (50 * 1000 * 1000 - 84) // 50)

    def test_dfm_cap_is_below_what_the_upload_cap_allows(self):
        """The cap must be able to trip on a legal upload: a 50 MB binary STL
        holds ~1M triangles, which OOM'd the service. A cap at or above that
        (e.g. the slicer's 3M) protects nothing."""
        from checks.mesh_limits import MAX_TRIANGLE_COUNT
        max_upload_triangles = (50 * 1000 * 1000 - 84) // 50
        self.assertLess(MAX_TRIANGLE_COUNT, max_upload_triangles // 2)

    def test_open_mesh_is_not_watertight(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        # Remove one face to create an open boundary
        mesh.faces = mesh.faces[:-1]
        mesh.remove_unreferenced_vertices()
        path = _write_stl(mesh)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertFalse(result.is_watertight)
            self.assertFalse(result.is_manifold)
            self.assertGreaterEqual(len(result.hole_locations), 1)
            self.assertEqual(len(result.hole_locations[0]), 3)
            # A simple missing-face hole has zero non-manifold edges -- proves
            # the M2 distinction doesn't over-flag an ordinary hole.
            self.assertEqual(result.non_manifold_edge_count, 0)
        finally:
            os.remove(path)

    def test_non_manifold_edge_is_distinguished_from_a_hole(self):
        """Proof of the M2 fix: three faces sharing one edge (a classic
        non-manifold 'book' shape) must be reported as a non-manifold edge,
        not mislabeled as an open-boundary hole. Real bug: the message used
        to say 'open boundaries (holes)' regardless of which was actually
        wrong."""
        v0, v1 = [0, 0, 0], [0, 0, 10]
        vA, vB, vC = [10, 0, 5], [-10, 0, 5], [0, 10, 5]
        vertices = np.array([v0, v1, vA, vB, vC])
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]])
        mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
        path = _write_stl(mesh)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertGreaterEqual(result.non_manifold_edge_count, 1)
            self.assertTrue(any("non-manifold" in issue for issue in result.issues))
            # All 3 faces share the one non-manifold edge (v0-v1) -- every
            # one of them must be reported, for solid-highlight rendering.
            self.assertEqual(set(result.non_manifold_face_indices), {0, 1, 2})
        finally:
            os.remove(path)

    def test_degenerate_faces_are_located(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        # Append a zero-area (degenerate) triangle by duplicating a vertex
        degenerate_face = np.array([[mesh.vertices[0], mesh.vertices[0], mesh.vertices[1]]])
        mesh = trimesh.Trimesh(
            vertices=np.vstack([mesh.vertices, degenerate_face[0]]),
            faces=np.vstack([mesh.faces, [[len(mesh.vertices), len(mesh.vertices) + 1, len(mesh.vertices) + 2]]]),
            process=False,
        )
        path = _write_stl(mesh)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertGreater(result.degenerate_face_count, 0)
            self.assertGreater(len(result.degenerate_face_locations), 0)
            self.assertEqual(len(result.degenerate_face_locations[0]), 3)
        finally:
            os.remove(path)

    def test_degenerate_face_locations_match_known_injection_points_exactly(self):
        """Proof that degenerate_face_locations reflects real per-face
        geometry, not placeholder data: inject zero-area triangles at three
        deliberately distinct, far-apart, arbitrary coordinates and assert
        the engine reports back exactly those coordinates, and only those."""
        box = trimesh.creation.box(extents=[10, 10, 10])
        known_points = [(100.0, 100.0, 100.0), (200.0, 200.0, 200.0), (300.0, 100.0, 300.0)]
        n0 = len(box.vertices)
        extra_verts = []
        extra_faces = []
        for i, p in enumerate(known_points):
            extra_verts.extend([p, p, p])  # zero-area: same point 3x
            base = n0 + i * 3
            extra_faces.append([base, base + 1, base + 2])
        mesh = trimesh.Trimesh(
            vertices=np.vstack([box.vertices, np.array(extra_verts)]),
            faces=np.vstack([box.faces, np.array(extra_faces)]),
            process=False,
        )
        path = _write_stl(mesh)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertEqual(result.degenerate_face_count, 3)
            reported = {tuple(loc) for loc in result.degenerate_face_locations}
            self.assertEqual(reported, set(known_points))
            # degenerate_face_indices must be the exact injected face indices
            # (box.faces has 12 rows, so the 3 appended degenerate faces land
            # at indices 12, 13, 14) -- for solid-highlight rendering, this
            # must point at the REAL triangles, not a placeholder/approximation.
            self.assertEqual(set(result.degenerate_face_indices), {12, 13, 14})
        finally:
            os.remove(path)

    def test_hole_locations_match_known_corners_not_merged_or_fabricated(self):
        """Proof that hole_locations trace real per-hole boundary vertices
        (not one fabricated/averaged centroid per hole): remove two faces at
        opposite (100mm-apart) corners of a large box and assert every single
        reported point is a genuine vertex of one of the two removed
        triangles, that all 6 real vertices (3 per hole) are accounted for,
        and that nothing extra is invented."""
        box = trimesh.creation.box(extents=[100, 100, 100])
        face_centroids = box.triangles_center
        face_a = int(np.argmin(np.linalg.norm(face_centroids - np.array([50, 50, 50]), axis=1)))
        face_b = int(np.argmin(np.linalg.norm(face_centroids - np.array([-50, -50, -50]), axis=1)))
        known_vertices = np.vstack([box.vertices[box.faces[face_a]], box.vertices[box.faces[face_b]]])

        keep = np.ones(len(box.faces), dtype=bool)
        keep[[face_a, face_b]] = False
        holey = trimesh.Trimesh(vertices=box.vertices, faces=box.faces[keep], process=False)
        path = _write_stl(holey)
        try:
            result, _ = check_mesh_integrity(path)
            self.assertEqual(result.hole_count, 2)
            reported = np.array(result.hole_locations)
            # No fabricated points: every reported location must sit on one
            # of the two removed triangles' actual vertices.
            for point in reported:
                dists = np.linalg.norm(known_vertices - point, axis=1)
                self.assertLess(dists.min(), 0.5, f"{point} isn't a real vertex of either removed face")
            # No missing points: all 6 real vertices (3 per hole) must be traced.
            for kv in known_vertices:
                dists = np.linalg.norm(reported - kv, axis=1)
                self.assertLess(dists.min(), 0.5, f"known vertex {kv} was never reported")
        finally:
            os.remove(path)


class TestOverhang(unittest.TestCase):
    def test_box_on_plate_has_low_overhang(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        mesh.apply_translation([0, 0, 5])
        result = analyze_overhangs(mesh, threshold_angle_deg=45.0)
        self.assertLessEqual(result.overhang_percentage, 5.0)

    def test_sphere_has_significant_overhang(self):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=10.0)
        mesh.apply_translation([0, 0, 10])
        result = analyze_overhangs(mesh, threshold_angle_deg=45.0)
        self.assertGreater(result.overhang_percentage, 0.0)
        self.assertGreater(len(result.overhang_face_centroids), 0)
        self.assertLessEqual(len(result.overhang_face_centroids), 20)
        self.assertEqual(len(result.overhang_face_centroids[0]), 3)
        # overhang_face_indices is NOT capped at 20 like the centroids above
        # (it's for solid-highlight rendering of the true extent) -- every
        # index must be a real, in-bounds face, and every qualifying face's
        # own normal must genuinely be past the angle limit.
        self.assertGreater(len(result.overhang_face_indices), 20)
        angles = np.degrees(np.arccos(np.clip(mesh.face_normals[:, 2], -1, 1)))
        for idx in result.overhang_face_indices:
            self.assertTrue(0 <= idx < len(mesh.faces))
            self.assertGreater(angles[idx], 135.0)  # 180 - 45deg limit

    def test_tiny_sliver_faces_do_not_count_as_overhang(self):
        """Proof the min-face-area filter works: a box flush on the plate
        (should have ~0% overhang) plus several genuinely tiny (0.001mm^2)
        downward-facing sliver triangles floating well above it. Without the
        filter, these slivers would register as overhang despite being mesh
        noise, not a real overhanging wall."""
        base = trimesh.creation.box(extents=[10, 10, 10])
        base.apply_translation([0, 0, 5])  # flush on the plate, z in [0,10]

        # A few tiny downward-facing triangles floating at z=20 (clearly not
        # touching the plate), each with area ~0.0005mm^2 -- far below any
        # legitimate face size, comparable to a genuine mesh defect.
        slivers = []
        for i in range(5):
            x = i * 2.0
            v0 = [x, 0, 20]
            v1 = [x + 0.03, 0, 20]
            v2 = [x, 0.03, 20]
            slivers.append(trimesh.Trimesh(vertices=[v0, v1, v2], faces=[[0, 2, 1]], process=False))
        combined = trimesh.util.concatenate([base] + slivers)

        result = analyze_overhangs(combined, threshold_angle_deg=45.0)
        self.assertLess(result.overhang_percentage, 1.0)
        self.assertEqual(len(result.overhang_face_centroids), 0)

    def test_borderline_overhang_is_lenient_not_full_weight(self):
        """Proof of the borderline-leniency ramp: a panel at exactly 46deg
        from vertical (1deg past a 45deg limit) must contribute far less than
        its full area to overhang_percentage -- a hard 0/1 cutoff would count
        it identically to a 90deg (fully vertical-facing) overhang."""
        # A small anchor block well below, so the panel above isn't excluded
        # by the on-plate mask (which is relative to the whole mesh's min z).
        anchor = trimesh.creation.box(extents=[2, 2, 2])
        anchor.apply_translation([50, 50, -50])

        # Flat panel initially facing straight down (angle_from_z=180deg),
        # rotated 44deg about X -> angle_from_z=136deg -> exactly 46deg past
        # vertical in conventional DFM terms (verified algebraically: a
        # downward normal rotated 44deg about X lands at angle_from_z=136deg,
        # i.e. 180-45-1=134... rather 90+46=136 -- matches the OH-03 fixture
        # from the DFM proposal's own test catalog: 46deg with a 45deg limit).
        panel = trimesh.Trimesh(
            vertices=[[0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]],
            faces=[[0, 2, 1], [0, 3, 2]],  # wound to face -Z (straight down)
            process=False,
        )
        theta = math.radians(44)
        panel.apply_transform(trimesh.transformations.rotation_matrix(theta, [1, 0, 0]))
        panel.apply_translation([0, 0, 30])  # well above the anchor's plate contact

        combined = trimesh.util.concatenate([anchor, panel])
        result = analyze_overhangs(combined, threshold_angle_deg=45.0)

        # A hard cutoff would count the whole ~100mm^2 panel as overhang here
        # (it's the dominant surface area in this mesh); the ramp should cut
        # that down to roughly 1/10th weight (1deg of a 10deg ramp span).
        self.assertLess(result.overhang_surface_area_mm2, 20.0)

    def test_overhang_centroids_cluster_on_the_overhanging_part_only(self):
        """Proof against fake/placeholder highlights: a box flush on the
        plate (should have ~zero overhang) plus a sphere floating well above
        it at a deliberately offset x position. If the check is real, every
        reported centroid must land near the sphere (x in [25,55]) and none
        near the flush box (x in [-10,10])."""
        base = trimesh.creation.box(extents=[10, 10, 10])
        base.apply_translation([0, 0, 5])  # sits on the plate
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=8.0)
        sphere.apply_translation([40, 0, 30])  # floating, offset in x
        combined = trimesh.util.concatenate([base, sphere])
        result = analyze_overhangs(combined, threshold_angle_deg=45.0)
        xs = [c[0] for c in result.overhang_face_centroids]
        self.assertGreater(len(xs), 0)
        self.assertTrue(all(25 <= x <= 55 for x in xs), xs)


class TestThinWall(unittest.TestCase):
    def test_thick_box_has_no_thin_walls(self):
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        result = check_thin_walls(mesh, limit_mm=0.4, sample_count=500)
        self.assertFalse(result.has_thin_walls)

    def test_thin_box_has_populated_thin_regions(self):
        mesh = trimesh.creation.box(extents=[20, 20, 0.5])
        result = check_thin_walls(mesh, limit_mm=2.0, sample_count=500)
        self.assertTrue(result.has_thin_walls)
        self.assertGreater(len(result.thin_regions), 0)
        self.assertEqual(len(result.thin_regions[0].location), 3)

    def test_borderline_thin_wall_scores_less_severe_than_genuinely_thin(self):
        """Proof of the wall-thickness leniency ramp: a wall marginally under
        the limit (1.95mm vs 2.0mm) must produce a lower thin_wall_percentage
        than an equally-sized wall that's genuinely thin (0.1mm) -- a raw
        count would score both identically since both simply qualify."""
        borderline = trimesh.creation.box(extents=[20, 20, 1.95])
        severe = trimesh.creation.box(extents=[20, 20, 0.1])
        r_borderline = check_thin_walls(borderline, limit_mm=2.0, sample_count=1000)
        r_severe = check_thin_walls(severe, limit_mm=2.0, sample_count=1000)
        self.assertTrue(r_borderline.has_thin_walls)
        self.assertTrue(r_severe.has_thin_walls)
        self.assertLess(r_borderline.thin_wall_percentage, r_severe.thin_wall_percentage)

    def test_thin_regions_cluster_on_the_thin_feature_only(self):
        """Proof against fake/placeholder highlights: a thick (50mm) box
        body plus a genuinely thin (0.3mm) fin offset to x=30. If the check
        is real, every reported thin_region must land near the fin (x in
        [24,36]) and none near the thick body (x in [-25,25])."""
        thick_box = trimesh.creation.box(extents=[50, 50, 50])
        thin_fin = trimesh.creation.box(extents=[10, 10, 0.3])
        thin_fin.apply_translation([30, 0, 0])
        combined = trimesh.util.concatenate([thick_box, thin_fin])
        result = check_thin_walls(combined, limit_mm=2.0, sample_count=2000)
        xs = [r.location[0] for r in result.thin_regions]
        self.assertGreater(len(xs), 0)
        self.assertTrue(all(24 <= x <= 36 for x in xs), xs)


class TestCavity(unittest.TestCase):
    def test_two_nested_spheres_flagged_as_trapped_cavity(self):
        """An outer sphere with a smaller, fully separate sphere inside it —
        the classic 'hollowed with no drain hole' failure mode. The two
        shells share no geometry, so they're two disconnected components."""
        outer = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
        inner = trimesh.creation.icosphere(subdivisions=2, radius=5.0)
        combined = trimesh.util.concatenate([outer, inner])
        result = check_cavities(combined)
        self.assertTrue(result.has_trapped_cavity)
        self.assertEqual(result.cavity_count, 1)
        self.assertGreater(result.total_trapped_volume_mm3, 0.0)
        self.assertEqual(len(result.cavities), 1)
        self.assertEqual(len(result.cavities[0].centroid), 3)

    def test_single_solid_box_has_no_cavity(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        result = check_cavities(mesh)
        self.assertFalse(result.has_trapped_cavity)
        self.assertEqual(result.cavity_count, 0)

    def test_non_watertight_debris_is_not_flagged_as_a_trapped_cavity(self):
        """Proof of a real bug found via manual testing on a genuinely messy
        real-world file: mesh.split() on a badly non-manifold mesh can
        produce hundreds of disconnected, non-watertight shards, several of
        which sit inside a watertight outer shell's bounding box and pass
        the vertex-containment test purely by coincidence. A non-watertight
        component's .volume is documented by trimesh itself as "garbage" --
        treating these as genuine trapped cavities produced 234 false
        "0.0mm3 trapped" results on one real file. Reproduces the shape of
        that bug directly: a non-manifold shard (3 faces sharing one edge,
        splitting into non-watertight fragments) placed fully inside a
        watertight box must NOT be counted."""
        box = trimesh.creation.box(extents=[30, 30, 30])
        v0, v1 = [0, 0, 0], [0, 0, 2]
        vA, vB, vC = [1, 0, 1], [-1, 0, 1], [0, 1, 1]
        shard = trimesh.Trimesh(
            vertices=np.array([v0, v1, vA, vB, vC]),
            faces=np.array([[0, 1, 2], [0, 1, 3], [0, 1, 4]]),
            process=False,
        )
        mesh = trimesh.util.concatenate([box, shard])
        result = check_cavities(mesh)
        self.assertFalse(result.has_trapped_cavity)
        self.assertEqual(result.cavity_count, 0)

    def test_two_separate_side_by_side_boxes_not_flagged(self):
        """Two disconnected components that do NOT nest (side by side, not
        one inside the other) must not be flagged as a trapped cavity."""
        box_a = trimesh.creation.box(extents=[5, 5, 5])
        box_b = trimesh.creation.box(extents=[5, 5, 5])
        box_b.apply_translation([100, 0, 0])  # far away, no containment
        combined = trimesh.util.concatenate([box_a, box_b])
        result = check_cavities(combined)
        self.assertFalse(result.has_trapped_cavity)

    def test_narrow_drain_hole_into_large_cavity_is_flagged(self):
        """A single hollow shell (one connected mesh -- never splits into 2
        components, so check_cavities()'s own has_trapped_cavity stays False)
        with one small hole punched in it. The interior is large relative to
        the opening -- this must be flagged by check_cavity_access(), the
        complementary check for a real-but-too-narrow opening."""
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
        target = np.array([20, 0, 0])
        dists = np.linalg.norm(sphere.triangles_center - target, axis=1)
        hole_face = np.argmin(dists)
        sphere.faces = np.delete(sphere.faces, hole_face, axis=0)
        sphere.remove_unreferenced_vertices()

        cavities_result = check_cavities(sphere)
        self.assertFalse(cavities_result.has_trapped_cavity)  # single shell, not "sealed"
        self.assertEqual(len(cavities_result.narrow_openings), 1)
        opening = cavities_result.narrow_openings[0]
        self.assertLess(opening.estimated_diameter_mm, 5.0)
        self.assertGreater(opening.estimated_depth_mm / opening.estimated_diameter_mm, 5.0)

    def test_wide_opening_into_shallow_cavity_not_flagged(self):
        """The negative case: a wide opening (diameter comparable to depth)
        must NOT be flagged as a narrow/inaccessible cavity."""
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=20.0)
        target = np.array([20, 0, 0])
        dists = np.linalg.norm(sphere.triangles_center - target, axis=1)
        wide_hole_faces = np.where(dists < 8.0)[0]
        sphere.faces = np.delete(sphere.faces, wide_hole_faces, axis=0)
        sphere.remove_unreferenced_vertices()

        openings, opening_count, _ = check_cavity_access(sphere)
        self.assertEqual(len(openings), 0)
        self.assertEqual(opening_count, 0)

    def test_cavity_access_bails_out_safely_on_pathological_boundary_edge_count(self):
        """Safety-valve proof: check_cavity_access()'s boundary-loop walk is
        structurally identical to mesh_integrity.py's hole-loop walk and
        sharp_corners.py's edge-clustering walk, both of which already cap
        at 20,000 to bound worst-case latency on a public, anonymous-upload
        endpoint -- this one didn't, and unlike sharp_corners's walk (only
        reached after a size check on sharp edges), it isn't gated behind
        any prior condition, so it ran the full walk unconditionally on
        every single upload. A mesh with tens of thousands of disjoint
        boundary edges (simulating badly broken/noisy scan geometry) must
        bail out with an empty result quickly instead of grinding through
        the full adjacency-map walk."""
        n_triangles = 8000  # 3 boundary edges each, disjoint -- 24,000 total, over the 20,000 cap
        vertices = []
        faces = []
        for i in range(n_triangles):
            base = i * 10.0
            vertices.extend([[base, 0.0, 0.0], [base + 1.0, 0.0, 0.0], [base, 1.0, 0.0]])
            faces.append([i * 3, i * 3 + 1, i * 3 + 2])
        mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces), process=False)

        start = time.perf_counter()
        openings, opening_count, face_indices = check_cavity_access(mesh)
        elapsed = time.perf_counter() - start

        self.assertEqual(openings, [])
        self.assertEqual(opening_count, 0)
        self.assertEqual(face_indices, [])
        self.assertLess(elapsed, 5.0)  # should bail out almost immediately, not walk 24k boundary edges


def _l_bracket_mesh(footprint=None, height=10.0):
    """Hand-built L-shaped prism (hexagonal footprint, fan-triangulated caps
    from the one vertex that can see the whole non-convex outline, quad side
    walls split into 2 triangles each). No boolean-mesh library available in
    this environment, so this is built directly from known-good vertices/
    faces -- gives exactly ONE genuine concave internal corner (the inner
    notch of the L) plus several convex outer corners, verified by hand
    against trimesh.face_adjacency_convex before being used as a test fixture."""
    poly = footprint or [(0, 0), (20, 0), (20, 10), (10, 10), (10, 20), (0, 20)]
    bottom = [(x, y, 0.0) for x, y in poly]
    top = [(x, y, height) for x, y in poly]
    vertices = np.array(bottom + top)
    n = len(poly)

    faces = []
    for i in range(1, n - 1):
        faces.append([0, i + 1, i])  # bottom cap, facing -z
    for i in range(1, n - 1):
        faces.append([n, n + i, n + i + 1])  # top cap, facing +z
    for i in range(n):
        j = (i + 1) % n
        b0, b1, t0, t1 = i, j, n + i, n + j
        faces.append([b0, b1, t1])
        faces.append([b0, t1, t0])

    mesh = trimesh.Trimesh(vertices=vertices, faces=np.array(faces), process=False)
    mesh.merge_vertices()
    return mesh


class TestSharpCorners(unittest.TestCase):
    def test_plain_box_has_no_sharp_corners(self):
        """A box's edges are all convex (they bulge outward) -- none should
        be flagged, since sharp CONVEX edges aren't mechanical stress risers."""
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        result = check_sharp_corners(mesh)
        self.assertFalse(result.has_sharp_corners)
        self.assertEqual(result.corner_count, 0)

    def test_l_bracket_detects_the_one_real_concave_corner(self):
        """Proof against fake/placeholder detection: an L-shaped prism has
        exactly one genuine concave internal corner (the inner notch) and
        several convex outer corners. Assert exactly one corner is reported,
        at a 90-degree angle, and its location lands on the known notch line
        (x=10, y=10) -- not fabricated, not one of the convex corners."""
        mesh = _l_bracket_mesh()
        result = check_sharp_corners(mesh)
        self.assertTrue(result.has_sharp_corners)
        self.assertEqual(result.corner_count, 1)
        corner = result.corners[0]
        self.assertAlmostEqual(corner.angle_deg, 90.0, delta=1.0)
        self.assertAlmostEqual(corner.location[0], 10.0, delta=0.5)
        self.assertAlmostEqual(corner.location[1], 10.0, delta=0.5)

    def test_sphere_curvature_is_not_flagged_as_sharp(self):
        """Proof against false positives: a finely-tessellated sphere has
        continuous curvature (small per-edge turn angles from tessellation
        alone), not genuine sharp corners. None of it should cross the
        min_angle_deg threshold."""
        sphere = trimesh.creation.icosphere(subdivisions=3, radius=10)
        result = check_sharp_corners(sphere)
        self.assertFalse(result.has_sharp_corners)

    def test_deeper_notch_scores_more_severely_than_a_shallow_one(self):
        """Proof the severity ramp is real: a 90-degree concave corner (full
        ramp severity) must produce a higher sharp_corner_percentage than a
        shallower concave corner closer to the min_angle_deg floor, on
        comparable meshes."""
        sharp = _l_bracket_mesh()  # 90-degree inner notch
        # A hexagon with a much shallower inward dent (further from 90deg,
        # closer to the ramp floor) via a wider, gentler notch.
        gentle_poly = [(0, 0), (20, 0), (20, 10), (12, 10), (10, 18), (0, 20)]
        gentle = _l_bracket_mesh(footprint=gentle_poly)
        sharp_result = check_sharp_corners(sharp)
        gentle_result = check_sharp_corners(gentle)
        self.assertGreater(sharp_result.sharp_corner_percentage, gentle_result.sharp_corner_percentage)

    def test_corner_count_is_not_silently_capped_at_max_reported(self):
        """Same real bug as support_risk.py's equivalent proof test: the
        `corners` marker list is deliberately capped at 20 for payload size,
        but `corner_count` (used for severity/scoring and the recommendation
        text) must reflect the TRUE total. 25 separate L-brackets, far enough
        apart that none of their corners cluster together, must report
        corner_count=25, not a marker-list-length-capped 20."""
        brackets = [_l_bracket_mesh() for _ in range(25)]
        for i, b in enumerate(brackets):
            b.apply_translation([i * 100, 0, 0])
        mesh = trimesh.util.concatenate(brackets)
        result = check_sharp_corners(mesh)
        self.assertEqual(len(result.corners), 20)  # the marker list IS capped
        self.assertEqual(result.corner_count, 25)  # but the true count is NOT


class TestSupportRisk(unittest.TestCase):
    def test_plain_box_has_no_bridge_or_trapped_overhang(self):
        box = trimesh.creation.box(extents=[20, 20, 20])
        bridges, bridge_count, _ = check_bridge_span(box)
        trapped, trapped_count, _ = check_trapped_overhang(box)
        self.assertEqual(len(bridges), 0)
        self.assertEqual(bridge_count, 0)
        self.assertEqual(len(trapped), 0)
        self.assertEqual(trapped_count, 0)

    def test_wide_bridge_between_two_columns_is_flagged(self):
        """Proof of O3: a slab spanning two columns, with a 40mm gap between
        them, must be reported with a span at least as long as that gap --
        not fabricated, not missed."""
        col_a = trimesh.creation.box(extents=[10, 10, 20]).apply_translation([0, 0, 10])
        col_b = trimesh.creation.box(extents=[10, 10, 20]).apply_translation([50, 0, 10])
        slab = trimesh.creation.box(extents=[60, 10, 2]).apply_translation([25, 0, 21])
        mesh = trimesh.util.concatenate([col_a, col_b, slab])
        bridges, bridge_count, _ = check_bridge_span(mesh, max_bridge_span_mm=30.0)
        self.assertGreaterEqual(len(bridges), 1)
        self.assertEqual(bridge_count, len(bridges))
        self.assertGreaterEqual(bridges[0].span_mm, 40.0)

    def test_short_bridge_under_threshold_not_flagged(self):
        """Negative control: a 5mm gap between columns is well within any
        reasonable bridging limit and must not be flagged."""
        col_a = trimesh.creation.box(extents=[10, 10, 20]).apply_translation([0, 0, 10])
        col_b = trimesh.creation.box(extents=[10, 10, 20]).apply_translation([15, 0, 10])
        slab = trimesh.creation.box(extents=[25, 10, 2]).apply_translation([7.5, 0, 21])
        mesh = trimesh.util.concatenate([col_a, col_b, slab])
        bridges, bridge_count, _ = check_bridge_span(mesh, max_bridge_span_mm=30.0)
        self.assertEqual(len(bridges), 0)
        self.assertEqual(bridge_count, 0)

    def test_shelf_above_another_shelf_is_a_trapped_overhang(self):
        """Proof of O4: a column with two cantilevered shelves, the upper
        directly above the lower. The LOWER shelf's underside overhangs into
        open air all the way to the plate (not trapped). The UPPER shelf's
        underside overhangs directly above the lower shelf -- a support
        column heading straight down from it hits the lower shelf's top
        surface (z=12) before ever reaching the plate (z=0), so it must be
        reported as trapped, blocked at z close to 12, not at the plate."""
        column = trimesh.creation.box(extents=[10, 10, 30]).apply_translation([0, 0, 15])
        lower_shelf = trimesh.creation.box(extents=[30, 10, 2]).apply_translation([10, 0, 11])
        upper_shelf = trimesh.creation.box(extents=[30, 10, 2]).apply_translation([10, 0, 21])
        mesh = trimesh.util.concatenate([column, lower_shelf, upper_shelf])
        trapped, trapped_count, _ = check_trapped_overhang(mesh, overhang_angle_limit_deg=45.0)
        self.assertGreaterEqual(len(trapped), 1)
        self.assertEqual(trapped_count, len(trapped))
        for t in trapped:
            self.assertGreater(t.blocked_at_z_mm, 5.0)  # well above the plate (z=0)
            self.assertLess(t.blocked_at_z_mm, 15.0)  # at the lower shelf, not fabricated higher/lower

    def test_count_is_not_silently_capped_at_max_reported(self):
        """Proof of a real bug found via manual testing (a Stanford Bunny
        report showing suspiciously-round '20' counts for both Trapped
        Overhang and Sharp Corners): the *returned marker list* is
        deliberately capped at max_reported=20 for payload size, but the
        *count* used for severity/scoring and the recommendation text must
        reflect the TRUE total, not the capped list's length -- otherwise a
        mesh with 200 trapped-overhang faces would score identically to one
        with exactly 20. Subdividing the upper shelf's underside into many
        small triangles produces a genuinely-more-than-20-face trapped
        region."""
        column = trimesh.creation.box(extents=[10, 10, 30]).apply_translation([0, 0, 15])
        lower_shelf = trimesh.creation.box(extents=[30, 30, 2]).apply_translation([10, 0, 11])
        upper_shelf = trimesh.creation.box(extents=[30, 30, 2]).apply_translation([10, 0, 21])
        upper_shelf = upper_shelf.subdivide().subdivide()
        mesh = trimesh.util.concatenate([column, lower_shelf, upper_shelf])
        trapped, trapped_count, _ = check_trapped_overhang(mesh, overhang_angle_limit_deg=45.0)
        self.assertEqual(len(trapped), 20)  # the marker list IS capped
        self.assertGreater(trapped_count, 20)  # but the true count is NOT

    def test_small_ring_on_edge_is_not_a_trapped_overhang(self):
        """Proof of a real bug found via a user-reported score: a small ring
        (washer/distance-ring, ~7mm OD) standing on its edge ray-casts from
        the top-inner surface of its hole straight down onto the OPPOSITE
        side of the same hole, just a few mm below -- geometrically
        "blocked" by other solid, but this is exactly how every circular
        hole prints with its axis horizontal (the slicer bridges across the
        shrinking gap near the top, same as any small hole) and isn't a real
        support-strategy problem. Before the min_gap_mm filter, this scored
        as ~88 "trapped" faces on a real user file and tanked the score to
        54/100 despite the part printing fine."""
        ring = trimesh.creation.annulus(r_min=1.5, r_max=3.5, height=2.0, sections=64)
        # Stand the ring on its edge (hole axis horizontal) and rest it on the plate.
        ring.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2, [1, 0, 0]))
        ring.apply_translation([0, 0, -ring.bounds[0][2]])
        _, trapped_count, _ = check_trapped_overhang(ring, overhang_angle_limit_deg=45.0)
        self.assertEqual(trapped_count, 0)


class TestWarpingRisk(unittest.TestCase):
    def test_small_box_has_no_warping_risk(self):
        box = trimesh.creation.box(extents=[10, 10, 10])
        result = check_warping_risk(box, warp_safe_area_mm2=5000.0)
        self.assertFalse(result.has_warping_risk)

    def test_large_flat_base_exceeds_threshold(self):
        """Proof of S3: a 100x100mm flat base (10,000mm^2) must be flagged
        against a 5,000mm^2 threshold, with the exact measured area reported
        (not an approximation)."""
        big_flat = trimesh.creation.box(extents=[100, 100, 5])
        result = check_warping_risk(big_flat, warp_safe_area_mm2=5000.0)
        self.assertTrue(result.has_warping_risk)
        self.assertEqual(result.largest_flat_base_area_mm2, 10000.0)


class TestBuildVolume(unittest.TestCase):
    def test_small_part_fits(self):
        mesh = trimesh.creation.box(extents=[50, 50, 50])
        result = check_build_volume(mesh, bed_x_mm=200, bed_y_mm=200, bed_z_mm=200)
        self.assertTrue(result.fits)

    def test_oversized_part_does_not_fit_any_rotation(self):
        mesh = trimesh.creation.box(extents=[500, 500, 500])
        result = check_build_volume(mesh, bed_x_mm=200, bed_y_mm=200, bed_z_mm=200)
        self.assertFalse(result.fits)

    def test_part_fits_only_after_axis_swap(self):
        # 250mm on X exceeds a 200x300x300 bed on X, but fits if X<->Y swap
        mesh = trimesh.creation.box(extents=[250, 100, 100])
        result = check_build_volume(mesh, bed_x_mm=200, bed_y_mm=300, bed_z_mm=300)
        self.assertTrue(result.fits)
        self.assertIsNotNone(result.fitting_rotation_deg)


class TestAutoOrient(unittest.TestCase):
    def test_finds_orientation_at_least_as_good_as_original(self):
        mesh = trimesh.creation.icosphere(subdivisions=2, radius=10.0)
        result = auto_orient(mesh, threshold_angle_deg=45.0)
        self.assertIsNotNone(result.best_orientation)
        self.assertGreaterEqual(result.improvement_percent, 0.0)
        self.assertTrue(result.best_orientation.is_recommended)

    def test_prefers_wide_flat_orientation_over_tall_narrow_one(self):
        """Proof the width-to-height ratio actually drives ranking: a long
        plank (60x10x10) has ~0% overhang in every axis-aligned resting
        orientation (a box has no angled faces), so the only signal that
        can distinguish "lying flat" from "standing on end" is the tip-over
        risk term. The recommended orientation must be a low, wide one
        (height close to 10mm), not tall-and-narrow (height close to 60mm)."""
        mesh = trimesh.creation.box(extents=[60, 10, 10])
        result = auto_orient(mesh, threshold_angle_deg=45.0)
        self.assertIsNotNone(result.best_orientation.z_height_mm)
        # Standing on its narrow 10x10 end would give z_height ~60mm; lying
        # on a long face gives z_height ~10mm. Assert it picked the latter.
        self.assertLess(result.best_orientation.z_height_mm, 20.0)

    def test_never_recommends_a_corner_balanced_pose(self):
        """Proof of a real bug found via a user-reported case: a part shown
        tipped up and balanced on a single corner, touching the plate at
        almost nothing -- yet Overhang read 0.0% and the auto-orient
        recommendation was exactly that precarious pose. A mostly-vertical
        surface has almost no DOWNWARD-facing area, so face-angle overhang%
        alone can't see that the part can't physically stand like that.
        A 20x20x1 plate tipped 45 deg on two axes is exactly this shape:
        0% overhang (nothing is facing down) but a near-zero base contact
        ratio (only one corner touches). No candidate this unstable may
        ever be the recommendation, regardless of its overhang number."""
        plate = trimesh.creation.box(extents=[20, 20, 1])
        result = auto_orient(plate, threshold_angle_deg=45.0)
        corner_balanced = next(
            c for c in result.candidates
            if c.rotation_x_deg == 45.0 and c.rotation_y_deg == 45.0
        )
        self.assertLess(corner_balanced.base_contact_ratio, 0.02)
        self.assertFalse(corner_balanced.is_recommended)
        for c in result.candidates:
            if c.is_recommended:
                self.assertGreaterEqual(c.base_contact_ratio, 0.02)


class TestScoring(unittest.TestCase):
    def test_clean_box_scores_high(self):
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        mesh_integrity, loaded = check_mesh_integrity(_write_stl(mesh))
        overhang = analyze_overhangs(loaded, 45.0)
        thin_wall = check_thin_walls(loaded, 0.4, 500)
        cavity = check_cavities(loaded)
        support_risk = check_support_risk(loaded)
        warping_risk = check_warping_risk(loaded)
        sharp_corners = check_sharp_corners(loaded)
        score, checks, recommendations = build_report_summary(
            mesh_integrity, overhang, thin_wall, cavity, support_risk, warping_risk, sharp_corners, None, 0.4
        )
        self.assertGreaterEqual(score, 90)
        self.assertTrue(all(c.verdict == "pass" for c in checks))

    def test_non_manifold_mesh_scores_low(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        mesh.faces = mesh.faces[:-1]
        mesh.remove_unreferenced_vertices()
        path = _write_stl(mesh)
        mesh_integrity, loaded = check_mesh_integrity(path)
        os.remove(path)
        overhang = analyze_overhangs(loaded, 45.0)
        thin_wall = check_thin_walls(loaded, 0.4, 500)
        cavity = check_cavities(loaded)
        support_risk = check_support_risk(loaded)
        warping_risk = check_warping_risk(loaded)
        sharp_corners = check_sharp_corners(loaded)
        score, checks, recommendations = build_report_summary(
            mesh_integrity, overhang, thin_wall, cavity, support_risk, warping_risk, sharp_corners, None, 0.4
        )
        self.assertLessEqual(score, 60)
        self.assertTrue(any(c.verdict == "fail" for c in checks))

    def _clean_supporting_results(self):
        """Minimal, all-passing results for every OTHER check, so a test can
        vary just one check's inputs and see its isolated effect on the score."""
        mesh_integrity = MeshIntegrityResult(
            is_valid_format=True, is_watertight=True, is_manifold=True, has_inverted_normals=False,
            has_volume=True, hole_count=0, degenerate_face_count=0, volume_mm3=1000.0, triangle_count=1000,
        )
        thin_wall = ThinWallResult(
            has_thin_walls=False, min_wall_thickness_mm=2.0, thin_wall_percentage=0.0,
            limit_mm=0.4, sample_count=500, thin_sample_count=0,
        )
        cavity = CavityResult(has_trapped_cavity=False, cavity_count=0, total_trapped_volume_mm3=0.0)
        warping_risk = WarpingRiskResult(has_warping_risk=False, largest_flat_base_area_mm2=0.0, safe_area_threshold_mm2=5000.0)
        sharp_corners = SharpCornerResult(has_sharp_corners=False, sharp_corner_percentage=0.0, corner_count=0)
        return mesh_integrity, thin_wall, cavity, warping_risk, sharp_corners

    def test_trapped_overhang_severity_is_proportional_not_raw_count(self):
        """Proof of a real bug found via a user-reported score: the Stanford
        Bunny (112k triangles) reported 1412 trapped-overhang faces and
        maxed out the entire 30-point Support Risk category on the raw count
        alone -- the same absolute count means something very different on a
        mesh with 2,000 overhanging faces (a lot of genuinely unreachable
        surface) vs one with 200,000 (almost all of it is still fine). Same
        trapped_overhang_count (10) against two different overhang_face_count
        totals must NOT produce the same severity."""
        mesh_integrity, thin_wall, cavity, warping_risk, sharp_corners = self._clean_supporting_results()

        def _score_with(overhang_face_count, trapped_count):
            overhang = OverhangResult(
                overhang_percentage=10.0, total_surface_area_mm2=1000.0, overhang_surface_area_mm2=100.0,
                threshold_angle_deg=45.0, total_face_count=overhang_face_count * 10, overhang_face_count=overhang_face_count,
            )
            trapped = [TrappedOverhang(location=[0, 0, i], blocked_at_z_mm=1.0, gap_mm=5.0) for i in range(trapped_count)]
            support_risk = SupportRiskResult(
                has_bridge_risk=False, has_trapped_overhang=True,
                trapped_overhang_count=trapped_count, trapped_overhangs=trapped,
            )
            score, _, _ = build_report_summary(
                mesh_integrity, overhang, thin_wall, cavity, support_risk, warping_risk, sharp_corners, None, 0.4
            )
            return score

        # Same 10 trapped faces: a small fraction of 2000 overhanging faces
        # (0.5%) should score far better than a small fraction of 20 (50%).
        score_low_ratio = _score_with(overhang_face_count=2000, trapped_count=10)
        score_high_ratio = _score_with(overhang_face_count=20, trapped_count=10)
        self.assertGreater(score_low_ratio, score_high_ratio)
        self.assertGreaterEqual(score_low_ratio, 90)  # 0.5% trapped shouldn't meaningfully hurt
        self.assertLessEqual(score_high_ratio, 75)  # 50% trapped is a real, heavy penalty

    def test_trapped_cavity_severity_is_proportional_not_raw_count(self):
        """Proof of the same raw-count bug class already fixed for Mesh
        Integrity and Trapped Overhang (see the test above), but missed for
        Trapped Cavities: the old formula
        (min(1.0, 0.4 + 0.1*(cavity_count-1))) cost 16 of Structural's 40
        points for a SINGLE cavity regardless of its volume relative to the
        part, and saturated the whole 40-point category at just 7 cavities.
        A large, otherwise-sound part with a handful of small deliberate/
        incidental sealed voids must NOT score anywhere near as badly as a
        badly broken part where the trapped volume is a real fraction of the
        part's own volume."""
        _, thin_wall, _, warping_risk, sharp_corners = self._clean_supporting_results()
        overhang = OverhangResult(
            overhang_percentage=0.0, total_surface_area_mm2=1000.0, overhang_surface_area_mm2=0.0,
            threshold_angle_deg=45.0, total_face_count=1000, overhang_face_count=0,
        )
        support_risk = SupportRiskResult(has_bridge_risk=False, has_trapped_overhang=False)

        def _score_with(part_volume_mm3, cavity_count, total_trapped_volume_mm3):
            mesh_integrity = MeshIntegrityResult(
                is_valid_format=True, is_watertight=True, is_manifold=True, has_inverted_normals=False,
                has_volume=True, hole_count=0, degenerate_face_count=0,
                volume_mm3=part_volume_mm3, triangle_count=1000,
            )
            cavities = [
                TrappedCavity(volume_mm3=total_trapped_volume_mm3 / cavity_count, centroid=[0.0, 0.0, float(i)])
                for i in range(cavity_count)
            ]
            cavity = CavityResult(
                has_trapped_cavity=True, cavity_count=cavity_count,
                total_trapped_volume_mm3=total_trapped_volume_mm3, cavities=cavities,
            )
            score, _, _ = build_report_summary(
                mesh_integrity, overhang, thin_wall, cavity, support_risk, warping_risk, sharp_corners, None, 0.4
            )
            return score

        # A large part (1,000,000mm3) with 5 small sealed voids totaling
        # 500mm3 (0.05% of its own volume) is a minor, real defect.
        score_large_sound_part = _score_with(
            part_volume_mm3=1_000_000.0, cavity_count=5, total_trapped_volume_mm3=500.0
        )
        # Same cavity_count, but trapped volume is 30% of the part's own
        # volume -- a genuinely badly broken part.
        score_badly_broken_part = _score_with(
            part_volume_mm3=1_000_000.0, cavity_count=5, total_trapped_volume_mm3=300_000.0
        )
        self.assertGreater(score_large_sound_part, score_badly_broken_part)
        self.assertGreaterEqual(score_large_sound_part, 90)  # a tiny trapped fraction shouldn't meaningfully hurt
        self.assertLessEqual(score_badly_broken_part, 65)  # 30% of the part's own volume trapped is a heavy penalty

        # Proof it's scaled by volume ratio, not just raw cavity_count or raw
        # trapped volume in isolation: the exact same cavity_count (5) and
        # exact same total_trapped_volume_mm3 (500) on a much smaller part
        # (5,000mm3 -- 10% of its own volume trapped) must score meaningfully
        # worse than the identical numbers on the large part above, purely
        # because the part's own volume differs.
        score_same_cavities_small_part = _score_with(
            part_volume_mm3=5_000.0, cavity_count=5, total_trapped_volume_mm3=500.0
        )
        self.assertGreater(score_large_sound_part, score_same_cavities_small_part)


class TestMaterialThresholds(unittest.TestCase):
    def test_no_material_no_explicit_uses_global_defaults(self):
        """Byte-for-byte compatibility: a caller who never heard of
        materialKey (every caller before this change) must get identical
        behavior to today."""
        thin, overhang = resolve_thresholds(None, None, None)
        self.assertEqual(thin, DEFAULT_MIN_WALL_THICKNESS_MM)
        self.assertEqual(overhang, DEFAULT_MAX_OVERHANG_ANGLE_DEG)

    def test_material_key_resolves_its_own_thresholds(self):
        thin, overhang = resolve_thresholds("tpu", None, None)
        self.assertEqual(thin, 1.2)
        self.assertEqual(overhang, 30.0)

    def test_explicit_values_win_over_material_key(self):
        thin, overhang = resolve_thresholds("tpu", 3.0, 10.0)
        self.assertEqual(thin, 3.0)
        self.assertEqual(overhang, 10.0)

    def test_unrecognized_material_key_falls_back_to_global_defaults(self):
        thin, overhang = resolve_thresholds("some-future-exotic-resin", None, None)
        self.assertEqual(thin, DEFAULT_MIN_WALL_THICKNESS_MM)
        self.assertEqual(overhang, DEFAULT_MAX_OVERHANG_ANGLE_DEG)

    def test_material_key_is_case_and_whitespace_insensitive(self):
        thin, overhang = resolve_thresholds("  TPU  ", None, None)
        self.assertEqual(thin, 1.2)
        self.assertEqual(overhang, 30.0)


class TestProcessFamilyThresholds(unittest.TestCase):
    """Phase 1 of docs/DFM-SEQUENCING-AND-PROCESS-PLAN.md: process_family
    changes threshold RESOLUTION only -- no new check logic, nothing
    disabled. The two things that matter most: every existing caller (who
    never heard of process_family) must be byte-identical to before, and a
    caller who DOES pass a non-FDM process_family must get genuinely
    different numbers back."""

    def test_omitted_process_family_is_byte_identical_to_explicit_fdm(self):
        without = resolve_thresholds(None, None, None)
        with_fdm = resolve_thresholds(None, None, None, process_family="fdm")
        self.assertEqual(without, with_fdm)
        self.assertEqual(without, (DEFAULT_MIN_WALL_THICKNESS_MM, DEFAULT_MAX_OVERHANG_ANGLE_DEG))

        without_support = resolve_support_thresholds(None)
        with_fdm_support = resolve_support_thresholds(None, process_family="fdm")
        self.assertEqual(without_support, with_fdm_support)
        self.assertEqual(without_support, (DEFAULT_MAX_BRIDGE_SPAN_MM, DEFAULT_WARP_SAFE_AREA_MM2))

    def test_sla_process_family_genuinely_changes_wall_thickness_and_overhang(self):
        """The concrete example the task asks to prove: passing
        process_family='sla' must change the resolved Wall Thickness
        threshold (and, per the plan, the numeric overhang/bridge-span
        convention too)."""
        thin, overhang = resolve_thresholds(None, None, None, process_family="sla")
        self.assertEqual(thin, 0.5)
        self.assertEqual(overhang, 30.0)
        self.assertNotEqual(thin, DEFAULT_MIN_WALL_THICKNESS_MM)
        self.assertNotEqual(overhang, DEFAULT_MAX_OVERHANG_ANGLE_DEG)

        bridge, warp = resolve_support_thresholds(None, process_family="sla")
        self.assertEqual(bridge, 15.0)
        self.assertEqual(warp, 4000.0)

    def test_sls_and_mjf_process_family_changes_wall_thickness_only(self):
        """SLS/MJF get their own (thinner) wall-thickness minimum, per the
        plan's "SLS/MJF ~0.7-1mm" guidance -- overhang/bridge/warp are
        deliberately left at the FDM/global numbers (a documented Phase 1.5
        placeholder, powder-bed support-free behavior isn't modeled yet)."""
        thin_sls, overhang_sls = resolve_thresholds(None, None, None, process_family="sls")
        self.assertEqual(thin_sls, 0.7)
        self.assertEqual(overhang_sls, DEFAULT_MAX_OVERHANG_ANGLE_DEG)

        thin_mjf, overhang_mjf = resolve_thresholds(None, None, None, process_family="mjf")
        self.assertEqual(thin_mjf, 0.7)
        self.assertEqual(overhang_mjf, DEFAULT_MAX_OVERHANG_ANGLE_DEG)

    def test_explicit_value_still_wins_over_process_family(self):
        thin, overhang = resolve_thresholds(None, 1.75, 22.0, process_family="sla")
        self.assertEqual((thin, overhang), (1.75, 22.0))

    def test_material_key_still_wins_over_a_mismatched_process_family(self):
        """A materialKey match always wins today, even against a declared
        process_family it wasn't authored for -- MATERIAL_THRESHOLDS isn't
        process-scoped yet (see material_thresholds.py's module docstring).
        Documents current behavior, not a claim it's the ideal outcome for
        a genuinely mismatched combo."""
        thin, overhang = resolve_thresholds("pla", None, None, process_family="sla")
        self.assertEqual(thin, 0.8)  # PLA's own value, not SLA's 0.5

    def test_unrecognized_process_family_falls_back_to_fdm_defaults(self):
        thin, overhang = resolve_thresholds(None, None, None, process_family="some-future-process")
        self.assertEqual((thin, overhang), (DEFAULT_MIN_WALL_THICKNESS_MM, DEFAULT_MAX_OVERHANG_ANGLE_DEG))

    def test_process_family_is_case_and_whitespace_insensitive(self):
        thin, overhang = resolve_thresholds(None, None, None, process_family="  SLA  ")
        self.assertEqual(thin, 0.5)
        self.assertEqual(overhang, 30.0)


class TestAnalysisCache(unittest.TestCase):
    """Proof of the /analyze speedup: re-analyzing the same uploaded file
    with only a different materialKey must reuse the parsed mesh and every
    material-independent check result (mesh integrity, cavity, sharp
    corners, auto-orient) instead of redoing them -- see analysis_cache.py's
    docstring for why (auto-orient's candidate search -- geometry-only, no
    network calls -- is the expensive part this is meant to skip)."""

    def setUp(self):
        # Each test gets a clean slate -- these are process-global caches.
        analysis_cache._cache.clear()

    def test_hash_is_deterministic_and_content_sensitive(self):
        self.assertEqual(analysis_cache.hash_file(b"abc"), analysis_cache.hash_file(b"abc"))
        self.assertNotEqual(analysis_cache.hash_file(b"abc"), analysis_cache.hash_file(b"abd"))

    def test_put_then_get_returns_the_same_entry(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        mesh_integrity, _ = check_mesh_integrity(_write_stl(mesh))
        cavity = check_cavities(mesh)
        sharp_corners = check_sharp_corners(mesh)
        analysis_cache.put("key1", mesh, mesh_integrity, cavity, sharp_corners)
        cached = analysis_cache.get("key1")
        self.assertIsNotNone(cached)
        self.assertIs(cached.mesh, mesh)
        self.assertIsNone(cached.auto_orient)  # not requested yet

    def test_unknown_key_is_a_miss(self):
        self.assertIsNone(analysis_cache.get("never-inserted"))

    def test_set_auto_orient_updates_an_existing_entry_lazily(self):
        """A first request without autoOrient must not force a second,
        different-material request for the SAME file to also skip it."""
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        mesh_integrity, _ = check_mesh_integrity(_write_stl(mesh))
        cavity = check_cavities(mesh)
        sharp_corners = check_sharp_corners(mesh)
        analysis_cache.put("key1", mesh, mesh_integrity, cavity, sharp_corners, auto_orient=None)
        result = auto_orient(mesh, 45.0)
        analysis_cache.set_auto_orient("key1", result)
        self.assertIs(analysis_cache.get("key1").auto_orient, result)

    def test_expired_entry_is_evicted_on_read(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        mesh_integrity, _ = check_mesh_integrity(_write_stl(mesh))
        cavity = check_cavities(mesh)
        sharp_corners = check_sharp_corners(mesh)
        analysis_cache.put("key1", mesh, mesh_integrity, cavity, sharp_corners)
        analysis_cache._cache["key1"].inserted_at -= (analysis_cache.CACHE_TTL_SECONDS + 1)
        self.assertIsNone(analysis_cache.get("key1"))
        self.assertNotIn("key1", analysis_cache._cache)

    def test_cache_is_bounded_and_evicts_the_oldest_entry(self):
        mesh = trimesh.creation.box(extents=[10, 10, 10])
        mesh_integrity, _ = check_mesh_integrity(_write_stl(mesh))
        cavity = check_cavities(mesh)
        sharp_corners = check_sharp_corners(mesh)
        for i in range(analysis_cache.MAX_CACHE_ENTRIES):
            analysis_cache.put(f"key{i}", mesh, mesh_integrity, cavity, sharp_corners)
            analysis_cache._cache[f"key{i}"].inserted_at = i  # force a stable insertion order
        self.assertEqual(len(analysis_cache._cache), analysis_cache.MAX_CACHE_ENTRIES)
        analysis_cache.put("one-more", mesh, mesh_integrity, cavity, sharp_corners)
        self.assertEqual(len(analysis_cache._cache), analysis_cache.MAX_CACHE_ENTRIES)
        self.assertNotIn("key0", analysis_cache._cache)  # the oldest was evicted
        self.assertIn("one-more", analysis_cache._cache)

    def test_coalesced_compute_runs_the_expensive_work_only_once_for_concurrent_callers(self):
        """Stampede protection proof: two callers racing on the SAME key
        must trigger the real computation only once -- the second awaits the
        first's in-flight result instead of independently redoing the same
        expensive work. Reproduces the real scenario from main.py: two
        near-simultaneous uploads of the same file both pass the cache-miss
        check before either finishes, since the real `await file.read()` I/O
        yields the event loop in between."""
        call_count = {"n": 0}

        async def slow_compute():
            call_count["n"] += 1
            await asyncio.sleep(0.05)
            return "computed-result"

        async def scenario():
            return await asyncio.gather(
                analysis_cache.coalesced_compute("shared-key", slow_compute),
                analysis_cache.coalesced_compute("shared-key", slow_compute),
            )

        results = asyncio.run(scenario())
        self.assertEqual(call_count["n"], 1)
        self.assertEqual(results, ["computed-result", "computed-result"])
        self.assertNotIn("shared-key", analysis_cache._inflight)  # cleaned up once done

    def test_coalesced_compute_different_keys_run_independently(self):
        """Two different keys must NOT be coalesced into one computation --
        only genuinely concurrent requests for the SAME file should share
        work."""
        call_count = {"n": 0}

        async def compute():
            call_count["n"] += 1
            await asyncio.sleep(0.01)
            return call_count["n"]

        async def scenario():
            return await asyncio.gather(
                analysis_cache.coalesced_compute("key-a", compute),
                analysis_cache.coalesced_compute("key-b", compute),
            )

        asyncio.run(scenario())
        self.assertEqual(call_count["n"], 2)

    def test_coalesced_compute_propagates_exceptions_to_every_waiter(self):
        """If the leader's computation fails, every follower awaiting it
        must see the same failure, not hang or silently get no result."""

        async def failing_compute():
            await asyncio.sleep(0.02)
            raise ValueError("boom")

        async def scenario():
            return await asyncio.gather(
                analysis_cache.coalesced_compute("fail-key", failing_compute),
                analysis_cache.coalesced_compute("fail-key", failing_compute),
                return_exceptions=True,
            )

        results = asyncio.run(scenario())
        self.assertEqual(len(results), 2)
        self.assertTrue(all(isinstance(r, ValueError) for r in results))
        self.assertNotIn("fail-key", analysis_cache._inflight)  # cleaned up even on failure

    def test_coalesced_compute_a_later_non_concurrent_call_recomputes(self):
        """Once the in-flight future for a key is cleaned up, a genuinely
        LATER (non-concurrent) call for the same key must run its own
        compute() again -- coalescing is only for requests that overlap in
        time, not a permanent memoization of the key."""
        call_count = {"n": 0}

        async def compute():
            call_count["n"] += 1
            return call_count["n"]

        first = asyncio.run(analysis_cache.coalesced_compute("seq-key", compute))
        second = asyncio.run(analysis_cache.coalesced_compute("seq-key", compute))
        self.assertEqual((first, second), (1, 2))
        self.assertEqual(call_count["n"], 2)


class TestAnalyzeEndpointProcessFamily(unittest.TestCase):
    """End-to-end proof that main.py's /analyze endpoint is actually WIRED
    to material_thresholds.py's process_family resolution -- TestProcessFamilyThresholds
    above proves the resolution function itself is correct in isolation, this
    proves the real endpoint parameter reaches it. Calls main.analyze_full()
    directly as a coroutine (bypassing the HTTP/ASGI layer, since httpx isn't
    installed in this venv for a TestClient) with a real UploadFile."""

    def setUp(self):
        analysis_cache._cache.clear()

    @staticmethod
    def _make_upload(mesh: trimesh.Trimesh) -> UploadFile:
        stl_bytes = mesh.export(file_type="stl")
        if isinstance(stl_bytes, str):
            stl_bytes = stl_bytes.encode()
        return UploadFile(file=io.BytesIO(stl_bytes), filename="part.stl")

    def _analyze(self, mesh, **kwargs):
        params = dict(
            overhangThreshold=None, thinWallLimit=None, thinWallSamples=200,
            bedX=None, bedY=None, bedZ=None, autoOrient=False, materialKey=None, processFamily=None,
            rotationXDeg=0.0, rotationYDeg=0.0, rotationZDeg=0.0,
        )
        params.update(kwargs)
        return asyncio.run(main.analyze_full(file=self._make_upload(mesh), **params))

    def test_omitted_process_family_uses_fdm_wall_thickness_limit(self):
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        report = self._analyze(mesh)
        self.assertEqual(report.wall_thickness.limit_mm, DEFAULT_MIN_WALL_THICKNESS_MM)

    def test_process_family_sla_changes_the_real_endpoints_wall_thickness_limit(self):
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        report = self._analyze(mesh, processFamily="sla")
        self.assertEqual(report.wall_thickness.limit_mm, 0.5)
        self.assertNotEqual(report.wall_thickness.limit_mm, DEFAULT_MIN_WALL_THICKNESS_MM)

    # ── Pose-aware /analyze (rotationXDeg/Y/Z, issue #176) ──────────────
    # Regression coverage for the reported bug: after a customer applies
    # auto-orient's recommended pose, the viewer visually rotates the
    # model but the score and every location-based marker kept describing
    # the ORIGINAL, as-uploaded pose -- correct geometry, wrong
    # classification, which read as "the highlights don't make sense."

    def test_omitted_rotation_is_byte_identical_to_the_pre_feature_behavior(self):
        # A box has one real vertical wall face (normal [0,-1,0]) that
        # should never register as an overhang at 0deg rotation.
        mesh = trimesh.creation.box(extents=[20, 20, 40])
        report = self._analyze(mesh)
        self.assertEqual(report.overhang.overhang_face_count, 0)

    def test_rotation_reclassifies_a_real_face_and_reports_its_true_original_location(self):
        mesh = trimesh.creation.box(extents=[20, 20, 40])
        # The face whose normal is closest to [0,-1,0] -- a real, plain
        # vertical wall -- confirmed by hand trigonometry to cross the
        # default 45deg overhang threshold once the whole part is rotated
        # 50deg about X (its angle from the build (+Z) axis becomes
        # 90+50=140deg, past the 180-45=135deg cutoff).
        target_normal = np.array([0.0, -1.0, 0.0])
        candidate_idx = int(np.argmax(mesh.face_normals @ target_normal))
        original_centroid = [round(float(c), 2) for c in mesh.triangles_center[candidate_idx]]

        baseline = self._analyze(mesh)
        self.assertEqual(
            baseline.overhang.overhang_face_count, 0,
            "sanity check: this face must NOT be an overhang before rotation",
        )

        rotated = self._analyze(mesh, rotationXDeg=50.0)
        self.assertGreater(
            rotated.overhang.overhang_face_count, 0,
            "rotating the part should genuinely reclassify this face as an overhang",
        )
        # The critical assertion: the reported marker coordinate must be
        # the face's REAL location on the ORIGINAL, as-uploaded mesh (what
        # apps/frontend's raw, never-mutated geometry actually contains) --
        # not a coordinate in the rotated scoring frame, which would land
        # on empty space once the frontend applies its own render-time
        # rotation on top of an already-rotated position.
        self.assertIn(
            original_centroid, rotated.overhang.overhang_face_centroids,
            "the marker must be reported in the ORIGINAL mesh's frame, "
            "not the rotated scoring frame",
        )

    def test_rotation_does_not_change_a_genuinely_orientation_independent_measurement(self):
        # Wall thickness is a property of the geometry itself, not the
        # print orientation -- confirms the rotation plumbing doesn't
        # corrupt a check that legitimately shouldn't be affected by it.
        mesh = trimesh.creation.box(extents=[20, 20, 40])
        baseline = self._analyze(mesh)
        rotated = self._analyze(mesh, rotationXDeg=90.0)
        self.assertEqual(
            baseline.wall_thickness.min_wall_thickness_mm,
            rotated.wall_thickness.min_wall_thickness_mm,
        )


# ── Multi-Process Routing Tests ───────────────────────────────────────────────
# Verifies the process-family routing gate added to main.py and the new check
# functions in checks_powder_bed.py and checks_sla.py. Tests operate on the
# direct check / scoring function interfaces to stay fast and unit-level.
# Acceptance criteria from the implementation plan:
#   - SLS/MJF: "Overhang", "Bridge Span", "Trapped Overhang", "Warping Risk"
#     must NOT appear in checks[].
#   - SLS/MJF: "Powder Escape" check must appear.
#   - SLA: "Drain Holes" and "Cupping Risk" must appear; same FDM-specific
#     names must not appear.
#   - FDM: behavior unchanged; per-process fields are None.

from checks.checks_powder_bed import check_powder_escape
from checks.checks_sla import check_drain_holes, check_cupping_risk
from scoring import build_powder_bed_report_summary, build_sla_report_summary


class TestPowderBedDFM(unittest.TestCase):
    """Unit tests for SLS / MJF powder-bed DFM checks."""

    def test_check_powder_escape_solid_box_has_no_escape_risk(self):
        """A simple solid box has no internal cavities — should pass."""
        from checks.cavity import check_cavities
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        cavity_result = check_cavities(mesh)
        result = check_powder_escape(mesh, cavity_result)
        self.assertFalse(result.has_escape_risk)
        self.assertEqual(result.sealed_cavity_count, 0)
        self.assertEqual(result.inadequate_opening_count, 0)

    def test_check_powder_escape_returns_correct_escape_hole_threshold(self):
        """Default escape diameter threshold must match seed_config.py's seeded value."""
        from checks.cavity import check_cavities
        from checks.checks_powder_bed import DEFAULT_ESCAPE_HOLE_MIN_MM
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        cavity_result = check_cavities(mesh)
        result = check_powder_escape(mesh, cavity_result)
        self.assertEqual(result.min_escape_hole_diameter_mm, DEFAULT_ESCAPE_HOLE_MIN_MM)
        self.assertEqual(DEFAULT_ESCAPE_HOLE_MIN_MM, 3.0)

    def test_scoring_sls_checks_list_has_no_fdm_specific_entries(self):
        """build_powder_bed_report_summary must not include Overhang, Bridge Span,
        Trapped Overhang, or Warping Risk in its checks[] list for any SLS part."""
        from checks.mesh_integrity import check_mesh_integrity
        from checks.wall_thickness import check_thin_walls
        from checks.cavity import check_cavities
        from checks.sharp_corners import check_sharp_corners

        mesh = trimesh.creation.box(extents=[20, 20, 20])
        path = _write_stl(mesh)
        try:
            mesh_integrity, loaded = check_mesh_integrity(path)
        finally:
            os.remove(path)

        thin_wall = check_thin_walls(loaded, limit_mm=0.7)
        cavity = check_cavities(loaded)
        sharp_corners = check_sharp_corners(loaded)
        powder_escape = check_powder_escape(loaded, cavity)

        _, checks, _ = build_powder_bed_report_summary(
            mesh_integrity, main._empty_overhang(45.0), thin_wall, cavity, powder_escape,
            sharp_corners, None, 0.7, process_family="sls",
        )

        check_names = {c.name for c in checks}
        self.assertNotIn("Overhang", check_names)
        self.assertNotIn("Bridge Span", check_names)
        self.assertNotIn("Trapped Overhang", check_names)
        self.assertNotIn("Warping Risk", check_names)
        self.assertIn("Powder Escape", check_names)
        self.assertIn("Wall Thickness", check_names)
        self.assertIn("Mesh Integrity", check_names)

    def test_scoring_mjf_uses_same_powder_bed_function(self):
        """MJF shares the same scoring path — process_family param is forwarded."""
        from checks.mesh_integrity import check_mesh_integrity
        from checks.wall_thickness import check_thin_walls
        from checks.cavity import check_cavities
        from checks.sharp_corners import check_sharp_corners

        mesh = trimesh.creation.box(extents=[20, 20, 20])
        path = _write_stl(mesh)
        try:
            mesh_integrity, loaded = check_mesh_integrity(path)
        finally:
            os.remove(path)

        thin_wall = check_thin_walls(loaded, limit_mm=0.7)
        cavity = check_cavities(loaded)
        sharp_corners = check_sharp_corners(loaded)
        powder_escape = check_powder_escape(loaded, cavity)

        _, checks, recs = build_powder_bed_report_summary(
            mesh_integrity, main._empty_overhang(45.0), thin_wall, cavity, powder_escape,
            sharp_corners, None, 0.7, process_family="mjf",
        )
        check_names = {c.name for c in checks}
        self.assertIn("Powder Escape", check_names)
        self.assertNotIn("Warping Risk", check_names)
        # process_family="mjf" should appear in the success recommendation
        self.assertTrue(any("MJF" in r for r in recs))


class TestSLADFM(unittest.TestCase):
    """Unit tests for SLA resin DFM checks."""

    def test_check_drain_holes_solid_box_passes(self):
        """A solid box has no hollow interior — no drain risk."""
        from checks.cavity import check_cavities
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        cavity_result = check_cavities(mesh)
        result = check_drain_holes(mesh, cavity_result)
        self.assertFalse(result.has_drain_risk)
        self.assertEqual(result.sealed_cavity_count, 0)
        self.assertEqual(result.single_opening_count, 0)

    def test_check_drain_holes_returns_correct_min_diameter(self):
        """Default drain min diameter must be the placeholder value from checks_sla.py."""
        from checks.cavity import check_cavities
        from checks.checks_sla import DEFAULT_DRAIN_MIN_MM
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        cavity_result = check_cavities(mesh)
        result = check_drain_holes(mesh, cavity_result)
        self.assertEqual(result.min_drain_diameter_mm, DEFAULT_DRAIN_MIN_MM)
        self.assertEqual(DEFAULT_DRAIN_MIN_MM, 4.0)

    def test_check_cupping_risk_solid_box_has_no_cupping(self):
        """A solid box has no boundary-loop openings — cupping risk must be false."""
        from checks.cavity import check_cavities
        mesh = trimesh.creation.box(extents=[20, 20, 20])
        cavity_result = check_cavities(mesh)
        result = check_cupping_risk(mesh, cavity_result)
        self.assertFalse(result.has_cupping_risk)
        self.assertEqual(result.cupping_region_count, 0)

    def test_scoring_sla_report_has_drain_and_cupping_not_fdm_checks(self):
        """build_sla_report_summary must include Drain Holes and Cupping Risk
        but not FDM-specific check names."""
        from checks.mesh_integrity import check_mesh_integrity
        from checks.wall_thickness import check_thin_walls
        from checks.cavity import check_cavities
        from checks.sharp_corners import check_sharp_corners

        mesh = trimesh.creation.box(extents=[20, 20, 20])
        path = _write_stl(mesh)
        try:
            mesh_integrity, loaded = check_mesh_integrity(path)
        finally:
            os.remove(path)

        thin_wall = check_thin_walls(loaded, limit_mm=0.5)
        cavity = check_cavities(loaded)
        sharp_corners = check_sharp_corners(loaded)
        drain_result = check_drain_holes(loaded, cavity)
        cupping_result = check_cupping_risk(loaded, cavity)

        _, checks, _ = build_sla_report_summary(
            mesh_integrity, main._empty_overhang(30.0), thin_wall, cavity,
            drain_result, cupping_result, sharp_corners, None, 0.5,
        )
        check_names = {c.name for c in checks}
        self.assertNotIn("Overhang", check_names)
        self.assertNotIn("Bridge Span", check_names)
        self.assertNotIn("Trapped Overhang", check_names)
        self.assertNotIn("Warping Risk", check_names)
        self.assertIn("Drain Holes", check_names)
        self.assertIn("Cupping Risk", check_names)
        self.assertIn("Wall Thickness", check_names)


class TestFDMUnchanged(unittest.TestCase):
    """Regression: FDM code path must be unaffected by process-routing additions.
    Verifies that FDM reports still include FDM-specific checks, and that the new
    per-process fields default to None for FDM reports."""

    def test_fdm_report_includes_overhang_and_warping_risk(self):
        """FDM reports must still include Overhang and Warping Risk checks."""
        from checks.mesh_integrity import check_mesh_integrity
        from checks.wall_thickness import check_thin_walls
        from checks.cavity import check_cavities
        from checks.sharp_corners import check_sharp_corners
        from checks.support_risk import check_support_risk
        from checks.warping import check_warping_risk

        mesh = trimesh.creation.box(extents=[20, 20, 20])
        path = _write_stl(mesh)
        try:
            mesh_integrity, loaded = check_mesh_integrity(path)
        finally:
            os.remove(path)

        thin_wall = check_thin_walls(loaded, limit_mm=2.0)
        cavity = check_cavities(loaded)
        sharp_corners = check_sharp_corners(loaded)
        overhang = analyze_overhangs(loaded, threshold_angle_deg=45.0)
        support_risk = check_support_risk(loaded)
        warping_risk = check_warping_risk(loaded)

        _, checks, _ = build_report_summary(
            mesh_integrity, overhang, thin_wall, cavity, support_risk, warping_risk,
            sharp_corners, None, 2.0,
        )
        check_names = {c.name for c in checks}
        self.assertIn("Overhang", check_names)
        self.assertIn("Warping Risk", check_names)
        self.assertNotIn("Powder Escape", check_names)
        self.assertNotIn("Drain Holes", check_names)
        self.assertNotIn("Cupping Risk", check_names)

    def test_dfm_report_model_per_process_fields_default_to_none(self):
        """Per-process fields (powder_escape, drain_holes, cupping_risk) must
        default to None when not supplied — backward-compatible for FDM callers."""
        from models import DFMReport, MeshIntegrityResult, ThinWallResult, OverhangResult
        from models import CavityResult, SupportRiskResult, WarpingRiskResult, SharpCornerResult
        # Build a minimal DFMReport without supplying any per-process fields.
        # If the model defaults are correct, no ValidationError will be raised.
        report = DFMReport(
            score=100,
            checks=[],
            mesh_integrity=MeshIntegrityResult(
                is_valid_format=True, is_watertight=True, is_manifold=True,
                has_inverted_normals=False, has_volume=True, hole_count=0,
                non_manifold_edge_count=0, degenerate_face_count=0,
                boundary_edge_count=0, volume_mm3=8000.0, triangle_count=12,
                issues=[], hole_locations=[], degenerate_face_locations=[],
                unit_scale_warning=None, degenerate_face_indices=[],
                non_manifold_face_indices=[],
            ),
            wall_thickness=ThinWallResult(
                has_thin_walls=False, min_wall_thickness_mm=5.0, thin_wall_percentage=0.0,
                limit_mm=2.0, thin_regions=[], thin_face_indices=[],
                sample_count=1000, thin_sample_count=0,
            ),
            overhang=OverhangResult(
                overhang_percentage=0.0, threshold_angle_deg=45.0,
                overhang_face_centroids=[], overhang_face_indices=[], overhang_face_count=0,
                total_surface_area_mm2=0.0, overhang_surface_area_mm2=0.0, total_face_count=0,
            ),
            cavity=CavityResult(
                has_trapped_cavity=False, cavity_count=0, total_trapped_volume_mm3=0.0,
                cavities=[], narrow_openings=[], narrow_opening_count=0,
                narrow_opening_face_indices=[],
            ),
            support_risk=SupportRiskResult(
                has_bridge_risk=False, has_trapped_overhang=False, bridge_count=0,
                trapped_overhang_count=0, bridges=[], trapped_overhangs=[],
                bridge_face_indices=[], trapped_overhang_face_indices=[],
            ),
            warping_risk=WarpingRiskResult(
                has_warping_risk=False, largest_flat_base_area_mm2=0.0,
                safe_area_threshold_mm2=5000.0, location=None, face_indices=[],
            ),
            sharp_corners=SharpCornerResult(
                has_sharp_corners=False, sharp_corner_percentage=0.0,
                corner_count=0, corners=[], corner_face_indices=[],
            ),
        )
        self.assertIsNone(report.powder_escape)
        self.assertIsNone(report.drain_holes)
        self.assertIsNone(report.cupping_risk)
        self.assertIsNone(report.process_family)
        self.assertIsNone(report.fdm_approximation_note)



class TestUnloadableMeshMessage(unittest.TestCase):
    """A valid STL over the triangle cap must not be reported as unparseable
    (a 309,223-triangle sculpted model was told to "re-export", 2026-10-06)."""

    def _invalid(self, reason):
        from models import MeshIntegrityResult
        return MeshIntegrityResult(
            is_valid_format=False, is_watertight=False, is_manifold=False,
            has_inverted_normals=False, has_volume=False, hole_count=0,
            degenerate_face_count=0, volume_mm3=0.0, triangle_count=0,
            issues=[reason], hole_locations=[], degenerate_face_locations=[],
        )

    def test_too_many_triangles_says_so_in_every_process(self):
        from scoring import build_report_summary, build_powder_bed_report_summary, build_sla_report_summary
        from checks.mesh_limits import MAX_TRIANGLE_COUNT
        reason = (f"This mesh specifies 309,223 triangles, above the {MAX_TRIANGLE_COUNT:,}-triangle "
                  "limit - please simplify/decimate the mesh.")
        mi = self._invalid(reason)
        for score, checks, recs in (
            build_report_summary(mi, None, None, None, None, None, None, None, 2.0),
            build_powder_bed_report_summary(mi, None, None, None, None, None, None, 2.0),
            build_sla_report_summary(mi, None, None, None, None, None, None, None, 2.0),
        ):
            self.assertEqual(score, 0)
            self.assertIn("309,223 triangles", checks[0].detail)
            self.assertNotIn("could not be parsed", checks[0].detail)
            self.assertIn("Simplify", recs[0])
            self.assertNotIn("Re-export", recs[0])

    def test_a_real_parse_failure_still_says_re_export(self):
        from scoring import build_report_summary
        score, checks, recs = build_report_summary(
            self._invalid("Failed to parse STL file: bad header"), None, None, None, None, None, None, None, 2.0)
        self.assertIn("could not be parsed", checks[0].detail)
        self.assertIn("bad header", checks[0].detail)
        self.assertIn("Re-export", recs[0])

if __name__ == "__main__":
    unittest.main()

class _FakeGcsReader(io.BytesIO):
    def __init__(self, data, bucket):
        super().__init__(data)
        self.bucket = bucket

    def read(self, n=-1):
        self.bucket.read_sizes.append(n)
        if self.bucket.read_error:
            raise ConnectionError("connection reset, internal host 10.0.0.7")
        return super().read(n)


class _FakeGcsBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name = bucket, name

    @property
    def size(self):
        return len(self.bucket.objects[self.name])

    def open(self, mode, chunk_size=None):
        self.bucket.opened.append((self.name, mode, chunk_size))
        return _FakeGcsReader(self.bucket.objects[self.name], self.bucket)


class _FakeGcsBucket:
    def __init__(self, objects):
        self.objects = dict(objects)
        self.requested, self.opened, self.read_sizes = [], [], []
        self.get_error = None
        self.read_error = False

    def get_blob(self, name):
        self.requested.append(name)
        if self.get_error:
            raise self.get_error
        return _FakeGcsBlob(self, name) if name in self.objects else None


class _FakeGcsClient:
    def __init__(self, bucket):
        self._bucket = bucket
        self.bucket_names = []

    def bucket(self, name):
        self.bucket_names.append(name)
        return self._bucket


class TestAnalyzeStorageKey(unittest.TestCase):
    """/analyze reads the backend's stored model by its storage key
    (fracktal-ops Metorite 1588): Cloud Run refuses request bodies over
    32 MiB, so a 31-50 MB model can't reach this service as bytes.

    This service is public, so the key is honoured only with a valid
    X-Internal-Key; only quote/<sha256>.stl and order/<sha256>.stl are
    read; the object is streamed in chunks with the 50 MB cap checked first.
    """

    KEY = "storage-test-internal-key"

    def setUp(self):
        from unittest import mock
        import rate_limit
        analysis_cache._cache.clear()
        self.stl = trimesh.creation.box(extents=[20, 20, 20]).export(file_type="stl")
        self.sha = hashlib.sha256(self.stl).hexdigest()
        self.quote_key = f"quote/{self.sha}.stl"
        self.order_key = f"order/{self.sha}.stl"
        self.bucket = _FakeGcsBucket({self.quote_key: self.stl, self.order_key: self.stl})
        self.gcs = _FakeGcsClient(self.bucket)
        for patcher in (
            mock.patch.object(storage_source, "_client", self.gcs),
            mock.patch.object(rate_limit, "_INTERNAL_KEY", self.KEY),
            mock.patch.dict(os.environ, {"GCS_BUCKET": "uploads-test"}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _post(self, fields, key=KEY, file_bytes=None, client_ip="198.51.100.40"):
        headers = {} if key is None else {"X-Internal-Key": key}
        return _asgi_post("/analyze", fields, file_bytes=file_bytes, client_ip=client_ip, headers=headers)

    def test_internal_caller_gets_a_report_from_the_stored_object(self):
        status, body = self._post({"storageKey": self.quote_key})
        self.assertEqual(status, 200, body[:300])
        report = json.loads(body)
        self.assertIn("score", report)
        self.assertEqual(self.gcs.bucket_names, ["uploads-test"])
        # Streamed in bounded chunks, never one whole-object read.
        self.assertEqual(self.bucket.opened, [(self.quote_key, "rb", storage_source.READ_CHUNK_BYTES)])
        self.assertTrue(all(n == storage_source.READ_CHUNK_BYTES for n in self.bucket.read_sizes))
        # Cached under the content hash, the same key an upload of these bytes gets.
        self.assertIsNotNone(analysis_cache.get(self.sha))

    def test_same_report_as_uploading_the_bytes(self):
        status, by_key = self._post({"storageKey": self.order_key})
        self.assertEqual(status, 200, by_key[:300])
        analysis_cache._cache.clear()
        status, by_file = self._post({}, key=None, file_bytes=self.stl, client_ip="198.51.100.41")
        self.assertEqual(status, 200, by_file[:300])
        self.assertEqual(json.loads(by_key)["score"], json.loads(by_file)["score"])

    def test_public_caller_cannot_make_it_read_the_bucket(self):
        for key in (None, "", "wrong-internal-key", self.KEY + "x"):
            with self.subTest(key=key):
                status, body = self._post({"storageKey": self.quote_key}, key=key, client_ip="198.51.100.42")
                self.assertEqual(status, 403)
                self.assertEqual(json.loads(body)["error_code"], "STORAGE_KEY_FORBIDDEN")
        self.assertEqual(self.bucket.requested, [])

    def test_no_configured_internal_key_means_no_storage_reads(self):
        from unittest import mock
        import rate_limit
        with mock.patch.object(rate_limit, "_INTERNAL_KEY", None):
            status, _ = self._post({"storageKey": self.quote_key}, key="")
        self.assertEqual(status, 403)
        self.assertEqual(self.bucket.requested, [])

    def test_only_the_backends_model_keys_are_read(self):
        bad = [
            f"quote/../order/{self.sha}.stl", f"secrets/{self.sha}.stl", f"quote/{self.sha}.STL",
            f"quote/{self.sha.upper()}.stl", f"quote/direct/{self.sha}.stl", f"/quote/{self.sha}.stl",
            f"{self.sha}.stl", "quote/x.stl", f"quote/{self.sha}.stl/..",
        ]
        for key in bad:
            with self.subTest(key=key):
                self.assertFalse(storage_source.is_valid_storage_key(key))
                status, body = self._post({"storageKey": key})
                self.assertEqual(status, 400, body)
                self.assertEqual(json.loads(body)["error_code"], "STORAGE_KEY_INVALID")
        self.assertEqual(self.bucket.requested, [])

    def test_file_and_key_together_is_400(self):
        status, _ = self._post({"storageKey": self.quote_key}, file_bytes=self.stl)
        self.assertEqual(status, 400)
        self.assertEqual(self.bucket.requested, [])

    def test_neither_file_nor_key_is_422(self):
        status, _ = self._post({"autoOrient": "false"})
        self.assertEqual(status, 422)

    def test_size_cap_is_checked_before_any_byte_is_read(self):
        from unittest import mock
        created = []
        real_mkstemp = tempfile.mkstemp

        def recording_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            created.append(path)
            return fd, path

        with mock.patch.object(main, "MAX_UPLOAD_BYTES", len(self.stl) - 1), \
                mock.patch.object(main.tempfile, "mkstemp", side_effect=recording_mkstemp):
            status, body = self._post({"storageKey": self.quote_key})
        self.assertEqual(status, 413)
        self.assertIn(b"50MB", body)
        self.assertEqual(self.bucket.opened, [])
        self.assertTrue(created and not any(os.path.exists(p) for p in created))

    def test_missing_object_is_404(self):
        status, body = self._post({"storageKey": "quote/" + "0" * 64 + ".stl"})
        self.assertEqual(status, 404)
        self.assertEqual(json.loads(body)["error_code"], "STORAGE_OBJECT_MISSING")

    def test_storage_error_is_503_without_internals(self):
        class Forbidden(Exception):
            code = 403

        self.bucket.get_error = Forbidden("sa-123@project.iam.gserviceaccount.com lacks storage.objects.get")
        with self.assertLogs("main", level="ERROR"):
            status, body = self._post({"storageKey": self.quote_key})
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body)["error_code"], "STORAGE_UNAVAILABLE")
        self.assertNotIn(b"sa-123", body)

    def test_error_while_streaming_is_503(self):
        self.bucket.read_error = True
        with self.assertLogs("main", level="ERROR"):
            status, body = self._post({"storageKey": self.quote_key})
        self.assertEqual(status, 503)
        self.assertEqual(json.loads(body)["error_code"], "STORAGE_UNAVAILABLE")
        self.assertNotIn(b"10.0.0.7", body)

    def test_no_bucket_configured_is_503(self):
        from unittest import mock
        with mock.patch.dict(os.environ, {"GCS_BUCKET": ""}), self.assertLogs("main", level="ERROR"):
            status, _ = self._post({"storageKey": self.quote_key})
        self.assertEqual(status, 503)
        self.assertEqual(self.bucket.requested, [])

    def test_direct_call_with_only_a_file_is_unchanged(self):
        upload = UploadFile(file=io.BytesIO(self.stl), filename="box.stl")
        report = asyncio.run(main.analyze_full(
            file=upload, overhangThreshold=None, thinWallLimit=None, thinWallSamples=200,
            bedX=None, bedY=None, bedZ=None, autoOrient=False, materialKey=None, processFamily=None,
            rotationXDeg=0.0, rotationYDeg=0.0, rotationZDeg=0.0,
        ))
        self.assertIsNotNone(report.score)
        self.assertEqual(self.bucket.requested, [])


class TestDockerfileCopiesEveryModule(unittest.TestCase):
    """The image COPYs files one by one; a new top-level module left out
    builds fine and then fails every request with ModuleNotFoundError."""

    def test_every_top_level_module_is_copied(self):
        here = os.path.dirname(os.path.abspath(__file__))
        with open(os.path.join(here, "Dockerfile"), encoding="utf-8") as f:
            copied = {
                token
                for line in f if line.startswith("COPY ") and "--from=" not in line
                for token in line.split()[1:-1]
            }
        modules = {n for n in os.listdir(here) if n.endswith(".py") and not n.startswith("test_")}
        self.assertEqual(modules - copied, set())


if __name__ == "__main__":
    unittest.main()


class TestLargeMeshSimplification(unittest.TestCase):
    """DFM-Engine #10: a mesh over the per-face budget (e.g. a 534k-face
    sculpted model) used to get no DFM at all. Now integrity is measured on
    the original and the other checks run on a simplified copy. The budget is
    patched down (5,000 / 3,000) so these run in seconds; the real numbers
    are 250k / 200k (mesh_limits.py)."""

    def setUp(self):
        from unittest.mock import patch
        analysis_cache._cache.clear()
        for name, value in (("MAX_TRIANGLE_COUNT", 5_000), ("ANALYSIS_TARGET_TRIANGLES", 3_000)):
            p = patch(f"checks.mesh_integrity.{name}", value)
            p.start()
            self.addCleanup(p.stop)

    def _integrity(self, mesh):
        path = _write_stl(mesh)
        try:
            return check_mesh_integrity(path)
        finally:
            os.remove(path)

    def test_a_very_detailed_mesh_is_analysed_on_a_simplified_copy(self):
        sphere = trimesh.creation.icosphere(subdivisions=5, radius=20)  # 20,480 faces
        result, mesh = self._integrity(sphere)
        self.assertTrue(result.is_valid_format)
        self.assertEqual(result.triangle_count, 20_480)  # integrity describes the original
        self.assertTrue(result.simplified_for_analysis)
        self.assertLessEqual(len(mesh.faces), 5_000)
        self.assertEqual(result.analysis_triangle_count, len(mesh.faces))
        self.assertTrue(mesh.is_watertight)
        self.assertAlmostEqual(mesh.volume, sphere.volume, delta=sphere.volume * 0.02)

    def test_holes_are_found_on_the_original_even_if_simplification_would_hide_them(self):
        sphere = trimesh.creation.icosphere(subdivisions=5, radius=20)
        sphere.faces = sphere.faces[:-1]  # one missing triangle
        result, _ = self._integrity(sphere)
        self.assertFalse(result.is_watertight)
        self.assertGreaterEqual(result.hole_count, 1)
        self.assertTrue(result.simplified_for_analysis)

    def test_a_thin_wall_is_still_found_and_a_clean_part_gains_no_failure(self):
        outer = trimesh.creation.icosphere(subdivisions=5, radius=20)
        inner = trimesh.creation.icosphere(subdivisions=5, radius=19.6)
        inner.invert()
        shell = trimesh.util.concatenate([outer, inner])  # 0.4 mm wall, 40,960 faces
        _, shell_mesh = self._integrity(shell)
        thin = check_thin_walls(shell_mesh, limit_mm=1.0, sample_count=400)
        self.assertTrue(thin.has_thin_walls)

        _, solid_mesh = self._integrity(trimesh.creation.icosphere(subdivisions=5, radius=20))
        self.assertFalse(check_thin_walls(solid_mesh, limit_mm=1.0, sample_count=400).has_thin_walls)

    def test_small_meshes_are_untouched(self):
        box = trimesh.creation.box(extents=[10, 10, 10])
        result, mesh = self._integrity(box)
        self.assertFalse(result.simplified_for_analysis)
        self.assertIsNone(result.analysis_triangle_count)
        self.assertEqual(len(mesh.faces), 12)

    def test_the_report_says_it_ran_on_a_simplified_copy(self):
        sphere = trimesh.creation.icosphere(subdivisions=5, radius=20)
        upload = UploadFile(file=io.BytesIO(sphere.export(file_type="stl")), filename="sculpt.stl")
        report = asyncio.run(main.analyze_full(
            file=upload, overhangThreshold=None, thinWallLimit=None, thinWallSamples=200,
            bedX=None, bedY=None, bedZ=None, autoOrient=False, materialKey=None, processFamily=None,
            rotationXDeg=0.0, rotationYDeg=0.0, rotationZDeg=0.0,
        ))
        self.assertTrue(report.mesh_integrity.simplified_for_analysis)
        self.assertGreater(report.score, 0)
        self.assertTrue(any("simplified copy" in r for r in report.recommendations))



class TestRateLimitCoverage(unittest.TestCase):
    """Every upload endpoint is rate-limited (DFM-Engine #12).

    The old allow-list of paths silently missed /support-risk, /warping-risk
    and /sharp-corners when they were added; limiting is now the default for
    every POST, and this class fails if a POST route ever escapes it.
    """

    def test_every_post_route_is_limited(self):
        import rate_limit
        post_paths = [r.path for r in main.app.routes if "POST" in (getattr(r, "methods", None) or set())]
        self.assertGreaterEqual(len(post_paths), 10)
        unlimited = [p for p in post_paths if not rate_limit.is_limited("POST", p)]
        self.assertEqual(unlimited, [], f"POST routes with no rate limit: {unlimited}")

    def test_health_check_is_never_limited(self):
        import rate_limit
        self.assertFalse(rate_limit.is_limited("GET", "/health"))

    def test_a_previously_missed_endpoint_returns_429_over_the_limit(self):
        import rate_limit
        from starlette.requests import Request
        from starlette.responses import Response

        middleware = rate_limit.RateLimitMiddleware(app=lambda scope, receive, send: None)

        async def call_next(request):
            return Response("ok")

        def request():
            return Request({"type": "http", "method": "POST", "path": "/sharp-corners",
                            "headers": [], "client": ("203.0.113.7", 50000), "query_string": b""})

        async def run():
            codes = [(await middleware.dispatch(request(), call_next)).status_code
                     for _ in range(rate_limit.MAX_REQUESTS_PER_WINDOW + 1)]
            return codes

        codes = asyncio.run(run())
        self.assertEqual(codes[:-1], [200] * rate_limit.MAX_REQUESTS_PER_WINDOW)
        self.assertEqual(codes[-1], 429)


class TestAnalyzeErrorMessage(unittest.TestCase):
    """A failure inside /analyze never echoes internal exception text (DFM-Engine #12)."""

    def test_internal_error_detail_is_not_returned(self):
        from unittest import mock
        from fastapi import HTTPException

        box = trimesh.creation.box(extents=[10, 10, 10])
        upload = UploadFile(file=io.BytesIO(box.export(file_type="stl")), filename="box.stl")
        with mock.patch.object(main, "check_mesh_integrity",
                               side_effect=RuntimeError("internal path /srv/secret.db")):
            with self.assertRaises(HTTPException) as ctx:
                asyncio.run(main.analyze_full(
                    file=upload, overhangThreshold=None, thinWallLimit=None, thinWallSamples=200,
                    bedX=None, bedY=None, bedZ=None, autoOrient=False, materialKey=None, processFamily=None,
                    rotationXDeg=0.0, rotationYDeg=0.0, rotationZDeg=0.0,
                ))
        self.assertEqual(ctx.exception.status_code, 500)
        self.assertNotIn("secret", ctx.exception.detail)
        self.assertNotIn("RuntimeError", ctx.exception.detail)


class TestUploadTempFileCleanup(unittest.TestCase):
    """A rejected or failed upload removes its own temp file.

    Callers only delete temp_path in a `finally` that runs after
    _save_upload_to_temp returns, so a 413, a read error or a client
    disconnect used to leak the partial file. On Cloud Run /tmp is RAM, so
    each leak held up to MAX_UPLOAD_BYTES of instance memory.
    """

    _PARAMS = dict(
        overhangThreshold=None, thinWallLimit=None, thinWallSamples=200,
        bedX=None, bedY=None, bedZ=None, autoOrient=False, materialKey=None, processFamily=None,
        rotationXDeg=0.0, rotationYDeg=0.0, rotationZDeg=0.0,
    )

    def _analyze_recording_temp_paths(self, upload):
        from unittest import mock
        created = []
        real_mkstemp = tempfile.mkstemp

        def recording_mkstemp(*args, **kwargs):
            fd, path = real_mkstemp(*args, **kwargs)
            created.append(path)
            return fd, path

        with mock.patch.object(main.tempfile, "mkstemp", side_effect=recording_mkstemp):
            try:
                asyncio.run(main.analyze_full(file=upload, **self._PARAMS))
            except BaseException as exc:  # noqa: BLE001 -- the test inspects it
                return exc, created
        return None, created

    def test_oversized_upload_returns_413_and_leaves_no_temp_file(self):
        from unittest import mock
        from fastapi import HTTPException

        upload = UploadFile(file=io.BytesIO(b"\x00" * 4096), filename="big.stl")
        with mock.patch.object(main, "MAX_UPLOAD_BYTES", 1024):
            # A single 1 MB read returns all 4 KB at once, over the 1 KB cap.
            exc, created = self._analyze_recording_temp_paths(upload)

        self.assertIsInstance(exc, HTTPException)
        self.assertEqual(exc.status_code, 413)
        self.assertEqual(exc.detail, "File exceeds the 50MB limit.")
        self.assertEqual(len(created), 1)
        self.assertFalse(os.path.exists(created[0]), f"leaked temp file: {created[0]}")

    def test_read_error_returns_400_and_leaves_no_temp_file(self):
        from unittest import mock
        from fastapi import HTTPException

        upload = UploadFile(file=io.BytesIO(b"\x00" * 4096), filename="part.stl")
        with mock.patch.object(upload, "read", side_effect=OSError("connection reset")):
            exc, created = self._analyze_recording_temp_paths(upload)

        self.assertIsInstance(exc, HTTPException)
        self.assertEqual(exc.status_code, 400)
        self.assertEqual(exc.detail, "Failed to read uploaded file.")
        self.assertEqual(len(created), 1)
        self.assertFalse(os.path.exists(created[0]), f"leaked temp file: {created[0]}")

    def test_cancelled_upload_leaves_no_temp_file(self):
        """A client disconnect cancels the read; that must not leak either."""
        from unittest import mock

        upload = UploadFile(file=io.BytesIO(b"\x00" * 4096), filename="part.stl")
        with mock.patch.object(upload, "read", side_effect=asyncio.CancelledError()):
            exc, created = self._analyze_recording_temp_paths(upload)

        self.assertIsInstance(exc, asyncio.CancelledError)
        self.assertEqual(len(created), 1)
        self.assertFalse(os.path.exists(created[0]), f"leaked temp file: {created[0]}")


def _asgi_post(path, fields, file_bytes=None, client_ip="198.51.100.1", headers=None):
    """POST multipart form data through the real ASGI app (main.app), so
    FastAPI's own request validation runs -- httpx/TestClient aren't
    installed in this venv. Returns (status_code, body_bytes). If the app
    raises after ServerErrorMiddleware has sent a 500, the 500 is returned."""
    boundary = "dfm-test-boundary"
    parts = [
        f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
        for k, v in fields.items()
    ]
    if file_bytes is not None:
        parts.append(
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="part.stl"\r\n'
            f'Content-Type: application/octet-stream\r\n\r\n'.encode() + file_bytes + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode())
    body = b"".join(parts)
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": "POST", "scheme": "http", "path": path, "raw_path": path.encode(),
        "root_path": "", "query_string": b"",
        "headers": [
            (b"host", b"testserver"),
            (b"content-type", f"multipart/form-data; boundary={boundary}".encode()),
            (b"content-length", str(len(body)).encode()),
            *[(k.lower().encode(), v.encode("latin-1")) for k, v in (headers or {}).items()],
        ],
        "client": (client_ip, 50000), "server": ("testserver", 80),
    }
    result = {"status": None, "body": b""}

    async def run():
        done = asyncio.Event()
        sent = False

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            await done.wait()
            return {"type": "http.disconnect"}

        async def send(message):
            if message["type"] == "http.response.start":
                result["status"] = message["status"]
            elif message["type"] == "http.response.body":
                result["body"] += message.get("body", b"")
                if not message.get("more_body", False):
                    done.set()

        try:
            await main.app(scope, receive, send)
        except Exception:
            if result["status"] is None:
                raise

    asyncio.run(run())
    return result["status"], result["body"]


class TestSampleCountBounds(unittest.TestCase):
    """/thin-walls `samples` and /analyze `thinWallSamples` are bounded
    (DFM-Engine B13). Each value becomes a surface sample and a ray cast, so
    an unbounded count let one request exhaust memory. Out-of-range values
    must be rejected with 422 by FastAPI's validation, before any sampling."""

    _ip_counter = 0

    def setUp(self):
        analysis_cache._cache.clear()
        self.stl = trimesh.creation.box(extents=[20, 20, 20]).export(file_type="stl")

    def _post(self, path, **fields):
        # A fresh client IP per request keeps the app's shared rate limiter
        # out of these tests.
        TestSampleCountBounds._ip_counter += 1
        n = TestSampleCountBounds._ip_counter
        return _asgi_post(path, fields, self.stl, client_ip=f"198.51.{n // 250}.{n % 250 + 1}")

    def _assert_rejected_without_sampling(self, path, **fields):
        from unittest import mock
        with mock.patch("trimesh.sample.sample_surface",
                        side_effect=AssertionError("sample_surface must not run")) as spy:
            status, body = self._post(path, **fields)
        self.assertEqual(status, 422, body)
        spy.assert_not_called()

    def _assert_accepted_with(self, path, expected_count, **fields):
        from unittest import mock
        with mock.patch("trimesh.sample.sample_surface", wraps=trimesh.sample.sample_surface) as spy:
            status, body = self._post(path, **fields)
        self.assertEqual(status, 200, body)
        self.assertEqual(spy.call_args.args[1], expected_count)

    def test_limit_is_well_above_the_default(self):
        from checks.wall_thickness import MAX_SAMPLE_COUNT
        self.assertGreaterEqual(MAX_SAMPLE_COUNT, 10 * 1000)

    def test_thin_walls_rejects_a_huge_sample_count(self):
        self._assert_rejected_without_sampling("/thin-walls", samples=100_000_000)

    def test_thin_walls_rejects_one_over_the_limit(self):
        from checks.wall_thickness import MAX_SAMPLE_COUNT
        self._assert_rejected_without_sampling("/thin-walls", samples=MAX_SAMPLE_COUNT + 1)

    def test_thin_walls_rejects_zero_and_negative_counts(self):
        self._assert_rejected_without_sampling("/thin-walls", samples=0)
        self._assert_rejected_without_sampling("/thin-walls", samples=-5)

    def test_thin_walls_accepts_the_default_and_the_limit(self):
        from checks.wall_thickness import MAX_SAMPLE_COUNT
        self._assert_accepted_with("/thin-walls", 1000)
        self._assert_accepted_with("/thin-walls", MAX_SAMPLE_COUNT, samples=MAX_SAMPLE_COUNT)

    def test_analyze_rejects_a_huge_thin_wall_sample_count(self):
        self._assert_rejected_without_sampling("/analyze", thinWallSamples=100_000_000)

    def test_analyze_rejects_one_over_the_limit_and_zero(self):
        from checks.wall_thickness import MAX_SAMPLE_COUNT
        self._assert_rejected_without_sampling("/analyze", thinWallSamples=MAX_SAMPLE_COUNT + 1)
        self._assert_rejected_without_sampling("/analyze", thinWallSamples=0)

    def test_analyze_accepts_the_default_and_the_limit(self):
        from checks.wall_thickness import MAX_SAMPLE_COUNT
        self._assert_accepted_with("/analyze", 1000)
        analysis_cache._cache.clear()
        self._assert_accepted_with("/analyze", MAX_SAMPLE_COUNT, thinWallSamples=MAX_SAMPLE_COUNT)


class TestInternalKeyCheck(unittest.TestCase):
    """The x-internal-key exemption from the rate limit is compared in
    constant time and never matches when either side is empty (DFM-Engine B13)."""

    KEY = "correct-internal-key"

    def _key(self, value):
        from unittest import mock
        import rate_limit
        return mock.patch.object(rate_limit, "_INTERNAL_KEY", value)

    def test_correct_key_is_exempt(self):
        import rate_limit
        with self._key(self.KEY):
            self.assertTrue(rate_limit.is_internal_caller(self.KEY))

    def test_wrong_key_is_not_exempt(self):
        import rate_limit
        with self._key(self.KEY):
            self.assertFalse(rate_limit.is_internal_caller("wrong-internal-key"))
            self.assertFalse(rate_limit.is_internal_caller(self.KEY + "x"))
            self.assertFalse(rate_limit.is_internal_caller(self.KEY[:-1]))

    def test_empty_header_with_empty_configured_key_is_not_exempt(self):
        import rate_limit
        for configured in ("", None):
            with self._key(configured):
                self.assertFalse(rate_limit.is_internal_caller(""))
                self.assertFalse(rate_limit.is_internal_caller(None))

    def test_missing_header_is_not_exempt(self):
        import rate_limit
        with self._key(self.KEY):
            self.assertFalse(rate_limit.is_internal_caller(None))
            self.assertFalse(rate_limit.is_internal_caller(""))

    def test_non_ascii_header_is_rejected_not_an_error(self):
        # Starlette decodes headers as latin-1, so a client can send
        # characters that make hmac.compare_digest raise TypeError on str.
        import rate_limit
        with self._key(self.KEY):
            self.assertFalse(rate_limit.is_internal_caller("\xe9t\xe9"))

    def test_comparison_uses_hmac_compare_digest(self):
        import hmac
        from unittest import mock
        import rate_limit
        with self._key(self.KEY), \
                mock.patch("rate_limit.hmac.compare_digest", wraps=hmac.compare_digest) as spy:
            self.assertTrue(rate_limit.is_internal_caller(self.KEY))
            self.assertFalse(rate_limit.is_internal_caller("wrong-internal-key"))
        self.assertEqual(spy.call_count, 2)

    def _dispatch_codes(self, header_value, count):
        import rate_limit
        from starlette.requests import Request
        from starlette.responses import Response

        middleware = rate_limit.RateLimitMiddleware(app=lambda scope, receive, send: None)

        async def call_next(request):
            return Response("ok")

        headers = [] if header_value is None else [(b"x-internal-key", header_value)]

        def request():
            return Request({"type": "http", "method": "POST", "path": "/thin-walls",
                            "headers": headers, "client": ("203.0.113.9", 50000), "query_string": b""})

        async def run():
            return [(await middleware.dispatch(request(), call_next)).status_code for _ in range(count)]

        return asyncio.run(run())

    def test_middleware_exempts_only_the_correct_key(self):
        import hmac
        from unittest import mock
        import rate_limit
        over = rate_limit.MAX_REQUESTS_PER_WINDOW + 1
        with self._key(self.KEY), \
                mock.patch("rate_limit.hmac.compare_digest", wraps=hmac.compare_digest) as spy:
            self.assertEqual(self._dispatch_codes(self.KEY.encode(), over), [200] * over)
            self.assertTrue(spy.called)
            self.assertEqual(self._dispatch_codes(b"wrong-internal-key", over)[-1], 429)
            self.assertEqual(self._dispatch_codes("\xe9t\xe9".encode("latin-1"), over)[-1], 429)
        with self._key(""):
            self.assertEqual(self._dispatch_codes(b"", over)[-1], 429)
