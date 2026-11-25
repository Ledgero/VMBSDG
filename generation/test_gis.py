import unittest

import numpy as np
from shapely.geometry import Polygon

from generation.gis import Mesh
from generation.geometry import camera_pose, intrinsics
from generation.mesh_render import render_mesh


class GISGeometryTests(unittest.TestCase):
    def test_roof_mesh_preserves_courtyard(self):
        mesh = Mesh()
        shape = Polygon([(0, 0), (8, 0), (8, 8), (0, 8)],
                        [[(2, 2), (6, 2), (6, 6), (2, 6)]])
        mesh.surface(shape, 1, (200, 100, 50))
        triangles, _ = mesh.arrays()
        xy = triangles[:, :, :2]
        area = sum(Polygon(t).area for t in xy)
        self.assertAlmostEqual(area, shape.area)
        self.assertTrue(all(shape.covers(Polygon(t)) for t in xy))

    def test_rasterizer_outputs_optical_axis_depth(self):
        triangles = np.array([[[5, -10, -10], [5, 10, -10], [5, 0, 10]]], dtype=float)
        rgb, depth = render_mesh(triangles, np.array([[50, 100, 150]], dtype=np.uint8),
                                 camera_pose([0, 0, 0], 0, 0, 0), intrinsics(9, 9, 90),
                                 9, 9, .1, 100.)
        self.assertAlmostEqual(depth[4, 4], 5)
        np.testing.assert_array_equal(rgb[4, 4], [50, 100, 150])

    def test_fixed_map_keeps_layout_when_wall_rules_change(self):
        from pathlib import Path
        import yaml
        from generation.gis import build_gis_scene

        folder = Path(__file__).parent
        rules = yaml.safe_load((folder / "gis_rules.yaml").read_text())
        source = folder / "maps/berlin.osm"
        (vertices, colors), meta, layout = build_gis_scene(source, rules)
        self.assertGreater(meta["feature_counts"]["trees"], 0)
        for style in rules["gis_styles"].values():
            style["wall_color"] = [10, 20, 30]
        (new_vertices, new_colors), _, new_layout = build_gis_scene(source, rules)
        self.assertEqual(layout, new_layout)
        np.testing.assert_array_equal(vertices, new_vertices)
        self.assertFalse(np.array_equal(colors, new_colors))

    def test_daylight_changes_rgb_and_preserves_depth(self):
        from generation.daylight import prepare_daylight

        triangles = np.array([[[5, -10, -10], [5, 10, -10], [5, 0, 10]]], dtype=float)
        colors = np.array([[135, 100, 85]], dtype=np.uint8)
        pose = camera_pose([0, 0, 0], 0, 0, 0)
        k = intrinsics(15, 11, 90)
        plain, depth = render_mesh(triangles, colors, pose, k, 15, 11, .1, 100.)
        lit, lit_depth = render_mesh(triangles, colors, pose, k, 15, 11, .1, 100.,
                                     daylight=prepare_daylight(triangles, 96))
        np.testing.assert_array_equal(depth, lit_depth)
        self.assertFalse(np.array_equal(plain, lit))

    def test_shadow_map_stores_nearest_sun_visible_surface(self):
        from generation.daylight import _shadow_map

        near = np.array([[1., 1., 2.], [7., 1., 2.], [1., 7., 2.]])
        far = near.copy()
        far[:, 2] = 9.
        depth = _shadow_map(np.stack([near, far]), np.eye(3), 9)
        self.assertEqual(depth[2, 2], 2.)
        self.assertEqual(depth[8, 8], 0.)

    def test_recessed_window_has_metric_depth(self):
        from generation.gis import _building

        mesh = Mesh()
        shape = Polygon([(5, -1.5), (9, -1.5), (9, 1.5), (5, 1.5)])
        style = {"floor_height_m": 3.2, "floors": [1, 1], "window_spacing_m": 3.,
                 "wall_color": (180, 170, 160), "roof_color": (100, 100, 100),
                 "window_color": (50, 80, 120), "window_recess_m": .2}
        _building(mesh, shape, {}, style, np.random.default_rng(42))
        pose = camera_pose([0, -.5, 1.5], 0, 0, 0)
        _, depth = render_mesh(*mesh.arrays(), pose, intrinsics(20, 20, 90), 20, 20, .1, 100.)
        self.assertAlmostEqual(depth[10, 10], 5.2, places=5)
        self.assertAlmostEqual(depth[10, 8], 5., places=5)

    def test_road_anchors_do_not_start_in_buildings(self):
        from shapely.geometry import Point, box

        from generation.gis import capture_anchors

        road = box(0, 0, 50, 10)
        building = box(0, 8, 50, 30)
        anchors = capture_anchors([("roads", road), ("buildings", building)], (0, 0, 50, 30), 10, 2)
        self.assertGreater(len(anchors), 1)
        for anchor in anchors:
            self.assertTrue(road.covers(Point(anchor)))
            self.assertGreaterEqual(building.distance(Point(anchor)), 2)
