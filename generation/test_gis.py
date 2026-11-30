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

    def test_cfg_storeys_and_glass_area(self):
        from generation.gis import _building

        mesh = Mesh()
        footprint = Polygon([(0, 0), (10, 0), (10, 10), (0, 10)])
        style = dict(floor_height_m=3, ground_floor_height_m=4.5, floors=[2, 2],
                     window_spacing_m=2.5, window_to_wall_ratio=.5, wall_color=[200, 200, 200],
                     roof_color=[90, 90, 90], window_color=[50, 80, 120])
        _building(mesh, footprint, {}, style, np.random.default_rng(42))
        triangles, colors = mesh.arrays()
        self.assertAlmostEqual(triangles[:, :, 2].max(), 7.5)
        glass = triangles[(colors == style["window_color"]).all(axis=1)]
        self.assertGreater(glass[:, :, 2].min(), 4.5)
        area = np.linalg.norm(np.cross(glass[:, 1]-glass[:, 0], glass[:, 2]-glass[:, 0]), axis=1).sum()/2
        self.assertAlmostEqual(area / (footprint.length * 3), .5)

    def test_city_weights_are_seeded_and_select_only_enabled_styles(self):
        from generation.gis import _style_selector

        rules = dict(building_style_weights={"commercial": .6, "apartments": .3, "landscape": .1, "disabled": 0},
                     gis_styles={key: {} for key in ("commercial", "apartments", "landscape", "disabled")})
        first = _style_selector(rules, np.random.default_rng(42))
        second = _style_selector(rules, np.random.default_rng(42))
        choices = [first("yes") for _ in range(100)]
        self.assertEqual(choices, [second("yes") for _ in range(100)])
        self.assertEqual(set(choices), {"commercial", "apartments", "landscape"})

    def test_density_places_seeded_trees_off_the_road(self):
        from shapely.geometry import box

        from generation.gis import _green_tree_points

        road = box(0, 0, 12, 100)
        green = box(0, 0, 100, 100)
        layout = [("green_areas", green)]
        low = list(_green_tree_points(layout, road, .2, np.random.default_rng(42)))
        high = list(_green_tree_points(layout, road, 1., np.random.default_rng(42)))
        self.assertGreater(len(low), 0)
        self.assertGreater(len(high), len(low))
        self.assertTrue(all(green.covers(point) and point.distance(road) >= 3 for point in high))

    def test_city_simplifies_footprints_in_the_generation_path(self):
        from pathlib import Path
        import yaml
        from generation.gis import build_gis_scene

        folder = Path(__file__).parent
        rules = yaml.safe_load((folder.parent / "configs/cfg_rules_city.yaml").read_text())
        source = folder / "maps/paris.osm"
        (vertices, _), scene, simplified = build_gis_scene(source, rules)
        rules["footprint_simplify_m"] = 0
        _, _, original = build_gis_scene(source, rules)
        size = lambda layout: sum(len(poly.exterior.coords) for kind, poly in layout if kind == "buildings")
        self.assertLess(size(simplified), size(original))
        self.assertEqual(sum(scene["building_style_counts"].values()), scene["feature_counts"]["buildings"])
        self.assertTrue(np.isfinite(vertices).all())
