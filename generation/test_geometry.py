import unittest

import numpy as np

from generation.geometry import camera_pose, overlap, rejection


class GeometryTests(unittest.TestCase):
    def test_zero_yaw_faces_world_x(self):
        pose = camera_pose([2, 3, 4], 0, 0, 0)
        np.testing.assert_allclose(pose @ [2, 3, 4, 1], [0, 0, 0, 1])
        np.testing.assert_allclose(pose @ [7, 3, 4, 1], [0, 0, 5, 1])

    def test_projection_counts_source_pixels_and_masks_zero_depth(self):
        depth = np.ones((4, 4))
        depth[0] = 0
        self.assertEqual(overlap(depth, depth, np.eye(4), np.eye(4), np.eye(3)), .75)
        moved = np.eye(4)
        moved[0, 3] = 10
        self.assertEqual(overlap(depth, depth, np.eye(4), moved, np.eye(3)), 0)

    def test_admission_boundaries(self):
        limits = dict(tau_max=.1, tau_min=.02, rho=10)
        self.assertIsNone(rejection(.02, .2, limits))
        self.assertEqual(rejection(.21, .02, limits), "imbalance")
        self.assertEqual(rejection(0, 0, limits), "low_overlap")


class AirSimTests(unittest.TestCase):
    def test_requests_registered_rgb_and_planar_depth_and_returns_world_pose(self):
        from io import BytesIO
        from types import SimpleNamespace
        from unittest.mock import Mock, patch

        from PIL import Image

        from generation.airsim_capture import AirSimCapture

        client = Mock()
        def frame(**kwargs):
            return SimpleNamespace(width=4, height=3, **kwargs)

        encoded = BytesIO()
        Image.new("RGB", (4, 3), (30, 50, 70)).save(encoded, format="PNG")
        client.simGetImages.return_value = [
            frame(image_data_uint8=encoded.getvalue()),
            frame(image_data_float=[5.] * 12,
                  camera_position=SimpleNamespace(x_val=2, y_val=3, z_val=-4),
                  camera_orientation=SimpleNamespace(x_val=0, y_val=0, z_val=0, w_val=1)),
        ]
        airsim = SimpleNamespace(
            VehicleClient=Mock(return_value=client), ImageType=SimpleNamespace(Scene=0, DepthPlanar=1),
            ImageRequest=Mock(side_effect=lambda *args: args), Pose=Mock(),
            Quaternionr=Mock(), Vector3r=Mock(),
        )
        with patch.dict("sys.modules", airsim=airsim):
            capture = AirSimCapture("localhost", 4, 3, .1, 100, 90)
            planned = camera_pose([2, 3, 4], 0, 0, 0)
            rgb, depth, actual, k = capture(planned)
        np.testing.assert_allclose(actual, planned)
        np.testing.assert_allclose(depth, 5)
        np.testing.assert_array_equal(rgb[0, 0], [30, 50, 70])
        np.testing.assert_allclose(k.diagonal(), [2, 2, 1])
        airsim.Vector3r.assert_called_once_with(2., 3., -4.)
        client.simGetImages.assert_called_once_with([("0", 0, False, True), ("0", 1, True, False)])
        self.assertEqual([call.args for call in client.simPause.call_args_list], [(True,), (False,)])


class ViewQualityTests(unittest.TestCase):
    def test_near_wall_is_rejected_and_distant_wall_passes(self):
        from generation.geometry import intrinsics, view_quality

        limits = dict(center_clearance_m=3., facade_distance_m=18.,
                      max_near_facade_fraction=.60, min_valid_fraction=.18)
        pose = camera_pose([0, 0, 2], 0, 0, 0)
        k = intrinsics(64, 48, 90)
        self.assertEqual(view_quality(np.full((48, 64), 6.), pose, k, limits)["reason"], "near_facade")
        self.assertIsNone(view_quality(np.full((48, 64), 24.), pose, k, limits)["reason"])

    def test_ground_dominance_rejects_downward_view_but_not_a_roof(self):
        from generation.geometry import intrinsics, view_quality

        limits = dict(center_clearance_m=3., facade_distance_m=18.,
                      max_near_facade_fraction=.60, min_valid_fraction=.18,
                      max_ground_fraction=.55, ground_height_tolerance_m=.23)
        k = intrinsics(64, 36, 90)
        y = (np.arange(36)[:, None] - k[1, 2]) / k[1, 1]
        pose = camera_pose([0, 0, 7], 0, 40, 0)
        z_direction = y*pose[1, 2]+pose[2, 2]
        depth = np.broadcast_to(-7 / z_direction, (36, 64))
        ground = view_quality(depth, pose, k, limits)
        self.assertEqual(ground["reason"], "ground_dominated")
        self.assertAlmostEqual(ground["ground_fraction"], 1.)
        roof = view_quality(depth, camera_pose([0, 0, 27], 0, 40, 0), k, limits)
        self.assertIsNone(roof["reason"])
        self.assertAlmostEqual(roof["ground_fraction"], 0.)


class CornerSamplingTests(unittest.TestCase):
    def test_corner_jitter_preserves_first_center_and_supports_independent_second_yaw(self):
        from generation.geometry import corner_candidates

        first = camera_pose([40, -12, 2], 4, -3, -110)
        second = camera_pose([38, -9, 2], 4, -3, -75)
        draws = list(corner_candidates([first, second], 128, 42))
        repeat = list(corner_candidates([first, second], 128, 42))
        def center(p):
            return -p[:3, :3].T @ p[:3, 3]

        def yaw_delta(p, base):
            yaw = np.arctan2(p[2, 1], p[2, 0])-np.arctan2(base[2, 1], base[2, 0])
            return (np.degrees(yaw)+180) % 360-180

        self.assertEqual(len(draws), 128)
        for (mode, a, b), (_, ra, rb) in zip(draws, repeat):
            self.assertEqual(mode, "wander")
            np.testing.assert_array_equal(a, ra)
            np.testing.assert_array_equal(b, rb)
            np.testing.assert_allclose(center(a), center(first))
            offset = center(b) - center(second)
            self.assertLessEqual(np.max(np.abs(offset[:2])), .4)
            self.assertAlmostEqual(offset[2], 0)
            shared = yaw_delta(a, first)
            self.assertLessEqual(abs(shared), 12)
            self.assertLessEqual(abs(yaw_delta(b, second) - shared), 12)
            np.testing.assert_allclose(a[:3, 2], first[:3, 2])
            np.testing.assert_allclose(b[:3, 2], second[:3, 2])
        self.assertGreater(np.std([yaw_delta(b, second)-yaw_delta(a, first) for _, a, b in draws]), 3)
