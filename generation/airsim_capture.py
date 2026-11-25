"""Capture registered Scene and DepthPlanar frames from AirSim ComputerVision."""

from io import BytesIO

import numpy as np
from PIL import Image

from .geometry import intrinsics

# Demo world (Z up) and OpenCV optical frame conversions at the API boundary.
WORLD_TO_NED = np.diag([1, 1, -1])
OPTICAL_TO_FRD = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])


class AirSimCapture:
    def __init__(self, host, width, height, near, far, hfov):
        import airsim
        from scipy.spatial.transform import Rotation

        self.airsim = airsim
        self.rotation = Rotation
        self.client = airsim.VehicleClient(ip=host)
        self.client.confirmConnection()
        self.width, self.height, self.near, self.far = width, height, near, far
        self.client.simSetCameraFov("0", hfov)
        self.k = intrinsics(width, height, hfov)

    def __call__(self, pose):
        airsim = self.airsim
        center = -pose[:3, :3].T @ pose[:3, 3]
        ned_rotation = WORLD_TO_NED @ pose[:3, :3].T @ OPTICAL_TO_FRD.T
        quat = self.rotation.from_matrix(ned_rotation).as_quat()
        self.client.simSetVehiclePose(
            airsim.Pose(airsim.Vector3r(*(WORLD_TO_NED @ center).tolist()), airsim.Quaternionr(*quat.tolist())), True
        )
        self.client.simPause(True)
        try:
            scene, planar = self.client.simGetImages([
                airsim.ImageRequest("0", airsim.ImageType.Scene, False, True),
                airsim.ImageRequest("0", airsim.ImageType.DepthPlanar, True, False),
            ])
        finally:
            self.client.simPause(False)
        if any((frame.width, frame.height) != (self.width, self.height) for frame in (scene, planar)):
            raise RuntimeError("Set Scene and DepthPlanar dimensions to match --size in AirSim settings.json")
        rgb = np.asarray(Image.open(BytesIO(bytes(scene.image_data_uint8))).convert("RGB"))
        depth = np.asarray(planar.image_data_float, dtype=np.float32).reshape(self.height, self.width)
        depth[~np.isfinite(depth) | (depth < self.near) | (depth >= self.far)] = 0
        orientation = planar.camera_orientation
        rotation = self.rotation.from_quat(
            [orientation.x_val, orientation.y_val, orientation.z_val, orientation.w_val]
        ).as_matrix()
        position = planar.camera_position
        actual = np.eye(4)
        actual[:3, :3] = OPTICAL_TO_FRD.T @ rotation.T @ WORLD_TO_NED
        actual[:3, 3] = -OPTICAL_TO_FRD.T @ rotation.T @ [position.x_val, position.y_val, position.z_val]
        return rgb, depth, actual, self.k
