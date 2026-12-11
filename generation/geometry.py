"""Camera sampling and source-pixel overlap following Algorithm 1."""

import numpy as np


def camera_pose(center, roll, pitch, yaw):
    """Return world-to-optical pose for an active XYZ camera orientation."""
    sr, sp, sy = np.sin(np.deg2rad([roll, pitch, yaw]))
    cr, cp, cy = np.cos(np.deg2rad([roll, pitch, yaw]))
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    # World +Z is up. Local forward/right/up become optical z/x/-y.
    optical = np.array([[0, 1, 0], [0, 0, -1], [1, 0, 0]])
    pose = np.eye(4)
    pose[:3, :3] = optical @ (rz @ ry @ rx).T
    pose[:3, 3] = -pose[:3, :3] @ center
    return pose


def intrinsics(width, height, hfov):
    focal = width / (2 * np.tan(np.deg2rad(hfov) / 2))
    return np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])


def pixel_grid(width, height):
    y, x = np.indices((height, width))
    return np.stack([x.ravel(), y.ravel(), np.ones(width * height)])


def overlap(source, target, t0, t1, k0, k1=None):
    """Count valid source projections, normalized by the full source image."""
    k1 = k0 if k1 is None else k1
    valid = np.isfinite(source.ravel()) & (source.ravel() > 0)
    rays = np.linalg.solve(k0, pixel_grid(source.shape[1], source.shape[0])[:, valid])
    relative = t1 @ np.linalg.inv(t0)
    points = relative[:3, :3] @ (rays * source.ravel()[valid]) + relative[:3, 3:4]
    projected = k1 @ points[:, points[2] > 0]
    xy = projected[:2] / projected[2]
    # Integer truncation for target depth lookup with floating-point stability on integer boundaries.
    xy = np.round(xy, decimals=9)
    height, width = target.shape
    inside = (xy[0] >= 0) & (xy[0] < width) & (xy[1] >= 0) & (xy[1] < height)
    x, y = np.floor(xy[:, inside]).astype(int)
    sampled = target[y, x]
    return float(np.count_nonzero(np.isfinite(sampled) & (sampled > 0)) / source.size)


def rejection(first, second, limits):
    low, high = sorted((first, second))
    if high < limits["tau_max"] or low < limits["tau_min"] or low == 0:
        return "low_overlap"
    if high > limits["rho"] * low:
        return "imbalance"
    return None


def candidates(anchors, config, seed, modes):
    rng = np.random.default_rng(seed)
    setup = config["initial_pose"]
    angles = setup["euler_sampling"]
    h_min, h_max = setup["height_range_m"]
    steps = setup["vertical_step_m"]
    heights = [h_min]
    while heights[-1] < h_max:
        fraction = (heights[-1] - h_min) / (h_max - h_min)
        step = steps["min"] + fraction * (steps["max"] - steps["min"])
        heights.append(min(heights[-1] + step, h_max))
    for height in heights:
        for x, y in anchors:
            center = np.array([x, y, height])
            for base in angles["base_angle_deg"]:
                roll = rng.uniform(-angles["roll_b_deg"], angles["roll_b_deg"])
                pitch = rng.uniform(-angles["pitch_a_deg"], angles["pitch_a_deg"])
                yaw = base + rng.uniform(0, angles["yaw_cap_c_deg"])
                first = camera_pose(center, roll, pitch, yaw)
                for mode in modes:
                    options = config["offset_pose"][mode]
                    if mode == "wander":
                        azimuth = np.deg2rad(rng.uniform(*options["azimuth_deg"]))
                        radius = rng.uniform(*options["radius_m"])
                        offset = center + radius * np.array([np.cos(azimuth), np.sin(azimuth), 0])
                        aim = center + config["wander_look_at_m"] * first[2, :3] - offset
                        jitter = rng.choice([-1, 1]) * rng.uniform(*options["jitter_deg"])
                        heading = np.rad2deg(np.arctan2(aim[1], aim[0])) + jitter
                        elevation = -np.rad2deg(np.arctan2(aim[2], np.hypot(*aim[:2])))
                        second = camera_pose(offset, roll, elevation, heading)
                    else:
                        interval = options["angle_interval_deg"]
                        heading = yaw + interval * rng.integers(round(360 / interval))
                        elevation = rng.uniform(-options["pitch_a_deg"], options["pitch_a_deg"])
                        forward = camera_pose(center, roll, elevation, heading)[2, :3]
                        offset = center + rng.uniform(*options["forward_distance_m"]) * forward
                        second = camera_pose(offset, roll, elevation, heading)
                    yield mode, first, second


def view_quality(depth, pose, calibration, limits):
    """Measure obstruction, nearby facades, and ground coverage on a fixed-size grid."""
    height, width = depth.shape
    y = np.linspace(0, height - 1, min(height, 48), dtype=int)
    x = np.linspace(0, width - 1, min(width, 64), dtype=int)
    sampled = depth[np.ix_(y, x)]
    valid = np.isfinite(sampled) & (sampled > 0)
    center = sampled[len(y)//3:2*len(y)//3, len(x)//3:2*len(x)//3]
    close_center = float(np.count_nonzero((center > 0) & (center < limits["center_clearance_m"]))
                         / max(1, center.size))
    u, v = np.meshgrid((x-calibration[0, 2])/calibration[0, 0],
                       (y-calibration[1, 2])/calibration[1, 1])
    points = np.stack((u, v, np.ones_like(u)), axis=-1) * sampled[..., None]
    normals = np.cross(points[:-1, 1:] - points[:-1, :-1],
                       points[1:, :-1] - points[:-1, :-1])
    magnitude = np.linalg.norm(normals, axis=-1)
    vertical = np.abs(normals @ pose[:3, 2]) < .35 * magnitude
    cells = valid[:-1, :-1] & valid[:-1, 1:] & valid[1:, :-1]
    near = (sampled[:-1, :-1] < limits["facade_distance_m"])
    nearby_facade = float(np.count_nonzero(cells & near & vertical) / max(1, cells.size))
    world_z = (points - pose[:3, 3]) @ pose[:3, 2]
    ground = valid & (np.abs(world_z) <= limits.get("ground_height_tolerance_m", .23))
    ground_fraction = float(ground.mean())
    valid_fraction = float(valid.mean())
    if valid_fraction < limits["min_valid_fraction"]:
        reason = "sparse_geometry"
    elif close_center >= .5:
        reason = "close_obstruction"
    elif ground_fraction >= limits.get("max_ground_fraction", np.inf):
        reason = "ground_dominated"
    elif nearby_facade >= limits["max_near_facade_fraction"]:
        reason = "near_facade"
    else:
        reason = None
    return dict(reason=reason, nearby_facade_fraction=nearby_facade,
                close_center_fraction=close_center, valid_fraction=valid_fraction,
                ground_fraction=ground_fraction)


def _yaw_and_shift(pose, yaw_deg, shift):
    rotation = pose[:3, :3]
    center = -rotation.T @ pose[:3, 3] + shift
    cosine, sine = np.cos(np.deg2rad(yaw_deg)), np.sin(np.deg2rad(yaw_deg))
    world_yaw = np.array([[cosine, -sine, 0], [sine, cosine, 0], [0, 0, 1]])
    result = np.eye(4)
    result[:3, :3] = rotation @ world_yaw.T
    result[:3, 3] = -result[:3, :3] @ center
    return result


def corner_candidates(base_poses, count, seed):
    first, second = base_poses
    rng = np.random.default_rng(seed)
    for _ in range(count):
        shared_yaw = rng.uniform(-12, 12)
        dx, dy = rng.uniform(-.4, .4, 2)
        second_yaw = rng.uniform(-12, 12)
        yield ("wander", _yaw_and_shift(first, shared_yaw, np.zeros(3)),
               _yaw_and_shift(second, shared_yaw + second_yaw, np.array([dx, dy, 0.])))
