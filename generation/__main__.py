"""Generate a small SynLoc RGB-D dataset from procedural rules."""

import argparse
from collections import Counter
import hashlib
import json
import shutil
from pathlib import Path

import h5py
import numpy as np
from PIL import Image
import yaml

from .geometry import candidates, corner_candidates, intrinsics, overlap, rejection, view_quality

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    parser.add_argument("--rules", type=Path)
    parser.add_argument("--osm", type=Path, required=True, help="OpenStreetMap XML snapshot with map bounds")
    parser.add_argument("--scene-only", action="store_true", help="Export the scene without capturing candidate pairs")
    parser.add_argument("--config", type=Path, default=HERE.parent / "configs/synloc_default.yaml")
    parser.add_argument("--sampling", choices=("auto", "corner", "grid"), default="auto",
                        help="Auto uses the corner for the bundled Paris map and default rules")
    parser.add_argument("--corner-count", type=int, default=360, help="Number of corner candidates")
    parser.add_argument("--strategy", choices=("wander", "zoom", "both"), help="Override the configured offset strategy")
    parser.add_argument("--backend", choices=("cpu", "airsim"), default="cpu")
    parser.add_argument("--airsim-host", default="127.0.0.1")
    parser.add_argument("--size", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"), default=(960, 540))
    args = parser.parse_args()
    width, height = args.size
    if min(width, height) < 1:
        parser.error("Image dimensions must be positive")
    if args.corner_count < 1:
        parser.error("--corner-count must be positive")
    preset = json.loads((HERE / "paris_corner.json").read_text())
    source_hash = hashlib.sha256(args.osm.read_bytes()).hexdigest()
    matching_map = source_hash == preset["source_sha256"]
    use_corner = args.sampling == "corner" or (
        args.sampling == "auto" and matching_map and not args.rules and not args.strategy
    )
    if use_corner and not matching_map:
        parser.error("corner sampling requires the bundled Paris map snapshot")
    if use_corner and args.strategy not in (None, "wander"):
        parser.error("corner sampling uses Wander; use --sampling grid for Zoom or both")
    sampling = "corner" if use_corner else "grid"
    config = yaml.safe_load(args.config.read_text())
    default_strategy = config["offset_pose"]["default_strategy"]
    if not use_corner and args.strategy is None and default_strategy not in ("wander", "zoom", "both"):
        parser.error("offset_pose.default_strategy must be wander, zoom or both")
    strategy = "wander" if use_corner else args.strategy or default_strategy
    modes = ("wander", "zoom") if strategy == "both" else (strategy,)
    rules_path = args.rules or HERE / "gis_rules.yaml"
    rules = yaml.safe_load(rules_path.read_text())
    if args.rules:
        defaults = yaml.safe_load((HERE / "gis_rules.yaml").read_text())
        rules.setdefault("capture_building_clearance_m", defaults["capture_building_clearance_m"])
        rules["view_quality"] = defaults["view_quality"] | rules.get("view_quality", {})
    config["offset_pose"]["default_strategy"] = strategy
    config["initial_pose"]["height_range_m"] = rules["height_range_m"]
    config["wander_look_at_m"] = rules["wander_look_at_m"]
    near, far = config["camera"]["depth_clip_m"]
    k = intrinsics(width, height, config["camera"]["hfov_deg"])
    from .daylight import prepare_daylight
    from .gis import build_gis_scene, capture_anchors, export_layout, export_mesh
    from .mesh_render import render_mesh

    (triangles, colors), metadata, layout = build_gis_scene(args.osm, rules)
    xmin, ymin, xmax, ymax = metadata["bounds_m"]
    inset = min(rules["capture_inset_m"], (xmax - xmin) / 4, (ymax - ymin) / 4)
    bounds = [xmin + inset, ymin + inset, xmax - inset, ymax - inset]
    daylight = None if args.scene_only or args.backend != "cpu" else prepare_daylight(triangles)
    metadata["appearance"] = "procedural_daylight" if daylight is not None else "base_materials"

    capture = None
    if args.backend == "airsim" and not args.scene_only:
        from .airsim_capture import AirSimCapture

        capture = AirSimCapture(args.airsim_host, width, height, near, far, config["camera"]["hfov_deg"])

    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    for folder in ("image", "depth", "index"):
        (root / folder).mkdir()
    metadata["input_sha256"] = source_hash
    metadata["capture_bounds_m"] = bounds
    export_mesh(triangles, colors, root / "street.obj")
    export_layout(layout, metadata["bounds_m"], root / "layout.png")
    shutil.copyfile(args.osm, root / "source.osm")
    (root / "scene.json").write_text(json.dumps(metadata, indent=2) + "\n")
    (root / "rules.yaml").write_text(yaml.safe_dump(rules, sort_keys=False))
    (root / "capture_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    if args.scene_only:
        return
    metadata["sampling"] = sampling
    if use_corner:
        metadata["corner_preset"] = preset
        metadata["corner_count"] = args.corner_count
        planned_pairs = corner_candidates(np.asarray(preset["world_to_camera"]),
                                          args.corner_count, rules["seed"])
    else:
        anchors = capture_anchors(layout, bounds, config["initial_pose"]["grid_step_m"],
                                  rules["capture_building_clearance_m"])
        metadata["capture_anchors_xy_m"] = [anchor.tolist() for anchor in anchors]
        planned_pairs = candidates(anchors, config, rules["seed"], modes)
    (root / "scene.json").write_text(json.dumps(metadata, indent=2) + "\n")
    poses, calibration, images, depths, pairs = [], [], [], [], []
    counts = Counter()
    with (root / "candidates.jsonl").open("w") as log:
        for index, (mode, first, second) in enumerate(planned_pairs):
            frames = []
            for planned_pose in (first, second):
                if capture is None:
                    rgb, depth = render_mesh(triangles, colors, planned_pose, k, width, height, near, far,
                                             daylight=daylight)
                    frames.append((rgb, depth, planned_pose, k))
                else:
                    frames.append(capture(planned_pose))
            (_, d0, t0, k0), (_, d1, t1, k1) = frames
            forward = overlap(d0, d1, t0, t1, k0, k1)
            backward = overlap(d1, d0, t1, t0, k1, k0)
            qualities = [view_quality(depth, pose, matrix, rules["view_quality"])
                         for depth, pose, matrix in ((d0, t0, k0), (d1, t1, k1))]
            covisibility_reason = rejection(forward, backward, config["covisibility_filter"])
            reason = next((quality["reason"] for quality in qualities if quality["reason"]),
                          covisibility_reason)
            counts[reason or "accepted"] += 1
            counts[f"{mode}_candidates"] += 1
            record = dict(candidate=index, strategy=mode, overlap_0_to_1=forward,
                          overlap_1_to_0=backward, accepted=reason is None, rejection=reason,
                          view_quality=qualities, covisibility_rejection=covisibility_reason,
                          poses=[t0.tolist(), t1.tolist()])
            if reason is None:
                ids = [len(images), len(images) + 1]
                record["image_ids"] = ids
                for frame_id, (rgb, depth, pose, matrix) in zip(ids, frames):
                    image_path = f"image/img{frame_id}.png"
                    depth_path = f"depth/img{frame_id}.h5"
                    Image.fromarray(rgb).save(root / image_path)
                    with h5py.File(root / depth_path, "w") as file:
                        file.create_dataset("depth", data=depth, compression="gzip", compression_opts=1)
                    poses.append(pose)
                    calibration.append(matrix)
                    images.append(image_path)
                    depths.append(depth_path)
                pairs.append((tuple(ids), max(forward, backward)))
            log.write(json.dumps(record) + "\n")
    # RoMa's loader expects ((image_id0, image_id1), scalar_overlap) here.
    pair_infos = np.empty((len(pairs), 2), dtype=object)
    for index, (ids, score) in enumerate(pairs):
        pair_infos[index, 0] = ids
        pair_infos[index, 1] = score
    np.savez(root / "index/demo.npz", poses=np.asarray(poses).reshape(-1, 4, 4),
             intrinsics=np.asarray(calibration).reshape(-1, 3, 3),
             image_paths=np.asarray(images, dtype=str), depth_paths=np.asarray(depths, dtype=str),
             pair_infos=pair_infos)
    summary = dict(backend=args.backend, sampling=sampling, seed=rules["seed"], resolution=[width, height],
                   candidates=sum(counts[f"{mode}_candidates"] for mode in modes), images=len(images),
                   accepted=counts["accepted"], low_overlap=counts["low_overlap"],
                   imbalance=counts["imbalance"],
                   view_quality_rejections={reason: counts[reason] for reason in
                                            ("close_obstruction", "near_facade", "sparse_geometry", "ground_dominated")},
                   per_strategy={mode: counts[f"{mode}_candidates"] for mode in modes})
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
