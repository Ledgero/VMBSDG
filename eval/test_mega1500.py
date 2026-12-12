"""Evaluate a SynLoc RoMa checkpoint with the upstream MegaDepth-1500 benchmark."""

import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np

SCENES = ("0015_0.1_0.3.npz", "0015_0.3_0.5.npz", "0022_0.1_0.3.npz",
          "0022_0.3_0.5.npz", "0022_0.5_0.7.npz")


def load_scenes(data_root, index_paths, max_pairs=None):
    scenes = []
    remaining = max_pairs
    for path in index_paths:
        archive = np.load(path, allow_pickle=True)
        with (nullcontext(archive) if isinstance(archive, dict) else archive) as archive:
            scene = {key: archive[key] for key in ("image_paths", "intrinsics", "poses", "pair_infos")}
        rows = scene["pair_infos"][:remaining] if remaining is not None else scene["pair_infos"]
        pairs = [(tuple(int(i) for i in row[0]),) for row in rows]
        for i in {i for (ids,) in pairs for i in ids}:
            if not 0 <= i < len(scene["image_paths"]):
                raise ValueError(f"{path}: image index {i} is out of range")
            relative = scene["image_paths"][i]
            if relative is None or not (data_root / str(relative)).is_file():
                raise FileNotFoundError(f"{path.name}: image {i} not found under {data_root}: {relative}")
        scene["pair_infos"] = pairs
        scenes.append(scene)
        if remaining is not None:
            remaining -= len(pairs)
            if remaining <= 0:
                break
    return scenes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Image root matching relative paths in the benchmark indices")
    parser.add_argument("--index-dir", type=Path, required=True,
                        help="Directory containing the five trusted MegaDepth-1500 NPZ files")
    parser.add_argument("--model-path", type=Path, help="Local SynLoc RoMa checkpoint")
    parser.add_argument("--dinov2-path", type=Path, help="Optional local DINOv2 backbone weights")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, help="Write JSON scores to this file")
    parser.add_argument("--max-pairs", type=int, help="Limit the run for smoke testing")
    parser.add_argument("--check-inputs", action="store_true", help="Validate indexed images without running RoMa")
    args = parser.parse_args()
    if args.max_pairs is not None and args.max_pairs < 1:
        parser.error("--max-pairs must be positive")
    if not args.check_inputs and args.model_path is None:
        parser.error("--model-path is required for evaluation")
    for path in (args.model_path, args.dinov2_path):
        if path is not None and not path.is_file():
            parser.error(f"weights file not found: {path}")
    index_paths = [args.index_dir / name for name in SCENES]
    try:
        scenes = load_scenes(args.data_root, index_paths, args.max_pairs)
    except (OSError, KeyError, ValueError) as error:
        parser.error(str(error))
    count = sum(len(scene["pair_infos"]) for scene in scenes)
    if count != (1500 if args.max_pairs is None else min(1500, args.max_pairs)):
        parser.error(f"Unexpected MegaDepth-1500 pair count: {count}")
    if args.check_inputs:
        print(json.dumps({"validated_pairs": count}))
        return

    try:
        import torch
        from romatch import roma_outdoor
        from romatch.benchmarks import MegaDepthPoseEstimationBenchmark
    except ImportError as error:
        parser.error(f"Install the upstream evaluation dependencies with -r eval/requirements.txt: {error}")

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    checkpoint = torch.load(args.model_path, map_location="cpu", weights_only=True)
    weights = checkpoint.get("model", checkpoint)
    backbone = (torch.load(args.dinov2_path, map_location="cpu", weights_only=True)
                if args.dinov2_path else None)
    model = roma_outdoor(device=device, weights=weights, dinov2_weights=backbone,
                         coarse_res=672, upsample_res=1344, use_custom_corr=False)
    benchmark = MegaDepthPoseEstimationBenchmark(str(args.data_root), scene_names=[])
    benchmark.scene_names = list(SCENES[:len(scenes)])
    benchmark.scenes = scenes
    results = {"pairs": count, "seed": args.seed,
               **benchmark.benchmark(model, model_name=args.model_path.stem)}
    encoded = json.dumps(results, indent=2)
    print(encoded)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n")


if __name__ == "__main__":
    main()
