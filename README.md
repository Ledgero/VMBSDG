
<p align="center">
  <h1 align="center">Virtual Modeling-Based Synthetic Data Generation for Enhanced Visual Localization</h1>
  <p align="center">
    <a href="https://huggingface.co/ledgero/VMBSDG_roma">🤗 Hugging Face</a>
  </p>
</p>
<p align="center">
  <img src="synloc.png" alt="SynLoc Visualization" width="80%">
</p>

<br/>

## SynLoc generation

The [generation demo](generation/README.md) uses bundled OpenStreetMap extracts
and executable modeling parameters to produce RGB-D frames, camera parameters,
and filtered pairs. Its requirements and commands are documented separately.

The [SynLoc dataset](https://doi.org/10.5281/zenodo.24595909) is available on
Zenodo. Available model checkpoints are listed on the
[SynLoc RoMa model page](https://huggingface.co/ledgero/VMBSDG_roma).

- [RoMa minReal0](https://huggingface.co/ledgero/VMBSDG_roma/blob/main/roma_minreal0-0.461-0.631-0.760.pth)
- [RoMa minReal1](https://huggingface.co/ledgero/VMBSDG_roma/blob/main/roma_minreal1-0.471-0.639-0.768.pth)

## RoMa evaluation on MegaDepth-1500

Use a dedicated Python environment for evaluation. The evaluation requirements
install the pinned upstream RoMa implementation and its benchmark.

```bash
python -m pip install -r eval/requirements.txt
```

Prepare the images and five trusted scene-index files using the
[MegaDepth-1500 benchmark instructions](https://github.com/Parskatt/DKM/blob/main/docs/benchmarks.md#megadepth-1500-loftr-split)
and [LoFTR's index files](https://github.com/zju3dv/LoFTR/tree/master/assets/megadepth_test_1500_scene_info).
Set `MEGADEPTH_ROOT` to the directory relative to which the index image paths
resolve, `MEGA1500_INDEX_DIR` to the index directory, and `ROMA_CHECKPOINT`
to the downloaded checkpoint. The following commands validate those inputs
and then write the benchmark metrics. The backbone is downloaded by RoMa
if local DINOv2 weights are not supplied via `--dinov2-path`.

```bash
python eval/test_mega1500.py --data-root "${MEGADEPTH_ROOT:?}" \
  --index-dir "${MEGA1500_INDEX_DIR:?}" --check-inputs
python eval/test_mega1500.py --data-root "${MEGADEPTH_ROOT:?}" \
  --index-dir "${MEGA1500_INDEX_DIR:?}" --model-path "${ROMA_CHECKPOINT:?}" \
  --output results/mega1500.json
```

For a basic matcher example, see the [upstream RoMa demos](https://github.com/Parskatt/RoMa/tree/4dcc287786ddced3fbd17e5c42aded0d06b9b2bc/demo).

## Settings

### Resolution

By default RoMa uses an initial resolution of `(560, 560)` which is then upsampled to `(864, 864)`.
You can change this at construction (see `roma_outdoor` kwargs).
You can also change this later by modifying:
- `roma_model.w_resized`
- `roma_model.h_resized`
- `roma_model.upsample_res`

### Sampling

`roma_model.sample_thresh` controls the thresholding used when sampling matches for estimation. In certain cases a lower or higher threshold may improve results.

## Training

For the standard RoMa training procedure, see the
[upstream instructions](https://github.com/Parskatt/RoMa#reproducing-results).
## License

All our code except DINOv2 is MIT license.
DINOv2 has an Apache 2 license [DINOv2](https://github.com/facebookresearch/dinov2/blob/main/LICENSE).

## Acknowledgement

Our codebase builds on the code in [RoMa](https://github.com/Parskatt/RoMa).
