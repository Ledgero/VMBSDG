# SynLoc GIS generation demo

## Real GIS workflow

The GIS demo imports building polygons (including courtyards), road centerlines,
mapped green areas and mapped tree points from OpenStreetMap. It projects each
snapshot into local UTM metres. The [Python procedural modeler](gis.py) uses
parameters from [gis_rules.yaml](gis_rules.yaml) to generate floors, facade
panels, windows, and a roof for each building polygon. OSM height and level
tags take precedence where present; the sample rule file supplies seeded floor
counts and class-specific roofs and materials elsewhere. Road surfaces follow
the buffered centerlines, using mapped widths where present and rule widths
otherwise. A headless triangle rasterizer uses the same geometry as the OBJ
export, including oblique facade edges and polygon holes.

The GIS rules build recessed glazing, window frames and mullions, darker
ground-floor panels, floor bands, and raised sidewalks with curb faces.
The CPU renderer adds world-space material variation, directional sunlight
and a reusable scene shadow map. A direction-dependent procedural sky
provides cloud and horizon detail. Colors are computed from the same depth
and triangle visibility as the exported RGB-D frames. OBJ/MTL contains the
detailed geometry and base colors. The CPU shading is applied at capture
time.

[configs/cfg_rules.txt](../configs/cfg_rules.txt) is a modeling-rule reference.
The demo loads its YAML parameters through `--rules`.

```sh
python -m pip install -r generation/requirements.txt
OPENBLAS_NUM_THREADS=1 python -m generation --osm generation/maps/berlin.osm --size 320 180 --output ./synloc-berlin
OPENBLAS_NUM_THREADS=1 python -m generation --osm generation/maps/paris.osm --size 320 180 --output ./synloc-paris
```

These commands use bundled snapshots and run offline. Each creates a
`layout.png`, `street.obj`, `street.mtl` and the same RGB-D and pair index
described below. `scene.json` records the source URL, bounds, projection,
local origin, source SHA-256, feature counts and triangle count. Use
`--scene-only` to export the mesh and layout without rendering all candidates,
or pass a modified copy of [gis_rules.yaml](gis_rules.yaml) as `--rules` to
compare outputs on the same map.

To run the [city rules profile](../configs/cfg_rules_city.yaml) on the bundled
Paris map:

```sh
OPENBLAS_NUM_THREADS=1 python -m generation --osm generation/maps/paris.osm \
  --rules configs/cfg_rules_city.yaml --size 160 90 --output ./synloc-paris-city
```

To download another small region, give a longitude/latitude bounding box
in west, south, east, north order:

```sh
python -m generation.download_osm --bbox 2.3500 48.8574 2.3520 48.8586 --output ./new-region.osm
OPENBLAS_NUM_THREADS=1 python -m generation --osm ./new-region.osm --scene-only --output ./new-city
```

For large regions, prepare bounded, reference-complete OSM XML tiles from an
offline extract and run the scene export per tile. The examples demonstrate
neighborhood-scale generation. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright),
licensed under ODbL; see [map sources](maps/README.md).

## Pose sampling

The bundled configuration runs both Wander and Zoom, one candidate per
mode for each base pose. Select a single strategy using `--strategy wander`,
`--strategy zoom`, or `offset_pose.default_strategy`.

The GIS demo snaps regular grid positions to mapped road space with a
minimum building setback. A separate per-view check screens sparse views,
close central obstructions, and frames dominated by nearby vertical surfaces
or ground. The street demo estimates ground coverage by back-projecting
depth into the local scene frame.
Its thresholds are in `gis_rules.yaml`. The candidate log gives these
per-view metrics and the independent Covisibility-Filter outcome.

The sampler uses the
paper's 20 m horizontal spacing and four yaw bins. The sample scene specifies
a 2–12 m height range and a 20 m look-at distance for Wander. Vertical step
sizes interpolate with height between the configured endpoints; Zoom samples
one heading bin per candidate and advances along that direction.

The projection uses meters, XYZ Euler composition, and the 4×4 world-to-camera
convention. Sampled camera orientations are converted into optical axes at
export. The AirSim adapter additionally converts world positions to NED at the
RPC boundary.

## Tests

Run `python -m unittest generation.test_geometry generation.test_gis`.

## Outputs

- `street.obj` and `street.mtl` contain the procedural scene.
- `image/*.png` and `depth/*.h5` contain accepted frames. HDF5 key `depth`
  stores float32 optical-axis depth in metres, with zero for invalid pixels.
- `index/demo.npz` contains `poses`, `intrinsics`, relative `image_paths`
  and `depth_paths`, and `pair_infos`. The scalar compatibility score is the
  larger directional score. The NPZ object array requires `allow_pickle=True`
  when reading your generated files.
- `candidates.jsonl` contains both directional scores, both transforms, the
  strategy and the admission decision for every candidate.
- `summary.json` gives counts by strategy and rejection reason. The output
  directory also contains snapshots of the rules and capture parameters.

The pinned example is a small-scale reproduction of the generation method.
The full training corpus has its own scene inputs and rendering setup.

## UE4/AirSim capture adapter

This backend requires a separately installed UE4 project with the AirSim
plugin running in ComputerVision mode. The adapter has an RPC-level test.
Live UE4/AirSim rendering is pending environment validation.

1. Generate the demonstration mesh using the CPU command above. Import the
   OBJ into the AirSim-enabled level, keeping the original world origin,
   +X/+Y horizontal directions and +Z up. Verify import scale explicitly:
   one mesh metre corresponds to 100 Unreal units. Align the AirSim vehicle
   spawn origin to the mesh origin and add lighting.
2. Merge [airsim_settings.json](airsim_settings.json) into the simulator's
   `Documents/AirSim/settings.json`. Use camera `0` with zero mount offset and
   the same capture size and FOV for Scene and DepthPlanar.
3. Start the simulator. Install the AirSim client matching the plugin and
   SciPy in the Python environment, then run:

```sh
python -m generation --osm generation/maps/paris.osm --backend airsim --airsim-host 127.0.0.1 --output ./synloc-airsim
```

The same candidate enumeration and filtering run for both backends. AirSim
requests Scene and DepthPlanar together and uses the returned depth-frame
camera pose for projection.
