# Cotton Tracking

Cotton Tracking is an end-to-end semantic center tracking and short-horizon
motion prediction system for a mobile agricultural robot. It detects plant
centers, maintains persistent identities when detections are intermittent,
separates robot camera motion from plant-relative motion, and predicts future
center locations.

The current motion model assumes that the environment is static and that
global image motion is caused by the moving robot.

## Pipeline

```text
ROS bag RGB stream
        |
        v
Center crop and resize
        |
        v
Semantic center probability map
        |
        v
Center extraction and duplicate suppression
        |
        v
Persistent online point tracking
        |
        +--------------------------+
        |                          |
        v                          v
Semantic center tracks     Static background tracks
        |                          |
        |                          v
        |                  Robust camera transform
        |                          |
        +------------+-------------+
                     |
                     v
        Camera-compensated plant motion
                     |
                     v
       Kalman and periodic-model prediction
                     |
                     v
        Accuracy metrics and visualization
```

## Main Features

- Semantic center extraction from a fixed-batch TensorFlow graph.
- Dynamic online track creation, duplicate suppression, visibility handling,
  slot reuse, and persistent track IDs.
- Robust frame-to-frame camera motion estimation from static background
  points using RANSAC.
- Online camera-motion extrapolation from recent affine transforms.
- Constant-velocity Kalman prediction.
- Automatic harmonic-frequency search for periodic plant motion.
- Confidence-weighted fusion of Kalman and periodic predictions.
- Evaluation with persistent IDs or frame-level center annotations.
- CSV, JSON, YOLO-label-directory, and trajectory-NPZ ground-truth loaders.

## Repository Layout

```text
annotations/       Ground-truth format documentation and examples
experiments/       Fixed-point and dynamic-background tracking experiments
results/           Small reproducible reports and contact sheets
tests/             Geometry and prediction unit tests
tools/             Production pipeline entry points
third_party/       Vendored inference and training backends
```

Model weights, ROS bags, datasets, generated arrays, and videos are excluded
from Git because they are large or machine-specific.

## Tested Environment

- Ubuntu 20.04 with ROS Noetic
- NVIDIA RTX 4090
- TensorFlow 2.14
- PyTorch 2.5.1 with CUDA 12.1
- OpenCV
- NumPy and SciPy

The detector and tracker can use separate Python environments:

```bash
pip install -r requirements-detector.txt
pip install -r requirements-tracking.txt
pip install -e third_party/tracking_backend
```

GPU-enabled PyTorch must match the CUDA driver installed on the target
machine.

## Running the Pipeline

### 1. Extract RGB Frames from a ROS Bag

```bash
source /opt/ros/noetic/setup.bash
/usr/bin/python3 tools/extract_rosbag_frames.py \
  --bag /path/to/input.bag \
  --topic /device_0/sensor_1/Color_0/image/data \
  --output-dir output/sequence
```

This creates:

- `frames_center_crop_256.npy`
- `timestamps.npy`
- `frames_metadata.json`

The system Python is used explicitly because ROS Noetic Python modules may not
be compatible with an active Conda interpreter.

### 2. Extract Semantic Centers

```bash
python tools/export_stem_detections.py \
  --frames output/sequence/frames_center_crop_256.npy \
  --model-dir /path/to/center_model_checkpoint \
  --output-dir output/sequence/center_detector \
  --threshold 0.78 \
  --merge-radius 16
```

The detector restores a fixed `5 x 300 x 400 x 3` graph, processes padded
batches, extracts connected-component centers, merges nearby responses, and
maps coordinates back to the 256 x 256 tracking image.

### 3. Track Semantic Centers

```bash
python tools/track_semantic_centers.py \
  --frames output/sequence/frames_center_crop_256.npy \
  --timestamps output/sequence/timestamps.npy \
  --detections output/sequence/center_detector/stem_detections.json \
  --checkpoint /path/to/tracker_checkpoint.pt \
  --output-dir output/sequence/semantic_tracks \
  --slots 32 \
  --duplicate-radius 16 \
  --max-invisible 5
```

The output visualization uses:

- Red rings for center-detector observations.
- Colored points and trails for tracked centers.
- Numeric labels for persistent track IDs.

`semantic_tracks.npz` contains:

- `tracks`: `(frame, slot, 2)` image coordinates.
- `visibles`: per-frame visibility flags.
- `track_ids`: persistent semantic identities.
- `active_counts` and `new_track_counts`.
- `timestamps`.

### 4. Track Static Background Points

```bash
python experiments/track_background_points.py \
  --frames output/sequence/frames_center_crop_256.npy \
  --timestamps output/sequence/timestamps.npy \
  --checkpoint /path/to/tracker_checkpoint.pt \
  --output-dir output/sequence/background_tracks \
  --target-points 96 \
  --refresh-interval 15 \
  --max-invisible 5 \
  --min-active 72
```

The background point manager continuously retires invisible points and adds
spatially distributed image features. These tracks are used only to estimate
robot camera motion.

### 5. Estimate Camera Motion

```bash
python tools/estimate_background_motion.py \
  --background-tracks output/sequence/background_tracks/background_tracks.npz \
  --output-dir output/sequence/background_motion \
  --model affine \
  --ransac-threshold 2.5 \
  --minimum-points 8
```

Only background tracks with the same persistent identity in adjacent frames
are used. RANSAC rejects moving leaves, mismatches, and other inconsistent
points. Partial affine motion is the online default because perspective
parameters are less stable when extrapolated into future frames.

### 6. Predict Future Center Locations

```bash
python tools/predict_leaf_motion.py \
  --semantic-tracks output/sequence/semantic_tracks/semantic_tracks.npz \
  --background-motion output/sequence/background_motion/background_motion.npz \
  --output-dir output/sequence/predictions \
  --horizons 1,3,5,10 \
  --history-window 30 \
  --camera-window 3
```

The prediction file includes six diagnostic methods:

- `online_background`: camera motion only.
- `online_kalman`: online camera motion plus Kalman plant motion.
- `online_hybrid`: online camera motion plus fused Kalman and periodic motion.
- `oracle_camera_background`: measured future camera motion only.
- `oracle_camera_kalman`: measured future camera motion plus Kalman motion.
- `oracle_camera_hybrid`: measured future camera motion plus fused motion.

The `oracle_camera_*` methods are offline diagnostics. They use future
background transforms to separate camera extrapolation error from plant-motion
prediction error and must not be treated as deployable online methods.

### 7. Evaluate Against Ground Truth

```bash
python tools/evaluate_center_predictions.py \
  --predictions output/sequence/predictions/leaf_predictions.npz \
  --ground-truth annotations/your_centers.csv \
  --output-dir output/sequence/metrics \
  --match-mode auto \
  --maximum-match-distance 50 \
  --pck-thresholds 5,10,20
```

Use direct ID matching when the annotation IDs correspond to the tracked
identities. For frame-level centers without persistent IDs, the evaluator uses
minimum-cost Hungarian matching with a configurable distance gate.

Supported metrics:

- Mean, median, P90, and root-mean-square pixel error.
- PCK at configurable pixel thresholds.
- Matching precision and recall.
- Separate reports for every method and prediction horizon.

Ground-truth schemas are documented in
[`annotations/README.md`](annotations/README.md).

## Current Sequence Results

The current test sequence contains 499 frames at approximately 29.92 FPS.

Tracking results:

- 300 semantic center observations.
- Detector output on 39.1% of frames.
- At least one visible semantic track on 90.4% of frames.
- 104 persistent tracks created.
- 196 detector observations associated with existing tracks.
- No track-slot overflow.

Static-background camera estimation:

- 498 of 498 inter-frame transforms estimated successfully.
- Median RANSAC inlier ratio: 97.9%.
- Median background reprojection error: 0.50 pixels.
- Online model: partial affine with a three-frame camera-motion window.

The following table uses future tracked positions as proxy ground truth. It is
intended to validate the pipeline and compare models; it is not a substitute
for manually annotated accuracy.

| Horizon | Online background | Online hybrid | Oracle-camera hybrid |
| ---: | ---: | ---: | ---: |
| 1 frame | 1.42 px | 1.36 px | 1.34 px |
| 3 frames | 3.80 px | 2.59 px | 2.48 px |
| 5 frames | 5.86 px | 3.85 px | 3.65 px |
| 10 frames | 9.65 px | 6.53 px | 5.98 px |

![Full tracking sequence](results/cotton_20260626/contact_sheet.jpg)

In the prediction backtest below, green circles are future tracked positions,
magenta crosses are predictions made five frames earlier, and yellow lines
show pixel errors.

![Five-frame prediction backtest](results/cotton_20260626/prediction_h5_contact_sheet.jpg)

Detailed reports are available in
[`results/cotton_20260626`](results/cotton_20260626).

## Accuracy with Manual Annotations

Once manually labeled cotton centers are available, run the evaluator directly
on those files. If their schema differs from the documented CSV, JSON, or YOLO
formats, add a loader without changing the prediction pipeline.

Manual annotations will provide the formal accuracy result. The current proxy
evaluation only measures consistency with future tracked positions.

## Limitations

- Sudden robot turns or speed changes can increase online camera extrapolation
  error.
- The periodic component needs enough visible history; short tracks fall back
  primarily to Kalman prediction.
- A single global affine transform approximates scene depth variation.
- Short-horizon odometry or robot-pose predictions can replace image-based
  camera extrapolation without changing the plant-motion model.
