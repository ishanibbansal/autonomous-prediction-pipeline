# Autonomous Prediction Pipeline

<p align="center">
  <img src="docs/assets/bev_demo.gif" alt="BEV Multi-Object Tracking & Multi-Modal Trajectory Prediction" width="580" />
</p>

A standalone C++17 library for multi-object tracking and trajectory prediction. This repository currently contains Milestone 1, Milestone 2, and Milestone 3 Phases 1–3: detection contracts, ego-to-world coordinate transforms, stream-based CSV ingestion, a single-target 6D Kalman filter, gated global data association, a multi-object tracker, a kinematic multimodal trajectory predictor, a minADE / minFDE / miss-rate evaluator, and a header-only bird's-eye-view SVG visualizer.

Detections can be transformed with a planar `SE(2)` pose or projected from an upstream `4 x 4` `SE(3)` ego-to-world transform onto the global bird's-eye-view plane. Downstream track and trajectory structs are declared so later phases can link against the same contracts.

## Phase 1

- Header-only `prediction_lib` with `Pose2D`, `Detection`, `DetectionFrame`, and the tracking/prediction contracts.
- Angle wrapping into `[-pi, pi]`.
- `SE(2)` ego/world transforms and their inverse.
- `SE(3)` projection that drops world `z` and takes heading from the rotated local forward vector.
- GoogleTest coverage for wrapping, `SE(2)` round trips, planar `SE(3)` equivalence, and a pitched/rolled BEV projection.

## Phase 2

`prediction::CsvReader` reads an unquoted perception CSV from any `std::istream` and groups consecutive valid rows with the same `frame_id` into `DetectionFrame` packets.

```text
frame_id,timestamp,ego_x,ego_y,ego_yaw,det_x,det_y,size_x,size_y,heading,score
```

- `read_next_frame(DetectionFrame&)` streams one frame at a time. `load_all_frames` is a convenience wrapper. On `false`, the output frame is unchanged.
- Frame IDs must be digit-only `uint64_t` values. All other required numeric fields must parse completely and be finite. Detection headings are normalized, and nonpositive box dimensions are rejected.
- Each valid frame receives both a planar ego pose and a matching roll- and pitch-free `SE(3)` ego-to-world transform.
- An empty frame is represented by one row whose six detection fields are individually empty or case-insensitive `nan`. Partial sentinels and other malformed rows are skipped without interrupting valid rows around them.
- The first valid row defines a frame's timestamp and ego pose. Later rows for that frame with conflicting metadata are skipped.

## Milestone 2, Phase 1

`prediction::KalmanFilter` is a header-only single-target filter on `TrackState`. The world-frame state is `[x, y, v_x, v_y, psi, omega]`. Measurements are world-frame detections `[x, y, heading]`. Heading is a directed `2 pi` angle, and the yaw residual is wrapped into `[-pi, pi]`.

- Process noise is discrete piecewise-constant white acceleration noise. The translational and yaw blocks use `(1/4) dt^4`, `(1/2) dt^3`, and `dt^2` times the configured acceleration variance. Splitting one interval into smaller predict steps changes the accumulated noise.
- `(v_x, v_y)` and `(psi, omega)` are independent linear blocks. This is not a coordinated-turn model: turn rate does not rotate the velocity vector.
- `predict` and `update` never change `track_id` or `status`. `update` does not gate. A large but valid innovation is applied; association belongs to the caller.
- The caller must pass world-frame detections. `Detection` does not record its frame, so the filter cannot check that itself.
- Configuration variances must be finite and strictly positive. An invalid config throws `std::invalid_argument` from the constructor. The stored copy is available only through `config()`.
- `initialize` returns `std::nullopt` for a detection whose position, heading, or score is non-finite, or whose length or width is not strictly positive. Score is not restricted to `[0, 1]`.
- `predict`, `update`, and `mahalanobis_distance_squared` fail transactionally. A negative, NaN, or infinite `dt`, a non-admissible track, a malformed detection, a failed or non-positive-definite innovation covariance, or a non-finite computed result leaves the track unchanged. `predict` with `dt == 0` on an admissible track is an exact no-op.
- Innovation systems are solved with `Eigen::LDLT`, not an explicit inverse. Covariance is symmetrized after propagation and update. The measurement update uses the Joseph form.

## Milestone 2, Phase 2

`prediction::DataAssociation` solves gated track-to-detection assignment. It does not predict or update tracks. Both the track state and every detection must already be in the same world frame.

- A pair is admissible when `KalmanFilter::mahalanobis_distance_squared` returns a finite value no greater than `gate_threshold_sq`. The default threshold is the 3-degree chi-squared 0.99 bound, `11.344866730144373`. The comparison is exact: equality is accepted.
- `gate_threshold_sq` must be finite and strictly positive. An invalid config throws `std::invalid_argument` from the constructor.
- Among admissible one-to-one matchings, the result first maximizes the number of matches and then minimizes the sum of squared Mahalanobis distances. Admissible solver costs are `d^2 / gate_threshold_sq`, so they lie in `[0, 1]`. Each track also has one private dummy column with cost `min(M, N) + 1`. Forbidden pairs, including any pair for which the filter returns `std::nullopt`, are omitted from the search rather than represented by a large finite cost.
- A non-admissible track or malformed detection therefore stays unmatched and does not disturb any other admissible pair. Inputs are not mutated.
- `matches` are sorted by ascending track index. `unmatched_tracks` and `unmatched_detections` are sorted ascending. Every supplied index appears in exactly one of those collections.
- `solve_cost_matrix` exposes the same rectangular assignment solver for direct tests. It preserves `0 x N` and `M x 0` dimensions and adds the cardinality-safe dummy penalty internally. Present costs must be finite and nonnegative, and should be normalized to at most 1 when cardinality priority is required.

## Multi-object tracker

`prediction::MultiObjectTracker` owns the track list. Each frame is transformed into the world frame, predicted once, associated, updated or coasted, pruned, then used to birth new tracks. Track state stays the Milestone 1 `TrackState`. Hit counters and timestamps live in a parallel `TrackRecord`, so association still receives the track vector directly.

Lifecycle, in order:

- A birth is `Tentative`, with one hit. If `min_hits_to_confirm` is 1, it is `Confirmed` in that same frame.
- Further consecutive hits promote `Tentative` to `Confirmed` once `consecutive_hits` reaches `min_hits_to_confirm`.
- A miss clears the consecutive-hit counter. `Confirmed` becomes `Lost`. A later hit returns `Lost` to `Confirmed` without waiting for another confirmation streak. `Lost` does not become `Tentative`.
- A `Tentative` track is removed when `consecutive_misses` exceeds `max_tentative_misses`. The default of 0 drops it on the first miss. Any status is removed when `consecutive_misses` exceeds `max_consecutive_misses`.

`TrackerConfig` defaults:

- `min_hits_to_confirm = 3`
- `max_consecutive_misses = 5`
- `max_tentative_misses = 0`
- `output_policy = ConfirmedAndLost`
- `pose_source = Planar`

Those three counters are checked before the filter and associator are built. `0` confirmation hits, `0` allowed misses, or a tentative-miss limit above the general miss limit throws `std::invalid_argument` naming the field. Invalid nested filter or association settings still throw from those constructors.

Output policies are `ConfirmedOnly`, `ConfirmedAndLost`, and `All`. `process_frame` returns a reference to the policy view of the live tracks. That reference is invalidated by the next `process_frame` or `reset`. `tracks(policy)` returns a copy. Live tracks, including those hidden by the policy, stay in ascending `track_id` order, starting at 1. `reset()` clears them and starts again at 1. Every returned state has been predicted to the latest accepted timestamp.

`PoseSource::Planar` uses `ego_pose_2d`. `PoseSource::SE3` uses `ego_pose_se3`. The other pose is not read and may be non-finite.

`process_frame` rejects a frame before it changes any tracker state when the timestamp is non-finite, the selected pose is non-finite, `frame_id` is not strictly greater than the previous accepted id, or the timestamp moves backwards. The first frame after construction or `reset()` may use any id, including 0, and any finite timestamp. Equal timestamps are accepted and produce `dt = 0`, which is still a hit if the detection matches. A rejected frame throws `std::invalid_argument` and leaves tracks, records, ids, history, and the previous output buffer unchanged.

```cpp
std::ifstream file("perception.csv");
prediction::CsvReader reader(file);
prediction::MultiObjectTracker tracker;
prediction::DetectionFrame frame;
while (reader.read_next_frame(frame)) {
  const std::vector<prediction::TrackState>& tracks = tracker.process_frame(frame);
  // tracks is invalidated by the next process_frame or reset.
}
```

## Milestone 3, Phase 1

`prediction::KinematicTrajectoryPredictor` forecasts one world-frame `TrackState` as three constant-speed modes. It does not track, associate, or advance a coasted track. The caller supplies a state that is already valid at `current_timestamp`.

- Samples are future steps only. With `N = round(H / dt)`, sample `m` is at `current_timestamp + m * dt`. The realized horizon is `N * dt`, which can overshoot or undershoot the requested horizon. `N` must be in `[1, 10000]`.
- World velocity stays independent of body heading, matching the Kalman filter. A mode with rate `r` rotates the supplied velocity. It does not rebuild velocity as speed along heading. Positive `r` is counterclockwise in the world frame, not an overtake; negative `r` is clockwise, not a yield.
- The straight rate is `0`. The other rates are `max(omega, branch_turn_rate)` and `min(omega, -branch_turn_rate)`. Those are minimum signed rates, not `omega +/- branch_turn_rate`.
- The circular displacement uses `t * sinc(r t / 2) * R(r t / 2)`. Near-zero angles use a Taylor series, so a tiny rate does not divide by the rate or subtract nearly equal cosines.
- An exactly stationary track holds its position and normalized heading in every mode. Any nonzero finite velocity is rolled out. There is no 0.1 m/s snap to zero.
- `modes` is the authoritative result, ordered straight, counterclockwise, clockwise. `waypoints` remains the Milestone 1 field and copies the straight mode without velocity. `current_state` is an unchanged copy of the input, including an unnormalized heading.
- Position covariance is the same heuristic in every mode: `P_pp + t^2 P_vv + q t I`. It ignores cross covariance and angular uncertainty. It is symmetric and positive semidefinite, not necessarily positive definite, and its diagonals need not grow when velocity variance and diffusion are zero. `q` is `pos_diffusion_rate` in m^2/s and is not squared again.
- Mixture weights are normalized when they already sum to 1 within `1e-6`. They are heuristic weights, not calibrated intent probabilities.
- Configuration and malformed-track failures throw `std::invalid_argument` and name the field. A nonfinite computed sample, or a finite timestamp grid that is no longer strictly increasing, throws `std::overflow_error`. A batch rejects the whole call; it does not return a prefix. Status is not filtered.
- The returned vectors may allocate on every call. There is no zero-allocation workspace overload in this phase.

## Milestone 3, Phase 2

`prediction::TrajectoryEvaluator` scores a multimodal forecast against a ground-truth trajectory. It does not predict. Positions are meters in the same frame as the forecast, and timestamps are seconds on the same clock. Frame and clock identity are caller obligations.

- Every supplied mode is scored in input order. The evaluator does not assume three modes, drop modes, or fall back to the legacy `waypoints` view. Probability, velocity, heading, covariance, `current_state`, and legacy waypoints are not read.
- Ground-truth waypoints and every mode must be nonempty and the same length. Used positions and timestamps must be finite. Timestamps must strictly increase inside the ground truth and, separately, inside each mode. One sample is valid. Times need not be positive or uniform.
- Alignment is an inclusive absolute timestamp difference of at most `timestamp_tolerance`. Zero tolerance is exact equality. Samples are not sorted, interpolated, truncated, or resampled. A non-finite timestamp difference cannot match any allowed tolerance.
- ADE is the unweighted arithmetic mean of `std::hypot(dx, dy)`. FDE is the distance at the last index. `min_ade` and `min_fde` are selected independently. Exact computed ties keep the earliest mode. `is_miss` is true only when `min_fde` is strictly greater than `miss_threshold_meters`.
- A non-finite coordinate difference, distance, or checked displacement sum throws `std::overflow_error`, including a sum in a mode that would not win. Overflow is not replaced by an online mean. Invalid structure, IDs, used fields, time order, or alignment throws `std::invalid_argument`.
- `evaluate_batch` scores prediction `i` against ground truth `i`. It does not join by ID. Pairs are weighted equally, not by waypoint count. One invalid pair or an aggregate overflow rejects the whole call.

`TrajectoryMetrics` is declared in `types.hpp` so a renderer can consume scores without including the evaluator. `metrics.hpp` still includes that declaration.

## Milestone 3, Phase 3

`prediction::BevVisualizer` renders one standalone SVG frame. It is header-only, has no graphics or filesystem dependency, and does not mutate its inputs. The only project include is `prediction/types.hpp`.

- World `(x, y)` maps to screen `(X, Y)` by `X = W/2 + (x - c_x) s` and `Y = H/2 - (y - c_y) s`. The viewport may be fractional and the camera may be off center.
- The metric grid is anchored to world multiples of `grid_spacing_meters`. If either axis would need more than 2048 visible lines, that frame omits the grid instead of walking an unbounded index.
- Covariance contours are `n`-sigma envelopes of the waypoint `2 x 2` position covariance, rotated by the major eigenvector. For a full-rank 2D Gaussian, a `2`-sigma contour encloses about 86.5 percent of the density, not 95 percent. Zero-rank envelopes are omitted. Rank-one envelopes are line segments.
- Vehicle boxes come only from the `tracks` argument. Heading rotates the box; velocity is drawn separately from `p` to `p + tau v`, so a north-facing box can have an eastward arrow.
- The first three mode colors are a convention for `KinematicTrajectoryPredictor` (straight, counterclockwise, clockwise), not inferred maneuver semantics. Modes at index 3 and above get a deterministic fallback color and a numeric index. Nonempty `modes` are authoritative; the legacy `waypoints` copy is ignored. An empty `modes` vector may still draw nonempty legacy waypoints.
- Score labels join by `track_id`. A duplicated id among tracks or among metrics omits that track's score line. The HUD still averages every supplied metric entry and reports miss percentage from `is_miss`. Empty metrics means the frame was not evaluated.

Named layers, back to front, are `background`, `grid`, `ground_truth`, `uncertainty`, `predictions`, `tracks`, `labels`, and `hud`.

### Optional scenario demo

`bev_demo` is not part of the library or the normal test build. Configure with the examples option, then write a fresh directory of frames:

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DPREDICTION_BUILD_EXAMPLES=ON
cmake --build build --target bev_demo
./build/bev_demo /tmp/bev_frames
```

The scenario uses `MultiObjectTracker` with `TrackOutputPolicy::All`, `KinematicTrajectoryPredictor`, `TrajectoryEvaluator`, and `BevVisualizer`. It writes `frame_0000.svg` upward. An existing `frame_*.svg` in the target directory is rejected so stale frames are not mixed in. The directory itself is not deleted.

`tools/make_gif.py` is optional and is not discovered by CMake. It needs `cairosvg` and `Pillow`:

```bash
python3 tools/make_gif.py \
  --input-dir /tmp/bev_frames \
  --output /tmp/bev_scenario.gif \
  --fps 10 \
  --width 640
```

Engineering decisions and verification notes live in [`docs/dev_log.md`](docs/dev_log.md).

## Milestone 4, Phase 1

`tools/export_waymo_to_csv.py` turns uncompressed Waymo Perception TFRecords into paired CSVs. It does not import TensorFlow. `waymo_benchmark` tracks those CSVs and scores confirmed forecasts. It is built only when `PREDICTION_BUILD_EXAMPLES` is ON, which remains OFF by default. Neither tool changes `include/prediction`.

### Bindings

The exporter imports `waymo_open_dataset.dataset_pb2.Frame`. Generate that module from the field-number-compatible protos in `tools/waymo_proto`. Camera JPEG and LiDAR range-image bytes stay opaque; they are not decoded. Checksums are in-tree CRC-32C (Castagnoli) plus the TensorFlow TFRecord mask. The check value is `CRC-32C("123456789") == 0xE3069283`. No checksum package is required.

```bash
python3 -m venv .venv
.venv/bin/pip install 'protobuf>=4.25' 'grpcio-tools==1.76.0'
.venv/bin/python -m grpc_tools.protoc -I tools/waymo_proto --python_out=tools/waymo_proto \
  tools/waymo_proto/waymo_open_dataset/label.proto \
  tools/waymo_proto/waymo_open_dataset/dataset.proto
export PYTHONPATH=tools/waymo_proto
```

That path was tested with protobuf 6.33.6 against a real Perception record. The official `waymo-open-dataset` wheel is not used because it pulls in the TensorFlow runtime.

### Export

Pass exactly one of `--input-file` or repeatable `--input-dir`, plus `--output-dir`. `--input-dir` is not recursive. Inputs are `.tfrecord` files, sorted after path deduplication. `--max-segments` is a positive limit applied after that dedup. The same basename with identical bytes is kept once. The same basename with different bytes is an error. `--vehicle-only` is the default and keeps `TYPE_VEHICLE` laser labels; `--no-vehicle-only` keeps every type. Generated data under `/data/` is gitignored. The output directory is whatever the flag names.

```bash
.venv/bin/python tools/export_waymo_to_csv.py \
  --input-file /path/to/segment.tfrecord \
  --output-dir /tmp/waymo_csv
```

Each file must be one Perception segment: uncompressed TFRecord framing, one nonempty `Frame.context.name`, and records that parse as `Frame`. Mixed contexts, gzip-wrapped input, truncated records, checksum failures, and non-Perception payloads are rejected with the input path and record index. A record longer than 256 MiB is rejected before the payload is allocated.

Clock: `timestamp_micros` is required and strictly increasing. Seconds are `(timestamp - first_timestamp) / 1e6` after the subtraction is done in integer microseconds. Coordinates: pose element `[3]` is x and `[7]` is y in the 16-element row-major ego-to-world matrix. Yaw is `atan2([4], [0])`. Only the first frame's XY translation is subtracted. World axes and absolute yaw are kept. Frame-zero yaw is not subtracted, `map_pose_offset` is not applied, and the CSV path does not use the full SE(3) transform.

Labels come from `Frame.laser_labels` and `label.box`, not from `camera_synced_box` or label velocity metadata. A selected label must have an explicit finite `center_x`, `center_y`, `length`, `width`, and `heading`, with positive length and width. Missing box fields are not coerced to zero. The Waymo string `label.id` is the segment-local `gt_id` and must be CSV-safe. Duplicate ids in one frame are rejected. The same class filter feeds both files. Score is `1`. An empty selected set writes one detection row whose last six fields are the literal `nan`, and no ground-truth rows. Both files are staged and published together; a handled failure does not leave a new partial pair.

World ground truth is `R(ego_yaw) · det_xy + shifted_ego_xy`. Heading is wrapped with `atan2(sin(heading + ego_yaw), cos(heading + ego_yaw))`, the same convention as `normalize_angle` in `types.hpp`. Dimensions are copied.

### Benchmark

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release -DPREDICTION_BUILD_EXAMPLES=ON
cmake --build build --target waymo_benchmark
./build/waymo_benchmark \
  --detections /tmp/waymo_csv/<segment>_detections.csv \
  --ground-truth /tmp/waymo_csv/<segment>_ground_truth.csv
./build/waymo_benchmark --dataset-dir /tmp/waymo_csv --svg-dir /tmp/waymo_svg
```

`--dataset-dir` pairs `<segment>_detections.csv` with `<segment>_ground_truth.csv` by that exact prefix, in sorted order. A missing counterpart is reported and the run exits nonzero. An empty directory is rejected. `--association-gate-m` and `--miss-threshold-m` default to `2`. `--timestamp-tolerance-s` defaults to `0.02` and must stay below half of the predictor's 0.1 s step.

The runner validates the paired CSV itself. `CsvReader` can skip malformed rows, so its stream is used only after that check and must return the same frames. Each segment gets a fresh tracker with `PoseSource::Planar`, `TrackOutputPolicy::ConfirmedOnly`, and the default confirmation settings. Every frame, including sentinels, is processed at its own timestamp. `KinematicTrajectoryPredictor::predict` is called with that timestamp. Its world-frame output is not transformed again, and the tracks are not advanced a second time. The forecast is the default three modes over 3.0 s.

At each anchor, confirmed track positions are matched to that frame's ground-truth centers by inclusive Euclidean distance. Ties break by track id, then Waymo id. The evaluator-facing `track_id` is the tracker's numeric id. Future samples of the matched Waymo id must fall after the anchor, stay in increasing order, and not be reused. The closest sample within tolerance is kept, and an exact distance tie keeps the earlier sample. Its observed timestamp is preserved. There is no interpolation. A missing waypoint, including the endpoint, drops the whole pair. A sample a few milliseconds before the nominal endpoint is valid when it is inside the tolerance.

`evaluate_batch` runs on each nonempty frame batch. ADE and FDE sums and miss counts are pooled by pair across segments, not averaged as segment means. A miss is `minFDE > miss_threshold_m`. Valid input with no eligible pair prints count `0` and metrics `N/A`. `--svg-dir` writes one SVG per processed frame under a per-segment directory, centered on the current ego translation. Rendering does not change the printed scores.

These scores are annotation-fed. The same laser labels are the tracker input and the future ground truth, so the numbers are not a detector benchmark and are not Waymo leaderboard scores. Objects must be confirmed before they are forecast, and a pair is dropped unless an observed sample covers the full horizon.

## Milestone 4, Phase 2

`ml/` is a self-contained PyTorch history predictor. It consumes vehicle-only `*_ground_truth.csv` files and does not import TensorFlow, the Waymo runtime, or the C++ library. The contract, frozen validation manifest, training commands, and ONNX export are in [`ml/README.md`](ml/README.md). Checkpoints and ONNX files under `/models/` are gitignored. Their SHA-256 and split provenance for the Phase 4.3 handoff are in `ml/artifacts/phase43_handoff.json`.

Reported numbers are ground-truth-history validation, not tracker-fed scores. Phase 4.3 compares this predictor and `KinematicTrajectoryPredictor` on the same tracker-fed matched anchors.

## Milestone 4, Phase 3

`PREDICTION_ENABLE_ONNX` is OFF by default. An OFF configure does not search for, include, link, or require ONNX Runtime. `prediction_lib` stays header-only with Eigen only. `waymo_benchmark` remains under `PREDICTION_BUILD_EXAMPLES`.

When the option is ON, CMake selects `include/onnxruntime_cxx_api.h` and `libonnxruntime.so` together from one SDK prefix: `ONNXRUNTIME_ROOT` (a CMake cache variable or the same environment variable), then each `CMAKE_PREFIX_PATH` entry. A header from one prefix is not paired with a library from another. That pair is the imported target `onnxruntime::onnxruntime`, linked privately by `prediction_onnx`. Discovery failure is a configure error. The Python wheel is not a C++ SDK, and configuration does not download binaries.

Verified setup on this workstation: ONNX Runtime 1.32.0, Linux x86-64 CPU C/C++ SDK at a local prefix such as `/opt/onnxruntime`. The runtime SONAME is `libonnxruntime.so.1`. Resolve it with the dynamic linker (`ldconfig` or `LD_LIBRARY_PATH`); the project does not hardcode that prefix or an RPATH. Python `onnxruntime==1.32.0` is the CPU reference runtime. Do not commit the SDK, checkpoints, ONNX files, or Waymo CSVs.

```bash
cmake -S . -B build-phase43 -DCMAKE_BUILD_TYPE=Release \
  -DPREDICTION_BUILD_EXAMPLES=ON \
  -DPREDICTION_ENABLE_ONNX=ON \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime
cmake --build build-phase43 -j18
PYTHONPATH=. .venv/bin/python tools/generate_ort_parity_fixtures.py \
  --model models/history_predictor.onnx \
  --val-dir data/waymo_val \
  --output-dir build-phase43/parity
PREDICTION_PARITY_DIR="$PWD/build-phase43/parity" \
  ctest --test-dir build-phase43 --output-on-failure
./build-phase43/waymo_benchmark \
  --dataset-dir data/waymo_val \
  --onnx-model models/history_predictor.onnx
```

Generate the parity fixtures before CTest, and point `PREDICTION_PARITY_DIR` at that directory. The tests fail, they do not skip, when those fixtures are missing. An OFF binary still parses `--onnx-model` and exits with an enablement hint. Without that flag the kinematic-only CLI and printed pool are unchanged. In a dual run both forecasts are joined by `track_id`; a duplicate kinematic id or a missing kinematic forecast for a matched track is an error.

`TrackHistoryBuffer` is updated once per frame with the whole `ConfirmedOnly` snapshot, including empty snapshots and tracks that have no ground-truth match. A miss removes the track from that snapshot, so both predictors lose it. Reacquisition does not reuse pre-gap history. The kinematic predictor can forecast on the first confirmed frame after the gap. The neural predictor needs three fresh confirmed rows, including the current anchor. That coverage gap is reported as `neural_history_exclusions`. It is not a kinematic fallback, and the tracker is not switched to `ConfirmedAndLost`.

`OnnxTrajectoryPredictor` loads one CPU `Ort::Session` for the explicit model path. Eligible tracks are batched in snapshot order. Ineligible tracks have no forecast entry. An empty batch does not call the runtime. Model outputs stay in model order. They are not straight/left/right labels and they are not calibrated maneuver probabilities. Position covariance is a zero placeholder. `--svg-dir` in a dual run still renders the kinematic forecast only.

The printed label is annotation-fed tracker validation. Head-to-head numbers are the common cohort: the same `(segment, frame_id, track_id, gt_id)` keys and the same selected ground-truth future. `kinematic_all` and `neural_eligible` are coverage, not the comparison. Moving is ground-truth displacement from the matched anchor position to the final selected future, strictly greater than 1 m. These are not detector scores, not Waymo leaderboard scores, and not a reproduction of the Phase 4.2 ground-truth-history evaluation.

## Directory structure

```
├── CMakeLists.txt                 # C++17, Eigen3, warning flags on prediction_lib
├── include/prediction/
│   ├── types.hpp                 # Contracts and SE(2) / SE(3) transforms
│   ├── csv_reader.hpp            # Stream-based CSV ingestion and frame grouping
│   ├── kalman_filter.hpp         # Single-target 6D world-frame Kalman filter
│   ├── data_association.hpp      # Gated Hungarian track-to-detection assignment
│   ├── tracker.hpp               # Multi-object lifecycle: confirm, coast, prune, birth
│   ├── predictor.hpp             # Constant-speed three-mode trajectory forecast
│   ├── metrics.hpp               # minADE, minFDE, and miss-rate evaluation
│   ├── visualizer.hpp            # Header-only bird's-eye-view SVG renderer
│   ├── onnx_predictor.hpp        # Optional tracker-history ONNX forecast; no ORT types
│   ├── paired_cohort.hpp         # Shared-anchor cohort membership for the dual benchmark
│   └── sha256.hpp                # Artifact digest used by the benchmark and parity tests
├── ml/                          # Phase 4.2 PyTorch history predictor; see ml/README.md
├── src/onnx_predictor.cpp       # Optional ONNX Runtime session; not in prediction_lib
├── tools/
│   ├── run_bev_scenario.cpp      # Optional deterministic intersection demo
│   ├── run_benchmark.cpp         # Optional Waymo CSV tracker/forecast benchmark
│   ├── generate_ort_parity_fixtures.py  # CPU ORT references for the C++ parity tests
│   ├── export_waymo_to_csv.py    # Perception TFRecord to paired CSV; not built by CMake
│   ├── make_gif.py               # Optional SVG-to-GIF conversion; not built by CMake
│   └── waymo_proto/              # Field-compatible Frame protos; compile for dataset_pb2
├── tests/
│   ├── CMakeLists.txt                # GoogleTest v1.14.0 via FetchContent
│   ├── test_ingestion.cpp            # Angle wrap and frame-transform tests
│   ├── test_csv_reader.cpp           # CSV schema, grouping, and malformed-input tests
│   ├── test_kalman_filter.cpp        # Filter contract, wrap, and rejection tests
│   ├── kalman_filter_linkage.cpp     # Second TU for the header-only filter ODR check
│   ├── test_data_association.cpp     # Gating, optimality, and rectangular assignment tests
│   ├── data_association_linkage.cpp  # Second TU for the header-only associator ODR check
│   ├── test_tracker.cpp              # Lifecycle, coasting, validation, and crossing tests
│   ├── tracker_linkage.cpp           # Second TU for the header-only tracker ODR check
│   ├── test_predictor.cpp            # Kinematic rollout, covariance, and rejection tests
│   ├── predictor_linkage.cpp         # Second TU for the header-only predictor ODR check
│   ├── test_metrics.cpp              # minADE/minFDE scoring, alignment, and overflow tests
│   ├── metrics_linkage.cpp           # Second TU for the header-only evaluator ODR check
│   ├── test_visualizer.cpp           # Projection, covariance, grid, and HUD tests
│   └── visualizer_linkage.cpp        # Second TU for the header-only visualizer ODR check
└── docs/dev_log.md               # Engineering scratchpad, not a user guide
```

## Build and test

Requires CMake 3.16+, a C++17 compiler, and an installed Eigen3. GoogleTest v1.14.0 is fetched at configure time, so the first configure needs network access unless that tag is already in the CMake fetch cache.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Warning flags (`-Wall -Wextra -Wpedantic -Wconversion -Wshadow`, or `/W4` on MSVC) are attached to `prediction_lib` and therefore to project tests. They are not applied globally, so the fetched GoogleTest sources are not rebuilt under those flags.
