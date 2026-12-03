# Autonomous Prediction Pipeline

[![C++17 Core Tests](https://github.com/ishanibbansal/autonomous-prediction-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/ishanibbansal/autonomous-prediction-pipeline/actions/workflows/ci.yml)

A C++17 pipeline that tracks vehicles from streaming detections and predicts three possible trajectories over the next 3 seconds. It benchmarks a header-only kinematic baseline and an optional ONNX Runtime neural predictor on the Waymo Open Dataset.

![Bird’s-eye-view demo of tracked vehicles and kinematic trajectory forecasts](docs/assets/bev_demo.gif)

## Waymo validation benchmark

Both predictors were scored on the same **26,471 tracker-fed anchors**, including **5,601 moving anchors** (ground-truth displacement > 1 m over the forecast horizon).

| Metric | Kinematic baseline | C++ ONNX predictor | Delta |
| :--- | ---: | ---: | ---: |
| Mean minADE · all | 0.536 m | 0.311 m | -41.9% |
| Mean minFDE · all | 1.122 m | 0.701 m | -37.5% |
| Miss rate · all | 17.41% | 10.92% | -6.5 pp |
| Mean minADE · moving | 2.266 m | 1.330 m | -41.3% |
| Mean minFDE · moving | 4.819 m | 3.108 m | -35.5% |
| Miss rate · moving | 76.72% | 51.40% | -25.3 pp |
| Mean single-thread CPU prediction latency | 0.134 ms/frame | 1.390 ms/frame | +1.256 ms/frame |

**Scope:** Waymo laser annotations supply both tracker detections and future ground truth; this is not a detector evaluation or a Waymo leaderboard result.

A miss is `minFDE > 2 m`. Latency is prediction-only across the same 991 frames in a Release build on an Intel Core Ultra 5 250K Plus, with ORT 1.32.0. Neural timing includes history updates, feature assembly, inference, and output conversion. Neither timer includes tracking, matching, scoring, or I/O.

## Architecture

```text
Detection CSV
  |
  v
prediction_lib (header-only; Eigen3 only)
  CSV reader -> ego-to-world transform -> 6D Kalman + gated Hungarian tracker
  |
  v
Confirmed world-frame tracks (benchmark)
  |-- prediction_lib  -> kinematic rollouts (straight, left, right)
  `-- prediction_onnx -> track history -> batched GRU (ONNX Runtime CPU)

Forecasts + ground-truth CSV -> prediction_lib trajectory evaluator
```

`PREDICTION_ENABLE_ONNX=OFF` by default. The core build does not look for ONNX Runtime. Enabling it adds the separate static target `prediction_onnx`, which links ONNX Runtime privately and keeps ORT types out of public headers. Python is used for data export, training, and fixture generation, not C++ inference.

The neural predictor needs at least three consecutive confirmed observations, including the anchor. The paired benchmark reports history exclusions separately rather than substituting a kinematic forecast.

## Quickstart

Run from the repository root with a C++17 compiler, Eigen3, and CMake 3.20+ for the commands below (the project minimum is 3.16). CMake fetches GoogleTest v1.14.0 unless it is already cached. Both builds enable `PREDICTION_BUILD_EXAMPLES` to include `waymo_benchmark`.

### Core C++17 — default, no inference runtime

```bash
cmake -S . -B build/core -DCMAKE_BUILD_TYPE=Release -DPREDICTION_BUILD_EXAMPLES=ON
cmake --build build/core --parallel 3
ctest --test-dir build/core --output-on-failure
```

Core CTest: **115/115 passed**, without needing Waymo data or a model. For the kinematic benchmark, [prepare the Waymo CSVs](#prepare-waymo-csvs), then run:

```bash
./build/core/waymo_benchmark --dataset-dir data/waymo_val
```

This run scores all eligible kinematic anchors. Use the dual run below for the common-cohort comparison in the table.

### With ONNX Runtime — native CPU inference

On Linux, unpack the **ONNX Runtime 1.32.0 CPU C/C++ SDK** at `/opt/onnxruntime`, with `include/onnxruntime_cxx_api.h` and `lib/libonnxruntime.so` under the same prefix (`lib64/` also works). A Python wheel is not a substitute for the SDK. Make `libonnxruntime.so.1` visible to the dynamic linker via `ldconfig` or by adding the SDK library directory to `LD_LIBRARY_PATH`.

```bash
cmake -S . -B build/onnx -DCMAKE_BUILD_TYPE=Release \
  -DPREDICTION_BUILD_EXAMPLES=ON -DPREDICTION_ENABLE_ONNX=ON \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime
cmake --build build/onnx --parallel 3
```

ONNX CTest: **133/133 passed** with parity fixtures. To run the full suite, install the Python dependencies in `.venv` per the [ML guide](ml/README.md#dependencies-and-tests), place `history_predictor.onnx` in `models/`, and [prepare the canonical CSVs](#prepare-waymo-csvs). Parity requires the exact model SHA-256 in the [artifact record](ml/artifacts/phase43_handoff.json); a fresh export is not guaranteed to match. Generate the fixtures **before** running CTest:

```bash
PYTHONPATH=. .venv/bin/python tools/generate_ort_parity_fixtures.py \
  --model models/history_predictor.onnx --val-dir data/waymo_val \
  --output-dir build/onnx/parity
PREDICTION_PARITY_DIR="$PWD/build/onnx/parity" \
  ctest --test-dir build/onnx --output-on-failure
```

Run both predictors in one pass with `--onnx-model`:

```bash
./build/onnx/waymo_benchmark --dataset-dir data/waymo_val \
  --onnx-model models/history_predictor.onnx
```

### Prepare Waymo CSVs

For the headline results, export the five Waymo Perception validation segments listed in the [canonical validation manifest](ml/manifests/canonical_validation.json). Put their uncompressed `.tfrecord` files in one directory and replace the input path below. The exporter produces paired `*_detections.csv` and `*_ground_truth.csv` files and defaults to vehicle-only labels. Skip this step if you already have the paired exports.

```bash
python3 -m venv .venv
.venv/bin/pip install 'protobuf>=4.25' 'grpcio-tools==1.76.0'
.venv/bin/python -m grpc_tools.protoc -I tools/waymo_proto --python_out=tools/waymo_proto \
  tools/waymo_proto/waymo_open_dataset/label.proto \
  tools/waymo_proto/waymo_open_dataset/dataset.proto
PYTHONPATH=tools/waymo_proto .venv/bin/python tools/export_waymo_to_csv.py \
  --input-dir /path/to/waymo/validation --output-dir data/waymo_val
```

## ML training and export

The PyTorch workflow trains a two-layer GRU on vehicle-only ground-truth histories. It takes up to 11 observations and predicts three 30-step trajectories plus mode scores. `ml.train` selects a checkpoint by validation minADE, `ml.evaluate` scores it on ground-truth history, and `ml.export_onnx` exports a self-contained, dynamic-batch **ONNX Opset 17** graph and checks it against PyTorch on CPU. See the [ML guide](ml/README.md) for commands, split provenance, and the tensor contract. Waymo CSVs and trained models are not committed.

## Repository layout and documentation

```text
.
├── CMakeLists.txt       C++17 targets and build options
├── include/prediction/  Core headers and public ONNX predictor API
├── src/                 Optional ONNX Runtime implementation
├── ml/                  PyTorch training, evaluation, and ONNX export
├── tools/               Waymo export, benchmark, parity fixtures, and BEV demo
├── tests/               C++ unit and parity tests
└── docs/                Engineering log and demo assets
```

- [Engineering log](docs/dev_log.md): design decisions, benchmark provenance, and verification history.
- [ML guide](ml/README.md): data preparation requirements, training, evaluation, and export.
