# Phase 4.2 history predictor

PyTorch package for a three-mode, 3-second vehicle trajectory predictor. It reads vehicle-only `*_ground_truth.csv` files from `tools/export_waymo_to_csv.py`. It does not import TensorFlow or the Waymo runtime, and it does not link the C++ tracker.

These scores are **ground-truth-history validation**. The same laser-label history is the input. They are not tracker-fed, not a detector benchmark, and not Waymo leaderboard scores. Validation selects the checkpoint; it is not an independent test set. Neither 27,030 examples nor an improvement over 0.540 m is a Phase 4.2 acceptance criterion.

Phase 4.3 consumes this contract from tracker state, not from these CSVs. `TrackHistoryBuffer` and `OnnxTrajectoryPredictor` rebuild the same features and score both predictors on the common tracker-fed cohort. A miss drops the track from `ConfirmedOnly`; reacquisition does not reuse pre-gap history, and that coverage gap is reported rather than filled with filter velocity or a kinematic fallback. See the repository README for the C++ build and the paired benchmark.

## Vehicle-only provenance

The CSV schema is

```text
frame_id,timestamp,gt_id,world_x,world_y,size_x,size_y,world_heading
```

There is no class column. An all-class export cannot be filtered reliably after the fact. Pass only exports made with the default `--vehicle-only` switch. That is an input requirement, not a filter this loader can reconstruct.

## Data split

```bash
python -m ml.train --train-dir /path/to/train --val-dir /path/to/val --output-dir models
python -m ml.evaluate --checkpoint models/history_predictor.pt --val-dir /path/to/val --cpu
python -m ml.export_onnx --checkpoint models/history_predictor.pt --val-dir /path/to/val \
  --output models/history_predictor.onnx
```

Segment ids are the filename with the exact `_ground_truth.csv` suffix removed. Before windows are built, every training segment whose id is in validation is excluded and logged, including `10072140764565668044_4060_000_4080_000` when it is present. A training file that is byte-identical to a validation file under a different name is excluded too. Either split with no eligible windows is an error.

Canonical mode is the default. `manifests/canonical_validation.json` freezes the validation segment ids and the SHA-256 of each `_ground_truth.csv`. Missing, extra, or changed validation files are rejected. `--no-canonical` is for synthetic fixtures; it does not weaken the check used for the frozen set.

Rows are grouped by `(segment_id, gt_id)`, never by `gt_id` alone. The loader rejects a bad header, non-finite values, duplicate `(frame_id, gt_id)` rows, and a per-agent timestamp or frame id that is not strictly increasing.

## Window contract

An example is anchored at an observed row `(f_0, t_0)`.

History is oldest-to-newest, at most 11 rows, including the anchor. Lookback step `j = 1..10` requires the same agent at frame `f_0 - j` within 0.02 s of `t_0 - 0.1 j`, inclusive under the selector's IEEE-754 double subtraction. The first gap or misaligned row stops the walk. Older rows beyond that gap are not used. Fewer than three valid rows drops the anchor. Remaining rows are left-padded with zeros in all seven channels. This is the Phase 4.2 history policy, not a rule from the benchmark. Zero-padding still occupies GRU steps; it is not a skipped recurrent update.

Future step `j = 1..30` uses the benchmark rule: same agent, frame and timestamp strictly after the anchor, timestamp strictly after the preceding selected sample, no reuse, absolute error at most 0.02 s. The nearest eligible sample wins. An exact computed tie keeps the earlier timestamp. The label is that sample's observed position. There is no interpolation. One missing step drops the window. Future rows never enter the features.

A note on the 0.02 s bound: `abs((1.1 + 0.02) - 1.1)` is one ulp above `0.02`, so that particular sum is rejected by this selector and by the C++ benchmark. The inclusive edge is the largest double whose absolute error is still `<= 0.02`.

## Features and augmentation

```text
p_local = R(-psi_0) (p_world - p_0)
p_world = p_0 + R(psi_0) p_local     # deployment inverse; not in the ONNX graph
```

Input is float32 `[batch, 11, 7]`:

| channel | meaning |
| --- | --- |
| 0, 1 | local x, y (m) |
| 2, 3 | local vx, vy (m/s) |
| 4, 5 | cos(d_yaw), sin(d_yaw) |
| 6 | valid mask |

Valid-row velocity is the backward finite difference of local positions divided by the actual observed timestamp difference. The first valid row has zero velocity. Heading is the body-yaw difference relative to the anchor, wrapped with `atan2(sin, cos)`. This is the Phase 4.3 feature contract: finite differences of tracked positions, not the filter velocity state.

Augmentation runs only in training. Defaults jitter valid history positions, including the anchor, by 0.05 m per axis and headings by 0.02 rad. Features are recomputed from the perturbed anchor, and the clean world-frame future is expressed in that same frame. With probability 0.5 the history and target are reflected laterally (`local_y`, `local_vy`, `sin(d_yaw)`, target y). Mask and padding are unchanged. These noise levels are heuristics, not measured tracker error. The clean anchor-to-final-target displacement used by the moving subset is computed before augmentation.

## Model and loss

Each history row is `Linear(7, 64) -> LayerNorm -> ReLU`, then multiplied by its validity mask. A two-layer unidirectional `GRU(64, 128, batch_first=True)` consumes the fixed 11-step sequence. The initial state is zeros sized from the runtime batch. The encoded state is the top layer's final state, `[batch, 128]`.

A `128 -> 128 -> 180` MLP, with ReLU between the linears, emits direct local positions at +0.1 s through +3.0 s, reshaped to `[batch, 3, 30, 2]`. There is no anchor waypoint and no cumulative sum. A `128 -> 64 -> 3` head returns logits. Softmax is applied over modes only at inference, including inside the ONNX graph. Those scores are not calibrated maneuver probabilities.

For a target `[batch, 30, 2]`, each mode's ADE is the mean of the 30 Euclidean distances. The detached argmin is the winner; an exact tie keeps the lowest mode index. Regression is mean coordinate-wise Smooth L1 (`beta=1.0`) on the winner only. Classification is mean cross-entropy on the raw logits. The default total is regression + `0.5 *` classification. Training logs per-mode win counts so mode collapse is visible.

## Training and evaluation

AdamW at `1e-3`, cosine annealing over the epoch budget, global gradient-norm clip `1.0`. The seed covers Python, NumPy, PyTorch initialization, the shuffle generator, and CUDA. Augmentation uses `SeedSequence([seed, epoch, index])`, so worker scheduling does not change which noise an index sees. `num_workers` defaults to 0; a worker init hook still reseeds worker RNGs when workers are enabled.

Determinism limits: this was tested with PyTorch 2.15.0+cu132 on an RTX 2060 and on CPU. CUDA reductions and different library builds are not bit-stable. Checkpoint selection uses pooled validation `mean_min_ade` and keeps the earlier epoch on a tie. The checkpoint stores the model, architecture config, seed, training config, split provenance (paths, SHA-256, exclusions), and the selected epoch.

Reported metrics, pooled per trajectory:

- `evaluated_trajectories`
- `mean_min_ade`
- `mean_min_fde`
- `miss_rate`

for all vehicles and for the subset whose clean anchor-to-final-target displacement is strictly greater than 1.0 m. ADE and FDE are minimized independently over the three modes, ignoring confidence. A miss is minFDE `> 2.0` m; exactly 2.0 m is a hit. An empty subgroup is `N/A`. Coverage is printed per validation segment.

## ONNX

One self-contained opset-17 graph, exported in CPU eval mode. Only the inference graph is exported.

| tensor | name | type and shape |
| --- | --- | --- |
| input | `history` | float32 `[batch, 11, 7]` |
| output | `trajectories` | float32 `[batch, 3, 30, 2]` |
| output | `mode_probs` | float32 `[batch, 3]` |

Only batch is dynamic. Pinned exporter configuration, tested with `nn.GRU` at opset 17 on torch 2.15.0:

- `dynamo=False` (legacy TorchScript exporter; not the 2.9+ dynamo default)
- `opset_version=17`
- `do_constant_folding=True`
- `external_data=False`
- `training=EVAL`
- example batch size 1
- `dynamic_axes` on axis 0 of the input and both outputs

The zero GRU initial state is created inside the module from `history.shape[0]`. The exported graph derives it as `Shape(history) -> Gather -> ConstantOfShape`, sliced per layer. It is not an initializer sized from the example batch. Export verification checks that ancestry, runs `onnx.checker`, and loads the graph with ONNX Runtime's CPU provider.

Verification uses batch size 1 for every case and one stacked batch larger than 1. Synthetic inputs cover padded and full histories plus stationary and moving vehicles. Real windows, when `--val-dir` is set, are a deterministic stratified sample: the median window (or even spacing if `--real-windows` is greater than 1) of the stationary class (`clean displacement <= 1.0 m`) and the moving class (`> 1.0 m`) in every canonical validation segment. The first-N sorted-file sampler is not used. The high-displacement anchor `10203656353524179475_7625_000_7645_000` / `XKFDjHhG0sIsQe0Jt89qJg` / frame 79 is always included, at batch size 1 and inside the larger batch. Canonical mode fails if that anchor or either motion class in any frozen segment is missing.

Names, dtypes, shapes, finite values, and probability row sums are checked. `mode_probs` keep a strict maximum absolute difference `< 1e-5` versus PyTorch CPU. Trajectory coordinates pass only `np.allclose(ort, torch, atol=1e-5, rtol=1e-5)`. The original absolute-only trajectory gate did not pass on the trained artifact: the measured maximum is `2.288818359375e-05` m. Count float32 ULPs at the predicted coordinate that produced the residual, not at the ground-truth displacement. On that artifact the batch-1 residual is `1.9073486328125e-05` m, five ULPs at about `47.4369` m, and the stacked maximum is six ULPs at about `62.9770` m. `66.8734` m is the required window's ground-truth displacement, not a predicted coordinate. A few ULPs are consistent with float32 reduction-order differences; that is not a proven root cause. Verification prints both `max_abs` and `max_rel` and fails if allclose misses or if `mode_probs` miss the strict absolute gate. Neither gate is silently relaxed. `--handoff` is accepted only with `--val-dir` and canonical validation, and the record is written only after that verification succeeds. `--allow-synthetic-only` is the smoke-test path and is not a substitute for the trained-checkpoint check.

## Dependencies and tests

```bash
python3 -m venv .venv
.venv/bin/pip install -r ml/requirements.txt
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv/bin/python -m pytest ml/tests -q
```

Tested environment: Python 3.14.4, torch 2.15.0+cu132, onnx 1.19.0 (built from the sdist; no cp314 wheel), onnxruntime 1.32.0, numpy 2.5.5, protobuf 6.33.6. `onnx` 1.19.0's sdist builds against the protobuf already used by the CSV exporter. No TensorFlow package is installed.

Generated checkpoints and ONNX files belong under `/models/`, which is gitignored. Do not commit them or Waymo CSVs. The Phase 4.3 handoff record is `ml/artifacts/phase43_handoff.json`: artifact SHA-256 and the split, seed, epoch, and metric provenance of the bytes named there.
