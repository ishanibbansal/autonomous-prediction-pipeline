#pragma once

#include "prediction/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace prediction {

/// One observed tracker pose kept by TrackHistoryBuffer.
/// x and y are world meters from state(0) and state(1). heading is directed
/// body yaw from state(4), not a wrapped copy and not filter velocity.
struct HistorySample {
  std::uint64_t frame_id{0};
  double timestamp{0.0};
  double x{0.0};
  double y{0.0};
  double heading{0.0};
};

/// One eligible history tensor plus the anchor used to build it.
///
/// values is contiguous row-major float32[11, 7], oldest to newest and
/// right-aligned. Left-padding rows are zero in every channel, including the
/// mask. Valid channels are (local_x, local_y, local_vx, local_vy, cos(d_yaw),
/// sin(d_yaw), 1). Velocity is a backward finite difference of double local
/// positions divided by the actual observed dt. The first valid row has zero
/// velocity. Cast to float32 happens only when the channel is written.
struct HistoryFeature {
  static constexpr std::size_t kRows = 11;
  static constexpr std::size_t kChannels = 7;
  std::array<float, kRows * kChannels> values{};
  std::size_t valid_rows{0};
  double anchor_x{0.0};
  double anchor_y{0.0};
  double anchor_yaw{0.0};
  double anchor_timestamp{0.0};
  std::uint64_t anchor_frame{0};
  std::uint64_t track_id{0};

  const float* row(std::size_t index) const { return values.data() + index * kChannels; }
};

/// Confirmed-track pose history for the Phase 4.2 feature contract.
///
/// Call update once per frame with the whole ConfirmedOnly snapshot, including
/// an empty snapshot and tracks that have no ground-truth match. Ground truth
/// is never read. At most 11 samples are kept per track_id. IDs absent from the
/// current snapshot are erased, so a Lost coasted track disappears and a later
/// reacquisition starts a new history. reset() is the segment boundary.
///
/// The first update may use any frame id, including 0, and any finite timestamp.
/// Later updates require a strictly greater frame id and a strictly later
/// timestamp. Duplicate ids, non-finite timestamps, and non-finite consumed pose
/// components (state(0), state(1), state(4)) throw std::invalid_argument and
/// leave the buffer unchanged. Filter velocity, size, status, and covariance
/// are not consumed and may be non-finite.
///
/// assemble anchors at the current frame and walks backward for j = 1..10,
/// requiring frame id f0 - j and abs(t - (t0 - 0.1 j)) <= 0.02 with no added
/// epsilon. The first missing or misaligned row stops the walk. Unsigned frame
/// ids do not wrap. Fewer than three rows, including the anchor, returns
/// nullopt. This 0.02 s history tolerance is fixed. It is not the benchmark
/// CLI's future-alignment tolerance.
class TrackHistoryBuffer {
 public:
  static constexpr std::size_t kHistorySteps = 11;
  static constexpr std::size_t kLookbackSteps = 10;
  static constexpr std::size_t kMinHistoryRows = 3;
  static constexpr std::size_t kFeatureDim = 7;
  static constexpr std::size_t kFutureSteps = 30;
  static constexpr std::size_t kModes = 3;
  static constexpr double kStepSeconds = 0.1;
  static constexpr double kTimestampToleranceS = 0.02;

  void reset();

  /// Append one sample per track and drop ids that are absent. Transactional:
  /// a rejected frame does not erase or append.
  void update(std::uint64_t frame_id, double timestamp, const std::vector<TrackState>& tracks);

  /// Feature for one track at the current frame, or nullopt when ineligible.
  std::optional<HistoryFeature> assemble(std::uint64_t track_id) const;

  bool has_frame() const { return has_frame_; }
  std::uint64_t frame_id() const { return frame_id_; }
  double timestamp() const { return timestamp_; }
  bool contains(std::uint64_t track_id) const;
  std::size_t stored_samples(std::uint64_t track_id) const;
  std::size_t track_count() const;

 private:
  struct Series {
    std::uint64_t track_id{0};
    std::vector<HistorySample> samples;
  };

  std::vector<Series> series_;
  bool has_frame_{false};
  std::uint64_t frame_id_{0};
  double timestamp_{0.0};
};

/// CPU ONNX Runtime session options. Thread counts are fixed at construction
/// and are the settings the benchmark reports. They are not "whatever the
/// library default is."
struct OnnxPredictorConfig {
  int intra_op_threads{1};
  int inter_op_threads{1};
};

/// Local-frame model outputs. trajectories is row-major [B, 3, 30, 2].
/// mode_probs is row-major [B, 3] in model order. Neither tensor is sorted or
/// renormalized.
struct OnnxLocalBatch {
  std::size_t batch{0};
  std::vector<float> trajectories;
  std::vector<float> mode_probs;
};

/// One CPU Ort::Session around an explicit ONNX file.
///
/// The public header does not include ONNX Runtime types. The session is
/// created once and reused. Load validates exactly one float32 input named
/// "history" with shape [B, 11, 7] and exactly two float32 outputs named
/// "trajectories" [B, 3, 30, 2] and "mode_probs" [B, 3]. Leading dimensions
/// must be dynamic. A missing file, a schema mismatch, or a failed load throws
/// std::invalid_argument. A failed Run throws std::runtime_error. Neither path
/// falls back to the kinematic predictor or skips the track as ineligible.
///
/// predict batches eligible tracks in input order and returns one forecast per
/// eligible track, preserving that order. An ineligible track has no entry.
/// An empty eligible set returns immediately and does not call the runtime.
/// Output mode order and probabilities are the model's. They are not
/// maneuver labels and they are not calibrated.
///
/// Model coordinates are direct local positions, not increments. World position
/// is p0 + R(psi0) p_local in double. Point j is timestamped t0 + 0.1 j for
/// j = 1..30. Velocity is the finite difference from the anchor and then
/// between consecutive waypoints, divided by the actual timestamp delta.
/// Heading is the path tangent when displacement is nonzero; otherwise the
/// previous heading is carried, starting at the raw anchor yaw. Position
/// covariance is the zero matrix: the model does not predict uncertainty.
/// Legacy waypoints copy the highest-probability mode without velocity. Ties
/// keep the lowest mode index.
class OnnxTrajectoryPredictor {
 public:
  explicit OnnxTrajectoryPredictor(std::string model_path, OnnxPredictorConfig config = {});
  ~OnnxTrajectoryPredictor();

  OnnxTrajectoryPredictor(OnnxTrajectoryPredictor&&) noexcept;
  OnnxTrajectoryPredictor& operator=(OnnxTrajectoryPredictor&&) noexcept;
  OnnxTrajectoryPredictor(const OnnxTrajectoryPredictor&) = delete;
  OnnxTrajectoryPredictor& operator=(const OnnxTrajectoryPredictor&) = delete;

  const std::string& model_path() const;
  const OnnxPredictorConfig& config() const;
  /// ONNX Runtime version string reported by the loaded library.
  const std::string& runtime_version() const;
  /// Number of session Run calls, including a discarded warm-up.
  std::uint64_t inference_count() const;

  /// Eligible forecasts only, in the order of tracks. Does not update history.
  std::vector<PredictedTrajectory> predict(const std::vector<TrackState>& tracks,
                                           const TrackHistoryBuffer& history) const;

  /// Run one already-serialized float32[B, 11, 7] tensor. B == 0 does not call
  /// the runtime. This is the raw-output parity path: the tensor is not rebuilt.
  OnnxLocalBatch infer_features(const float* features, std::size_t batch) const;

  /// Production unprojection. local is [3, 30, 2], probabilities is [3].
  static PredictedTrajectory trajectory_from_local(const TrackState& track, double anchor_timestamp,
                                                   double anchor_x, double anchor_y, double anchor_yaw,
                                                   const float* local, const float* probabilities);

  static Eigen::Vector2d local_to_world(double local_x, double local_y, double origin_x, double origin_y,
                                        double yaw);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace prediction
