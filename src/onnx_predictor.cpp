#include "prediction/onnx_predictor.hpp"

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>

namespace prediction {
namespace {

constexpr char kHistoryName[] = "history";
constexpr char kTrajectoryName[] = "trajectories";
constexpr char kProbabilityName[] = "mode_probs";
constexpr double kProbabilitySumTolerance = 1e-6;

std::string shape_text(const std::vector<std::int64_t>& shape) {
  std::string text = "[";
  for (std::size_t index = 0; index < shape.size(); ++index) {
    if (index != 0U) {
      text += ", ";
    }
    text += std::to_string(shape[index]);
  }
  text += "]";
  return text;
}

void require_float_tensor(const Ort::TypeInfo& type, const char* name, std::size_t rank,
                          const std::int64_t* tail, std::size_t tail_count) {
  const Ort::ConstTensorTypeAndShapeInfo tensor = type.GetTensorTypeAndShapeInfo();
  if (tensor.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    throw std::invalid_argument(std::string(name) + " must be float32");
  }
  const std::vector<std::int64_t> shape = tensor.GetShape();
  if (shape.size() != rank || tail_count + 1U != rank) {
    throw std::invalid_argument(std::string(name) + " rank must be " + std::to_string(rank) + ", got " +
                                shape_text(shape));
  }
  // A symbolic batch axis is negative. A fixed leading dimension is rejected.
  if (!(shape[0] < 0)) {
    throw std::invalid_argument(std::string(name) +
                                " leading dimension must be dynamic, got " + shape_text(shape));
  }
  for (std::size_t index = 0; index < tail_count; ++index) {
    if (shape[index + 1U] != tail[index]) {
      throw std::invalid_argument(std::string(name) + " trailing shape must be fixed, got " +
                                  shape_text(shape));
    }
  }
}

void validate_session_schema(const Ort::Session& session) {
  if (session.GetInputCount() != 1U || session.GetOutputCount() != 2U) {
    throw std::invalid_argument(
        "ONNX model must have exactly one input and two outputs, got " +
        std::to_string(session.GetInputCount()) + " inputs and " +
        std::to_string(session.GetOutputCount()) + " outputs");
  }
  if (session.GetOverridableInitializerCount() != 0U) {
    throw std::invalid_argument("ONNX model must not have overridable initializers");
  }
  Ort::AllocatorWithDefaultOptions allocator;
  const std::string input_name = session.GetInputNameAllocated(0, allocator).get();
  if (input_name != kHistoryName) {
    throw std::invalid_argument("ONNX input must be named 'history', got '" + input_name + "'");
  }
  const std::int64_t history_tail[] = {static_cast<std::int64_t>(TrackHistoryBuffer::kHistorySteps),
                                       static_cast<std::int64_t>(TrackHistoryBuffer::kFeatureDim)};
  require_float_tensor(session.GetInputTypeInfo(0), kHistoryName, 3U, history_tail, 2U);

  bool saw_trajectories = false;
  bool saw_probabilities = false;
  const std::int64_t trajectory_tail[] = {static_cast<std::int64_t>(TrackHistoryBuffer::kModes),
                                         static_cast<std::int64_t>(TrackHistoryBuffer::kFutureSteps), 2};
  const std::int64_t probability_tail[] = {static_cast<std::int64_t>(TrackHistoryBuffer::kModes)};
  for (std::size_t index = 0; index < 2U; ++index) {
    const std::string name = session.GetOutputNameAllocated(index, allocator).get();
    if (name == kTrajectoryName) {
      require_float_tensor(session.GetOutputTypeInfo(index), kTrajectoryName, 4U, trajectory_tail, 3U);
      saw_trajectories = true;
    } else if (name == kProbabilityName) {
      require_float_tensor(session.GetOutputTypeInfo(index), kProbabilityName, 2U, probability_tail, 1U);
      saw_probabilities = true;
    } else {
      throw std::invalid_argument("unexpected ONNX output '" + name + "'");
    }
  }
  if (!saw_trajectories || !saw_probabilities) {
    throw std::invalid_argument("ONNX outputs must be named 'trajectories' and 'mode_probs'");
  }
}

std::vector<std::int64_t> tensor_shape(const Ort::Value& value, const char* name) {
  if (!value.IsTensor()) {
    throw std::runtime_error(std::string(name) + " output is not a tensor");
  }
  return value.GetTensorTypeAndShapeInfo().GetShape();
}

void require_concrete_shape(const std::vector<std::int64_t>& shape, const std::int64_t* expected,
                            std::size_t rank, const char* name) {
  if (shape.size() != rank) {
    throw std::runtime_error(std::string(name) + " rank mismatch: " + shape_text(shape));
  }
  for (std::size_t index = 0; index < rank; ++index) {
    if (shape[index] != expected[index]) {
      throw std::runtime_error(std::string(name) + " shape mismatch, got " + shape_text(shape));
    }
  }
}

const float* tensor_floats(const Ort::Value& value, std::size_t count, const char* name) {
  if (value.GetTensorTypeAndShapeInfo().GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
    throw std::runtime_error(std::string(name) + " output is not float32");
  }
  if (value.GetTensorTypeAndShapeInfo().GetElementCount() != count) {
    throw std::runtime_error(std::string(name) + " output element count mismatch");
  }
  const float* data = value.GetTensorData<float>();
  if (data == nullptr && count != 0U) {
    throw std::runtime_error(std::string(name) + " output data is null");
  }
  return data;
}

void require_probabilities(const float* probabilities, std::size_t batch) {
  for (std::size_t row = 0; row < batch; ++row) {
    double sum = 0.0;
    for (std::size_t mode = 0; mode < TrackHistoryBuffer::kModes; ++mode) {
      const float value = probabilities[row * TrackHistoryBuffer::kModes + mode];
      if (!std::isfinite(value) || value < 0.0F || value > 1.0F) {
        throw std::runtime_error("mode_probs[" + std::to_string(row) + ", " + std::to_string(mode) +
                                 "] is outside [0, 1] or non-finite");
      }
      sum += static_cast<double>(value);
    }
    if (!(std::abs(sum - 1.0) <= kProbabilitySumTolerance)) {
      throw std::runtime_error("mode_probs[" + std::to_string(row) +
                               "] does not sum to 1 within 1e-6");
    }
  }
}

void require_finite_trajectory(const float* trajectories, std::size_t batch) {
  const std::size_t count =
      batch * TrackHistoryBuffer::kModes * TrackHistoryBuffer::kFutureSteps * 2U;
  for (std::size_t index = 0; index < count; ++index) {
    if (!std::isfinite(trajectories[index])) {
      throw std::runtime_error("trajectories contain a non-finite value");
    }
  }
}

Eigen::Vector2d rotate_to_local(double x, double y, double origin_x, double origin_y, double yaw) {
  const double cosine = std::cos(-yaw);
  const double sine = std::sin(-yaw);
  const double delta_x = x - origin_x;
  const double delta_y = y - origin_y;
  return Eigen::Vector2d(cosine * delta_x - sine * delta_y, sine * delta_x + cosine * delta_y);
}

HistoryFeature features_from_rows(const std::vector<HistorySample>& rows) {
  if (rows.empty() || rows.size() > TrackHistoryBuffer::kHistorySteps) {
    throw std::invalid_argument("history row count is outside [1, 11]");
  }
  HistoryFeature feature;
  feature.valid_rows = rows.size();
  const HistorySample& anchor = rows.back();
  feature.anchor_x = anchor.x;
  feature.anchor_y = anchor.y;
  feature.anchor_yaw = anchor.heading;
  feature.anchor_timestamp = anchor.timestamp;
  feature.anchor_frame = anchor.frame_id;
  const std::size_t offset = TrackHistoryBuffer::kHistorySteps - rows.size();
  bool have_previous = false;
  double previous_x = 0.0;
  double previous_y = 0.0;
  double previous_time = 0.0;
  for (std::size_t index = 0; index < rows.size(); ++index) {
    const HistorySample& sample = rows[index];
    const Eigen::Vector2d local =
        rotate_to_local(sample.x, sample.y, anchor.x, anchor.y, anchor.heading);
    double velocity_x = 0.0;
    double velocity_y = 0.0;
    if (have_previous) {
      const double dt = sample.timestamp - previous_time;
      if (!(dt > 0.0) || !std::isfinite(dt)) {
        throw std::invalid_argument("history timestamp difference is not strictly positive");
      }
      velocity_x = (local.x() - previous_x) / dt;
      velocity_y = (local.y() - previous_y) / dt;
    }
    const double delta_yaw = std::atan2(std::sin(sample.heading - anchor.heading),
                                        std::cos(sample.heading - anchor.heading));
    float* slot = feature.values.data() + (offset + index) * TrackHistoryBuffer::kFeatureDim;
    slot[0] = static_cast<float>(local.x());
    slot[1] = static_cast<float>(local.y());
    slot[2] = static_cast<float>(velocity_x);
    slot[3] = static_cast<float>(velocity_y);
    slot[4] = static_cast<float>(std::cos(delta_yaw));
    slot[5] = static_cast<float>(std::sin(delta_yaw));
    slot[6] = 1.0F;
    previous_x = local.x();
    previous_y = local.y();
    previous_time = sample.timestamp;
    have_previous = true;
  }
  return feature;
}

const HistorySample* find_frame(const std::vector<HistorySample>& samples, std::uint64_t frame_id) {
  for (const HistorySample& sample : samples) {
    if (sample.frame_id == frame_id) {
      return &sample;
    }
  }
  return nullptr;
}

}  // namespace

void TrackHistoryBuffer::reset() {
  series_.clear();
  has_frame_ = false;
  frame_id_ = 0;
  timestamp_ = 0.0;
}

void TrackHistoryBuffer::update(std::uint64_t frame_id, double timestamp,
                                const std::vector<TrackState>& tracks) {
  if (!std::isfinite(timestamp)) {
    throw std::invalid_argument("TrackHistoryBuffer timestamp must be finite");
  }
  if (has_frame_ && !(frame_id > frame_id_)) {
    throw std::invalid_argument("TrackHistoryBuffer frame_id must be strictly increasing");
  }
  if (has_frame_ && !(timestamp > timestamp_)) {
    throw std::invalid_argument("TrackHistoryBuffer timestamp must be strictly increasing");
  }

  std::vector<std::uint64_t> ids;
  ids.reserve(tracks.size());
  for (const TrackState& track : tracks) {
    if (!std::isfinite(track.state(0)) || !std::isfinite(track.state(1)) ||
        !std::isfinite(track.state(4))) {
      throw std::invalid_argument("TrackHistoryBuffer consumed pose component is non-finite");
    }
    ids.push_back(track.track_id);
  }
  std::vector<std::uint64_t> sorted_ids = ids;
  std::sort(sorted_ids.begin(), sorted_ids.end());
  if (std::adjacent_find(sorted_ids.begin(), sorted_ids.end()) != sorted_ids.end()) {
    throw std::invalid_argument("TrackHistoryBuffer snapshot has a duplicate track_id");
  }

  for (const TrackState& track : tracks) {
    Series* series = nullptr;
    for (Series& existing : series_) {
      if (existing.track_id == track.track_id) {
        series = &existing;
        break;
      }
    }
    if (series == nullptr) {
      series_.push_back(Series{});
      series = &series_.back();
      series->track_id = track.track_id;
    }
    HistorySample sample;
    sample.frame_id = frame_id;
    sample.timestamp = timestamp;
    sample.x = track.state(0);
    sample.y = track.state(1);
    sample.heading = track.state(4);
    series->samples.push_back(sample);
    if (series->samples.size() > kHistorySteps) {
      series->samples.erase(series->samples.begin(),
                            series->samples.end() - static_cast<std::ptrdiff_t>(kHistorySteps));
    }
  }

  series_.erase(std::remove_if(series_.begin(), series_.end(),
                               [&sorted_ids](const Series& series) {
                                 return !std::binary_search(sorted_ids.begin(), sorted_ids.end(),
                                                            series.track_id);
                               }),
                series_.end());
  has_frame_ = true;
  frame_id_ = frame_id;
  timestamp_ = timestamp;
}

std::optional<HistoryFeature> TrackHistoryBuffer::assemble(std::uint64_t track_id) const {
  if (!has_frame_) {
    return std::nullopt;
  }
  const Series* series = nullptr;
  for (const Series& existing : series_) {
    if (existing.track_id == track_id) {
      series = &existing;
      break;
    }
  }
  if (series == nullptr || series->samples.empty() || series->samples.back().frame_id != frame_id_) {
    return std::nullopt;
  }

  const HistorySample& anchor = series->samples.back();
  std::vector<HistorySample> rows;
  rows.push_back(anchor);
  for (std::size_t step = 1; step <= kLookbackSteps; ++step) {
    if (anchor.frame_id < static_cast<std::uint64_t>(step)) {
      break;
    }
    const std::uint64_t wanted = anchor.frame_id - static_cast<std::uint64_t>(step);
    const HistorySample* sample = find_frame(series->samples, wanted);
    if (sample == nullptr) {
      break;
    }
    const double target = anchor.timestamp - static_cast<double>(step) * kStepSeconds;
    const double difference = std::abs(sample->timestamp - target);
    // Direct comparison. Do not add an epsilon on top of the 0.02 s bound.
    if (!std::isfinite(difference) || difference > kTimestampToleranceS) {
      break;
    }
    rows.push_back(*sample);
  }
  if (rows.size() < kMinHistoryRows) {
    return std::nullopt;
  }
  std::reverse(rows.begin(), rows.end());
  HistoryFeature feature = features_from_rows(rows);
  feature.track_id = track_id;
  return feature;
}

bool TrackHistoryBuffer::contains(std::uint64_t track_id) const {
  for (const Series& series : series_) {
    if (series.track_id == track_id) {
      return true;
    }
  }
  return false;
}

std::size_t TrackHistoryBuffer::stored_samples(std::uint64_t track_id) const {
  for (const Series& series : series_) {
    if (series.track_id == track_id) {
      return series.samples.size();
    }
  }
  return 0U;
}

std::size_t TrackHistoryBuffer::track_count() const { return series_.size(); }

struct OnnxTrajectoryPredictor::Impl {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "prediction_onnx"};
  mutable std::optional<Ort::Session> session;
  Ort::MemoryInfo memory_info{nullptr};
  OnnxPredictorConfig config{};
  std::string model_path;
  std::string runtime_version;
  mutable std::uint64_t inference_count{0};
};

OnnxTrajectoryPredictor::OnnxTrajectoryPredictor(std::string model_path, OnnxPredictorConfig config)
    : impl_(std::make_unique<Impl>()) {
  if (config.intra_op_threads < 1 || config.inter_op_threads < 1) {
    throw std::invalid_argument("OnnxPredictorConfig thread counts must be >= 1");
  }
  std::error_code error;
  const bool regular = std::filesystem::is_regular_file(model_path, error);
  if (error || !regular) {
    throw std::invalid_argument("ONNX model path is not a readable file: " + model_path);
  }

  // Fixed CPU policy: one intra thread, one inter thread, all graph opts,
  // sequential execution. The benchmark reports these settings, not a default.
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(config.intra_op_threads);
  options.SetInterOpNumThreads(config.inter_op_threads);
  options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  options.SetExecutionMode(ORT_SEQUENTIAL);
  try {
    impl_->session.emplace(impl_->env, model_path.c_str(), options);
  } catch (const Ort::Exception& exception) {
    throw std::invalid_argument(std::string("failed to load ONNX model '") + model_path +
                                "': " + exception.what());
  }
  try {
    validate_session_schema(*impl_->session);
  } catch (const Ort::Exception& exception) {
    throw std::invalid_argument(std::string("ONNX model schema is incompatible: ") + exception.what());
  }
  impl_->memory_info = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  impl_->config = config;
  impl_->model_path = std::move(model_path);
  impl_->runtime_version = Ort::GetVersionString();
}

OnnxTrajectoryPredictor::~OnnxTrajectoryPredictor() = default;
OnnxTrajectoryPredictor::OnnxTrajectoryPredictor(OnnxTrajectoryPredictor&&) noexcept = default;
OnnxTrajectoryPredictor& OnnxTrajectoryPredictor::operator=(OnnxTrajectoryPredictor&&) noexcept = default;

const std::string& OnnxTrajectoryPredictor::model_path() const { return impl_->model_path; }

const OnnxPredictorConfig& OnnxTrajectoryPredictor::config() const { return impl_->config; }

const std::string& OnnxTrajectoryPredictor::runtime_version() const { return impl_->runtime_version; }

std::uint64_t OnnxTrajectoryPredictor::inference_count() const { return impl_->inference_count; }

OnnxLocalBatch OnnxTrajectoryPredictor::infer_features(const float* features, std::size_t batch) const {
  OnnxLocalBatch result;
  result.batch = batch;
  if (batch == 0U) {
    return result;
  }
  if (features == nullptr || impl_ == nullptr || !impl_->session.has_value()) {
    throw std::invalid_argument("infer_features requires a loaded session and a feature pointer");
  }
  std::vector<float> owned(features, features + batch * HistoryFeature::kRows * HistoryFeature::kChannels);
  const std::int64_t shape[] = {static_cast<std::int64_t>(batch),
                                static_cast<std::int64_t>(HistoryFeature::kRows),
                                static_cast<std::int64_t>(HistoryFeature::kChannels)};
  Ort::Value input =
      Ort::Value::CreateTensor<float>(impl_->memory_info, owned.data(), owned.size(), shape, 3U);
  const char* input_names[] = {kHistoryName};
  const char* output_names[] = {kTrajectoryName, kProbabilityName};
  std::vector<Ort::Value> outputs;
  try {
    Ort::RunOptions run_options;
    outputs = impl_->session->Run(run_options, input_names, &input, 1U, output_names, 2U);
  } catch (const Ort::Exception& exception) {
    throw std::runtime_error(std::string("ONNX inference failed: ") + exception.what());
  }
  ++impl_->inference_count;
  if (outputs.size() != 2U) {
    throw std::runtime_error("ONNX inference returned the wrong number of outputs");
  }

  const std::int64_t trajectory_shape[] = {static_cast<std::int64_t>(batch),
                                          static_cast<std::int64_t>(TrackHistoryBuffer::kModes),
                                          static_cast<std::int64_t>(TrackHistoryBuffer::kFutureSteps), 2};
  const std::int64_t probability_shape[] = {static_cast<std::int64_t>(batch),
                                           static_cast<std::int64_t>(TrackHistoryBuffer::kModes)};
  require_concrete_shape(tensor_shape(outputs[0], kTrajectoryName), trajectory_shape, 4U, kTrajectoryName);
  require_concrete_shape(tensor_shape(outputs[1], kProbabilityName), probability_shape, 2U,
                         kProbabilityName);
  const std::size_t trajectory_count =
      batch * TrackHistoryBuffer::kModes * TrackHistoryBuffer::kFutureSteps * 2U;
  const std::size_t probability_count = batch * TrackHistoryBuffer::kModes;
  const float* trajectory_data = tensor_floats(outputs[0], trajectory_count, kTrajectoryName);
  const float* probability_data = tensor_floats(outputs[1], probability_count, kProbabilityName);
  require_finite_trajectory(trajectory_data, batch);
  require_probabilities(probability_data, batch);
  result.trajectories.assign(trajectory_data, trajectory_data + trajectory_count);
  result.mode_probs.assign(probability_data, probability_data + probability_count);
  return result;
}

Eigen::Vector2d OnnxTrajectoryPredictor::local_to_world(double local_x, double local_y, double origin_x,
                                                       double origin_y, double yaw) {
  const double cosine = std::cos(yaw);
  const double sine = std::sin(yaw);
  return Eigen::Vector2d(origin_x + cosine * local_x - sine * local_y,
                         origin_y + sine * local_x + cosine * local_y);
}

PredictedTrajectory OnnxTrajectoryPredictor::trajectory_from_local(
    const TrackState& track, double anchor_timestamp, double anchor_x, double anchor_y, double anchor_yaw,
    const float* local, const float* probabilities) {
  if (local == nullptr || probabilities == nullptr) {
    throw std::invalid_argument("trajectory_from_local requires local positions and probabilities");
  }
  if (!std::isfinite(anchor_timestamp) || !std::isfinite(anchor_x) || !std::isfinite(anchor_y) ||
      !std::isfinite(anchor_yaw)) {
    throw std::invalid_argument("trajectory_from_local anchor pose is non-finite");
  }
  double sum = 0.0;
  std::size_t best_mode = 0;
  for (std::size_t mode = 0; mode < TrackHistoryBuffer::kModes; ++mode) {
    const float value = probabilities[mode];
    if (!std::isfinite(value) || value < 0.0F || value > 1.0F) {
      throw std::invalid_argument("trajectory_from_local probability is outside [0, 1] or non-finite");
    }
    sum += static_cast<double>(value);
    // Strict greater-than keeps the lowest index on an exact tie.
    if (value > probabilities[best_mode]) {
      best_mode = mode;
    }
  }
  if (!(std::abs(sum - 1.0) <= kProbabilitySumTolerance)) {
    throw std::invalid_argument("trajectory_from_local probabilities do not sum to 1 within 1e-6");
  }

  PredictedTrajectory forecast;
  forecast.track_id = track.track_id;
  forecast.current_state = track;
  forecast.modes.resize(TrackHistoryBuffer::kModes);
  forecast.waypoints.resize(TrackHistoryBuffer::kFutureSteps);
  for (std::size_t mode = 0; mode < TrackHistoryBuffer::kModes; ++mode) {
    forecast.modes[mode].probability = static_cast<double>(probabilities[mode]);
    forecast.modes[mode].waypoints.resize(TrackHistoryBuffer::kFutureSteps);
    Eigen::Vector2d previous_position(anchor_x, anchor_y);
    double previous_time = anchor_timestamp;
    // Raw anchor yaw, not a re-normalized copy. Zero covariance is the
    // not-modeled placeholder: the graph does not emit uncertainty.
    double carried_heading = anchor_yaw;
    for (std::size_t step = 1; step <= TrackHistoryBuffer::kFutureSteps; ++step) {
      const double timestamp =
          anchor_timestamp + static_cast<double>(step) * TrackHistoryBuffer::kStepSeconds;
      if (!std::isfinite(timestamp) || !(timestamp > previous_time)) {
        throw std::overflow_error("neural forecast timestamp is non-finite or not increasing");
      }
      const double dt = timestamp - previous_time;
      const std::size_t base = (mode * TrackHistoryBuffer::kFutureSteps + (step - 1U)) * 2U;
      const double local_x = static_cast<double>(local[base]);
      const double local_y = static_cast<double>(local[base + 1U]);
      if (!std::isfinite(local_x) || !std::isfinite(local_y)) {
        throw std::runtime_error("neural local waypoint is non-finite");
      }
      const Eigen::Vector2d world = local_to_world(local_x, local_y, anchor_x, anchor_y, anchor_yaw);
      if (!world.allFinite()) {
        throw std::overflow_error("neural world waypoint is non-finite");
      }
      const Eigen::Vector2d delta = world - previous_position;
      if (delta.x() != 0.0 || delta.y() != 0.0) {
        carried_heading = std::atan2(delta.y(), delta.x());
      }
      TrajectoryPoint point;
      point.position = world;
      point.velocity = delta / dt;
      point.heading = carried_heading;
      point.timestamp = timestamp;
      point.position_covariance.setZero();
      if (!point.velocity.allFinite() || !std::isfinite(point.heading)) {
        throw std::overflow_error("neural velocity or heading is non-finite");
      }
      forecast.modes[mode].waypoints[step - 1U] = point;
      previous_position = world;
      previous_time = timestamp;
    }
  }

  for (std::size_t step = 0; step < TrackHistoryBuffer::kFutureSteps; ++step) {
    const TrajectoryPoint& source = forecast.modes[best_mode].waypoints[step];
    PredictedWaypoint legacy;
    legacy.timestamp = source.timestamp;
    legacy.position = source.position;
    legacy.heading = source.heading;
    legacy.position_covariance.setZero();
    forecast.waypoints[step] = legacy;
  }
  return forecast;
}

std::vector<PredictedTrajectory> OnnxTrajectoryPredictor::predict(
    const std::vector<TrackState>& tracks, const TrackHistoryBuffer& history) const {
  if (tracks.empty()) {
    return {};
  }
  std::vector<std::uint64_t> ids;
  ids.reserve(tracks.size());
  for (const TrackState& track : tracks) {
    ids.push_back(track.track_id);
  }
  std::sort(ids.begin(), ids.end());
  if (std::adjacent_find(ids.begin(), ids.end()) != ids.end()) {
    throw std::invalid_argument("OnnxTrajectoryPredictor input has a duplicate track_id");
  }

  struct Row {
    std::size_t track_index{0};
    HistoryFeature feature;
  };
  std::vector<Row> rows;
  rows.reserve(tracks.size());
  for (std::size_t index = 0; index < tracks.size(); ++index) {
    std::optional<HistoryFeature> feature = history.assemble(tracks[index].track_id);
    if (!feature.has_value()) {
      continue;
    }
    if (tracks[index].state(0) != feature->anchor_x || tracks[index].state(1) != feature->anchor_y ||
        tracks[index].state(4) != feature->anchor_yaw) {
      throw std::invalid_argument(
          "OnnxTrajectoryPredictor track pose does not match the history anchor for track " +
          std::to_string(tracks[index].track_id));
    }
    rows.push_back(Row{index, *feature});
  }
  if (rows.empty()) {
    return {};
  }

  std::vector<float> packed(rows.size() * HistoryFeature::kRows * HistoryFeature::kChannels, 0.0F);
  for (std::size_t row = 0; row < rows.size(); ++row) {
    std::copy(rows[row].feature.values.begin(), rows[row].feature.values.end(),
              packed.begin() + static_cast<std::ptrdiff_t>(row * rows[row].feature.values.size()));
  }
  const OnnxLocalBatch local = infer_features(packed.data(), rows.size());
  std::vector<PredictedTrajectory> forecasts;
  forecasts.reserve(rows.size());
  const std::size_t trajectory_stride = TrackHistoryBuffer::kModes * TrackHistoryBuffer::kFutureSteps * 2U;
  for (std::size_t row = 0; row < rows.size(); ++row) {
    const TrackState& track = tracks[rows[row].track_index];
    const HistoryFeature& feature = rows[row].feature;
    forecasts.push_back(trajectory_from_local(
        track, feature.anchor_timestamp, feature.anchor_x, feature.anchor_y, feature.anchor_yaw,
        local.trajectories.data() + row * trajectory_stride,
        local.mode_probs.data() + row * TrackHistoryBuffer::kModes));
  }
  return forecasts;
}

}  // namespace prediction
