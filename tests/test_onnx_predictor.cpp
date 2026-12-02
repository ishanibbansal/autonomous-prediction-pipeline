#include "prediction/onnx_predictor.hpp"
#include "prediction/sha256.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

constexpr char kVerifiedModelSha[] = "55663e888a3f024d03c2c05e4900496fb69594922b86a42d906d6ce75ea10436";

std::string source_model_path() {
  if (const char* override_path = std::getenv("PREDICTION_ONNX_MODEL")) {
    return override_path;
  }
  return std::string(PREDICTION_SOURCE_DIR) + "/models/history_predictor.onnx";
}

std::string parity_dir() {
  if (const char* override_dir = std::getenv("PREDICTION_PARITY_DIR")) {
    return override_dir;
  }
  return std::string(PREDICTION_SOURCE_DIR) + "/build-phase43/parity";
}

float hex_f32(const std::string& text) {
  std::uint32_t bits = 0;
  std::stringstream stream;
  stream << std::hex << text;
  stream >> bits;
  float value = 0.0F;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

double hex_f64(const std::string& text) {
  std::uint64_t bits = 0;
  std::stringstream stream;
  stream << std::hex << text;
  stream >> bits;
  double value = 0.0;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::vector<std::string> tokens(const std::string& line) {
  std::stringstream stream(line);
  std::vector<std::string> parts;
  std::string token;
  while (stream >> token) {
    parts.push_back(token);
  }
  return parts;
}

prediction::TrackState pose_track(std::uint64_t track_id, double x, double y, double yaw) {
  prediction::TrackState track;
  track.track_id = track_id;
  track.status = prediction::TrackStatus::Confirmed;
  track.size = Eigen::Vector2d(4.5, 1.8);
  track.state << x, y, 12.0, -4.0, yaw, 0.3;
  track.covariance.setIdentity();
  return track;
}

void push_pose(prediction::TrackHistoryBuffer& buffer, std::uint64_t frame, double time,
               std::uint64_t track_id, double x, double y, double yaw) {
  buffer.update(frame, time, {pose_track(track_id, x, y, yaw)});
}

prediction::OnnxTrajectoryPredictor& verified_predictor() {
  static prediction::OnnxTrajectoryPredictor predictor(source_model_path());
  return predictor;
}

struct FixtureTrack {
  std::uint64_t track_id{0};
  std::vector<prediction::HistorySample> rows;
  std::vector<float> features;
  std::vector<float> trajectories;
  std::vector<float> probabilities;
  std::vector<double> world;
  std::vector<double> timestamps;
  double anchor_x{0.0};
  double anchor_y{0.0};
  double anchor_yaw{0.0};
  double anchor_timestamp{0.0};
  double local_scale{0.0};
};

struct FixtureCase {
  std::string name;
  int real_index{-1};
  std::vector<FixtureTrack> tracks;
};

struct FixtureFile {
  std::string model_sha256;
  std::string python_ort_version;
  std::string provider;
  int intra_op{0};
  int inter_op{0};
  std::string graph_optimization;
  std::string execution_mode;
  std::string required_segment;
  std::string required_gt;
  std::uint64_t required_frame{0};
  std::vector<FixtureCase> cases;
};

std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream stream(path);
  if (!stream) {
    throw std::runtime_error("cannot open parity fixture " + path);
  }
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(stream, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

std::vector<float> hex_f32_list(const std::vector<std::string>& parts, std::size_t begin) {
  std::vector<float> values;
  values.reserve(parts.size() - begin);
  for (std::size_t index = begin; index < parts.size(); ++index) {
    values.push_back(hex_f32(parts[index]));
  }
  return values;
}

std::vector<double> hex_f64_list(const std::vector<std::string>& parts, std::size_t begin) {
  std::vector<double> values;
  values.reserve(parts.size() - begin);
  for (std::size_t index = begin; index < parts.size(); ++index) {
    values.push_back(hex_f64(parts[index]));
  }
  return values;
}

FixtureFile load_fixture(const std::string& path) {
  const std::vector<std::string> lines = read_lines(path);
  FixtureFile file;
  std::size_t index = 0;
  auto take = [&](const char* key) {
    const auto parts = tokens(lines[index]);
    if (parts.size() < 2U || parts[0] != key) {
      throw std::runtime_error(std::string("fixture missing ") + key);
    }
    ++index;
    return parts;
  };
  file.model_sha256 = take("version").empty() ? "" : file.model_sha256;
  // version line consumed above only to fail on a missing header. Re-parse it.
  if (tokens(lines[0])[0] != "version") {
    throw std::runtime_error("fixture missing version");
  }
  index = 1;
  file.model_sha256 = take("model_sha256")[1];
  file.python_ort_version = take("python_ort_version")[1];
  file.provider = take("provider")[1];
  file.intra_op = std::stoi(take("intra_op")[1]);
  file.inter_op = std::stoi(take("inter_op")[1]);
  file.graph_optimization = take("graph_optimization")[1];
  file.execution_mode = take("execution_mode")[1];
  file.required_segment = take("required_segment")[1];
  file.required_gt = take("required_gt")[1];
  file.required_frame = static_cast<std::uint64_t>(std::stoull(take("required_frame")[1]));
  const int case_count = std::stoi(take("case_count")[1]);
  for (int case_index = 0; case_index < case_count; ++case_index) {
    FixtureCase fixture_case;
    fixture_case.name = take("case")[1];
    const int track_count = std::stoi(take("tracks")[1]);
    fixture_case.real_index = std::stoi(take("real_index")[1]);
    for (int track_index = 0; track_index < track_count; ++track_index) {
      FixtureTrack track;
      track.track_id = static_cast<std::uint64_t>(std::stoull(take("track_id")[1]));
      const int row_count = std::stoi(take("rows")[1]);
      for (int row = 0; row < row_count; ++row) {
        const auto parts = take("row");
        prediction::HistorySample sample;
        sample.frame_id = static_cast<std::uint64_t>(std::stoull(parts[1]));
        sample.timestamp = hex_f64(parts[2]);
        sample.x = hex_f64(parts[3]);
        sample.y = hex_f64(parts[4]);
        sample.heading = hex_f64(parts[5]);
        track.rows.push_back(sample);
      }
      const auto feature_header = take("features");
      track.features = hex_f32_list(tokens(lines[index]), 0);
      ++index;
      if (track.features.size() != static_cast<std::size_t>(std::stoul(feature_header[1]))) {
        throw std::runtime_error("feature token count mismatch");
      }
      const auto trajectory_header = take("trajectories");
      track.trajectories = hex_f32_list(tokens(lines[index]), 0);
      ++index;
      if (track.trajectories.size() != static_cast<std::size_t>(std::stoul(trajectory_header[1]))) {
        throw std::runtime_error("trajectory token count mismatch");
      }
      const auto probability_header = take("mode_probs");
      track.probabilities = hex_f32_list(tokens(lines[index]), 0);
      ++index;
      if (track.probabilities.size() != static_cast<std::size_t>(std::stoul(probability_header[1]))) {
        throw std::runtime_error("probability token count mismatch");
      }
      const auto world_header = take("world");
      track.world = hex_f64_list(tokens(lines[index]), 0);
      ++index;
      if (track.world.size() != static_cast<std::size_t>(std::stoul(world_header[1]))) {
        throw std::runtime_error("world token count mismatch");
      }
      track.anchor_x = hex_f64(take("anchor_x")[1]);
      track.anchor_y = hex_f64(take("anchor_y")[1]);
      track.anchor_yaw = hex_f64(take("anchor_yaw")[1]);
      track.anchor_timestamp = hex_f64(take("anchor_timestamp")[1]);
      track.local_scale = hex_f64(take("local_scale")[1]);
      const auto timestamp_header = take("timestamps");
      track.timestamps = hex_f64_list(tokens(lines[index]), 0);
      ++index;
      if (track.timestamps.size() != static_cast<std::size_t>(std::stoul(timestamp_header[1]))) {
        throw std::runtime_error("timestamp token count mismatch");
      }
      fixture_case.tracks.push_back(std::move(track));
    }
    if (tokens(lines[index])[0] != "end_case") {
      throw std::runtime_error("fixture missing end_case");
    }
    ++index;
    file.cases.push_back(std::move(fixture_case));
  }
  return file;
}

void require_model() {
  std::ifstream stream(source_model_path());
  if (!stream) {
    FAIL() << "verified ONNX model is required at " << source_model_path()
           << " or PREDICTION_ONNX_MODEL";
  }
}

const FixtureFile& fixtures() {
  static FixtureFile loaded = load_fixture(parity_dir() + "/parity_fixtures.txt");
  return loaded;
}

void require_fixtures() {
  std::ifstream stream(parity_dir() + "/parity_fixtures.txt");
  if (!stream) {
    FAIL() << "parity fixtures are required at " << parity_dir()
           << "/parity_fixtures.txt. Generate them with tools/generate_ort_parity_fixtures.py "
              "and set PREDICTION_PARITY_DIR if they live elsewhere. A skip does not satisfy "
              "acceptance.";
  }
}

bool allclose(const float* candidate, const float* reference, std::size_t count, double atol, double rtol,
              double& max_abs) {
  max_abs = 0.0;
  bool close = true;
  for (std::size_t index = 0; index < count; ++index) {
    if (!std::isfinite(candidate[index]) || !std::isfinite(reference[index])) {
      close = false;
      continue;
    }
    const double difference = std::abs(static_cast<double>(candidate[index]) - static_cast<double>(reference[index]));
    max_abs = std::max(max_abs, difference);
    const double limit = atol + rtol * std::abs(static_cast<double>(reference[index]));
    if (!(difference <= limit)) {
      close = false;
    }
  }
  return close;
}

prediction::TrackState track_from_sample(const prediction::HistorySample& sample, std::uint64_t track_id) {
  return pose_track(track_id, sample.x, sample.y, sample.heading);
}

std::vector<prediction::PredictedTrajectory> replay(prediction::OnnxTrajectoryPredictor& predictor,
                                                    const std::vector<FixtureTrack>& tracks) {
  prediction::TrackHistoryBuffer buffer;
  const std::size_t steps = tracks.front().rows.size();
  for (std::size_t step = 0; step < steps; ++step) {
    std::vector<prediction::TrackState> snapshot;
    snapshot.reserve(tracks.size());
    for (const FixtureTrack& track : tracks) {
      if (track.rows.size() != steps || track.rows[step].frame_id != tracks.front().rows[step].frame_id) {
        throw std::runtime_error("mixed fixture rows do not share frame ids");
      }
      snapshot.push_back(track_from_sample(track.rows[step], track.track_id));
    }
    buffer.update(tracks.front().rows[step].frame_id, tracks.front().rows[step].timestamp, snapshot);
  }
  std::vector<prediction::TrackState> anchor;
  for (const FixtureTrack& track : tracks) {
    anchor.push_back(track_from_sample(track.rows.back(), track.track_id));
  }
  return predictor.predict(anchor, buffer);
}

}  // namespace

TEST(OnnxConversion, LocalToWorldRotationAndHeadingCarry) {
  const Eigen::Vector2d world =
      prediction::OnnxTrajectoryPredictor::local_to_world(1.0, 0.0, 10.0, 20.0, prediction::kPi / 2.0);
  EXPECT_NEAR(world.x(), 10.0, 1e-12);
  EXPECT_NEAR(world.y(), 21.0, 1e-12);

  prediction::TrackState track = pose_track(4, 10.0, 20.0, 1.25);
  float local[3 * 30 * 2] = {};
  local[0] = 0.0F;
  local[1] = 0.0F;
  local[2] = 1.0F;
  local[3] = 0.0F;
  // Mode 1 is a different position. Equal probabilities must keep mode 0.
  local[30 * 2] = 4.0F;
  const float probabilities[3] = {0.5F, 0.5F, 0.0F};
  const prediction::PredictedTrajectory forecast = prediction::OnnxTrajectoryPredictor::trajectory_from_local(
      track, 2.0, 10.0, 20.0, 1.25, local, probabilities);
  EXPECT_EQ(forecast.track_id, 4U);
  EXPECT_DOUBLE_EQ(forecast.current_state.state(2), 12.0);
  ASSERT_EQ(forecast.modes.size(), 3U);
  EXPECT_DOUBLE_EQ(forecast.modes[0].probability, 0.5);
  EXPECT_NEAR(forecast.modes[0].waypoints[0].heading, 1.25, 1e-12);
  EXPECT_NEAR(forecast.modes[0].waypoints[0].velocity.x(), 0.0, 1e-12);
  EXPECT_NEAR(forecast.modes[0].waypoints[0].velocity.y(), 0.0, 1e-12);
  EXPECT_NEAR(forecast.modes[0].waypoints[1].timestamp, 2.2, 1e-12);
  const Eigen::Vector2d expected =
      prediction::OnnxTrajectoryPredictor::local_to_world(1.0, 0.0, 10.0, 20.0, 1.25);
  EXPECT_NEAR(forecast.modes[0].waypoints[1].position.x(), expected.x(), 1e-12);
  EXPECT_NEAR(forecast.modes[0].waypoints[1].position.y(), expected.y(), 1e-12);
  const double dt = 0.1;
  EXPECT_NEAR(forecast.modes[0].waypoints[1].velocity.x(), (expected.x() - 10.0) / dt, 1e-9);
  EXPECT_NEAR(forecast.modes[0].waypoints[1].heading, std::atan2(expected.y() - 20.0, expected.x() - 10.0),
              1e-12);
  EXPECT_EQ(forecast.modes[0].waypoints[1].position_covariance, Eigen::Matrix2d::Zero());
  EXPECT_EQ(forecast.waypoints[1].position, forecast.modes[0].waypoints[1].position);
  EXPECT_NE(forecast.waypoints[0].position, forecast.modes[1].waypoints[0].position);
}

TEST(OnnxConversion, RejectsBadProbabilities) {
  prediction::TrackState track = pose_track(1, 0.0, 0.0, 0.0);
  float local[3 * 30 * 2] = {};
  const float bad[3] = {0.2F, 0.2F, 0.2F};
  EXPECT_THROW(prediction::OnnxTrajectoryPredictor::trajectory_from_local(track, 0.0, 0.0, 0.0, 0.0, local, bad),
               std::invalid_argument);
}

TEST(OnnxPredictor, InvalidPathAndIncompatibleSchema) {
  try {
    prediction::OnnxTrajectoryPredictor missing("/tmp/does_not_exist_history_predictor.onnx");
    FAIL() << "missing model should throw";
  } catch (const std::invalid_argument& error) {
    EXPECT_NE(std::string(error.what()).find("does_not_exist"), std::string::npos) << error.what();
  }
  require_fixtures();
  try {
    prediction::OnnxTrajectoryPredictor incompatible(parity_dir() + "/incompatible.onnx");
    FAIL() << "incompatible schema should throw";
  } catch (const std::invalid_argument& error) {
    const std::string message = error.what();
    EXPECT_NE(message.find("ONNX"), std::string::npos) << message;
  }
  prediction::OnnxPredictorConfig bad;
  bad.intra_op_threads = 0;
  EXPECT_THROW(prediction::OnnxTrajectoryPredictor(source_model_path(), bad), std::invalid_argument);
}

TEST(OnnxPredictor, BatchOrderSparseEligibilityAndNoSessionOnEmpty) {
  require_model();
  prediction::OnnxTrajectoryPredictor& predictor = verified_predictor();
  const std::uint64_t before = predictor.inference_count();
  prediction::TrackHistoryBuffer empty_buffer;
  EXPECT_TRUE(predictor.predict({}, empty_buffer).empty());
  EXPECT_EQ(predictor.inference_count(), before);

  prediction::TrackHistoryBuffer short_buffer;
  push_pose(short_buffer, 1, 0.0, 3, 0.0, 0.0, 0.0);
  push_pose(short_buffer, 2, 0.1, 3, 1.0, 0.0, 0.0);
  EXPECT_TRUE(predictor.predict({pose_track(3, 1.0, 0.0, 0.0)}, short_buffer).empty());
  EXPECT_EQ(predictor.inference_count(), before);
  const prediction::OnnxLocalBatch empty_batch = predictor.infer_features(nullptr, 0);
  EXPECT_EQ(empty_batch.batch, 0U);
  EXPECT_EQ(predictor.inference_count(), before);

  prediction::TrackHistoryBuffer buffer;
  std::vector<prediction::TrackState> sparse = {
      pose_track(1, 0.0, 0.0, 0.0),
      pose_track(2, 10.0, 0.0, 0.2),
      pose_track(3, -4.0, 3.0, -0.4),
  };
  buffer.update(1, 0.0, {sparse[1], sparse[2]});
  sparse[1].state(0) = 10.4;
  sparse[2].state(0) = -3.6;
  buffer.update(2, 0.1, sparse);
  sparse[0].state(0) = 0.2;
  sparse[1].state(0) = 10.8;
  sparse[2].state(0) = -3.2;
  buffer.update(3, 0.2, sparse);
  sparse[1].state(0) = 11.4;
  sparse[2].state(0) = -2.6;
  buffer.update(4, 0.3, {sparse[1], sparse[2]});
  sparse[1].state(0) = 12.0;
  sparse[2].state(0) = -2.0;
  buffer.update(5, 0.4, {sparse[1], sparse[2]});

  std::vector<prediction::TrackState> query = {
      pose_track(1, 0.2, 0.0, 0.0),
      pose_track(2, 12.0, 0.0, 0.2),
      pose_track(3, -2.0, 3.0, -0.4),
  };
  const std::vector<prediction::PredictedTrajectory> forecasts = predictor.predict(query, buffer);
  ASSERT_EQ(forecasts.size(), 2U);
  EXPECT_EQ(forecasts[0].track_id, 2U);
  EXPECT_EQ(forecasts[1].track_id, 3U);
  EXPECT_EQ(predictor.inference_count(), before + 1U);

  std::vector<prediction::TrackState> swapped = {query[2], query[1]};
  const std::vector<prediction::PredictedTrajectory> swapped_forecasts = predictor.predict(swapped, buffer);
  ASSERT_EQ(swapped_forecasts.size(), 2U);
  EXPECT_EQ(swapped_forecasts[0].track_id, 3U);
  EXPECT_EQ(swapped_forecasts[1].track_id, 2U);

  for (const prediction::PredictedTrajectory& forecast : forecasts) {
    ASSERT_EQ(forecast.modes.size(), 3U);
    double sum = 0.0;
    for (std::size_t mode = 0; mode < 3U; ++mode) {
      EXPECT_GE(forecast.modes[mode].probability, 0.0);
      EXPECT_LE(forecast.modes[mode].probability, 1.0);
      sum += forecast.modes[mode].probability;
      ASSERT_EQ(forecast.modes[mode].waypoints.size(), 30U);
      for (std::size_t step = 0; step < 30U; ++step) {
        const prediction::TrajectoryPoint& point = forecast.modes[mode].waypoints[step];
        EXPECT_TRUE(point.position.allFinite());
        EXPECT_TRUE(point.velocity.allFinite());
        EXPECT_TRUE(std::isfinite(point.heading));
        EXPECT_NEAR(point.timestamp, 0.4 + 0.1 * static_cast<double>(step + 1U), 1e-12);
        EXPECT_EQ(point.position_covariance, Eigen::Matrix2d::Zero());
      }
    }
    EXPECT_NEAR(sum, 1.0, 1e-6);
    std::size_t best = 0;
    for (std::size_t mode = 1; mode < 3U; ++mode) {
      if (forecast.modes[mode].probability > forecast.modes[best].probability) {
        best = mode;
      }
    }
    EXPECT_EQ(forecast.waypoints[17].position, forecast.modes[best].waypoints[17].position);
    EXPECT_EQ(forecast.current_state.state(2), 12.0);
  }
  EXPECT_GT((forecasts[0].modes[0].waypoints.back().position - forecasts[1].modes[0].waypoints.back().position)
                .norm(),
            1.0);
}

TEST(OnnxParity, FeatureAssemblyMatchesPython) {
  require_model();
  require_fixtures();
  const FixtureFile& file = fixtures();
  ASSERT_EQ(file.model_sha256, kVerifiedModelSha);
  ASSERT_EQ(file.provider, "CPUExecutionProvider");
  ASSERT_EQ(file.intra_op, 1);
  ASSERT_EQ(file.inter_op, 1);
  bool saw_real = false;
  for (const FixtureCase& fixture_case : file.cases) {
    prediction::TrackHistoryBuffer buffer;
    const std::size_t steps = fixture_case.tracks.front().rows.size();
    for (std::size_t step = 0; step < steps; ++step) {
      std::vector<prediction::TrackState> snapshot;
      for (const FixtureTrack& track : fixture_case.tracks) {
        snapshot.push_back(track_from_sample(track.rows[step], track.track_id));
      }
      buffer.update(fixture_case.tracks.front().rows[step].frame_id,
                    fixture_case.tracks.front().rows[step].timestamp, snapshot);
    }
    for (std::size_t track_index = 0; track_index < fixture_case.tracks.size(); ++track_index) {
      const FixtureTrack& track = fixture_case.tracks[track_index];
      const std::optional<prediction::HistoryFeature> feature = buffer.assemble(track.track_id);
      ASSERT_TRUE(feature.has_value()) << fixture_case.name;
      ASSERT_EQ(feature->values.size(), track.features.size());
      for (std::size_t index = 0; index < track.features.size(); ++index) {
        EXPECT_EQ(feature->values[index], track.features[index])
            << fixture_case.name << " feature index " << index;
      }
      std::size_t mask_ones = 0;
      for (std::size_t row = 0; row < 11U; ++row) {
        if (feature->values[row * 7U + 6U] == 1.0F) {
          ++mask_ones;
        } else {
          EXPECT_EQ(feature->values[row * 7U + 6U], 0.0F);
        }
      }
      EXPECT_EQ(mask_ones, feature->valid_rows);
    }
    if (fixture_case.real_index >= 0) {
      saw_real = true;
      EXPECT_EQ(fixture_case.tracks[static_cast<std::size_t>(fixture_case.real_index)].rows.back().frame_id,
                file.required_frame);
    }
  }
  EXPECT_TRUE(saw_real);
  std::cout << "feature_parity model_sha256 " << file.model_sha256 << " python_ort "
            << file.python_ort_version << " exact_float32 1\n";
}

TEST(OnnxParity, RawCpuOrtOutputsMatchPython) {
  require_model();
  require_fixtures();
  const FixtureFile& file = fixtures();
  prediction::OnnxTrajectoryPredictor& predictor = verified_predictor();
  double max_trajectory = 0.0;
  double max_probability = 0.0;
  for (const FixtureCase& fixture_case : file.cases) {
    std::vector<float> packed;
    for (const FixtureTrack& track : fixture_case.tracks) {
      packed.insert(packed.end(), track.features.begin(), track.features.end());
    }
    const prediction::OnnxLocalBatch local = predictor.infer_features(packed.data(), fixture_case.tracks.size());
    ASSERT_EQ(local.batch, fixture_case.tracks.size());
    for (std::size_t track_index = 0; track_index < fixture_case.tracks.size(); ++track_index) {
      const FixtureTrack& track = fixture_case.tracks[track_index];
      double case_abs = 0.0;
      const float* trajectory = local.trajectories.data() + track_index * track.trajectories.size();
      EXPECT_TRUE(allclose(trajectory, track.trajectories.data(), track.trajectories.size(), 1e-5, 1e-5,
                           case_abs))
          << fixture_case.name << " raw trajectory max_abs " << case_abs;
      max_trajectory = std::max(max_trajectory, case_abs);
      for (std::size_t mode = 0; mode < track.probabilities.size(); ++mode) {
        const double difference = std::abs(static_cast<double>(local.mode_probs[track_index * 3U + mode]) -
                                            static_cast<double>(track.probabilities[mode]));
        max_probability = std::max(max_probability, difference);
        EXPECT_TRUE(std::isfinite(local.mode_probs[track_index * 3U + mode]));
      }
    }
  }
  EXPECT_LT(max_probability, 1e-5);
  std::cout << "raw_ort_parity native_ort " << predictor.runtime_version() << " python_ort "
            << file.python_ort_version << " intra_op " << predictor.config().intra_op_threads
            << " inter_op " << predictor.config().inter_op_threads
            << " graph ORT_ENABLE_ALL execution ORT_SEQUENTIAL max_abs_trajectory " << max_trajectory
            << " max_abs_mode_probs " << max_probability << "\n";
}

TEST(OnnxParity, EndToEndWorldMatchesIndependentUnprojection) {
  require_model();
  require_fixtures();
  const FixtureFile& file = fixtures();
  prediction::OnnxTrajectoryPredictor& predictor = verified_predictor();
  ASSERT_EQ(prediction::sha256_file(predictor.model_path()), kVerifiedModelSha);
  double max_world = 0.0;
  bool saw_recorded_index = false;
  for (const FixtureCase& fixture_case : file.cases) {
    const std::vector<prediction::PredictedTrajectory> forecasts = replay(predictor, fixture_case.tracks);
    ASSERT_EQ(forecasts.size(), fixture_case.tracks.size()) << fixture_case.name;
    for (std::size_t track_index = 0; track_index < fixture_case.tracks.size(); ++track_index) {
      const FixtureTrack& track = fixture_case.tracks[track_index];
      EXPECT_EQ(forecasts[track_index].track_id, track.track_id);
      const double limit = 1e-4 + 1e-4 * std::max(1.0, track.local_scale);
      ASSERT_LT(limit, 1.0) << "world tolerance must not grow with the world origin";
      double case_max = 0.0;
      for (std::size_t mode = 0; mode < 3U; ++mode) {
        EXPECT_FLOAT_EQ(static_cast<float>(forecasts[track_index].modes[mode].probability),
                        track.probabilities[mode]);
        for (std::size_t step = 0; step < 30U; ++step) {
          const prediction::TrajectoryPoint& point = forecasts[track_index].modes[mode].waypoints[step];
          EXPECT_DOUBLE_EQ(point.timestamp, track.timestamps[step]);
          const double dx = point.position.x() - track.world[(mode * 30U + step) * 2U];
          const double dy = point.position.y() - track.world[(mode * 30U + step) * 2U + 1U];
          case_max = std::max(case_max, std::hypot(dx, dy));
        }
      }
      max_world = std::max(max_world, case_max);
      EXPECT_LE(case_max, limit) << fixture_case.name << " track " << track.track_id
                                 << " local_scale " << track.local_scale;
    }
    if (fixture_case.real_index == 1 && fixture_case.tracks.size() > 1U) {
      saw_recorded_index = true;
      EXPECT_EQ(forecasts[1].track_id, fixture_case.tracks[1].track_id);
    }
  }
  EXPECT_TRUE(saw_recorded_index);
  std::ofstream record(parity_dir() + "/cpp_parity_record.txt");
  record << "model_sha256 " << kVerifiedModelSha << "\n";
  record << "native_ort_version " << predictor.runtime_version() << "\n";
  record << "python_ort_version " << file.python_ort_version << "\n";
  record << "intra_op " << predictor.config().intra_op_threads << "\n";
  record << "inter_op " << predictor.config().inter_op_threads << "\n";
  record << "graph_optimization ORT_ENABLE_ALL\n";
  record << "execution_mode ORT_SEQUENTIAL\n";
  record << "max_abs_world_m " << std::setprecision(17) << max_world << "\n";
  record << "required_window " << file.required_segment << " " << file.required_gt << " frame "
         << file.required_frame << "\n";
  std::cout << "end_to_end_parity native_ort " << predictor.runtime_version() << " python_ort "
            << file.python_ort_version << " model_sha256 " << kVerifiedModelSha << " max_world_m "
            << max_world << "\n";
}
