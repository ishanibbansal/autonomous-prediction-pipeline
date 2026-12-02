#include "prediction/onnx_predictor.hpp"
#include "prediction/tracker.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

prediction::TrackState pose_track(std::uint64_t track_id, double x, double y, double yaw,
                                  double vx = 0.0, double vy = 0.0) {
  prediction::TrackState track;
  track.track_id = track_id;
  track.status = prediction::TrackStatus::Confirmed;
  track.size = Eigen::Vector2d(4.5, 1.8);
  track.state << x, y, vx, vy, yaw, 0.0;
  track.covariance.setIdentity();
  return track;
}

void feed(prediction::TrackHistoryBuffer& buffer, std::uint64_t frame_id, double timestamp,
          const std::vector<prediction::TrackState>& tracks) {
  buffer.update(frame_id, timestamp, tracks);
}

const float* feature_row(const prediction::HistoryFeature& feature, std::size_t row) {
  return feature.values.data() + row * prediction::HistoryFeature::kChannels;
}

void expect_zero_row(const prediction::HistoryFeature& feature, std::size_t row) {
  const float* values = feature_row(feature, row);
  for (std::size_t channel = 0; channel < prediction::HistoryFeature::kChannels; ++channel) {
    EXPECT_EQ(values[channel], 0.0F) << "row " << row << " channel " << channel;
  }
}

prediction::Detection detection_at(double x, double y, double heading) {
  prediction::Detection detection;
  detection.position = Eigen::Vector2d(x, y);
  detection.size = Eigen::Vector2d(4.5, 1.8);
  detection.heading = heading;
  detection.score = 1.0;
  return detection;
}

prediction::DetectionFrame frame_at(std::uint64_t frame_id, double timestamp,
                                    std::vector<prediction::Detection> detections) {
  prediction::DetectionFrame frame;
  frame.frame_id = frame_id;
  frame.timestamp = timestamp;
  frame.detections = std::move(detections);
  return frame;
}

}  // namespace

TEST(HistoryFeatures, RotationAndFirstRowZeroVelocityIgnoreKalman) {
  prediction::TrackHistoryBuffer buffer;
  // Yaw pi/2 faces +world y. A point one meter west of the anchor is local +x.
  feed(buffer, 8, 1.0, {pose_track(3, 10.0, 20.0, prediction::kPi / 2.0, 99.0, -7.0)});
  feed(buffer, 9, 1.08, {pose_track(3, 9.0, 20.0, prediction::kPi / 2.0, 99.0, -7.0)});
  feed(buffer, 10, 1.19, {pose_track(3, 10.0, 20.0, prediction::kPi / 2.0, 99.0, -7.0)});

  const std::optional<prediction::HistoryFeature> feature = buffer.assemble(3);
  ASSERT_TRUE(feature.has_value());
  EXPECT_EQ(feature->valid_rows, 3U);
  EXPECT_EQ(feature->track_id, 3U);
  EXPECT_DOUBLE_EQ(feature->anchor_x, 10.0);
  EXPECT_DOUBLE_EQ(feature->anchor_y, 20.0);
  EXPECT_DOUBLE_EQ(feature->anchor_yaw, prediction::kPi / 2.0);
  for (std::size_t row = 0; row < 8U; ++row) {
    expect_zero_row(*feature, row);
  }

  const float* oldest = feature_row(*feature, 8);
  EXPECT_FLOAT_EQ(oldest[0], static_cast<float>(0.0));
  EXPECT_FLOAT_EQ(oldest[1], static_cast<float>(0.0));
  EXPECT_FLOAT_EQ(oldest[2], 0.0F);
  EXPECT_FLOAT_EQ(oldest[3], 0.0F);
  EXPECT_FLOAT_EQ(oldest[6], 1.0F);

  const float* middle = feature_row(*feature, 9);
  EXPECT_NEAR(middle[0], 0.0, 1e-6);
  EXPECT_NEAR(middle[1], 1.0, 1e-5);
  EXPECT_FLOAT_EQ(middle[6], 1.0F);

  const float* anchor = feature_row(*feature, 10);
  EXPECT_FLOAT_EQ(anchor[0], 0.0F);
  EXPECT_FLOAT_EQ(anchor[1], 0.0F);
  EXPECT_FLOAT_EQ(anchor[6], 1.0F);
  // Middle velocity is the observed 0.08 s step, not 0.1 s and not Kalman vx=99.
  const double dt = 1.08 - 1.0;
  EXPECT_NEAR(middle[2], static_cast<float>(0.0 / dt), 1e-5);
  EXPECT_NEAR(middle[3], static_cast<float>((1.0 - 0.0) / dt), 1e-5);
  const double anchor_dt = 1.19 - 1.08;
  EXPECT_NEAR(anchor[2], static_cast<float>((0.0 - 0.0) / anchor_dt), 1e-5);
  EXPECT_NEAR(anchor[3], static_cast<float>((0.0 - 1.0) / anchor_dt), 1e-4);
}

TEST(HistoryFeatures, DirectedYawWrapUsesAtan2) {
  prediction::TrackHistoryBuffer buffer;
  const double anchor_yaw = 3.1;
  const double older_yaw = -3.1;
  feed(buffer, 1, 0.0, {pose_track(1, 0.0, 0.0, older_yaw)});
  feed(buffer, 2, 0.1, {pose_track(1, 0.1, 0.0, older_yaw)});
  feed(buffer, 3, 0.2, {pose_track(1, 0.2, 0.0, anchor_yaw)});
  const std::optional<prediction::HistoryFeature> feature = buffer.assemble(1);
  ASSERT_TRUE(feature.has_value());
  const double delta = std::atan2(std::sin(older_yaw - anchor_yaw), std::cos(older_yaw - anchor_yaw));
  const float* oldest = feature_row(*feature, 8);
  EXPECT_FLOAT_EQ(oldest[4], static_cast<float>(std::cos(delta)));
  EXPECT_FLOAT_EQ(oldest[5], static_cast<float>(std::sin(delta)));
  const float* anchor = feature_row(*feature, 10);
  EXPECT_FLOAT_EQ(anchor[4], static_cast<float>(1.0));
  EXPECT_NEAR(anchor[5], 0.0, 1e-6);
}

TEST(HistoryFeatures, IrregularObservedDtAndRightAlignedPadding) {
  prediction::TrackHistoryBuffer buffer;
  feed(buffer, 4, 2.0, {pose_track(7, 0.0, 0.0, 0.0, 40.0, 40.0)});
  feed(buffer, 5, 2.08, {pose_track(7, 0.4, 0.0, 0.0)});
  feed(buffer, 6, 2.19, {pose_track(7, 1.5, 0.0, 0.0)});
  const std::optional<prediction::HistoryFeature> feature = buffer.assemble(7);
  ASSERT_TRUE(feature.has_value());
  EXPECT_EQ(feature->valid_rows, 3U);
  expect_zero_row(*feature, 0);
  expect_zero_row(*feature, 7);
  const float* oldest = feature_row(*feature, 8);
  EXPECT_FLOAT_EQ(oldest[2], 0.0F);
  EXPECT_FLOAT_EQ(oldest[3], 0.0F);
  EXPECT_NEAR(oldest[0], static_cast<float>(-1.5), 1e-5);
  const float* middle = feature_row(*feature, 9);
  EXPECT_NEAR(middle[2], static_cast<float>(0.4 / 0.08), 1e-4);
  const float* newest = feature_row(*feature, 10);
  EXPECT_NEAR(newest[2], static_cast<float>((1.5 - 0.4) / (2.19 - 2.08)), 1e-3);
  EXPECT_FLOAT_EQ(newest[6], 1.0F);
}

TEST(HistoryFeatures, MinimumHistoryAndFrameGapStopsTheWalk) {
  prediction::TrackHistoryBuffer buffer;
  feed(buffer, 1, 0.0, {pose_track(1, 0.0, 0.0, 0.0)});
  feed(buffer, 2, 0.1, {pose_track(1, 1.0, 0.0, 0.0)});
  EXPECT_FALSE(buffer.assemble(1).has_value());
  feed(buffer, 4, 0.3, {pose_track(1, 3.0, 0.0, 0.0)});
  // Frame 3 is missing. Older rows at 1 and 2 must not be used.
  EXPECT_FALSE(buffer.assemble(1).has_value());
  EXPECT_EQ(buffer.stored_samples(1), 3U);

  feed(buffer, 5, 0.4, {pose_track(1, 4.0, 0.0, 0.0)});
  feed(buffer, 6, 0.5, {pose_track(1, 5.0, 0.0, 0.0)});
  const std::optional<prediction::HistoryFeature> feature = buffer.assemble(1);
  ASSERT_TRUE(feature.has_value());
  EXPECT_EQ(feature->valid_rows, 3U);
  EXPECT_NEAR(feature_row(*feature, 8)[0], static_cast<float>(-2.0), 1e-5);
}

TEST(HistoryFeatures, TimestampToleranceIsDirectAndInclusive) {
  const double anchor_time = 1.1;
  const double target = anchor_time - 0.1;
  const double inside = target + 0.02;
  double accepted = inside;
  if (!(std::abs(accepted - target) <= prediction::TrackHistoryBuffer::kTimestampToleranceS)) {
    accepted = std::nextafter(target + prediction::TrackHistoryBuffer::kTimestampToleranceS, target);
  }
  ASSERT_LE(std::abs(accepted - target), prediction::TrackHistoryBuffer::kTimestampToleranceS);
  double rejected = accepted;
  for (int step = 0; step < 8; ++step) {
    rejected = std::nextafter(rejected, std::numeric_limits<double>::infinity());
  }
  while (!(std::abs(rejected - target) > prediction::TrackHistoryBuffer::kTimestampToleranceS)) {
    rejected = std::nextafter(rejected, std::numeric_limits<double>::infinity());
  }
  ASSERT_GT(std::abs(rejected - target), prediction::TrackHistoryBuffer::kTimestampToleranceS);

  prediction::TrackHistoryBuffer accepted_buffer;
  feed(accepted_buffer, 1, accepted - 0.1, {pose_track(1, 0.0, 0.0, 0.0)});
  feed(accepted_buffer, 2, accepted, {pose_track(1, 1.0, 0.0, 0.0)});
  feed(accepted_buffer, 3, anchor_time + (accepted - target), {pose_track(1, 2.0, 0.0, 0.0)});
  // Rebuild with the exact accepted lookback timestamp relative to a fixed anchor.
  prediction::TrackHistoryBuffer inside_buffer;
  feed(inside_buffer, 8, anchor_time - 0.2, {pose_track(1, -2.0, 0.0, 0.0)});
  feed(inside_buffer, 9, accepted, {pose_track(1, -1.0, 0.0, 0.0)});
  feed(inside_buffer, 10, anchor_time, {pose_track(1, 0.0, 0.0, 0.0)});
  EXPECT_TRUE(inside_buffer.assemble(1).has_value());

  prediction::TrackHistoryBuffer outside_buffer;
  feed(outside_buffer, 8, anchor_time - 0.2, {pose_track(1, -2.0, 0.0, 0.0)});
  feed(outside_buffer, 9, rejected, {pose_track(1, -1.0, 0.0, 0.0)});
  feed(outside_buffer, 10, anchor_time, {pose_track(1, 0.0, 0.0, 0.0)});
  EXPECT_FALSE(outside_buffer.assemble(1).has_value());

  // The documented IEEE edge: abs((1.1 + 0.02) - 1.1) is one ulp over 0.02.
  const double documented = (1.1 + 0.02);
  EXPECT_GT(std::abs(documented - 1.1), 0.02);
}

TEST(HistoryFeatures, EmptyFramePrunesAndReturningIdStartsFresh) {
  prediction::TrackHistoryBuffer buffer;
  feed(buffer, 1, 0.0, {pose_track(4, 1.0, 2.0, 0.2)});
  feed(buffer, 2, 0.1, {pose_track(4, 1.1, 2.0, 0.2)});
  feed(buffer, 3, 0.2, {pose_track(4, 1.2, 2.0, 0.2)});
  ASSERT_TRUE(buffer.assemble(4).has_value());

  feed(buffer, 4, 0.3, {});
  EXPECT_EQ(buffer.track_count(), 0U);
  EXPECT_FALSE(buffer.contains(4));
  EXPECT_FALSE(buffer.assemble(4).has_value());

  feed(buffer, 5, 0.4, {pose_track(4, 9.0, 2.0, 0.0)});
  EXPECT_EQ(buffer.stored_samples(4), 1U);
  EXPECT_FALSE(buffer.assemble(4).has_value());
  feed(buffer, 6, 0.5, {pose_track(4, 9.5, 2.0, 0.0)});
  EXPECT_FALSE(buffer.assemble(4).has_value());
  feed(buffer, 7, 0.6, {pose_track(4, 10.0, 2.0, 0.0)});
  const std::optional<prediction::HistoryFeature> feature = buffer.assemble(4);
  ASSERT_TRUE(feature.has_value());
  EXPECT_EQ(feature->valid_rows, 3U);
  EXPECT_NEAR(feature_row(*feature, 8)[0], static_cast<float>(-1.0), 1e-5);
  EXPECT_EQ(buffer.stored_samples(4), 3U);
}

TEST(HistoryFeatures, SegmentResetDropsIdsAndAllowsFrameReuse) {
  prediction::TrackHistoryBuffer buffer;
  feed(buffer, 3, 1.0, {pose_track(1, 0.0, 0.0, 0.0)});
  buffer.reset();
  EXPECT_FALSE(buffer.has_frame());
  EXPECT_EQ(buffer.track_count(), 0U);
  feed(buffer, 3, 1.0, {pose_track(1, 4.0, 0.0, 0.0)});
  EXPECT_EQ(buffer.stored_samples(1), 1U);
  EXPECT_FALSE(buffer.assemble(1).has_value());
}

TEST(HistoryFeatures, RejectsDuplicatesOrderAndNonFiniteWithoutMutation) {
  prediction::TrackHistoryBuffer buffer;
  feed(buffer, 2, 0.2, {pose_track(1, 1.0, 2.0, 0.3)});
  feed(buffer, 3, 0.3, {pose_track(1, 1.1, 2.0, 0.3)});
  feed(buffer, 4, 0.4, {pose_track(1, 1.2, 2.0, 0.3)});
  const prediction::HistoryFeature before = *buffer.assemble(1);

  EXPECT_THROW(feed(buffer, 5, 0.5, {pose_track(1, 0.0, 0.0, 0.0), pose_track(1, 1.0, 0.0, 0.0)}),
               std::invalid_argument);
  EXPECT_THROW(feed(buffer, 4, 0.5, {pose_track(1, 0.0, 0.0, 0.0)}), std::invalid_argument);
  EXPECT_THROW(feed(buffer, 5, 0.4, {pose_track(1, 0.0, 0.0, 0.0)}), std::invalid_argument);
  EXPECT_THROW(feed(buffer, 5, std::numeric_limits<double>::quiet_NaN(), {pose_track(1, 0.0, 0.0, 0.0)}),
               std::invalid_argument);
  prediction::TrackState bad_x = pose_track(1, 0.0, 0.0, 0.0);
  bad_x.state(0) = std::numeric_limits<double>::infinity();
  EXPECT_THROW(feed(buffer, 5, 0.5, {bad_x}), std::invalid_argument);
  prediction::TrackState bad_yaw = pose_track(1, 0.0, 0.0, 0.0);
  bad_yaw.state(4) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(feed(buffer, 5, 0.5, {bad_yaw}), std::invalid_argument);

  // Filter velocity is not consumed.
  prediction::TrackState nan_velocity = pose_track(2, 3.0, 4.0, 0.1);
  nan_velocity.state(2) = std::numeric_limits<double>::quiet_NaN();
  EXPECT_NO_THROW(feed(buffer, 5, 0.5, {pose_track(1, 1.3, 2.0, 0.3), nan_velocity}));
  const prediction::HistoryFeature after = *buffer.assemble(1);
  EXPECT_NE(after.anchor_x, before.anchor_x);
  EXPECT_EQ(buffer.stored_samples(1), 4U);
  EXPECT_TRUE(buffer.contains(2));
}

TEST(HistoryFeatures, UnsignedFrameWalkDoesNotWrapAndKeepsEleven) {
  prediction::TrackHistoryBuffer buffer;
  feed(buffer, 0, 0.0, {pose_track(1, 0.0, 0.0, 0.0)});
  feed(buffer, 1, 0.1, {pose_track(1, 1.0, 0.0, 0.0)});
  feed(buffer, 2, 0.2, {pose_track(1, 2.0, 0.0, 0.0)});
  ASSERT_TRUE(buffer.assemble(1).has_value());
  EXPECT_EQ(buffer.assemble(1)->valid_rows, 3U);

  prediction::TrackHistoryBuffer long_buffer;
  for (std::uint64_t frame = 1; frame <= 15; ++frame) {
    feed(long_buffer, frame, 0.1 * static_cast<double>(frame),
         {pose_track(9, static_cast<double>(frame), 0.0, 0.0)});
  }
  EXPECT_EQ(long_buffer.stored_samples(9), 11U);
  const std::optional<prediction::HistoryFeature> feature = long_buffer.assemble(9);
  ASSERT_TRUE(feature.has_value());
  EXPECT_EQ(feature->valid_rows, 11U);
  EXPECT_NEAR(feature_row(*feature, 0)[0], static_cast<float>(-10.0), 1e-4);
}

TEST(HistoryFeatures, StoresUnmatchedTracksAndEmptySnapshots) {
  prediction::TrackHistoryBuffer buffer;
  feed(buffer, 1, 0.0, {});
  EXPECT_TRUE(buffer.has_frame());
  EXPECT_EQ(buffer.track_count(), 0U);
  feed(buffer, 2, 0.1, {pose_track(8, 1.0, 1.0, 0.0)});
  EXPECT_TRUE(buffer.contains(8));
  EXPECT_FALSE(buffer.assemble(8).has_value());
}

TEST(HistoryFeatures, TrackerMissDropsConfirmedHistoryAndReacquireStartsOver) {
  prediction::TrackerConfig config;
  config.output_policy = prediction::TrackOutputPolicy::ConfirmedOnly;
  config.pose_source = prediction::PoseSource::Planar;
  config.min_hits_to_confirm = 3;
  prediction::MultiObjectTracker tracker(config);
  prediction::TrackHistoryBuffer buffer;

  std::uint64_t confirmed_id = 0;
  for (std::uint64_t frame = 0; frame < 5; ++frame) {
    const std::vector<prediction::TrackState>& live =
        tracker.process_frame(frame_at(frame, 0.1 * static_cast<double>(frame), {detection_at(0.0, 0.0, 0.0)}));
    buffer.update(frame, 0.1 * static_cast<double>(frame), live);
    if (!live.empty()) {
      confirmed_id = live.front().track_id;
    }
  }
  ASSERT_NE(confirmed_id, 0U);
  ASSERT_TRUE(buffer.assemble(confirmed_id).has_value());
  const std::size_t before_miss = buffer.stored_samples(confirmed_id);

  const std::vector<prediction::TrackState>& missed =
      tracker.process_frame(frame_at(5, 0.5, {}));
  EXPECT_TRUE(missed.empty());
  ASSERT_EQ(tracker.all_tracks().size(), 1U);
  EXPECT_EQ(tracker.all_tracks().front().status, prediction::TrackStatus::Lost);
  EXPECT_EQ(tracker.all_tracks().front().track_id, confirmed_id);
  buffer.update(5, 0.5, missed);
  EXPECT_FALSE(buffer.contains(confirmed_id));
  EXPECT_EQ(buffer.stored_samples(confirmed_id), 0U);

  const std::vector<prediction::TrackState>& back =
      tracker.process_frame(frame_at(6, 0.6, {detection_at(0.0, 0.0, 0.0)}));
  ASSERT_EQ(back.size(), 1U);
  EXPECT_EQ(back.front().track_id, confirmed_id);
  EXPECT_EQ(back.front().status, prediction::TrackStatus::Confirmed);
  buffer.update(6, 0.6, back);
  EXPECT_EQ(buffer.stored_samples(confirmed_id), 1U);
  EXPECT_FALSE(buffer.assemble(confirmed_id).has_value());
  EXPECT_LT(buffer.stored_samples(confirmed_id), before_miss);

  tracker.process_frame(frame_at(7, 0.7, {detection_at(0.0, 0.0, 0.0)}));
  buffer.update(7, 0.7, tracker.tracks(prediction::TrackOutputPolicy::ConfirmedOnly));
  EXPECT_FALSE(buffer.assemble(confirmed_id).has_value());
  tracker.process_frame(frame_at(8, 0.8, {detection_at(0.0, 0.0, 0.0)}));
  buffer.update(8, 0.8, tracker.tracks(prediction::TrackOutputPolicy::ConfirmedOnly));
  const std::optional<prediction::HistoryFeature> feature = buffer.assemble(confirmed_id);
  ASSERT_TRUE(feature.has_value());
  EXPECT_EQ(feature->valid_rows, 3U);
  EXPECT_EQ(buffer.stored_samples(confirmed_id), 3U);
}
