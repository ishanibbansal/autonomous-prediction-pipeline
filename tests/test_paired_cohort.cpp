#include "prediction/paired_cohort.hpp"
#include "prediction/sha256.hpp"

#include <cmath>
#include <cstdint>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

namespace {

prediction::AnchorKey key_for(std::uint64_t frame, std::uint64_t track, const char* gt) {
  prediction::AnchorKey key;
  key.segment = "seg";
  key.frame_id = frame;
  key.track_id = track;
  key.gt_id = gt;
  return key;
}

prediction::AnchorObservation observation(std::uint64_t frame, std::uint64_t track, const char* gt,
                                         bool matched, bool complete, bool kinematic, bool neural,
                                         bool moving) {
  prediction::AnchorObservation item;
  item.key = key_for(frame, track, gt);
  item.matched = matched;
  item.complete_future = complete;
  item.has_kinematic_forecast = kinematic;
  item.has_neural_forecast = neural;
  item.moving = moving;
  return item;
}

}  // namespace

TEST(PairedCohort, DivergentHistoryAndMissingHorizonShareExactCommonKeys) {
  const std::vector<prediction::AnchorObservation> observations = {
      observation(1, 10, "", false, false, true, false, false),
      observation(2, 11, "gt-gap", true, false, true, false, false),
      observation(3, 12, "gt-kin", true, true, true, false, false),
      observation(4, 13, "gt-move", true, true, true, true, true),
      observation(5, 14, "gt-stop", true, true, true, true, false),
      observation(6, 15, "gt-one", true, true, true, true, false),
  };
  const prediction::CohortMembership membership = prediction::classify_anchors(observations);

  EXPECT_EQ(membership.unmatched_confirmed, 1U);
  EXPECT_EQ(membership.incomplete_futures, 1U);
  EXPECT_EQ(membership.neural_exclusions, 1U);
  ASSERT_EQ(membership.kinematic_all.size(), 4U);
  ASSERT_EQ(membership.neural_eligible.size(), 3U);
  ASSERT_EQ(membership.common_kinematic.size(), membership.common_neural.size());
  EXPECT_TRUE(prediction::same_anchor_keys(membership.common_kinematic, membership.common_neural));
  EXPECT_EQ(membership.common_kinematic[0].gt_id, "gt-move");
  EXPECT_EQ(membership.common_kinematic[1].gt_id, "gt-stop");
  EXPECT_EQ(membership.common_kinematic[2].gt_id, "gt-one");

  ASSERT_EQ(membership.common_kinematic_moving.size(), 1U);
  EXPECT_EQ(membership.common_kinematic_moving[0].track_id, 13U);
  EXPECT_TRUE(prediction::same_anchor_keys(membership.common_kinematic_moving,
                                           membership.common_neural_moving));
  ASSERT_EQ(membership.kinematic_all_moving.size(), 1U);
  EXPECT_EQ(membership.kinematic_all_moving[0].gt_id, "gt-move");
  EXPECT_EQ(membership.neural_eligible[0].gt_id, "gt-move");
  EXPECT_EQ(membership.kinematic_all[0].gt_id, "gt-kin");

  // Count equality is not membership. A copy with a swapped neural key fails.
  prediction::CohortMembership swapped = membership;
  swapped.common_neural[0].gt_id = "other";
  EXPECT_FALSE(prediction::same_anchor_keys(swapped.common_kinematic, swapped.common_neural));
}

TEST(PairedCohort, MovingThresholdIsStrictAndIgnoresPredictedMotion) {
  EXPECT_FALSE(prediction::displacement_is_moving(1.0));
  EXPECT_FALSE(prediction::displacement_is_moving(0.0));
  EXPECT_TRUE(prediction::displacement_is_moving(std::nextafter(1.0, 2.0)));
  EXPECT_FALSE(prediction::displacement_is_moving(std::numeric_limits<double>::quiet_NaN()));
  EXPECT_EQ(prediction::kMovingDisplacementM, 1.0);
}

TEST(PairedCohort, PoolsByAnchorCountNotSegmentMeans) {
  prediction::MetricPool first;
  first.add(0.0, 1.0, false);
  prediction::MetricPool second;
  second.add(1.0, 2.0, true);
  second.add(1.0, 2.0, false);
  second.add(1.0, 2.0, false);
  prediction::MetricPool pooled;
  pooled.accumulate(first);
  pooled.accumulate(second);
  EXPECT_EQ(pooled.evaluated, 4U);
  EXPECT_DOUBLE_EQ(pooled.mean_ade(), 0.75);
  EXPECT_DOUBLE_EQ(pooled.miss_rate(), 0.25);
  const double mean_of_means = 0.5 * (first.mean_ade() + second.mean_ade());
  EXPECT_NE(pooled.mean_ade(), mean_of_means);
  EXPECT_THROW(pooled.add(std::numeric_limits<double>::infinity(), 0.0, false), std::overflow_error);
}

TEST(Sha256, KnownVectorsAndFileDigest) {
  EXPECT_EQ(prediction::sha256_hex(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(prediction::sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  const std::string path = "sha256_known_vector.txt";
  {
    std::ofstream out(path, std::ios::binary);
    ASSERT_TRUE(out);
    out << "abc";
  }
  EXPECT_EQ(prediction::sha256_file(path), prediction::sha256_hex("abc"));
  std::remove(path.c_str());
  EXPECT_THROW(prediction::sha256_file(path), std::runtime_error);
}
