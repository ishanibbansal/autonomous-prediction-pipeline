#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace prediction {

/// Clean anchor-to-final ground-truth displacement that splits stationary and
/// moving rows. Equality is stationary. This is not a tracker-speed threshold.
inline constexpr double kMovingDisplacementM = 1.0;

/// One scored or dropped anchor. Membership is the tuple, not a vector index.
struct AnchorKey {
  std::string segment;
  std::uint64_t frame_id{0};
  std::uint64_t track_id{0};
  std::string gt_id;

  bool operator==(const AnchorKey& other) const {
    return segment == other.segment && frame_id == other.frame_id && track_id == other.track_id &&
           gt_id == other.gt_id;
  }

  bool operator<(const AnchorKey& other) const {
    if (segment != other.segment) {
      return segment < other.segment;
    }
    if (frame_id != other.frame_id) {
      return frame_id < other.frame_id;
    }
    if (track_id != other.track_id) {
      return track_id < other.track_id;
    }
    return gt_id < other.gt_id;
  }

  std::string text() const {
    return segment + "|" + std::to_string(frame_id) + "|" + std::to_string(track_id) + "|" + gt_id;
  }
};

/// Flags for one confirmed track at one frame, after the shared future selector.
///
/// has_kinematic_forecast / has_neural_forecast are eligibility, not scores.
/// moving is displacement of the shared selected ground-truth future, strictly
/// greater than 1 m from the matched ground-truth anchor position. It is not
/// tracker speed and not predicted motion. Incomplete futures are not moving.
struct AnchorObservation {
  AnchorKey key{};
  bool matched{false};
  bool complete_future{false};
  bool has_kinematic_forecast{false};
  bool has_neural_forecast{false};
  bool moving{false};
};

/// Cohort membership produced by classify_anchors. Key vectors preserve input
/// order. common_kinematic and common_neural are the same anchors in the same
/// order; they are not merely equal counts.
struct CohortMembership {
  std::vector<AnchorKey> kinematic_all;
  std::vector<AnchorKey> kinematic_all_moving;
  std::vector<AnchorKey> neural_eligible;
  std::vector<AnchorKey> neural_eligible_moving;
  std::vector<AnchorKey> common_kinematic;
  std::vector<AnchorKey> common_neural;
  std::vector<AnchorKey> common_kinematic_moving;
  std::vector<AnchorKey> common_neural_moving;
  std::size_t unmatched_confirmed{0};
  std::size_t incomplete_futures{0};
  std::size_t neural_exclusions{0};
};

/// Finite displacement strictly above 1 m. Non-finite input is not moving.
/// Callers that already require a selected future should reject non-finite
/// displacements as errors instead of treating them as stationary.
inline bool displacement_is_moving(double displacement_m) {
  return std::isfinite(displacement_m) && displacement_m > kMovingDisplacementM;
}

/// Assign confirmed-track outcomes to the Phase 4.3 cohorts.
///
/// Unmatched tracks and incomplete futures are counted and then dropped from
/// every scored row. A neural-history exclusion is a matched anchor with a
/// complete shared future and no neural forecast. Kinematic eligibility is
/// independent: a miss that removes the track from ConfirmedOnly does not
/// appear here, and a reacquired id with too little post-gap history is an
/// exclusion rather than a kinematic fallback.
inline CohortMembership classify_anchors(const std::vector<AnchorObservation>& observations) {
  CohortMembership membership;
  for (const AnchorObservation& observation : observations) {
    if (!observation.matched) {
      ++membership.unmatched_confirmed;
      continue;
    }
    if (!observation.complete_future) {
      ++membership.incomplete_futures;
      continue;
    }
    if (observation.has_kinematic_forecast) {
      membership.kinematic_all.push_back(observation.key);
      if (observation.moving) {
        membership.kinematic_all_moving.push_back(observation.key);
      }
    }
    if (observation.has_neural_forecast) {
      membership.neural_eligible.push_back(observation.key);
      if (observation.moving) {
        membership.neural_eligible_moving.push_back(observation.key);
      }
    } else {
      ++membership.neural_exclusions;
    }
    if (observation.has_kinematic_forecast && observation.has_neural_forecast) {
      membership.common_kinematic.push_back(observation.key);
      membership.common_neural.push_back(observation.key);
      if (observation.moving) {
        membership.common_kinematic_moving.push_back(observation.key);
        membership.common_neural_moving.push_back(observation.key);
      }
    }
  }
  return membership;
}

inline bool same_anchor_keys(const std::vector<AnchorKey>& left, const std::vector<AnchorKey>& right) {
  return left == right;
}

/// Sum of per-anchor metric values. Pooling adds sums and counts. It does not
/// average already-averaged segment means.
struct MetricPool {
  std::size_t evaluated{0};
  double ade_sum{0.0};
  double fde_sum{0.0};
  std::size_t misses{0};

  bool empty() const { return evaluated == 0U; }

  void add(double ade, double fde, bool miss) {
    if (!std::isfinite(ade) || !std::isfinite(fde)) {
      throw std::overflow_error("MetricPool received a non-finite metric");
    }
    const double next_ade = ade_sum + ade;
    const double next_fde = fde_sum + fde;
    if (!std::isfinite(next_ade) || !std::isfinite(next_fde)) {
      throw std::overflow_error("MetricPool sum overflow");
    }
    ade_sum = next_ade;
    fde_sum = next_fde;
    ++evaluated;
    if (miss) {
      ++misses;
    }
  }

  void accumulate(const MetricPool& other) {
    if (other.evaluated == 0U) {
      return;
    }
    const double next_ade = ade_sum + other.ade_sum;
    const double next_fde = fde_sum + other.fde_sum;
    if (!std::isfinite(next_ade) || !std::isfinite(next_fde)) {
      throw std::overflow_error("MetricPool segment accumulation overflow");
    }
    ade_sum = next_ade;
    fde_sum = next_fde;
    evaluated += other.evaluated;
    misses += other.misses;
  }

  double mean_ade() const {
    return empty() ? 0.0 : ade_sum / static_cast<double>(evaluated);
  }

  double mean_fde() const {
    return empty() ? 0.0 : fde_sum / static_cast<double>(evaluated);
  }

  double miss_rate() const {
    return empty() ? 0.0 : static_cast<double>(misses) / static_cast<double>(evaluated);
  }
};

}  // namespace prediction
