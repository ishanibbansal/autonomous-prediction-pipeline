// Waymo CSV benchmark runner.
//
// Scores confirmed tracks from MultiObjectTracker against paired detection and
// ground-truth CSVs. Association for scoring is an inclusive Euclidean gate on
// the current frame, independent of the tracker's Mahalanobis associator.
// Future samples are observed Waymo timestamps within timestamp_tolerance of the
// predictor grid. Missing or misaligned waypoints drop the whole pair. SVG
// rendering, when requested, does not feed back into the scores.

#include "prediction/csv_reader.hpp"
#include "prediction/metrics.hpp"
#include "prediction/predictor.hpp"
#include "prediction/tracker.hpp"
#include "prediction/visualizer.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr char kDetHeader[] =
    "frame_id,timestamp,ego_x,ego_y,ego_yaw,det_x,det_y,size_x,size_y,heading,score";
constexpr char kGtHeader[] =
    "frame_id,timestamp,gt_id,world_x,world_y,size_x,size_y,world_heading";
constexpr char kSentinelTail[] = "nan,nan,nan,nan,nan,nan";

struct Options {
  std::string detections;
  std::string ground_truth;
  std::string dataset_dir;
  std::string svg_dir;
  double association_gate_m{2.0};
  double miss_threshold_m{2.0};
  double timestamp_tolerance_s{0.02};
  bool have_detections{false};
  bool have_ground_truth{false};
  bool have_dataset{false};
  bool have_svg{false};
};

struct GtObject {
  std::string id;
  double x{0.0};
  double y{0.0};
};

struct GtSample {
  std::uint64_t frame_id{0};
  double timestamp{0.0};
  Eigen::Vector2d position{Eigen::Vector2d::Zero()};
};

struct FrameGt {
  std::string timestamp_token;
  std::vector<GtObject> objects;
};

struct SegmentData {
  std::string name;
  std::vector<prediction::DetectionFrame> frames;
  std::map<std::uint64_t, FrameGt> gt_by_frame;
  std::map<std::string, std::vector<GtSample>> samples_by_id;
};

struct Pool {
  std::size_t frames{0};
  std::size_t candidates{0};
  std::size_t unmatched{0};
  std::size_t skipped{0};
  std::size_t evaluated{0};
  double ade_sum{0.0};
  double fde_sum{0.0};
  std::size_t misses{0};
  bool have_delta{false};
  double max_delta{0.0};
};

struct FrameViz {
  double timestamp{0.0};
  prediction::Pose2D ego{};
  std::uint64_t frame_id{0};
  std::vector<prediction::TrackState> tracks;
  std::vector<prediction::PredictedTrajectory> predictions;
  std::vector<prediction::GroundTruthTrajectory> ground_truths;
  std::vector<prediction::TrajectoryMetrics> metrics;
};

struct SegmentResult {
  std::string name;
  Pool pool;
  std::vector<FrameViz> frames;
};

struct MatchChoice {
  double distance{0.0};
  std::uint64_t track_id{0};
  std::string gt_id;
  std::size_t track_index{0};
  std::size_t gt_index{0};

  bool operator<(const MatchChoice& other) const {
    if (distance < other.distance) {
      return true;
    }
    if (other.distance < distance) {
      return false;
    }
    if (track_id < other.track_id) {
      return true;
    }
    if (other.track_id < track_id) {
      return false;
    }
    return gt_id < other.gt_id;
  }
};

[[noreturn]] void fail(const std::string& message) {
  std::cerr << "waymo_benchmark: " << message << "\n";
  std::exit(1);
}

void usage() {
  std::cerr
      << "usage: waymo_benchmark (--detections <file> --ground-truth <file> | --dataset-dir <dir>)\n"
      << "         [--svg-dir <dir>] [--association-gate-m N] [--miss-threshold-m N]\n"
      << "         [--timestamp-tolerance-s N]\n";
}

std::string require_value(int& index, int argc, char** argv, const char* flag) {
  if (index + 1 >= argc) {
    std::cerr << "waymo_benchmark: missing value for " << flag << "\n";
    usage();
    std::exit(2);
  }
  ++index;
  return argv[index];
}

double parse_option_number(const std::string& text, const char* flag) {
  try {
    std::size_t consumed = 0;
    const double value = std::stod(text, &consumed);
    if (consumed != text.size() || !std::isfinite(value)) {
      fail(std::string(flag) + " must be a finite number, got '" + text + "'");
    }
    return value;
  } catch (const std::exception&) {
    fail(std::string(flag) + " must be a finite number, got '" + text + "'");
  }
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string arg = argv[index];
    if (arg == "--help" || arg == "-h") {
      usage();
      std::exit(0);
    } else if (arg == "--detections") {
      options.detections = require_value(index, argc, argv, "--detections");
      options.have_detections = true;
    } else if (arg == "--ground-truth") {
      options.ground_truth = require_value(index, argc, argv, "--ground-truth");
      options.have_ground_truth = true;
    } else if (arg == "--dataset-dir") {
      options.dataset_dir = require_value(index, argc, argv, "--dataset-dir");
      options.have_dataset = true;
    } else if (arg == "--svg-dir") {
      options.svg_dir = require_value(index, argc, argv, "--svg-dir");
      options.have_svg = true;
    } else if (arg == "--association-gate-m") {
      options.association_gate_m =
          parse_option_number(require_value(index, argc, argv, "--association-gate-m"),
                              "--association-gate-m");
    } else if (arg == "--miss-threshold-m") {
      options.miss_threshold_m =
          parse_option_number(require_value(index, argc, argv, "--miss-threshold-m"),
                              "--miss-threshold-m");
    } else if (arg == "--timestamp-tolerance-s") {
      options.timestamp_tolerance_s = parse_option_number(
          require_value(index, argc, argv, "--timestamp-tolerance-s"), "--timestamp-tolerance-s");
    } else {
      std::cerr << "waymo_benchmark: unknown argument '" << arg << "'\n";
      usage();
      std::exit(2);
    }
  }

  const bool pair = options.have_detections || options.have_ground_truth;
  if (pair == options.have_dataset || (pair && !(options.have_detections && options.have_ground_truth))) {
    std::cerr << "waymo_benchmark: pass either --detections and --ground-truth, or --dataset-dir\n";
    usage();
    std::exit(2);
  }
  if (!std::isfinite(options.association_gate_m) || options.association_gate_m < 0.0) {
    fail("--association-gate-m must be finite and nonnegative");
  }
  if (!std::isfinite(options.miss_threshold_m) || !(options.miss_threshold_m > 0.0)) {
    fail("--miss-threshold-m must be finite and strictly positive");
  }
  if (!std::isfinite(options.timestamp_tolerance_s) || options.timestamp_tolerance_s < 0.0) {
    fail("--timestamp-tolerance-s must be finite and nonnegative");
  }
  prediction::KinematicTrajectoryPredictor predictor;
  const double half_step = 0.5 * predictor.config().step_size_seconds;
  if (!(options.timestamp_tolerance_s < half_step)) {
    fail("--timestamp-tolerance-s must be below half the fixed rollout step (" +
         std::to_string(half_step) + " s)");
  }
  return options;
}

std::string strip_cr(std::string line) {
  if (!line.empty() && line.back() == '\r') {
    line.pop_back();
  }
  return line;
}

std::vector<std::string> split_exact(const std::string& line) {
  std::vector<std::string> fields;
  std::string::size_type start = 0;
  while (true) {
    const auto comma = line.find(',', start);
    fields.push_back(line.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
    if (comma == std::string::npos) {
      return fields;
    }
    start = comma + 1;
  }
}

bool parse_u64(const std::string& token, std::uint64_t& value) {
  if (token.empty()) {
    return false;
  }
  std::uint64_t result = 0;
  for (const char digit : token) {
    if (digit < '0' || digit > '9') {
      return false;
    }
    const auto number = static_cast<std::uint64_t>(digit - '0');
    if (result > (std::numeric_limits<std::uint64_t>::max() - number) / 10U) {
      return false;
    }
    result = result * 10U + number;
  }
  value = result;
  return true;
}

bool parse_finite(const std::string& token, double& value) {
  if (token.empty() || token.find_first_of(" \t") != std::string::npos) {
    return false;
  }
  try {
    std::size_t consumed = 0;
    value = std::stod(token, &consumed);
    return consumed == token.size() && std::isfinite(value);
  } catch (const std::exception&) {
    return false;
  }
}

std::ifstream open_input(const std::filesystem::path& path) {
  std::ifstream stream(path);
  if (!stream) {
    fail("cannot open " + path.string());
  }
  return stream;
}

void require_header(std::istream& stream, const std::filesystem::path& path, const char* expected) {
  std::string line;
  if (!std::getline(stream, line)) {
    fail(path.string() + ": missing header");
  }
  line = strip_cr(line);
  if (line != expected) {
    fail(path.string() + ":1: header must be exactly '" + expected + "'");
  }
}

struct ParsedDetRow {
  std::uint64_t frame_id{0};
  std::string timestamp_token;
  double timestamp{0.0};
  std::string ego_x;
  std::string ego_y;
  std::string ego_yaw;
  bool sentinel{false};
  int line{0};
};

std::vector<ParsedDetRow> parse_detections(const std::filesystem::path& path) {
  std::ifstream stream = open_input(path);
  require_header(stream, path, kDetHeader);
  std::vector<ParsedDetRow> rows;
  std::string raw;
  int line_number = 1;
  while (std::getline(stream, raw)) {
    ++line_number;
    raw = strip_cr(raw);
    if (raw.empty()) {
      continue;
    }
    const auto fields = split_exact(raw);
    if (fields.size() != 11U) {
      fail(path.string() + ":" + std::to_string(line_number) + ": expected 11 fields");
    }
    ParsedDetRow row;
    row.line = line_number;
    double ego_x = 0.0;
    double ego_y = 0.0;
    double ego_yaw = 0.0;
    if (!parse_u64(fields[0], row.frame_id) || !parse_finite(fields[1], row.timestamp) ||
        !parse_finite(fields[2], ego_x) || !parse_finite(fields[3], ego_y) ||
        !parse_finite(fields[4], ego_yaw)) {
      fail(path.string() + ":" + std::to_string(line_number) +
           ": frame metadata must be a uint64 frame id and finite timestamp, ego_x, ego_y, ego_yaw");
    }
    row.timestamp_token = fields[1];
    row.ego_x = fields[2];
    row.ego_y = fields[3];
    row.ego_yaw = fields[4];
    const std::string tail = fields[5] + "," + fields[6] + "," + fields[7] + "," + fields[8] + "," +
                             fields[9] + "," + fields[10];
    row.sentinel = tail == kSentinelTail;
    if (!row.sentinel) {
      double det_x = 0.0;
      double det_y = 0.0;
      double size_x = 0.0;
      double size_y = 0.0;
      double heading = 0.0;
      double score = 0.0;
      if (!parse_finite(fields[5], det_x) || !parse_finite(fields[6], det_y) ||
          !parse_finite(fields[7], size_x) || !parse_finite(fields[8], size_y) ||
          !parse_finite(fields[9], heading) || !parse_finite(fields[10], score) || !(size_x > 0.0) ||
          !(size_y > 0.0)) {
        fail(path.string() + ":" + std::to_string(line_number) +
             ": detection fields must be finite and size_x/size_y must be positive, or a single "
             "literal nan sentinel");
      }
    }
    rows.push_back(std::move(row));
  }
  if (rows.empty()) {
    fail(path.string() + ": no detection rows");
  }
  return rows;
}

void validate_detection_groups(const std::filesystem::path& path, const std::vector<ParsedDetRow>& rows) {
  std::size_t index = 0;
  bool have_previous = false;
  std::uint64_t previous_id = 0;
  double previous_timestamp = 0.0;
  while (index < rows.size()) {
    const std::size_t begin = index;
    const ParsedDetRow& first = rows[index];
    while (index < rows.size() && rows[index].frame_id == first.frame_id) {
      if (rows[index].timestamp_token != first.timestamp_token || rows[index].ego_x != first.ego_x ||
          rows[index].ego_y != first.ego_y || rows[index].ego_yaw != first.ego_yaw) {
        fail(path.string() + ":" + std::to_string(rows[index].line) + ": frame " +
             std::to_string(first.frame_id) + " metadata token disagrees with line " +
             std::to_string(first.line));
      }
      ++index;
    }
    if (have_previous && !(first.frame_id > previous_id)) {
      fail(path.string() + ":" + std::to_string(first.line) + ": frame_id must be strictly increasing");
    }
    if (have_previous && !(first.timestamp > previous_timestamp)) {
      fail(path.string() + ":" + std::to_string(first.line) +
           ": timestamp must be strictly increasing");
    }
    const std::size_t count = index - begin;
    std::size_t sentinels = 0;
    for (std::size_t row = begin; row < index; ++row) {
      if (rows[row].sentinel) {
        ++sentinels;
      }
    }
    if (sentinels != 0U && (sentinels != 1U || count != 1U)) {
      fail(path.string() + ": frame " + std::to_string(first.frame_id) +
           ": expected one literal nan sentinel row or only finite detection rows");
    }
    have_previous = true;
    previous_id = first.frame_id;
    previous_timestamp = first.timestamp;
  }
}

std::vector<prediction::DetectionFrame> load_via_reader(const std::filesystem::path& path,
                                                        const std::vector<ParsedDetRow>& rows) {
  std::ifstream stream = open_input(path);
  prediction::CsvReader reader(stream);
  std::vector<prediction::DetectionFrame> frames;
  prediction::DetectionFrame frame;
  while (reader.read_next_frame(frame)) {
    frames.push_back(frame);
  }
  std::size_t groups = 0;
  if (!rows.empty()) {
    groups = 1;
    for (std::size_t index = 1; index < rows.size(); ++index) {
      if (rows[index].frame_id != rows[index - 1].frame_id) {
        ++groups;
      }
    }
  }
  if (frames.size() != groups) {
    fail(path.string() + ": CsvReader returned " + std::to_string(frames.size()) +
         " frames but validation counted " + std::to_string(groups) +
         "; refusing to score a stream that dropped rows");
  }
  std::size_t row = 0;
  for (const prediction::DetectionFrame& loaded : frames) {
    const std::size_t begin = row;
    while (row < rows.size() && rows[row].frame_id == rows[begin].frame_id) {
      ++row;
    }
    const bool sentinel = rows[begin].sentinel;
    const std::size_t expected = sentinel ? 0U : row - begin;
    if (loaded.frame_id != rows[begin].frame_id || loaded.timestamp != rows[begin].timestamp ||
        loaded.detections.size() != expected) {
      fail(path.string() + ": frame " + std::to_string(rows[begin].frame_id) +
           ": CsvReader output disagrees with the validated export");
    }
  }
  return frames;
}

void load_ground_truth(const std::filesystem::path& path, const std::vector<ParsedDetRow>& det_rows,
                       SegmentData& segment) {
  std::ifstream stream = open_input(path);
  require_header(stream, path, kGtHeader);
  std::map<std::uint64_t, std::string> det_timestamp;
  std::map<std::uint64_t, bool> det_sentinel;
  for (const ParsedDetRow& row : det_rows) {
    det_timestamp.emplace(row.frame_id, row.timestamp_token);
    det_sentinel.emplace(row.frame_id, row.sentinel);
  }

  std::string raw;
  int line_number = 1;
  std::uint64_t previous_frame = 0;
  bool have_frame = false;
  while (std::getline(stream, raw)) {
    ++line_number;
    raw = strip_cr(raw);
    if (raw.empty()) {
      continue;
    }
    const auto fields = split_exact(raw);
    if (fields.size() != 8U) {
      fail(path.string() + ":" + std::to_string(line_number) + ": expected 8 fields");
    }
    std::uint64_t frame_id = 0;
    double timestamp = 0.0;
    double world_x = 0.0;
    double world_y = 0.0;
    double size_x = 0.0;
    double size_y = 0.0;
    double heading = 0.0;
    if (!parse_u64(fields[0], frame_id) || !parse_finite(fields[1], timestamp) ||
        !parse_finite(fields[3], world_x) || !parse_finite(fields[4], world_y) ||
        !parse_finite(fields[5], size_x) || !parse_finite(fields[6], size_y) ||
        !parse_finite(fields[7], heading) || !(size_x > 0.0) || !(size_y > 0.0)) {
      fail(path.string() + ":" + std::to_string(line_number) +
           ": ground-truth row requires a uint64 frame id, finite fields, and positive sizes");
    }
    const std::string& gt_id = fields[2];
    if (gt_id.empty() || std::isspace(static_cast<unsigned char>(gt_id.front())) ||
        std::isspace(static_cast<unsigned char>(gt_id.back())) ||
        gt_id.find('"') != std::string::npos) {
      fail(path.string() + ":" + std::to_string(line_number) + ": gt_id is not CSV-safe");
    }
    const auto det = det_timestamp.find(frame_id);
    if (det == det_timestamp.end()) {
      fail(path.string() + ":" + std::to_string(line_number) + ": frame " + std::to_string(frame_id) +
           " has ground truth but no detection group");
    }
    if (det_sentinel[frame_id]) {
      fail(path.string() + ":" + std::to_string(line_number) + ": frame " + std::to_string(frame_id) +
           " is a detection sentinel and must not have ground truth");
    }
    if (fields[1] != det->second) {
      fail(path.string() + ":" + std::to_string(line_number) + ": frame " + std::to_string(frame_id) +
           " timestamp token does not match detections");
    }
    FrameGt& group = segment.gt_by_frame[frame_id];
    if (group.timestamp_token.empty()) {
      group.timestamp_token = fields[1];
    }
    for (const GtObject& existing : group.objects) {
      if (existing.id == gt_id) {
        fail(path.string() + ": frame " + std::to_string(frame_id) + ": duplicate gt_id '" + gt_id +
             "'");
      }
    }
    if (have_frame && frame_id < previous_frame) {
      fail(path.string() + ":" + std::to_string(line_number) + ": ground-truth frames are not ordered");
    }
    have_frame = true;
    previous_frame = frame_id;
    GtObject object;
    object.id = gt_id;
    object.x = world_x;
    object.y = world_y;
    group.objects.push_back(object);
    GtSample sample;
    sample.frame_id = frame_id;
    sample.timestamp = timestamp;
    sample.position = Eigen::Vector2d(world_x, world_y);
    segment.samples_by_id[gt_id].push_back(sample);
  }

  for (const auto& entry : det_timestamp) {
    const bool sentinel = det_sentinel[entry.first];
    const bool has_gt = segment.gt_by_frame.count(entry.first) != 0U;
    if (sentinel && has_gt) {
      fail(path.string() + ": frame " + std::to_string(entry.first) +
           ": sentinel detection has ground truth");
    }
    if (!sentinel && !has_gt) {
      fail(path.string() + ": frame " + std::to_string(entry.first) +
           ": detection rows have no matching ground-truth rows");
    }
    if (!sentinel && has_gt) {
      std::size_t detection_rows = 0;
      for (const ParsedDetRow& row : det_rows) {
        if (row.frame_id == entry.first) {
          ++detection_rows;
        }
      }
      if (detection_rows != segment.gt_by_frame.at(entry.first).objects.size()) {
        fail(path.string() + ": frame " + std::to_string(entry.first) +
             ": detection row count does not match ground-truth row count");
      }
    }
  }
  for (auto& entry : segment.samples_by_id) {
    double previous = 0.0;
    bool started = false;
    for (const GtSample& sample : entry.second) {
      if (started && !(sample.timestamp > previous)) {
        fail(path.string() + ": gt_id '" + entry.first + "' timestamps are not strictly increasing");
      }
      started = true;
      previous = sample.timestamp;
    }
  }
}

SegmentData load_segment(const std::string& name, const std::filesystem::path& detections,
                         const std::filesystem::path& ground_truth) {
  const std::vector<ParsedDetRow> rows = parse_detections(detections);
  validate_detection_groups(detections, rows);
  SegmentData segment;
  segment.name = name;
  segment.frames = load_via_reader(detections, rows);
  load_ground_truth(ground_truth, rows, segment);
  return segment;
}

std::string segment_name_from_detections(const std::filesystem::path& path) {
  const std::string filename = path.filename().string();
  const std::string suffix = "_detections.csv";
  if (filename.size() > suffix.size() &&
      filename.compare(filename.size() - suffix.size(), suffix.size(), suffix) == 0) {
    return filename.substr(0, filename.size() - suffix.size());
  }
  return path.stem().string();
}

std::vector<std::pair<std::filesystem::path, std::filesystem::path>> dataset_pairs(
    const std::filesystem::path& directory) {
  if (!std::filesystem::is_directory(directory)) {
    fail("--dataset-dir is not a directory: " + directory.string());
  }
  std::map<std::string, std::filesystem::path> detections;
  std::map<std::string, std::filesystem::path> ground_truth;
  for (const std::filesystem::directory_entry& entry : std::filesystem::directory_iterator(directory)) {
    if (!entry.is_regular_file()) {
      continue;
    }
    const std::string filename = entry.path().filename().string();
    const std::string det_suffix = "_detections.csv";
    const std::string gt_suffix = "_ground_truth.csv";
    if (filename.size() > det_suffix.size() &&
        filename.compare(filename.size() - det_suffix.size(), det_suffix.size(), det_suffix) == 0) {
      const std::string prefix = filename.substr(0, filename.size() - det_suffix.size());
      if (prefix.empty()) {
        fail(entry.path().string() + ": empty segment prefix");
      }
      detections.emplace(prefix, entry.path());
    } else if (filename.size() > gt_suffix.size() &&
               filename.compare(filename.size() - gt_suffix.size(), gt_suffix.size(), gt_suffix) == 0) {
      const std::string prefix = filename.substr(0, filename.size() - gt_suffix.size());
      if (prefix.empty()) {
        fail(entry.path().string() + ": empty segment prefix");
      }
      ground_truth.emplace(prefix, entry.path());
    }
  }
  if (detections.empty() && ground_truth.empty()) {
    fail("dataset directory has no segment CSV pairs: " + directory.string());
  }
  bool missing = false;
  for (const auto& entry : detections) {
    if (ground_truth.find(entry.first) == ground_truth.end()) {
      std::cerr << "waymo_benchmark: missing ground truth for segment " << entry.first << " ("
                << entry.second.string() << ")\n";
      missing = true;
    }
  }
  for (const auto& entry : ground_truth) {
    if (detections.find(entry.first) == detections.end()) {
      std::cerr << "waymo_benchmark: missing detections for segment " << entry.first << " ("
                << entry.second.string() << ")\n";
      missing = true;
    }
  }
  if (missing) {
    std::exit(1);
  }
  std::vector<std::pair<std::filesystem::path, std::filesystem::path>> pairs;
  for (const auto& entry : detections) {
    pairs.emplace_back(entry.second, ground_truth.at(entry.first));
  }
  return pairs;
}

void add_checked(double& sum, double term, const std::string& where) {
  if (!std::isfinite(term)) {
    fail(where + " is non-finite");
  }
  const double next = sum + term;
  if (!std::isfinite(next)) {
    fail(where + " sum overflow");
  }
  sum = next;
}

bool select_sample(const std::vector<GtSample>& samples, double target, double anchor_timestamp,
                   std::uint64_t anchor_frame, double tolerance, double previous_timestamp,
                   bool have_previous, std::vector<char>& used, std::size_t& chosen, double& delta) {
  bool found = false;
  double best_delta = 0.0;
  std::size_t best_index = 0;
  for (std::size_t index = 0; index < samples.size(); ++index) {
    if (used[index] != 0) {
      continue;
    }
    const GtSample& sample = samples[index];
    if (!(sample.frame_id > anchor_frame) || !(sample.timestamp > anchor_timestamp)) {
      continue;
    }
    if (have_previous && !(sample.timestamp > previous_timestamp)) {
      continue;
    }
    const double difference = std::abs(sample.timestamp - target);
    if (!std::isfinite(difference) || difference > tolerance) {
      continue;
    }
    const bool closer = !found || difference < best_delta;
    const bool exact_tie_earlier =
        found && difference == best_delta && sample.timestamp < samples[best_index].timestamp;
    if (closer || exact_tie_earlier) {
      found = true;
      best_delta = difference;
      best_index = index;
    }
  }
  if (!found) {
    return false;
  }
  chosen = best_index;
  delta = best_delta;
  return true;
}

SegmentResult score_segment(const SegmentData& segment, const Options& options,
                            const prediction::KinematicTrajectoryPredictor& predictor,
                            const prediction::TrajectoryEvaluator& evaluator) {
  prediction::TrackerConfig tracker_config;
  tracker_config.pose_source = prediction::PoseSource::Planar;
  tracker_config.output_policy = prediction::TrackOutputPolicy::ConfirmedOnly;
  prediction::MultiObjectTracker tracker(tracker_config);

  SegmentResult result;
  result.name = segment.name;
  for (const prediction::DetectionFrame& frame : segment.frames) {
    const std::vector<prediction::TrackState>& live = tracker.process_frame(frame);
    std::vector<prediction::TrackState> confirmed = live;
    std::vector<prediction::PredictedTrajectory> forecasts;
    if (!confirmed.empty()) {
      forecasts = predictor.predict(confirmed, frame.timestamp);
    }
    result.pool.frames += 1U;
    result.pool.candidates += confirmed.size();

    const auto gt_group = segment.gt_by_frame.find(frame.frame_id);
    const std::vector<GtObject> empty;
    const std::vector<GtObject>& objects =
        gt_group == segment.gt_by_frame.end() ? empty : gt_group->second.objects;

    std::vector<MatchChoice> choices;
    for (std::size_t track_index = 0; track_index < confirmed.size(); ++track_index) {
      const Eigen::Vector2d position = confirmed[track_index].state.head<2>();
      for (std::size_t gt_index = 0; gt_index < objects.size(); ++gt_index) {
        const double distance =
            std::hypot(position.x() - objects[gt_index].x, position.y() - objects[gt_index].y);
        if (!std::isfinite(distance) || distance > options.association_gate_m) {
          continue;
        }
        MatchChoice choice;
        choice.distance = distance;
        choice.track_id = confirmed[track_index].track_id;
        choice.gt_id = objects[gt_index].id;
        choice.track_index = track_index;
        choice.gt_index = gt_index;
        choices.push_back(std::move(choice));
      }
    }
    // Inclusive gate. Equal distances break by track id, then Waymo id, so a
    // crossing tie is repeatable and independent of input order.
    std::sort(choices.begin(), choices.end());
    std::vector<char> track_used(confirmed.size(), 0);
    std::vector<char> gt_used(objects.size(), 0);
    std::vector<std::pair<std::size_t, std::size_t>> matches;
    for (const MatchChoice& choice : choices) {
      if (track_used[choice.track_index] != 0 || gt_used[choice.gt_index] != 0) {
        continue;
      }
      track_used[choice.track_index] = 1;
      gt_used[choice.gt_index] = 1;
      matches.emplace_back(choice.track_index, choice.gt_index);
    }
    result.pool.unmatched += confirmed.size() - matches.size();

    std::vector<prediction::PredictedTrajectory> aligned_predictions;
    std::vector<prediction::GroundTruthTrajectory> aligned_truth;
    std::vector<prediction::GroundTruthTrajectory> viz_truth;
    for (const auto& match : matches) {
      const prediction::TrackState& track = confirmed[match.first];
      const GtObject& object = objects[match.second];
      const prediction::PredictedTrajectory& forecast = forecasts[match.first];
      if (forecast.modes.empty()) {
        fail(segment.name + ": frame " + std::to_string(frame.frame_id) +
             ": predictor returned no modes");
      }
      const auto samples = segment.samples_by_id.find(object.id);
      if (samples == segment.samples_by_id.end()) {
        fail(segment.name + ": frame " + std::to_string(frame.frame_id) + ": missing samples for " +
             object.id);
      }
      const std::size_t waypoint_count = forecast.modes.front().waypoints.size();
      bool grid_ok = waypoint_count > 0U;
      for (const prediction::TrajectoryMode& mode : forecast.modes) {
        if (mode.waypoints.size() != waypoint_count) {
          grid_ok = false;
        }
        for (std::size_t step = 0; step < mode.waypoints.size() && step < waypoint_count; ++step) {
          if (mode.waypoints[step].timestamp != forecast.modes.front().waypoints[step].timestamp) {
            grid_ok = false;
          }
        }
      }
      if (!grid_ok) {
        fail(segment.name + ": frame " + std::to_string(frame.frame_id) +
             ": predictor modes do not share one timestamp grid");
      }

      prediction::GroundTruthTrajectory truth;
      truth.track_id = track.track_id;
      std::vector<char> used(samples->second.size(), 0);
      double previous_timestamp = frame.timestamp;
      double pair_max_delta = 0.0;
      bool complete = true;
      for (std::size_t step = 0; step < waypoint_count; ++step) {
        const double target = forecast.modes.front().waypoints[step].timestamp;
        std::size_t chosen = 0;
        double delta = 0.0;
        if (!select_sample(samples->second, target, frame.timestamp, frame.frame_id,
                           options.timestamp_tolerance_s, previous_timestamp, true, used, chosen,
                           delta)) {
          complete = false;
          break;
        }
        used[chosen] = 1;
        prediction::GroundTruthWaypoint waypoint;
        waypoint.timestamp = samples->second[chosen].timestamp;
        waypoint.position = samples->second[chosen].position;
        previous_timestamp = waypoint.timestamp;
        truth.waypoints.push_back(waypoint);
        if (delta > pair_max_delta) {
          pair_max_delta = delta;
        }
      }
      if (!complete) {
        result.pool.skipped += 1U;
        continue;
      }
      if (!result.pool.have_delta || pair_max_delta > result.pool.max_delta) {
        result.pool.max_delta = pair_max_delta;
        result.pool.have_delta = true;
      }
      aligned_predictions.push_back(forecast);
      aligned_truth.push_back(truth);
      viz_truth.push_back(truth);
    }

    std::vector<prediction::TrajectoryMetrics> frame_metrics;
    if (!aligned_predictions.empty()) {
      const prediction::BatchMetricsSummary summary =
          evaluator.evaluate_batch(aligned_predictions, aligned_truth);
      result.pool.evaluated += summary.evaluated_count;
      for (const prediction::TrajectoryMetrics& metrics : summary.per_track) {
        add_checked(result.pool.ade_sum, metrics.min_ade, segment.name + " ADE");
        add_checked(result.pool.fde_sum, metrics.min_fde, segment.name + " FDE");
        if (metrics.is_miss) {
          result.pool.misses += 1U;
        }
      }
      frame_metrics = summary.per_track;
    }

    if (options.have_svg) {
      FrameViz viz;
      viz.timestamp = frame.timestamp;
      viz.ego = frame.ego_pose_2d;
      viz.frame_id = frame.frame_id;
      viz.tracks = confirmed;
      viz.predictions = forecasts;
      viz.ground_truths = std::move(viz_truth);
      viz.metrics = std::move(frame_metrics);
      result.frames.push_back(std::move(viz));
    }
  }
  return result;
}

std::string format_metric(bool available, double value) {
  if (!available) {
    return "N/A";
  }
  std::ostringstream out;
  out.imbue(std::locale::classic());
  out << std::setprecision(17) << value;
  return out.str();
}

void print_pool(const std::string& title, const Pool& pool) {
  const bool scored = pool.evaluated > 0U;
  std::cout << title << "\n";
  std::cout << "  frames " << pool.frames << "\n";
  std::cout << "  confirmed_forecast_candidates " << pool.candidates << "\n";
  std::cout << "  unmatched_candidates " << pool.unmatched << "\n";
  std::cout << "  skipped_missing_or_misaligned_future " << pool.skipped << "\n";
  std::cout << "  evaluated_trajectories " << pool.evaluated << "\n";
  std::cout << "  mean_min_ade "
            << format_metric(scored, scored ? pool.ade_sum / static_cast<double>(pool.evaluated) : 0.0)
            << "\n";
  std::cout << "  mean_min_fde "
            << format_metric(scored, scored ? pool.fde_sum / static_cast<double>(pool.evaluated) : 0.0)
            << "\n";
  std::cout << "  miss_rate "
            << format_metric(scored, scored ? static_cast<double>(pool.misses) /
                                                   static_cast<double>(pool.evaluated)
                                             : 0.0)
            << "\n";
  std::cout << "  max_accepted_timestamp_delta_s " << format_metric(pool.have_delta, pool.max_delta)
            << "\n";
}

void accumulate(Pool& total, const Pool& segment) {
  total.frames += segment.frames;
  total.candidates += segment.candidates;
  total.unmatched += segment.unmatched;
  total.skipped += segment.skipped;
  total.evaluated += segment.evaluated;
  add_checked(total.ade_sum, segment.ade_sum, "overall ADE");
  add_checked(total.fde_sum, segment.fde_sum, "overall FDE");
  total.misses += segment.misses;
  if (segment.have_delta && (!total.have_delta || segment.max_delta > total.max_delta)) {
    total.max_delta = segment.max_delta;
    total.have_delta = true;
  }
}

void write_svgs(const std::filesystem::path& svg_dir, const SegmentResult& result) {
  std::filesystem::create_directories(svg_dir / result.name);
  prediction::VisualizerConfig config;
  for (const FrameViz& viz : result.frames) {
    config.center_world = Eigen::Vector2d(viz.ego.x, viz.ego.y);
    config.pixels_per_meter = 8.0;
    config.grid_spacing_meters = 10.0;
    prediction::BevVisualizer visualizer(config);
    const std::string svg = visualizer.render_frame(viz.timestamp, viz.tracks, viz.predictions,
                                                     viz.ground_truths, viz.metrics);
    std::ostringstream filename;
    filename << "frame_" << std::setw(6) << std::setfill('0') << viz.frame_id << ".svg";
    const std::filesystem::path path = svg_dir / result.name / filename.str();
    std::ofstream out(path);
    if (!out) {
      fail("cannot write " + path.string());
    }
    out << svg;
    if (!out) {
      fail("failed while writing " + path.string());
    }
  }
}

std::string safe_segment_dir(const std::string& name) {
  if (name.empty() || name == "." || name == ".." ||
      name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
    fail("segment name is not a safe directory component: " + name);
  }
  return name;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::cout.imbue(std::locale::classic());
    std::cerr.imbue(std::locale::classic());
    const Options options = parse_options(argc, argv);
    std::vector<std::pair<std::string, std::pair<std::filesystem::path, std::filesystem::path>>> jobs;
    if (options.have_dataset) {
      for (const auto& pair : dataset_pairs(options.dataset_dir)) {
        jobs.emplace_back(segment_name_from_detections(pair.first), pair);
      }
    } else {
      jobs.emplace_back(segment_name_from_detections(options.detections),
                        std::make_pair(std::filesystem::path(options.detections),
                                       std::filesystem::path(options.ground_truth)));
    }

    prediction::KinematicTrajectoryPredictor predictor;
    prediction::MetricsConfig metrics_config;
    metrics_config.miss_threshold_meters = options.miss_threshold_m;
    metrics_config.timestamp_tolerance = options.timestamp_tolerance_s;
    prediction::TrajectoryEvaluator evaluator(metrics_config);

    std::vector<SegmentResult> results;
    for (const auto& job : jobs) {
      const SegmentData segment = load_segment(job.first, job.second.first, job.second.second);
      results.push_back(score_segment(segment, options, predictor, evaluator));
    }

    Pool overall;
    for (const SegmentResult& result : results) {
      print_pool("segment " + result.name, result.pool);
      accumulate(overall, result.pool);
    }
    print_pool(results.size() == 1U ? "overall" : "overall", overall);

    if (options.have_svg) {
      for (SegmentResult& result : results) {
        result.name = safe_segment_dir(result.name);
        write_svgs(options.svg_dir, result);
      }
    }
  } catch (const std::exception& exc) {
    std::cerr << "waymo_benchmark: " << exc.what() << "\n";
    return 1;
  }
  return 0;
}
