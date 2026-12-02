#pragma once

// Optional live-path diagnostics only. Correlation storage is fixed-size;
// streaming callbacks skip a sample rather than wait for a metrics lock.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>

namespace squeakview {

enum class LiveMetricStage : unsigned { queue_sink, queue_src, convert_src, mux_src, infer_src, tracker_src, count };
constexpr size_t LIVE_METRIC_STAGES = static_cast<size_t>(LiveMetricStage::count);
constexpr size_t LIVE_METRIC_RING = 512;
static_assert(std::atomic<uint64_t>::is_always_lock_free, "Live metric counters must be lock-free");
constexpr uint64_t LIVE_METRIC_NO_PTS = std::numeric_limits<uint64_t>::max();
constexpr std::array<const char*, LIVE_METRIC_STAGES> LIVE_METRIC_STAGE_NAMES{
    "queue_sink", "queue_src", "convert_src", "mux_src", "infer_src", "tracker_src"};
constexpr std::array<const char*, 6> LIVE_METRIC_LATENCY_NAMES{
    "queue_wait", "conversion", "mux_wait", "ingress_to_mux", "inference_and_pose", "tracking_and_observation"};
constexpr std::array<uint64_t, 11> LIVE_METRIC_BOUNDS_NS{
    1000000, 2000000, 5000000, 10000000, 20000000, 50000000,
    100000000, 250000000, 500000000, 1000000000, 5000000000ULL};

inline std::string live_metric_json_string(const std::string& value) {
  std::ostringstream out;
  out << '"';
  const char hex[] = "0123456789abcdef";
  for (unsigned char byte : value) {
    if (byte == '"' || byte == '\\') out << '\\' << char(byte);
    else if (byte < 32) out << "\\u00" << hex[byte >> 4] << hex[byte & 15];
    else out << char(byte);
  }
  out << '"';
  return out.str();
}

struct LiveMetricHistogram {
  uint64_t samples = 0, sum_ns = 0, max_ns = 0;
  std::array<uint64_t, LIVE_METRIC_BOUNDS_NS.size() + 1> buckets{};
  void add(uint64_t elapsed) {
    ++samples;
    const auto remaining = std::numeric_limits<uint64_t>::max() - sum_ns;
    sum_ns += std::min(remaining, elapsed);
    max_ns = std::max(max_ns, elapsed);
    const auto bin = std::lower_bound(LIVE_METRIC_BOUNDS_NS.begin(), LIVE_METRIC_BOUNDS_NS.end(), elapsed);
    ++buckets[static_cast<size_t>(bin - LIVE_METRIC_BOUNDS_NS.begin())];
  }
};

struct LiveMetricSnapshot {
  unsigned stream_id = 0;
  bool available = false, active = false;
  std::string error;
  std::array<bool, LIVE_METRIC_STAGES> stages{};
  std::array<uint64_t, LIVE_METRIC_STAGES> counts{}, unknown_pts{}, correlation_missing{};
  uint64_t probe_skipped = 0, missing_batch_meta = 0, duplicate_ingress_pts = 0;
  uint64_t ring_evictions = 0, clock_regressions = 0, snapshot_skipped = 0;
  uint64_t queue_capacity = 0, queue_leaky = 0, queue_highwater = 0, queue_overruns = 0;
  std::array<LiveMetricHistogram, LIVE_METRIC_LATENCY_NAMES.size()> latency{};

  std::string json() const {
    std::ostringstream out;
    out << "{\"schema_version\":1,\"stream_id\":" << stream_id
        << ",\"available\":" << (available ? "true" : "false")
        << ",\"active\":" << (active ? "true" : "false")
        << ",\"error\":" << (error.empty() ? "null" : live_metric_json_string(error))
        << ",\"ring_capacity\":" << LIVE_METRIC_RING << ",\"stages_available\":{";
    for (size_t i = 0; i < stages.size(); ++i)
      out << (i ? "," : "") << '"' << LIVE_METRIC_STAGE_NAMES[i] << "\":" << (stages[i] ? "true" : "false");
    out << "},\"counters\":{";
    uint64_t unknown_total = 0;
    for (size_t i = 0; i < counts.size(); ++i) {
      out << (i ? "," : "") << '"' << LIVE_METRIC_STAGE_NAMES[i] << "\":" << counts[i];
      unknown_total += unknown_pts[i];
    }
    out << ",\"unknown_pts\":" << unknown_total << ",\"unknown_pts_by_stage\":{";
    for (size_t i = 0; i < counts.size(); ++i)
      out << (i ? "," : "") << '"' << LIVE_METRIC_STAGE_NAMES[i] << "\":" << unknown_pts[i];
    out << "},\"correlation_missing_by_stage\":{";
    for (size_t i = 0; i < counts.size(); ++i)
      out << (i ? "," : "") << '"' << LIVE_METRIC_STAGE_NAMES[i] << "\":" << correlation_missing[i];
    out << "},\"probe_skipped\":" << probe_skipped << ",\"snapshot_skipped\":" << snapshot_skipped
        << ",\"missing_batch_meta\":" << missing_batch_meta
        << ",\"duplicate_ingress_pts\":" << duplicate_ingress_pts
        << ",\"ring_evictions\":" << ring_evictions << ",\"clock_regressions\":" << clock_regressions
        << "},\"queue\":{\"capacity\":" << queue_capacity << ",\"leaky\":" << queue_leaky
        << ",\"max_observed_buffers\":" << queue_highwater << ",\"overrun_events\":" << queue_overruns
        << ",\"sampling\":\"property_snapshot_and_overrun\"},\"latency\":{";
    for (size_t i = 0; i < latency.size(); ++i) {
      const auto& item = latency[i];
      out << (i ? "," : "") << '"' << LIVE_METRIC_LATENCY_NAMES[i] << "\":{\"samples\":" << item.samples
          << ",\"sum_ns\":" << item.sum_ns << ",\"max_ns\":" << item.max_ns << ",\"histogram_upper_bounds_ns\":[";
      for (auto bound : LIVE_METRIC_BOUNDS_NS) out << bound << ',';
      out << "null],\"histogram_counts\":[";
      for (size_t bin = 0; bin < item.buckets.size(); ++bin) out << (bin ? "," : "") << item.buckets[bin];
      out << "]}";
    }
    out << "}}";
    return out.str();
  }
};

class LiveMetrics {
  struct Entry {
    uint64_t pts = 0;
    std::array<uint64_t, LIVE_METRIC_STAGES> time{};
    unsigned present = 0;
    bool valid = false, ambiguous = false;
  };
  std::mutex mutex_;
  std::array<Entry, LIVE_METRIC_RING> entries_{};
  size_t next_ = 0;
  unsigned final_stage_ = static_cast<unsigned>(LiveMetricStage::mux_src);
  std::array<std::atomic<uint64_t>, LIVE_METRIC_STAGES> counts_{}, unknown_pts_{};
  std::atomic<uint64_t> skipped_{0}, missing_batch_{0}, overruns_{0}, highwater_{0}, snapshot_skipped_{0};
  LiveMetricSnapshot data_;
  const unsigned stream_id_;
  std::atomic<uint64_t> capacity_{0};

  Entry* find(uint64_t pts) {
    for (auto& entry : entries_) if (entry.valid && entry.pts == pts) return &entry;
    return nullptr;
  }
  void latency(Entry& entry, size_t metric, unsigned from, unsigned to) {
    if (!(entry.present & (1U << from))) return;
    if (entry.time[to] < entry.time[from]) { ++data_.clock_regressions; return; }
    data_.latency[metric].add(entry.time[to] - entry.time[from]);
  }
public:
  explicit LiveMetrics(unsigned stream_id = 0) : stream_id_(stream_id) { data_.stream_id = stream_id; }

  // Configuration runs before pad probes are installed. Streaming callbacks
  // never read mutable GObject properties or the owning element's fields.
  void configure(const std::array<bool, LIVE_METRIC_STAGES>& stages, uint64_t capacity,
                 uint64_t leaky, const std::string& error) {
    std::lock_guard<std::mutex> guard(mutex_);
    data_.stages = stages;
    data_.available = stages[0] && stages[1] && stages[2] && stages[3];
    data_.active = true;
    data_.error = error.substr(0, 1024);
    data_.queue_capacity = capacity;
    capacity_.store(capacity, std::memory_order_relaxed);
    data_.queue_leaky = leaky;
    if (stages[5]) final_stage_ = 5;
    else if (stages[4]) final_stage_ = 4;
    else final_stage_ = 3;
  }
  void deactivate() {
    std::lock_guard<std::mutex> guard(mutex_);
    data_.active = false;
  }
  void overrun() {
    overruns_.fetch_add(1, std::memory_order_relaxed);
    observe_queue(capacity_.load(std::memory_order_relaxed));
  }
  void missing_batch() { missing_batch_.fetch_add(1, std::memory_order_relaxed); }
  void observe_queue(uint64_t level) {
    // Getter-side sample only. No queue mutex/property access on frame probes.
    auto previous = highwater_.load(std::memory_order_relaxed);
    for (unsigned retry = 0; retry < 4 && level > previous; ++retry)
      if (highwater_.compare_exchange_weak(previous, level, std::memory_order_relaxed)) break;
  }
  void record(LiveMetricStage stage, uint64_t pts, uint64_t now) {
    const unsigned index = static_cast<unsigned>(stage);
    if (index >= LIVE_METRIC_STAGES) return;
    counts_[index].fetch_add(1, std::memory_order_relaxed);
    if (pts == LIVE_METRIC_NO_PTS) {
      unknown_pts_[index].fetch_add(1, std::memory_order_relaxed);
      return;
    }
    std::unique_lock<std::mutex> guard(mutex_, std::try_to_lock);
    if (!guard.owns_lock()) { skipped_.fetch_add(1, std::memory_order_relaxed); return; }
    Entry* entry = find(pts);
    if (stage == LiveMetricStage::queue_sink) {
      if (entry) {
        entry->ambiguous = true;
        ++data_.duplicate_ingress_pts;
        return;
      }
      entry = &entries_[next_];
      next_ = (next_ + 1) % entries_.size();
      if (entry->valid) ++data_.ring_evictions;
      *entry = Entry{};
      entry->pts = pts;
      entry->valid = true;
    } else if (!entry || entry->ambiguous) {
      ++data_.correlation_missing[index];
      return;
    }
    if (entry->present & (1U << index)) {
      // Repeated PTS at a stage cannot be safely assigned to a unique frame.
      ++data_.correlation_missing[index];
      return;
    }
    entry->time[index] = now;
    entry->present |= 1U << index;
    switch (stage) {
      case LiveMetricStage::queue_sink: break;
      case LiveMetricStage::queue_src:
        latency(*entry, 0, 0, 1);
        break;
      case LiveMetricStage::convert_src:
        if (!(entry->present & (1U << 1))) ++data_.correlation_missing[index];
        latency(*entry, 1, 1, 2);
        break;
      case LiveMetricStage::mux_src:
        if (!(entry->present & (1U << 2))) ++data_.correlation_missing[index];
        latency(*entry, 2, 2, 3);
        latency(*entry, 3, 0, 3);
        break;
      case LiveMetricStage::infer_src:
        if (!(entry->present & (1U << 3))) ++data_.correlation_missing[index];
        latency(*entry, 4, 3, 4);
        break;
      case LiveMetricStage::tracker_src:
        if (!(entry->present & (1U << 4))) ++data_.correlation_missing[index];
        latency(*entry, 5, 4, 5);
        break;
      default: break;
    }
    if (index == final_stage_) entry->valid = false;
  }

  LiveMetricSnapshot snapshot() {
    LiveMetricSnapshot result;
    result.stream_id = stream_id_;
    {
      std::unique_lock<std::mutex> guard(mutex_, std::try_to_lock);
      if (guard.owns_lock()) result = data_;
      else {
        snapshot_skipped_.fetch_add(1, std::memory_order_relaxed);
        result.error = "metrics snapshot busy; retry";
      }
    }
    for (size_t i = 0; i < counts_.size(); ++i) {
      result.counts[i] = counts_[i].load(std::memory_order_relaxed);
      result.unknown_pts[i] = unknown_pts_[i].load(std::memory_order_relaxed);
    }
    result.probe_skipped = skipped_.load(std::memory_order_relaxed);
    result.snapshot_skipped = snapshot_skipped_.load(std::memory_order_relaxed);
    result.missing_batch_meta = missing_batch_.load(std::memory_order_relaxed);
    result.queue_overruns = overruns_.load(std::memory_order_relaxed);
    result.queue_highwater = highwater_.load(std::memory_order_relaxed);
    return result;
  }
};
}  // namespace squeakview
