// Deterministic camera-free checks for bounded native live timing correlation.
#include "../src/live_metrics.hpp"
#include <cassert>
#include <iostream>
#include <thread>

using squeakview::LiveMetrics;
using Stage = squeakview::LiveMetricStage;

static std::array<bool, squeakview::LIVE_METRIC_STAGES> stages(bool infer = true, bool tracker = true) {
  return {true, true, true, true, infer, tracker};
}

static void complete_frame(LiveMetrics& metrics, uint64_t pts, uint64_t base = 100) {
  metrics.record(Stage::queue_sink, pts, base);
  metrics.record(Stage::queue_src, pts, base + 10);
  metrics.record(Stage::convert_src, pts, base + 40);
  metrics.record(Stage::mux_src, pts, base + 100);
  metrics.record(Stage::infer_src, pts, base + 400);
  metrics.record(Stage::tracker_src, pts, base + 600);
}

int main() {
  {
    LiveMetrics metrics(3);
    metrics.configure(stages(), 32, 2, "");
    complete_frame(metrics, 700);
    auto result = metrics.snapshot();
    assert(result.available && result.active && result.stream_id == 3);
    for (auto count : result.counts) assert(count == 1);
    const uint64_t expected[] = {10, 30, 60, 100, 300, 200};
    for (size_t i = 0; i < 6; ++i) {
      assert(result.latency[i].samples == 1);
      assert(result.latency[i].sum_ns == expected[i]);
      assert(result.latency[i].max_ns == expected[i]);
      assert(result.latency[i].buckets[0] == 1);
    }
    metrics.observe_queue(3);
    metrics.overrun();
    metrics.overrun();
    metrics.observe_queue(2);
    metrics.deactivate();
    result = metrics.snapshot();
    assert(!result.active && result.available);
    assert(result.queue_overruns == 2 && result.queue_highwater == 32);
    assert(result.queue_capacity == 32 && result.queue_leaky == 2);
    assert(result.latency[5].samples == 1);  // Final snapshot retains counters.
    std::cout << result.json() << '\n';
  }
  {
    LiveMetrics metrics;
    metrics.configure(stages(false, false), 32, 2, "");
    for (unsigned i = 0; i < 2; ++i) {
      // Reusing a PTS after the terminal stage is not an ambiguous duplicate.
      metrics.record(Stage::queue_sink, 3, 0);
      metrics.record(Stage::queue_src, 3, 1000000 + i);
      metrics.record(Stage::convert_src, 3, 2000000);
      metrics.record(Stage::mux_src, 3, 3000000);
    }
    auto result = metrics.snapshot();
    assert(result.latency[0].samples == 2);
    assert(result.latency[0].buckets[0] == 1 && result.latency[0].buckets[1] == 1);
    assert(result.latency[4].samples == 0 && result.latency[5].samples == 0);
    assert(result.duplicate_ingress_pts == 0);
  }
  {
    LiveMetrics metrics;
    metrics.configure(stages(), 32, 2, "");
    metrics.record(Stage::queue_sink, squeakview::LIVE_METRIC_NO_PTS, 0);
    metrics.record(Stage::convert_src, 99, 10);
    metrics.missing_batch();
    metrics.record(Stage::queue_sink, 5, 100);
    metrics.record(Stage::queue_sink, 5, 101);
    metrics.record(Stage::queue_src, 5, 102);
    auto result = metrics.snapshot();
    assert(result.unknown_pts[0] == 1 && result.counts[0] == 3);
    assert(result.correlation_missing[2] == 1 && result.correlation_missing[1] == 1);
    assert(result.missing_batch_meta == 1 && result.duplicate_ingress_pts == 1);
    assert(result.latency[0].samples == 0);
  }
  {
    LiveMetrics metrics;
    metrics.configure(stages(), 32, 2, "");
    for (size_t i = 0; i <= squeakview::LIVE_METRIC_RING; ++i)
      metrics.record(Stage::queue_sink, i, i);
    metrics.record(Stage::queue_src, 0, 10000);
    const auto result = metrics.snapshot();
    assert(result.ring_evictions == 1 && result.correlation_missing[1] == 1);
  }
  {
    LiveMetrics metrics;
    metrics.configure(stages(), 32, 2, "");
    metrics.record(Stage::queue_sink, 1, 100);
    metrics.record(Stage::queue_src, 1, 90);
    metrics.record(Stage::convert_src, 1, 110);
    const auto result = metrics.snapshot();
    assert(result.clock_regressions == 1 && result.latency[0].samples == 0);
    assert(result.latency[1].sum_ns == 20);
  }
  {
    LiveMetrics metrics(1);
    metrics.configure({}, 0, 0, "targets unavailable");
    auto result = metrics.snapshot();
    assert(!result.available && result.error == "targets unavailable" && result.stream_id == 1);
  }
  {
    // Contended timing samples may be skipped; native probe counters remain
    // exact, memory stays fixed, and sampling never waits for a producer lock.
    LiveMetrics metrics;
    metrics.configure(stages(), 32, 2, "");
    std::atomic<bool> start{false};
    auto producer = [&](uint64_t offset) {
      while (!start.load()) std::this_thread::yield();
      for (uint64_t i = 0; i < 10000; ++i) metrics.record(Stage::queue_sink, offset + i, i);
    };
    std::thread first(producer, 0), second(producer, 10000);
    start.store(true);
    for (unsigned i = 0; i < 1000; ++i) metrics.snapshot();
    first.join(); second.join();
    const auto result = metrics.snapshot();
    assert(result.counts[0] == 20000);
  }
}
