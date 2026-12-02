// Include the production translation unit so these camera-free tests exercise
// its actual GstElement event dispatch and create() EOS boundary.
#include "../src/gstflirspinsrc.cpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

struct DrainHarness {
  std::mutex mutex;
  std::condition_variable changed;
  bool reading = false;
  bool release = false;
  bool idle = false;
  unsigned created = 0;
  std::atomic<unsigned> delivered{0};
};

struct DrainTestSrc {
  GstFlirSpinSrc parent;
  DrainHarness* harness;
};
struct DrainTestSrcClass { GstFlirSpinSrcClass parent; };
G_DEFINE_TYPE(DrainTestSrc, drain_test_src, GST_TYPE_FLIR_SPIN_SRC)

static gboolean test_start(GstBaseSrc* base) {
  auto* self = reinterpret_cast<DrainTestSrc*>(base);
  g_atomic_int_set(&self->parent.stopping, FALSE);
  g_atomic_int_set(&self->parent.graceful_eos_requested, FALSE);
  self->parent.acquisition_started = TRUE;
  GstCaps* caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING,
      "GRAY8", "width", G_TYPE_INT, 1, "height", G_TYPE_INT, 1,
      "framerate", GST_TYPE_FRACTION, 30, 1, nullptr);
  gboolean result = gst_base_src_set_caps(base, caps);
  gst_caps_unref(caps);
  return result;
}

static gboolean test_stop(GstBaseSrc* base) {
  auto* self = reinterpret_cast<DrainTestSrc*>(base);
  self->parent.acquisition_started = FALSE;
  return TRUE;
}

static GstFlowReturn test_create(GstPushSrc* push, GstBuffer** buffer) {
  auto* self = reinterpret_cast<DrainTestSrc*>(push);
  auto* h = self->harness;
  // This is the production source's next-read boundary. In particular, there
  // is deliberately no EOS check after the fake blocking camera read succeeds.
  if (g_atomic_int_get(&self->parent.graceful_eos_requested)) return GST_FLOW_EOS;
  const unsigned index = h->created;
  if (index == 1 || h->idle) {
    std::unique_lock<std::mutex> lock(h->mutex);
    h->reading = true;
    h->changed.notify_all();
    const bool released = h->changed.wait_for(lock, std::chrono::seconds(3), [&] { return h->release; });
    if (!released) return GST_FLOW_ERROR;
    // An idle triggered camera times out rather than acquiring another frame.
    if (h->idle && g_atomic_int_get(&self->parent.graceful_eos_requested)) return GST_FLOW_EOS;
  }
  *buffer = gst_buffer_new_allocate(nullptr, 1, nullptr);
  GST_BUFFER_PTS(*buffer) = index * GST_SECOND / 30;
  GST_BUFFER_DURATION(*buffer) = GST_SECOND / 30;
  ++h->created;
  return GST_FLOW_OK;
}

static void test_finalize(GObject* object) {
  auto* self = reinterpret_cast<DrainTestSrc*>(object);
  delete self->harness;
  G_OBJECT_CLASS(drain_test_src_parent_class)->finalize(object);
}

static void drain_test_src_class_init(DrainTestSrcClass* klass) {
  // Inherit the actual production send_event, unlock and unlock_stop handlers.
  // A test-only baseline switch restores GstBaseSrc's old external EOS behavior
  // to demonstrate the same final-buffer loss with the identical blocked read.
  if (g_getenv("SQUEAKVIEW_TEST_BASESRC_EOS")) {
    GST_ELEMENT_CLASS(klass)->send_event =
        GST_ELEMENT_CLASS(gst_flir_spin_src_parent_class)->send_event;
  }
  auto* base = GST_BASE_SRC_CLASS(klass);
  base->start = test_start;
  base->stop = test_stop;
  GST_PUSH_SRC_CLASS(klass)->create = test_create;
  G_OBJECT_CLASS(klass)->finalize = test_finalize;
}
static void drain_test_src_init(DrainTestSrc* self) { self->harness = new DrainHarness; }

static void handoff(GstElement*, GstBuffer*, GstPad*, gpointer user) {
  ++static_cast<DrainHarness*>(user)->delivered;
}

static void assert_pipeline_drains(unsigned sources, bool idle, bool property_stop = false) {
  GstElement* pipeline = gst_pipeline_new(nullptr);
  std::vector<DrainTestSrc*> cameras;
  for (unsigned index = 0; index < sources; ++index) {
    auto* src = reinterpret_cast<DrainTestSrc*>(g_object_new(drain_test_src_get_type(), nullptr));
    src->harness->idle = idle;
    cameras.push_back(src);
    GstElement* queue = gst_element_factory_make("queue", nullptr);
    GstElement* sink = gst_element_factory_make("fakesink", nullptr);
    g_object_set(sink, "sync", FALSE, "async", FALSE, "signal-handoffs", TRUE, nullptr);
    g_signal_connect(sink, "handoff", G_CALLBACK(handoff), src->harness);
    gst_bin_add_many(GST_BIN(pipeline), GST_ELEMENT(src), queue, sink, nullptr);
    g_assert_true(gst_element_link_many(GST_ELEMENT(src), queue, sink, nullptr));
  }
  g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_PLAYING), !=, GST_STATE_CHANGE_FAILURE);
  for (auto* src : cameras) {
    auto* h = src->harness;
    std::unique_lock<std::mutex> lock(h->mutex);
    g_assert_true(h->changed.wait_for(lock, std::chrono::seconds(3), [&] { return h->reading; }));
  }
  // A real camera read completes independently of send_event(). GstBaseSrc's
  // default EOS handler may wait for the streaming thread, so release our fake
  // read from another thread once the EOS handler has requested either drain
  // (fixed path) or unlock/flush (old path).
  std::thread complete_camera_read([&] {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    for (auto* src : cameras) {
      while (!g_atomic_int_get(&src->parent.graceful_eos_requested) &&
             !g_atomic_int_get(&src->parent.stopping) &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
      }
      auto* h = src->harness;
      std::lock_guard<std::mutex> lock(h->mutex);
      h->release = true;
      h->changed.notify_all();
    }
  });
  if (property_stop) {
    // This must return even while a source is blocked in its current read.
    // Repeat and attempt cancellation: neither may discard the current frame.
    for (auto* src : cameras) {
      g_object_set(src, "graceful-eos", TRUE, nullptr);
      g_object_set(src, "graceful-eos", TRUE, nullptr);
      g_object_set(src, "graceful-eos", FALSE, nullptr);
      gboolean requested = FALSE;
      g_object_get(src, "graceful-eos", &requested, nullptr);
      g_assert_true(requested);
    }
  } else {
    g_assert_true(gst_element_send_event(pipeline, gst_event_new_eos()));
    if (!g_getenv("SQUEAKVIEW_TEST_BASESRC_EOS")) {
      g_assert_true(gst_element_send_event(pipeline, gst_event_new_eos()));
    }
  }
  for (auto* src : cameras) {
    if (!g_getenv("SQUEAKVIEW_TEST_BASESRC_EOS")) {
      g_assert_true(g_atomic_int_get(&src->parent.graceful_eos_requested));
      g_assert_false(g_atomic_int_get(&src->parent.stopping));
    }
  }
  complete_camera_read.join();
  GstBus* bus = gst_element_get_bus(pipeline);
  GstMessage* message = gst_bus_timed_pop_filtered(bus, 5 * GST_SECOND,
      static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  g_assert_nonnull(message);
  g_assert_cmpint(GST_MESSAGE_TYPE(message), ==, GST_MESSAGE_EOS);
  for (auto* src : cameras) {
    const unsigned expected = idle ? 0 : 2;
    g_assert_cmpuint(src->harness->created, ==, expected);
    g_assert_cmpuint(src->harness->delivered.load(), ==, expected);
  }
  gst_message_unref(message);
  gst_object_unref(bus);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
}

static void production_eos_boundary() {
  auto* src = GST_FLIR_SPIN_SRC(g_object_new(GST_TYPE_FLIR_SPIN_SRC, nullptr));
  GstBuffer* buffer = nullptr;
  // No camera acquisition is started: this directly exercises the production
  // event virtual and create boundary without touching a device or opening files.
  g_assert_true(gst_element_send_event(GST_ELEMENT(src), gst_event_new_eos()));
  g_assert_true(g_atomic_int_get(&src->graceful_eos_requested));
  g_assert_false(g_atomic_int_get(&src->stopping));
  g_assert_cmpint(gst_flir_spin_src_create(GST_PUSH_SRC(src), &buffer), ==, GST_FLOW_EOS);
  g_assert_null(buffer);
  g_assert_cmpuint(src->frame_count, ==, 0);
  gst_object_unref(src);
}

static void native_timestamp_contract() {
  g_assert_false(native_timestamp_is_valid(std::nullopt, 0, 0));
  g_assert_true(native_timestamp_is_valid(0, 0, 0));
  g_assert_true(native_timestamp_is_valid(101, 1, 100));
  g_assert_false(native_timestamp_is_valid(100, 1, 100));
  g_assert_false(native_timestamp_is_valid(99, 1, 100));
  auto* src = GST_FLIR_SPIN_SRC(g_object_new(GST_TYPE_FLIR_SPIN_SRC, nullptr));
  gboolean available = FALSE;
  g_object_get(src, "native-timing-validation", &available, nullptr);
  g_assert_true(available);
  gst_object_unref(src);
}

static void compact_capture_health_contract() {
  auto* src = GST_FLIR_SPIN_SRC(g_object_new(GST_TYPE_FLIR_SPIN_SRC, nullptr));
  gchar* directory = g_dir_make_tmp("squeakview-health-XXXXXX", nullptr);
  g_assert_nonnull(directory);
  gchar* path = g_build_filename(directory, "capture_health_cam0.json", nullptr);
  g_object_set(src, "capture-health-path", path, nullptr);
  src->health_active = TRUE;
  src->frame_manifest = std::tmpfile();
  g_assert_nonnull(src->frame_manifest);
  std::fputs("canonical frame row\n", src->frame_manifest);
  g_assert_true(write_capture_health(src, false));
  gchar* data = nullptr;
  gsize length = 0;
  g_assert_true(g_file_get_contents(path, &data, &length, nullptr));
  g_assert_nonnull(std::strstr(data, "\"state\":\"recording\""));
  g_assert_nonnull(std::strstr(data, "\"source_frames\":0"));
  g_free(data);
  // A whole day's count still occupies one bounded object, not a ledger.
  src->frame_count = 2592000;
  src->total_crc_failures = 1;
  src->total_missing_frames = 2;
  close_camera(src);
  g_assert_true(g_file_get_contents(path, &data, &length, nullptr));
  g_assert_cmpuint(length, <, 1024);
  g_assert_nonnull(std::strstr(data, "\"state\":\"closed\""));
  g_assert_nonnull(std::strstr(data, "\"source_frames\":2592000"));
  g_assert_nonnull(std::strstr(data, "\"total_crc_failures\":1"));
  g_assert_nonnull(std::strstr(data, "\"native_timing_validated\":true"));
  g_assert_nonnull(std::strstr(data, "\"gap_mapping_validated\":true"));
  g_assert_nonnull(std::strstr(data, "\"total_missing_frames\":2"));
  g_assert_null(std::strstr(data, "camera_timestamp_ns"));
  g_free(data);
  // Failed checkpoint publication is reported; no partial file is published.
  g_object_set(src, "capture-health-path", "/nonexistent-squeakview-health/health.json", nullptr);
  src->health_active = TRUE;
  g_assert_false(write_capture_health(src, false));
  src->health_active = FALSE;
  gst_object_unref(src);
  std::remove(path);
  std::remove(directory);
  g_free(path);
  g_free(directory);
}

struct LiveQueueHarness {
  std::atomic<unsigned> emitted{0}, delivered{0};
  std::atomic<bool> blocked{false}, release{false}, eos_at_queue{false};
};

static void live_source_queue_gap() {
  gchar* path = nullptr;
  int fd = g_file_open_tmp("squeakview-live-queue-XXXXXX", &path, nullptr);
  g_assert_cmpint(fd, >=, 0);
  squeakview::initialize_live_mailbox(fd, 16);
  close(fd);
  squeakview::LiveMailbox publisher(path);
  auto* pipeline = gst_pipeline_new(nullptr);
  auto* source = GST_ELEMENT(g_object_new(gst_squeak_live_src_get_type(),
      "mailbox-path", path, "width", 4U, "height", 4U, nullptr));
  auto* queue = gst_element_factory_make("queue", nullptr);
  auto* sink = gst_element_factory_make("fakesink", nullptr);
  g_object_set(queue, "max-size-buffers", 1U, "max-size-bytes", 0U,
      "max-size-time", static_cast<guint64>(0), "leaky", 2, nullptr);
  g_object_set(sink, "sync", FALSE, "async", FALSE, "signal-handoffs", TRUE, nullptr);
  LiveQueueHarness harness;
  auto* source_pad = gst_element_get_static_pad(source, "src");
  gst_pad_add_probe(source_pad, GST_PAD_PROBE_TYPE_BUFFER,
      +[](GstPad*, GstPadProbeInfo*, gpointer value) -> GstPadProbeReturn {
        ++static_cast<LiveQueueHarness*>(value)->emitted; return GST_PAD_PROBE_OK;
      }, &harness, nullptr);
  gst_object_unref(source_pad);
  auto* queue_pad = gst_element_get_static_pad(queue, "sink");
  gst_pad_add_probe(queue_pad, GST_PAD_PROBE_TYPE_EVENT_DOWNSTREAM,
      +[](GstPad*, GstPadProbeInfo* info, gpointer value) -> GstPadProbeReturn {
        if (GST_EVENT_TYPE(GST_PAD_PROBE_INFO_EVENT(info)) == GST_EVENT_EOS)
          static_cast<LiveQueueHarness*>(value)->eos_at_queue = true;
        return GST_PAD_PROBE_OK;
      }, &harness, nullptr);
  gst_object_unref(queue_pad);
  g_signal_connect(sink, "handoff", G_CALLBACK(+[](GstElement*, GstBuffer* buffer, GstPad*, gpointer value) {
    auto* h = static_cast<LiveQueueHarness*>(value);
    const unsigned delivered = ++h->delivered;
    const auto* meta = gst_buffer_get_nvds_meta(buffer);
    g_assert_nonnull(meta);
    const auto* json = static_cast<const char*>(meta->meta_data);
    if (delivered == 1) {
      g_assert_nonnull(g_strstr_len(json, -1, "\"live_read_sequence\":1"));
      h->blocked = true;
      const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (!h->release && std::chrono::steady_clock::now() < deadline) g_usleep(1000);
      g_assert_true(h->release.load());
    } else {
      // All four frames were read, but the one-frame queue retained only #4.
      // Publication and reader deltas agree: the gap is downstream of reading.
      g_assert_cmpuint(delivered, ==, 2);
      g_assert_nonnull(g_strstr_len(json, -1, "\"source_sequence_index\":3"));
      g_assert_nonnull(g_strstr_len(json, -1, "\"live_publication_sequence\":4"));
      g_assert_nonnull(g_strstr_len(json, -1, "\"live_read_sequence\":4"));
    }
  }), &harness);
  gst_bin_add_many(GST_BIN(pipeline), source, queue, sink, nullptr);
  g_assert_true(gst_element_link_many(source, queue, sink, nullptr));
  g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_PLAYING), !=, GST_STATE_CHANGE_FAILURE);
  uint8_t pixels[16]{};
  for (unsigned i = 0; i < 4; ++i) {
    g_assert_true(publisher.publish(pixels, 16,
        "{\"source_sequence_index\":" + std::to_string(i) + "}", 4, 4, i * 33333333ULL, 33333333));
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while ((harness.emitted < i + 1 || (i == 0 && !harness.blocked)) &&
           std::chrono::steady_clock::now() < deadline) g_usleep(1000);
    g_assert_cmpuint(harness.emitted.load(), ==, i + 1);
    if (i == 0) g_assert_true(harness.blocked.load());
  }
  g_object_set(source, "graceful-eos", TRUE, nullptr);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!harness.eos_at_queue && std::chrono::steady_clock::now() < deadline) g_usleep(1000);
  g_assert_true(harness.eos_at_queue.load());
  harness.release = true;
  auto* bus = gst_element_get_bus(pipeline);
  auto* message = gst_bus_timed_pop_filtered(bus, 3 * GST_SECOND,
      static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
  g_assert_nonnull(message);
  g_assert_cmpint(GST_MESSAGE_TYPE(message), ==, GST_MESSAGE_EOS);
  g_assert_cmpuint(harness.delivered.load(), ==, 2);
  gst_message_unref(message);
  gst_object_unref(bus);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  unlink(path);
  g_free(path);
}

static void live_source_timing_and_eos() {
  gchar* path = nullptr;
  int fd = g_file_open_tmp("squeakview-live-source-XXXXXX", &path, nullptr);
  g_assert_cmpint(fd, >=, 0);
  squeakview::initialize_live_mailbox(fd, 16);
  close(fd);
  squeakview::LiveMailbox publisher(path);
  uint8_t pixels[16]{};
  g_assert_true(publisher.publish(pixels, 16, "{\"source_sequence_index\":42}",
                                4, 4, 123456789, 33333333));
  auto* pipeline = gst_pipeline_new(nullptr);
  auto* source = GST_ELEMENT(g_object_new(gst_squeak_live_src_get_type(),
      "mailbox-path", path, "width", 4U, "height", 4U, nullptr));
  auto* sink = gst_element_factory_make("fakesink", nullptr);
  g_object_set(sink, "sync", FALSE, "async", FALSE, "signal-handoffs", TRUE, nullptr);
  std::atomic<unsigned> delivered{0};
  g_signal_connect(sink, "handoff", G_CALLBACK(+[](GstElement*, GstBuffer* buffer, GstPad* pad, gpointer value) {
    // Check negotiated caps at buffer delivery, after BaseSrc negotiation.
    // Setting caps in start() alone can later be replaced by template minima.
    auto* caps = gst_pad_get_current_caps(pad);
    g_assert_nonnull(caps);
    const auto* structure = gst_caps_get_structure(caps, 0);
    gint width = 0;
    gint height = 0;
    gint fps_n = 0;
    gint fps_d = 0;
    g_assert_true(gst_structure_get_int(structure, "width", &width));
    g_assert_true(gst_structure_get_int(structure, "height", &height));
    g_assert_true(gst_structure_get_fraction(structure, "framerate", &fps_n, &fps_d));
    g_assert_cmpint(width, ==, 4);
    g_assert_cmpint(height, ==, 4);
    g_assert_cmpint(fps_n, ==, 30);
    g_assert_cmpint(fps_d, ==, 1);
    gst_caps_unref(caps);
    g_assert_cmpuint(GST_BUFFER_PTS(buffer), ==, 123456789);
    g_assert_cmpuint(GST_BUFFER_DURATION(buffer), ==, 33333333);
    const auto* meta = gst_buffer_get_nvds_meta(buffer);
    g_assert_nonnull(meta);
    const auto* json = static_cast<const char*>(meta->meta_data);
    g_assert_nonnull(json);
    g_assert_nonnull(g_strstr_len(json, -1, "\"source_sequence_index\":42"));
    g_assert_nonnull(g_strstr_len(json, -1, "\"live_publication_sequence\":1"));
    g_assert_nonnull(g_strstr_len(json, -1, "\"live_read_sequence\":1"));
    g_assert_nonnull(g_strstr_len(json, -1, "\"live_read_monotonic_ns\":"));
    ++*static_cast<std::atomic<unsigned>*>(value);
  }), &delivered);
  gst_bin_add_many(GST_BIN(pipeline), source, sink, nullptr);
  g_assert_true(gst_element_link(source, sink));
  g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_PLAYING), !=, GST_STATE_CHANGE_FAILURE);
  auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (!delivered && std::chrono::steady_clock::now() < deadline) g_usleep(1000);
  g_assert_cmpuint(delivered.load(), ==, 1);
  g_object_set(source, "graceful-eos", TRUE, nullptr);
  auto* bus = gst_element_get_bus(pipeline);
  auto* message = gst_bus_timed_pop_filtered(bus, 3 * GST_SECOND,
      static_cast<GstMessageType>(GST_MESSAGE_ERROR | GST_MESSAGE_EOS));
  g_assert_nonnull(message);
  g_assert_cmpint(GST_MESSAGE_TYPE(message), ==, GST_MESSAGE_EOS);
  gst_message_unref(message);
  gst_object_unref(bus);
  gst_element_set_state(pipeline, GST_STATE_NULL);
  gst_object_unref(pipeline);
  unlink(path);
  g_free(path);
}

static void pipeline_null_state_contract() {
  for (GType type : {GST_TYPE_FLIR_SPIN_SRC, gst_squeak_live_src_get_type()}) {
    GstElement* pipeline = gst_pipeline_new(nullptr);
    GstElement* source = GST_ELEMENT(g_object_new(type, nullptr));
    gboolean confirmed = TRUE;
    // An orphaned source cannot prove anything about pipeline closure.
    g_object_get(source, "pipeline-null", &confirmed, nullptr);
    g_assert_false(confirmed);
    gst_bin_add(GST_BIN(pipeline), source);
    g_object_get(source, "pipeline-null", &confirmed, nullptr);
    g_assert_true(confirmed);
    // READY does not acquire a camera or open a mailbox.
    g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_READY), ==, GST_STATE_CHANGE_SUCCESS);
    g_object_get(source, "pipeline-null", &confirmed, nullptr);
    g_assert_false(confirmed);
    g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_NULL), ==, GST_STATE_CHANGE_SUCCESS);
    g_object_get(source, "pipeline-null", &confirmed, nullptr);
    g_assert_true(confirmed);
    gst_object_unref(pipeline);
  }
}


static GstElement* metrics_test_pipeline(const char* description) {
  static gsize registered = 0;
  if (g_once_init_enter(&registered)) {
    g_assert_true(gst_element_register(nullptr, "squeakviewlivemetrics_test", GST_RANK_NONE,
                                       gst_squeakview_live_metrics_get_type()));
    g_once_init_leave(&registered, 1);
  }
  GError* error = nullptr;
  auto* pipeline = gst_parse_launch(description, &error);
  g_assert_no_error(error);
  g_assert_nonnull(pipeline);
  return pipeline;
}

static void metrics_test_run_to_null(GstElement* pipeline) {
  auto* bus = gst_element_get_bus(pipeline);
  g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_PLAYING), !=, GST_STATE_CHANGE_FAILURE);
  auto* message = gst_bus_timed_pop_filtered(bus, 5 * GST_SECOND,
      static_cast<GstMessageType>(GST_MESSAGE_EOS | GST_MESSAGE_ERROR));
  g_assert_nonnull(message);
  if (GST_MESSAGE_TYPE(message) == GST_MESSAGE_ERROR) {
    GError* error = nullptr;
    gchar* debug = nullptr;
    gst_message_parse_error(message, &error, &debug);
    g_test_message("Metrics pipeline error: %s (%s)", error->message, debug ? debug : "");
    g_clear_error(&error);
    g_free(debug);
  }
  g_assert_cmpint(GST_MESSAGE_TYPE(message), ==, GST_MESSAGE_EOS);
  gst_message_unref(message);
  gst_object_unref(bus);
  g_assert_cmpint(gst_element_set_state(pipeline, GST_STATE_NULL), !=, GST_STATE_CHANGE_FAILURE);
  GstState current = GST_STATE_VOID_PENDING;
  g_assert_cmpint(gst_element_get_state(pipeline, &current, nullptr, GST_SECOND), !=, GST_STATE_CHANGE_FAILURE);
  g_assert_cmpint(current, ==, GST_STATE_NULL);
}

static void live_metrics_native_lifecycle() {
  auto* pipeline = metrics_test_pipeline(
      "videotestsrc num-buffers=3 pattern=black ! "
      "video/x-raw,format=GRAY8,width=32,height=32,framerate=30/1 ! "
      "queue name=infer_queue0 max-size-buffers=32 max-size-time=0 max-size-bytes=0 leaky=2 ! "
      "identity name=infer_convert0 ! "
      "squeakviewlivemetrics_test name=live_metrics0 queue-name=infer_queue0 convert-name=infer_convert0 ! "
      "identity name=mux ! fakesink sync=false async=false");
  auto* element = gst_bin_get_by_name(GST_BIN(pipeline), "live_metrics0");
  auto* metrics = reinterpret_cast<GstSqueakViewLiveMetrics*>(element);
  for (unsigned run = 0; run < 2; ++run) {
    metrics_test_run_to_null(pipeline);
    const auto snapshot = metrics->state->metrics->snapshot();
    g_assert_true(snapshot.available);
    g_assert_false(snapshot.active);
    g_assert_cmpuint(snapshot.counts[0], ==, 3);
    g_assert_cmpuint(snapshot.counts[1], ==, 3);
    g_assert_cmpuint(snapshot.counts[2], ==, 3);
    g_assert_cmpuint(snapshot.counts[3], ==, 0);
    g_assert_cmpuint(snapshot.missing_batch_meta, ==, 3);
    g_assert_cmpuint(snapshot.queue_capacity, ==, 32);
    g_assert_cmpuint(snapshot.queue_leaky, ==, 2);
    g_assert_false(snapshot.stages[4]);
    g_assert_false(snapshot.stages[5]);
    gchar* json = nullptr;
    g_object_get(element, "metrics-json", &json, nullptr);
    g_assert_nonnull(g_strstr_len(json, -1, "\"active\":false"));
    g_assert_nonnull(g_strstr_len(json, -1, "\"queue_sink\":3"));
    g_free(json);
  }
  gst_object_unref(element);
  gst_object_unref(pipeline);
}

static void live_metrics_native_overrun() {
  auto* pipeline = metrics_test_pipeline(
      "videotestsrc num-buffers=30 pattern=black ! "
      "video/x-raw,format=GRAY8,width=32,height=32,framerate=30/1 ! "
      "queue name=infer_queue0 max-size-buffers=2 max-size-time=0 max-size-bytes=0 leaky=2 ! "
      "identity name=infer_convert0 sleep-time=10000 ! "
      "squeakviewlivemetrics_test name=live_metrics0 queue-name=infer_queue0 convert-name=infer_convert0 ! "
      "identity name=mux ! fakesink sync=false async=false");
  auto* element = gst_bin_get_by_name(GST_BIN(pipeline), "live_metrics0");
  metrics_test_run_to_null(pipeline);
  const auto snapshot = reinterpret_cast<GstSqueakViewLiveMetrics*>(element)->state->metrics->snapshot();
  g_assert_true(snapshot.available);
  g_assert_cmpuint(snapshot.counts[0], ==, 30);
  g_assert_cmpuint(snapshot.counts[1], <, 30);
  g_assert_cmpuint(snapshot.counts[2], ==, snapshot.counts[1]);
  g_assert_cmpuint(snapshot.queue_overruns, >, 0);
  g_assert_cmpuint(snapshot.queue_highwater, ==, 2);
  g_assert_cmpuint(snapshot.queue_capacity, ==, 2);
  g_assert_cmpuint(snapshot.queue_leaky, ==, 2);
  g_assert_cmpuint(snapshot.latency[1].samples, >, 0);
  g_assert_cmpuint(snapshot.latency[1].max_ns, >=, GST_MSECOND);
  auto* queue = gst_bin_get_by_name(GST_BIN(pipeline), "infer_queue0");
  guint capacity = 0;
  gint leaky = 0;
  g_object_get(queue, "max-size-buffers", &capacity, "leaky", &leaky, nullptr);
  g_assert_cmpuint(capacity, ==, 2);
  g_assert_cmpint(leaky, ==, 2);
  gst_object_unref(queue);
  gst_object_unref(element);
  gst_object_unref(pipeline);
}

static void live_metrics_native_missing_targets() {
  auto* pipeline = metrics_test_pipeline(
      "videotestsrc num-buffers=3 ! video/x-raw,format=GRAY8,width=32,height=32 ! "
      "squeakviewlivemetrics_test name=live_metrics0 queue-name=absent convert-name=absent ! "
      "fakesink sync=false async=false");
  auto* element = gst_bin_get_by_name(GST_BIN(pipeline), "live_metrics0");
  auto* src = gst_element_get_static_pad(element, "src");
  std::atomic<unsigned> passed{0};
  gst_pad_add_probe(src, GST_PAD_PROBE_TYPE_BUFFER,
      [](GstPad*, GstPadProbeInfo*, gpointer data) -> GstPadProbeReturn {
        static_cast<std::atomic<unsigned>*>(data)->fetch_add(1);
        return GST_PAD_PROBE_OK;
      }, &passed, nullptr);
  metrics_test_run_to_null(pipeline);
  const auto snapshot = reinterpret_cast<GstSqueakViewLiveMetrics*>(element)->state->metrics->snapshot();
  g_assert_false(snapshot.available);
  g_assert_false(snapshot.active);
  g_assert_false(snapshot.error.empty());
  g_assert_cmpuint(passed.load(), ==, 3);
  gst_object_unref(src);
  gst_object_unref(element);
  gst_object_unref(pipeline);
}

int main(int argc, char** argv) {
  gst_init(&argc, &argv);
  g_test_init(&argc, &argv, nullptr);
  g_test_add_func("/preview/label-outside-box", [] {
    NvDsObjectMeta object{};
    char label[] = "mouse T0 0.97";
    object.text_params.display_text = label;
    object.text_params.font_params.font_size = 18;
    object.rect_params.left = 120;
    object.rect_params.top = 160;
    object.rect_params.border_width = 3;
    // Simulate the upstream nvosdbin override before our renderer probe.
    object.text_params.y_offset = 130;
    squeakview::place_preview_label(object);
    g_assert_cmpuint(object.text_params.x_offset, ==, 120);
    g_assert_cmpuint(object.text_params.y_offset, ==, 112);
    g_assert_cmpuint(object.text_params.y_offset + 44, <, object.rect_params.top);
    object.rect_params.top = 10;
    squeakview::place_preview_label(object);
    g_assert_cmpstr(label, ==, "");
    g_assert_cmpfloat(object.rect_params.top, ==, 10);
  });
  g_test_add_func("/live/metrics/native-lifecycle", live_metrics_native_lifecycle);
  g_test_add_func("/live/metrics/native-overrun", live_metrics_native_overrun);
  g_test_add_func("/live/metrics/missing-targets-passthrough", live_metrics_native_missing_targets);
  g_test_add_func("/capture/pipeline-null", pipeline_null_state_contract);
  g_test_add_func("/flir/timing/live-native-validation", native_timestamp_contract);
  g_test_add_func("/flir/health/compact-checkpoint-and-close", compact_capture_health_contract);
  g_test_add_func("/flir/eos/production-boundary", production_eos_boundary);
  g_test_add_func("/live/source/timestamps-and-eos", live_source_timing_and_eos);
  g_test_add_func("/live/source/slow-consumer-gap-attribution", live_source_queue_gap);
  g_test_add_func("/flir/eos/inflight-free-running", [] { assert_pipeline_drains(1, false); });
  g_test_add_func("/flir/eos/inflight-two-cameras", [] { assert_pipeline_drains(2, false); });
  g_test_add_func("/flir/eos/idle-triggered", [] { assert_pipeline_drains(1, true); });
  g_test_add_func("/flir/eos/property-inflight", [] { assert_pipeline_drains(1, false, true); });
  g_test_add_func("/flir/eos/property-two-cameras", [] { assert_pipeline_drains(2, false, true); });
  g_test_add_func("/flir/eos/property-idle-triggered", [] { assert_pipeline_drains(1, true, true); });
  return g_test_run();
}
