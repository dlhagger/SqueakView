// A caps-preserving pass-through element that owns optional native pad probes.
// The probes own shared metrics state, never the element, so teardown cannot
// free callback data while another camera/mux streaming thread still uses it.
#include "live_metrics.hpp"
#include <gst/base/gstbasetransform.h>
#include <new>
#include <memory>
#include <utility>

namespace squeakview_live_metrics_detail {
using LiveMetricPointer = std::shared_ptr<squeakview::LiveMetrics>;
struct LiveMetricProbeData {
  LiveMetricPointer metrics;
  squeakview::LiveMetricStage stage;
  unsigned stream_id;
  bool batched;
};
struct LiveMetricAttachment { GstPad* pad; gulong id; };
struct LiveMetricElementState {
  std::mutex mutex;
  LiveMetricPointer metrics;
  std::array<LiveMetricAttachment, squeakview::LIVE_METRIC_STAGES> probes{};
  size_t probe_count = 0;
  GstElement* queue = nullptr;
  gulong overrun = 0;
  gchar* queue_name = nullptr;
  gchar* convert_name = nullptr;
  unsigned stream_id = 0;
};
struct ObjectUnref {
  template<class T> void operator()(T* object) const { if (object) gst_object_unref(object); }
};
template<class T> using ObjectRef = std::unique_ptr<T, ObjectUnref>;
}
using squeakview_live_metrics_detail::LiveMetricPointer;
using squeakview_live_metrics_detail::LiveMetricProbeData;
using squeakview_live_metrics_detail::LiveMetricAttachment;
using squeakview_live_metrics_detail::LiveMetricElementState;
using squeakview_live_metrics_detail::ObjectRef;

struct GstSqueakViewLiveMetrics { GstBaseTransform parent; LiveMetricElementState* state; };
struct GstSqueakViewLiveMetricsClass { GstBaseTransformClass parent; };
G_DEFINE_TYPE(GstSqueakViewLiveMetrics, gst_squeakview_live_metrics, GST_TYPE_BASE_TRANSFORM)

enum { LIVE_METRICS_PROP_0, LIVE_METRICS_PROP_QUEUE, LIVE_METRICS_PROP_CONVERT,
       LIVE_METRICS_PROP_STREAM, LIVE_METRICS_PROP_JSON };

static GstPadProbeReturn live_metrics_probe(GstPad*, GstPadProbeInfo* info, gpointer user_data) {
  const auto* data = static_cast<LiveMetricProbeData*>(user_data);
  auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  if (!buffer) return GST_PAD_PROBE_OK;
  const auto now = static_cast<uint64_t>(g_get_monotonic_time()) * 1000;
  if (!data->batched) {
    data->metrics->record(data->stage, GST_BUFFER_PTS(buffer), now);
    return GST_PAD_PROBE_OK;
  }
  auto* batch = gst_buffer_get_nvds_batch_meta(buffer);
  if (!batch) { data->metrics->missing_batch(); return GST_PAD_PROBE_OK; }
  for (auto* item = batch->frame_meta_list; item; item = item->next) {
    const auto* frame = static_cast<NvDsFrameMeta*>(item->data);
    if (frame && frame->pad_index == data->stream_id)
      data->metrics->record(data->stage, frame->buf_pts, now);
  }
  return GST_PAD_PROBE_OK;
}
static void live_metrics_probe_destroy(gpointer data) { delete static_cast<LiveMetricProbeData*>(data); }
static void live_metrics_overrun(GstElement*, gpointer data) {
  (*static_cast<LiveMetricPointer*>(data))->overrun();
}
static void live_metrics_signal_destroy(gpointer data, GClosure*) { delete static_cast<LiveMetricPointer*>(data); }

static void live_metrics_detach(GstSqueakViewLiveMetrics* self) {
  auto* state = self->state;
  // Called by the state owner only; getters take their own element reference
  // before releasing the lifecycle mutex and reading sampled queue properties.
  std::array<LiveMetricAttachment, squeakview::LIVE_METRIC_STAGES> probes{};
  size_t probe_count = 0;
  GstElement* queue = nullptr;
  gulong overrun = 0;
  LiveMetricPointer metrics;
  {
    std::lock_guard<std::mutex> guard(state->mutex);
    probes = state->probes;
    probe_count = state->probe_count;
    state->probe_count = 0;
    queue = state->queue;
    state->queue = nullptr;
    overrun = state->overrun;
    state->overrun = 0;
    metrics = state->metrics;
  }
  for (size_t i = 0; i < probe_count; ++i) {
    const auto& probe = probes[i];
    if (probe.id) gst_pad_remove_probe(probe.pad, probe.id);
    gst_object_unref(probe.pad);
  }
  if (queue) {
    if (overrun) g_signal_handler_disconnect(queue, overrun);
    gst_object_unref(queue);
  }
  if (metrics) metrics->deactivate();
}

static bool live_metrics_add_probe(LiveMetricElementState* state, GstElement* element,
                                  const char* pad_name, squeakview::LiveMetricStage stage, bool batched) {
  if (!element) return false;
  auto* pad = gst_element_get_static_pad(element, pad_name);
  if (!pad) return false;
  auto* data = new (std::nothrow) LiveMetricProbeData{state->metrics, stage, state->stream_id, batched};
  if (!data) { gst_object_unref(pad); return false; }
  const auto id = gst_pad_add_probe(pad, GST_PAD_PROBE_TYPE_BUFFER,
                                    live_metrics_probe, data, live_metrics_probe_destroy);
  if (!id) { gst_object_unref(pad); return false; }
  state->probes[state->probe_count++] = {pad, id};
  return true;
}

static void live_metrics_attach(GstSqueakViewLiveMetrics* self) {
  live_metrics_detach(self);
  auto* state = self->state;
  std::lock_guard<std::mutex> guard(state->mutex);
  state->metrics = std::make_shared<squeakview::LiveMetrics>(state->stream_id);
  ObjectRef<GstObject> parent(gst_object_get_parent(GST_OBJECT(self)));
  if (!parent || !GST_IS_BIN(parent.get())) {
    state->metrics->configure({}, 0, 0, "live metrics element has no parent bin");
    return;
  }
  auto* bin = GST_BIN(parent.get());
  ObjectRef<GstElement> queue(state->queue_name ? gst_bin_get_by_name(bin, state->queue_name) : nullptr);
  ObjectRef<GstElement> convert(state->convert_name ? gst_bin_get_by_name(bin, state->convert_name) : nullptr);
  ObjectRef<GstElement> mux(gst_bin_get_by_name(bin, "mux"));
  ObjectRef<GstElement> infer(gst_bin_get_by_name(bin, "infer"));
  ObjectRef<GstElement> tracker(gst_bin_get_by_name(bin, "tracker"));
  std::array<bool, squeakview::LIVE_METRIC_STAGES> stages{};
  guint capacity = 0;
  gint leaky = 0;
  if (queue && g_object_class_find_property(G_OBJECT_GET_CLASS(queue.get()), "max-size-buffers") &&
               g_object_class_find_property(G_OBJECT_GET_CLASS(queue.get()), "leaky")) {
    g_object_get(queue.get(), "max-size-buffers", &capacity, "leaky", &leaky, nullptr);
    stages[0] = live_metrics_add_probe(state, queue.get(), "sink", squeakview::LiveMetricStage::queue_sink, false);
    stages[1] = live_metrics_add_probe(state, queue.get(), "src", squeakview::LiveMetricStage::queue_src, false);
    auto* signal_data = new (std::nothrow) LiveMetricPointer(state->metrics);
    if (signal_data)
      state->overrun = g_signal_connect_data(queue.get(), "overrun", G_CALLBACK(live_metrics_overrun),
          signal_data, live_metrics_signal_destroy, GConnectFlags(0));
    state->queue = queue.release();  // Keep the sibling reference until detach.
  }
  stages[2] = live_metrics_add_probe(state, convert.get(), "src", squeakview::LiveMetricStage::convert_src, false);
  stages[3] = live_metrics_add_probe(state, mux.get(), "src", squeakview::LiveMetricStage::mux_src, true);
  if (infer) stages[4] = live_metrics_add_probe(state, infer.get(), "src", squeakview::LiveMetricStage::infer_src, true);
  if (tracker) stages[5] = live_metrics_add_probe(state, tracker.get(), "src", squeakview::LiveMetricStage::tracker_src, true);
  const bool complete = stages[0] && stages[1] && stages[2] && stages[3];
  state->metrics->configure(stages, capacity, static_cast<unsigned>(std::max(0, leaky)),
      complete ? "" : "one or more queue/converter/mux pad probes unavailable");

}

static void live_metrics_set_property(GObject* object, guint id, const GValue* value, GParamSpec* spec) {
  auto* state = reinterpret_cast<GstSqueakViewLiveMetrics*>(object)->state;
  std::lock_guard<std::mutex> guard(state->mutex);
  switch (id) {
    case LIVE_METRICS_PROP_QUEUE: g_free(state->queue_name); state->queue_name = g_value_dup_string(value); break;
    case LIVE_METRICS_PROP_CONVERT: g_free(state->convert_name); state->convert_name = g_value_dup_string(value); break;
    case LIVE_METRICS_PROP_STREAM: state->stream_id = g_value_get_uint(value); break;
    default: G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, spec); break;
  }
}
static void live_metrics_get_property(GObject* object, guint id, GValue* value, GParamSpec* spec) {
  auto* state = reinterpret_cast<GstSqueakViewLiveMetrics*>(object)->state;
  LiveMetricPointer metrics;
  GstElement* queue = nullptr;
  {
    std::lock_guard<std::mutex> guard(state->mutex);
    switch (id) {
      case LIVE_METRICS_PROP_QUEUE: g_value_set_string(value, state->queue_name); return;
      case LIVE_METRICS_PROP_CONVERT: g_value_set_string(value, state->convert_name); return;
      case LIVE_METRICS_PROP_STREAM: g_value_set_uint(value, state->stream_id); return;
      case LIVE_METRICS_PROP_JSON:
        metrics = state->metrics;
        if (state->queue) queue = GST_ELEMENT(gst_object_ref(state->queue));
        break;
      default: G_OBJECT_WARN_INVALID_PROPERTY_ID(object, id, spec); return;
    }
  }
  try {
    if (queue) {
      guint level = 0;
      g_object_get(queue, "current-level-buffers", &level, nullptr);
      metrics->observe_queue(level);
      gst_object_unref(queue);
      queue = nullptr;
    }
    g_value_take_string(value, g_strdup(metrics->snapshot().json().c_str()));
  } catch (...) {
    if (queue) gst_object_unref(queue);
    g_value_set_string(value, "{\"schema_version\":1,\"available\":false,\"error\":\"metrics snapshot unavailable\"}");
  }
}

static GstStateChangeReturn live_metrics_change_state(GstElement* element, GstStateChange transition) {
  auto* self = reinterpret_cast<GstSqueakViewLiveMetrics*>(element);
  if (transition == GST_STATE_CHANGE_READY_TO_PAUSED) {
    try { live_metrics_attach(self); }
    catch (...) {
      live_metrics_detach(self);
      try {
        std::lock_guard<std::mutex> guard(self->state->mutex);
        self->state->metrics->configure({}, 0, 0, "live metric probe installation failed");
        self->state->metrics->deactivate();
      } catch (...) {}
      // Diagnostics must not prevent the live processing path from starting.
      GST_WARNING_OBJECT(self, "live metric probes could not be installed");
    }
  }
  const auto result = GST_ELEMENT_CLASS(gst_squeakview_live_metrics_parent_class)->change_state(element, transition);
  if (transition == GST_STATE_CHANGE_PAUSED_TO_READY ||
      (transition == GST_STATE_CHANGE_READY_TO_PAUSED && result == GST_STATE_CHANGE_FAILURE))
    live_metrics_detach(self);
  return result;
}
static GstFlowReturn live_metrics_transform_ip(GstBaseTransform*, GstBuffer*) { return GST_FLOW_OK; }
static void live_metrics_finalize(GObject* object) {
  auto* self = reinterpret_cast<GstSqueakViewLiveMetrics*>(object);
  live_metrics_detach(self);
  g_free(self->state->queue_name);
  g_free(self->state->convert_name);
  delete self->state;
  self->state = nullptr;
  G_OBJECT_CLASS(gst_squeakview_live_metrics_parent_class)->finalize(object);
}
static void gst_squeakview_live_metrics_class_init(GstSqueakViewLiveMetricsClass* klass) {
  auto* object = G_OBJECT_CLASS(klass);
  object->set_property = live_metrics_set_property;
  object->get_property = live_metrics_get_property;
  object->finalize = live_metrics_finalize;
  const auto writable = GParamFlags(G_PARAM_READWRITE | G_PARAM_STATIC_STRINGS | GST_PARAM_MUTABLE_READY);
  g_object_class_install_property(object, LIVE_METRICS_PROP_QUEUE,
      g_param_spec_string("queue-name", "Queue name", "Sibling inference input queue", nullptr, writable));
  g_object_class_install_property(object, LIVE_METRICS_PROP_CONVERT,
      g_param_spec_string("convert-name", "Converter name", "Sibling inference converter", nullptr, writable));
  g_object_class_install_property(object, LIVE_METRICS_PROP_STREAM,
      g_param_spec_uint("stream-id", "Stream ID", "Mux sink pad index", 0, G_MAXUINT, 0, writable));
  g_object_class_install_property(object, LIVE_METRICS_PROP_JSON,
      g_param_spec_string("metrics-json", "Metrics JSON", "Bounded cumulative live-stage diagnostics", nullptr,
                          GParamFlags(G_PARAM_READABLE | G_PARAM_STATIC_STRINGS)));
  auto* element = GST_ELEMENT_CLASS(klass);
  element->change_state = live_metrics_change_state;
  gst_element_class_set_static_metadata(element, "SqueakView live path metrics", "Filter/Analyzer/Video",
      "Best-effort bounded native live-stage timing without frame copies", "SqueakView");
  auto* caps = gst_caps_from_string("video/x-raw(ANY)");
  gst_element_class_add_pad_template(element, gst_pad_template_new("sink", GST_PAD_SINK, GST_PAD_ALWAYS, caps));
  gst_element_class_add_pad_template(element, gst_pad_template_new("src", GST_PAD_SRC, GST_PAD_ALWAYS, caps));
  gst_caps_unref(caps);
  auto* transform = GST_BASE_TRANSFORM_CLASS(klass);
  transform->transform_ip = live_metrics_transform_ip;
  transform->passthrough_on_same_caps = TRUE;
}
static void gst_squeakview_live_metrics_init(GstSqueakViewLiveMetrics* self) {
  self->state = new LiveMetricElementState;
  self->state->metrics = std::make_shared<squeakview::LiveMetrics>();
  gst_base_transform_set_in_place(GST_BASE_TRANSFORM(self), TRUE);
  gst_base_transform_set_passthrough(GST_BASE_TRANSFORM(self), TRUE);
}
