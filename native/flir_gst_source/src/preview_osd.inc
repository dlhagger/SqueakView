// Native preview wrapper: adjust labels after nvosdbin's own metadata probe,
// immediately before GPU rendering. No frame copies or Python callbacks.
#include "preview_label_layout.hpp"

typedef struct _GstSqueakViewOsd { GstBin parent; } GstSqueakViewOsd;
typedef struct _GstSqueakViewOsdClass { GstBinClass parent; } GstSqueakViewOsdClass;
G_DEFINE_TYPE(GstSqueakViewOsd, gst_squeakview_osd, GST_TYPE_BIN)

static GstPadProbeReturn squeakview_place_labels(GstPad*, GstPadProbeInfo* info, gpointer) {
  auto* buffer = GST_PAD_PROBE_INFO_BUFFER(info);
  auto* batch = buffer ? gst_buffer_get_nvds_batch_meta(buffer) : nullptr;
  if (batch) {
    for (auto* frame_item = batch->frame_meta_list; frame_item; frame_item = frame_item->next) {
      auto* frame = static_cast<NvDsFrameMeta*>(frame_item->data);
      for (auto* item = frame->obj_meta_list; item; item = item->next)
        squeakview::place_preview_label(*static_cast<NvDsObjectMeta*>(item->data));
    }
  }
  return GST_PAD_PROBE_OK;
}

static void gst_squeakview_osd_class_init(GstSqueakViewOsdClass* klass) {
  auto* element = GST_ELEMENT_CLASS(klass);
  gst_element_class_set_static_metadata(element, "SqueakView preview overlay", "Bin/Video",
      "GPU overlay with animal labels outside the bounding box", "SqueakView");
  static GstStaticPadTemplate sink = GST_STATIC_PAD_TEMPLATE("sink", GST_PAD_SINK,
      GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);
  static GstStaticPadTemplate src = GST_STATIC_PAD_TEMPLATE("src", GST_PAD_SRC,
      GST_PAD_ALWAYS, GST_STATIC_CAPS_ANY);
  gst_element_class_add_static_pad_template(element, &sink);
  gst_element_class_add_static_pad_template(element, &src);
}

static void gst_squeakview_osd_init(GstSqueakViewOsd* self) {
  auto* overlay = gst_element_factory_make("nvosdbin", "preview_overlay");
  if (!overlay) {
    GST_ERROR_OBJECT(self, "DeepStream nvosdbin is unavailable");
    return;
  }
  g_object_set(overlay, "font", "Sans", nullptr);
  // DeepStream 9.2 installs its layout probe on this pad during construction.
  auto* renderer = gst_bin_get_by_name(GST_BIN(overlay), "nvosd_bin_nvosd");
  auto* render_pad = renderer ? gst_element_get_static_pad(renderer, "sink") : nullptr;
  if (renderer) gst_object_unref(renderer);
  if (!render_pad) {
    GST_ERROR_OBJECT(self, "DeepStream renderer pad unavailable; preview layout cannot be installed");
    gst_object_unref(overlay);
    return;
  }
  gst_pad_add_probe(render_pad, GST_PAD_PROBE_TYPE_BUFFER, squeakview_place_labels, nullptr, nullptr);
  gst_object_unref(render_pad);
  gst_bin_add(GST_BIN(self), overlay);
  for (const char* name : {"sink", "src"}) {
    auto* target = gst_element_get_static_pad(overlay, name);
    auto* ghost = gst_ghost_pad_new(name, target);
    gst_object_unref(target);
    gst_element_add_pad(GST_ELEMENT(self), ghost);
  }
}
