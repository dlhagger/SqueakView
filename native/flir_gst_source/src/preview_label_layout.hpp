#pragma once

#include <algorithm>
#include <cmath>
#include "nvdsmeta.h"

namespace squeakview {
// GPU OSD includes font ascent/descent and background padding. Reserve a
// conservative two font sizes plus padding, then leave a visible border gap.
inline void place_preview_label(NvDsObjectMeta& object) {
  auto& text = object.text_params;
  if (!text.display_text || !*text.display_text) return;
  const unsigned height = text.font_params.font_size * 2 + 8;
  const unsigned gap = std::max(4U, object.rect_params.border_width + 1);
  const double top = object.rect_params.top;
  if (!std::isfinite(top) || top < height + gap) {
    // There is no room above the animal at the image edge. Hide this preview
    // label rather than cover the animal; detection metadata stays intact.
    text.display_text[0] = '\0';
    return;
  }
  text.x_offset = static_cast<unsigned>(std::max(0.0, double(object.rect_params.left)));
  text.y_offset = static_cast<unsigned>(top - height - gap);
}
}  // namespace squeakview
