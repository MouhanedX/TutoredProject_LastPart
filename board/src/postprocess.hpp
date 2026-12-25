// Detector postprocessing: integer score threshold -> DFL decoding of the few candidate cells -> NMS.
// Classifier postprocessing: softmax, best class, "unknown" when the confidence is under the threshold.
#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include "dpu.hpp"

struct Box { float x1, y1, x2, y2, score; };

inline std::vector<Box> decode(const Slot& s, int net_h, float conf, float iou, int max_det) {
  std::vector<Box> c;
  const float lg = std::log(conf / (1 - conf));
  for (int g = 0; g < 3; g++) {
    const int stride = 8 << g, H = net_h / stride;
    int jb = -1, js = -1;
    for (size_t j = 0; j < s.out_dims.size(); j++)
      if (s.out_dims[j][1] == H) (s.out_dims[j][3] == 64 ? jb : js) = (int)j;
    if (jb < 0 || js < 0) throw std::runtime_error("unexpected detector outputs");
    const int W = s.out_dims[js][2];
    const int8_t *score = s.output[js], *box = s.output[jb];
    const float ks = std::ldexp(1.f, -s.out_fp[js]), kb = std::ldexp(1.f, -s.out_fp[jb]);
    const int thr = (int)std::ceil(lg / ks);
    for (int i = 0; i < H * W; i++) {
      if (score[i] < thr) continue;
      float d[4];
      for (int e = 0; e < 4; e++) {
        const int8_t* b = box + i * 64 + e * 16;
        const int8_t m = *std::max_element(b, b + 16);
        float sum = 0, acc = 0;
        for (int k = 0; k < 16; k++) { float p = std::exp((b[k] - m) * kb); sum += p; acc += k * p; }
        d[e] = acc / sum * stride;
      }
      const float cx = (i % W + .5f) * stride, cy = (i / W + .5f) * stride;
      c.push_back({cx - d[0], cy - d[1], cx + d[2], cy + d[3], 1 / (1 + std::exp(-score[i] * ks))});
    }
  }
  std::stable_sort(c.begin(), c.end(), [](const Box& a, const Box& b) { return a.score > b.score; });
  std::vector<Box> keep;
  for (auto& a : c) {
    bool ok = true;
    for (auto& b : keep) {
      const float w = std::min(a.x2, b.x2) - std::max(a.x1, b.x1), h = std::min(a.y2, b.y2) - std::max(a.y1, b.y1);
      if (w <= 0 || h <= 0) continue;
      const float in = w * h, un = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - in;
      if (in > iou * un) { ok = false; break; }
    }
    if (ok) keep.push_back(a);
    if ((int)keep.size() >= max_det) break;
  }
  return keep;
}

struct ClassResult { int32_t cls; float conf; int32_t known; };

inline ClassResult classify(const Slot& s, float threshold) {
  const int n = (int)s.out_bytes[0];
  const int8_t* o = s.output[0];
  const int best = (int)(std::max_element(o, o + n) - o);
  const float k = std::ldexp(1.f, -s.out_fp[0]);
  float sum = 0;
  for (int i = 0; i < n; i++) sum += std::exp((o[i] - o[best]) * k);
  const float p = 1 / sum;
  return {best, p, p >= threshold};
}
