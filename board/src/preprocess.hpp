// Image preprocessing on the board, straight from the decoder's YUV 4:2:0 frame. Same rules as tsr/preprocess.py:
//   detector:   letterbox to 640x384 (scale r = min(640/W, 384/H), linear if r >= 0.5 else area), pad 114, x/255 at fix point
//   classifier: crop of the box (rounded, clipped), 48x48 (area if both sides > 48 else linear), pixel - 128
// The YUV planes are resampled first, then converted to RGB with the PC decoder's own coefficients (fitted: tensors are
// 90-100 % identical to the PC's, all within 1 INT8 step). Fast NEON paths: 1/2 (720p), 1/3 (1080p) and colour.
#pragma once
extern "C" {
#include <libavutil/frame.h>
}
#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace pre {

constexpr int Q = 14;  // resampling weights: Q14 integers that sum to exactly 1 << 14

struct Taps {  // output d = sum_k w[d*n + k] * src[first[d] + k]
  int n = 0;
  std::vector<int> first;
  std::vector<int32_t> w;
};

inline Taps make_taps(int src, int dst, bool linear) {
  Taps t;
  const double s = double(src) / dst;
  std::vector<std::vector<double>> ws(dst);
  for (int d = 0; d < dst; d++) {
    int i0;
    if (linear) {  // OpenCV INTER_LINEAR coordinates
      double x = (d + 0.5) * s - 0.5;
      i0 = int(std::floor(x));
      double a = x - i0;
      if (i0 < 0) { i0 = 0; a = 0; }
      if (i0 >= src - 1) { i0 = src - 1; a = 0; }
      ws[d] = {1 - a, a};
    } else {  // OpenCV INTER_AREA: overlap of [d*s, (d+1)*s)
      double a = d * s, b = std::min<double>(src, a + s);
      i0 = int(std::floor(a));
      for (int i = i0; i < b; i++) ws[d].push_back((std::min<double>(i + 1, b) - std::max<double>(i, a)) / s);
    }
    while (ws[d].size() > 1 && ws[d].back() == 0) ws[d].pop_back();
    if (i0 + int(ws[d].size()) > src) ws[d].resize(src - i0);
    t.first.push_back(i0);
    t.n = std::max<int>(t.n, int(ws[d].size()));
  }
  for (int d = 0; d < dst; d++) {
    int sum = 0;
    for (int k = 0; k < t.n; k++) {
      int v = k < int(ws[d].size()) ? int(std::lround(ws[d][k] * (1 << Q))) : 0;
      if (k == int(ws[d].size()) - 1) v = (1 << Q) - sum;
      sum += v;
      t.w.push_back(v);
    }
  }
  return t;
}

// Colour conversion of the PC's decoder for video files (FFmpeg through OpenCV: BT.601 limited range whatever the file
// says), fitted on decoded frames: channel = (y*Y + u*U + v*V + off) >> 10 on the raw 8-bit samples.
struct Coef { int y, u, v, off; };
inline Coef RGB[3] = {{1192, 5, 1638, -229931}, {1192, -399, -829, 137095}, {1187, 2103, 18, -290538}};
// Camera frames are JPEG: full-range BT.601 (JFIF). R = Y + 1.402 V', G = Y - 0.344136 U' - 0.714136 V', B = Y + 1.772 U'
// (U' = U - 128, V' = V - 128), in the same 1/1024 fixed point with rounding. Call once, before any preprocessing.
inline void use_jpeg_colours() {
  RGB[0] = {1024, 0, 1436, -1436 * 128 + 512};
  RGB[1] = {1024, -352, -731, (352 + 731) * 128 + 512};
  RGB[2] = {1024, 1815, 0, -1815 * 128 + 512};
}
inline int channel(const Coef& k, int y, int u, int v) { return std::min(255, std::max(0, (k.y * y + k.u * u + k.v * v + k.off) >> 10)); }

// ---------------------------------------------------------------- one output row of a resampled plane
// Any ratio: the source rows are combined first (whole rows, so the compiler vectorises it), then the columns once.
template <int N>  // N taps per output; 0: tx.n
inline void columns(const int32_t* r, const Taps& tx, int dw, uint8_t* o) {
  constexpr int SH = 2 * Q - 6;
  const int n = N ? N : tx.n;
  const int32_t* w = tx.w.data();
  for (int x = 0; x < dw; x++, w += n) {
    const int32_t* p = r + tx.first[x];
    int32_t v = 1 << (SH - 1);
    for (int j = 0; j < n; j++) v += w[j] * p[j];
    o[x] = uint8_t(std::min(255, std::max(0, v >> SH)));
  }
}
inline void generic_row(const uint8_t* src, int stride, const Taps& tx, const Taps& ty, int sw, int dw, int y, uint8_t* o,
                        std::vector<int32_t>& acc) {
  acc.assign(size_t(sw) + tx.n, 0);  // tx.n more: taps of weight 0 past the last column
  int32_t* r = acc.data();
  const int32_t* wy = &ty.w[size_t(y) * ty.n];
  for (int k = 0; k < ty.n; k++) {
    if (!wy[k]) continue;
    const uint8_t* s = src + size_t(ty.first[y] + k) * stride;
    const int32_t w = wy[k];
    for (int x = 0; x < sw; x++) r[x] += w * s[x];
  }
  for (int x = 0; x < sw; x++) r[x] >>= 6;
  switch (tx.n) {
    case 1: columns<1>(r, tx, dw, o); break;
    case 2: columns<2>(r, tx, dw, o); break;
    case 3: columns<3>(r, tx, dw, o); break;
    case 4: columns<4>(r, tx, dw, o); break;
    default: columns<0>(r, tx, dw, o);
  }
}

inline void half_row(const uint8_t* r0, const uint8_t* r1, int dw, uint8_t* o) {  // 2x2 average
  int x = 0;
  for (; x + 8 <= dw; x += 8) {
    uint16x8_t s = vaddq_u16(vpaddlq_u8(vld1q_u8(r0 + 2 * x)), vpaddlq_u8(vld1q_u8(r1 + 2 * x)));
    vst1_u8(o + x, vrshrn_n_u16(s, 2));
  }
  for (; x < dw; x++) o[x] = uint8_t((r0[2 * x] + r0[2 * x + 1] + r1[2 * x] + r1[2 * x + 1] + 2) >> 2);
}

inline uint8x8_t div9(uint16x8_t s) {  // round(s / 9) for s <= 2295, exact
  uint32x4_t lo = vmull_n_u16(vget_low_u16(s), 7282), hi = vmull_n_u16(vget_high_u16(s), 7282);
  return vmovn_u16(vcombine_u16(vrshrn_n_u32(lo, 16), vrshrn_n_u32(hi, 16)));
}

inline void third_row(const uint8_t* r0, const uint8_t* r1, const uint8_t* r2, int dw, uint8_t* o) {  // 3x3 average
  int x = 0;
  for (; x + 8 <= dw; x += 8) {
    uint8x8x3_t a = vld3_u8(r0 + 3 * x), b = vld3_u8(r1 + 3 * x), c = vld3_u8(r2 + 3 * x);
    uint16x8_t s = vaddl_u8(a.val[0], a.val[1]);
    s = vaddw_u8(s, a.val[2]); s = vaddw_u8(s, b.val[0]); s = vaddw_u8(s, b.val[1]); s = vaddw_u8(s, b.val[2]);
    s = vaddw_u8(s, c.val[0]); s = vaddw_u8(s, c.val[1]); s = vaddw_u8(s, c.val[2]);
    vst1_u8(o + x, div9(s));
  }
  for (; x < dw; x++) {
    int s = 0;
    for (const uint8_t* r : {r0, r1, r2}) s += r[3 * x] + r[3 * x + 1] + r[3 * x + 2];
    o[x] = uint8_t((s * 7282 + 32768) >> 16);
  }
}

// 2/3 area: rows A (weight 2) and B (weight 1); columns in groups of 3 -> 2 outputs (2*c0 + c1, c1 + 2*c2)
inline void twothirds_row(const uint8_t* A, const uint8_t* B, int dw, uint8_t* o) {
  int x = 0;
  for (; x + 16 <= dw; x += 16) {
    uint8x8x3_t a = vld3_u8(A + 3 * x / 2), b = vld3_u8(B + 3 * x / 2);
    uint16x8_t v0 = vaddw_u8(vshll_n_u8(a.val[0], 1), b.val[0]);
    uint16x8_t v1 = vaddw_u8(vshll_n_u8(a.val[1], 1), b.val[1]);
    uint16x8_t v2 = vaddw_u8(vshll_n_u8(a.val[2], 1), b.val[2]);
    uint8x8x2_t out;
    out.val[0] = div9(vaddq_u16(vshlq_n_u16(v0, 1), v1));
    out.val[1] = div9(vaddq_u16(v1, vshlq_n_u16(v2, 1)));
    vst2_u8(o + x, out);
  }
  for (; x < dw; x++) {
    int g = 3 * (x / 2);
    auto v = [&](int c) { return 2 * A[c] + B[c]; };
    int s = (x % 2 == 0) ? 2 * v(g) + v(g + 1) : v(g + 1) + 2 * v(g + 2);
    o[x] = uint8_t((s * 7282 + 32768) >> 16);
  }
}

// colour + INT8 for fix point 6 (INT8 = (pixel + 2) >> 2, equal to the PC table), 8 pixels per step
inline void colour_row6(const uint8_t* py, const uint8_t* pu, const uint8_t* pv, int n, int8_t* q) {
  int x = 0;
  for (; x + 8 <= n; x += 8) {
    int16x8_t Y = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(py + x)));
    int16x8_t U = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(pu + x)));
    int16x8_t V = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(pv + x)));
    auto half = [](int16x4_t y, int16x4_t u, int16x4_t v, const Coef& k) {
      int32x4_t s = vmlal_n_s16(vmlal_n_s16(vmlal_n_s16(vdupq_n_s32(k.off), y, k.y), u, k.u), v, k.v);
      return vqshrun_n_s32(s, 10);  // negative -> 0
    };
    auto px = [&](const Coef& k) {
      uint16x8_t w = vcombine_u16(half(vget_low_s16(Y), vget_low_s16(U), vget_low_s16(V), k),
                                  half(vget_high_s16(Y), vget_high_s16(U), vget_high_s16(V), k));
      return vrshr_n_u8(vqmovn_u16(w), 2);  // > 255 -> 255, then (p + 2) >> 2
    };
    uint8x8x3_t rgb;
    rgb.val[0] = px(RGB[0]);
    rgb.val[1] = px(RGB[1]);
    rgb.val[2] = px(RGB[2]);
    vst3_u8(reinterpret_cast<uint8_t*>(q + 3 * x), rgb);
  }
  for (; x < n; x++)
    for (int c = 0; c < 3; c++) q[3 * x + c] = int8_t((channel(RGB[c], py[x], pu[x], pv[x]) + 2) >> 2);
}

// ---------------------------------------------------------------- detector input
class Detector {
 public:
  static constexpr int PAD = 114;
  Detector(int W, int H, int dw, int dh, int fix) : W_(W), H_(H), dw_(dw), dh_(dh), fix_(fix) {
    r = std::min(double(dw) / W, double(dh) / H);
    nw_ = int(std::lround(W * r));
    nh_ = int(std::lround(H * r));
    left = (dw - nw_) / 2;
    top = (dh - nh_) / 2;
    const bool lin = r >= 0.5;
    yx_ = make_taps(W, nw_, lin);
    yy_ = make_taps(H, nh_, lin);
    const int cw = (W + 1) / 2, ch = (H + 1) / 2;
    cx_ = make_taps(cw, nw_, cw < nw_);
    cy_ = make_taps(ch, nh_, ch < nh_);
    if (W == 2 * nw_ && H == 2 * nh_) ymode_ = HALF;
    else if (W == 3 * nw_ && H == 3 * nh_) ymode_ = THIRD;
    if (cw == nw_ && ch == nh_) cmode_ = SAME;
    else if (2 * cw == 3 * nw_ && 2 * ch == 3 * nh_) cmode_ = TWOTHIRDS;
    for (int i = 0; i < 256; i++) lut_[i] = int8_t(std::clamp<long>(std::lround(i / 255.0 * (1 << fix)), -128, 127));
  }
  // Tensor rows [y0, y1) of the dh x dw x 3 INT8 tensor t (split the rows over threads if wanted).
  void run(const AVFrame* f, int8_t* t, int y0, int y1) const {
    std::vector<uint8_t> ry(nw_), ru(nw_), rv(nw_);
    std::vector<int32_t> acc;
    const int8_t padv = lut_[PAD];
    const uint8_t *Y = f->data[0], *U = f->data[1], *V = f->data[2];
    const int ls = f->linesize[0], lu = f->linesize[1], lv = f->linesize[2];
    for (int y = y0; y < y1; y++) {
      int8_t* o = t + size_t(y) * dw_ * 3;
      const int sy = y - top;
      if (sy < 0 || sy >= nh_) { std::memset(o, padv, size_t(dw_) * 3); continue; }
      std::memset(o, padv, size_t(left) * 3);
      std::memset(o + size_t(left + nw_) * 3, padv, size_t(dw_ - left - nw_) * 3);
      if (ymode_ == HALF) half_row(Y + size_t(2 * sy) * ls, Y + size_t(2 * sy + 1) * ls, nw_, ry.data());
      else if (ymode_ == THIRD) third_row(Y + size_t(3 * sy) * ls, Y + size_t(3 * sy + 1) * ls, Y + size_t(3 * sy + 2) * ls, nw_, ry.data());
      else generic_row(Y, ls, yx_, yy_, W_, nw_, sy, ry.data(), acc);
      const uint8_t *pu = ru.data(), *pv = rv.data();
      if (cmode_ == SAME) {
        pu = U + size_t(sy) * lu;
        pv = V + size_t(sy) * lv;
      } else if (cmode_ == TWOTHIRDS) {
        const int m = sy / 2, a = sy % 2 ? 3 * m + 2 : 3 * m, b = 3 * m + 1;  // heavy row, light row
        twothirds_row(U + size_t(a) * lu, U + size_t(b) * lu, nw_, ru.data());
        twothirds_row(V + size_t(a) * lv, V + size_t(b) * lv, nw_, rv.data());
      } else {
        generic_row(U, lu, cx_, cy_, (W_ + 1) / 2, nw_, sy, ru.data(), acc);
        generic_row(V, lv, cx_, cy_, (W_ + 1) / 2, nw_, sy, rv.data(), acc);
      }
      int8_t* q = o + size_t(left) * 3;
      if (fix_ == 6) colour_row6(ry.data(), pu, pv, nw_, q);
      else
        for (int x = 0; x < nw_; x++)
          for (int c = 0; c < 3; c++) q[3 * x + c] = lut_[channel(RGB[c], ry[x], pu[x], pv[x])];
    }
  }
  double r = 1;
  int left = 0, top = 0;

 private:
  enum { GENERIC, HALF, THIRD } ymode_ = GENERIC;
  enum { CGENERIC, SAME, TWOTHIRDS } cmode_ = CGENERIC;
  int W_, H_, dw_, dh_, fix_, nw_, nh_;
  Taps yx_, yy_, cx_, cy_;
  int8_t lut_[256];
};

// ---------------------------------------------------------------- classifier input
// One sign crop (box in frame pixels, x1 y1 x2 y2) -> size x size x 3 INT8 (pixel - 128). False if the box is too small.
// Each output sample uses the luma taps; chroma is read at the same full-resolution positions (the PC upsamples chroma
// by repetition before resizing, so this is the same computation).
inline bool crop(const AVFrame* f, int W, int H, const float* box, int size, int8_t* out) {
  int x1 = int(std::lround(box[0])), y1 = int(std::lround(box[1])), x2 = int(std::lround(box[2])), y2 = int(std::lround(box[3]));
  x1 = std::max(0, x1); y1 = std::max(0, y1); x2 = std::min(W, x2); y2 = std::min(H, y2);
  const int cw = x2 - x1, ch = y2 - y1;
  if (cw < 2 || ch < 2) return false;
  const bool lin = std::min(cw, ch) <= size;
  const Taps tx = make_taps(cw, size, lin), ty = make_taps(ch, size, lin);
  const uint8_t* plane[3] = {f->data[0], f->data[1], f->data[2]};
  const int stride[3] = {f->linesize[0], f->linesize[1], f->linesize[2]};
  for (int y = 0; y < size; y++)
    for (int x = 0; x < size; x++) {
      int64_t acc[3] = {0, 0, 0};
      for (int a = 0; a < ty.n; a++) {
        const int wy = ty.w[size_t(y) * ty.n + a];
        if (!wy) continue;
        const int sy = y1 + ty.first[y] + a;
        for (int b = 0; b < tx.n; b++) {
          const int wx = tx.w[size_t(x) * tx.n + b];
          if (!wx) continue;
          const int sx = x1 + tx.first[x] + b;
          const int64_t w = int64_t(wy) * wx;
          acc[0] += w * plane[0][size_t(sy) * stride[0] + sx];
          acc[1] += w * plane[1][size_t(sy / 2) * stride[1] + sx / 2];
          acc[2] += w * plane[2][size_t(sy / 2) * stride[2] + sx / 2];
        }
      }
      int yuv[3];
      for (int c = 0; c < 3; c++) yuv[c] = int((acc[c] + (int64_t(1) << (2 * Q - 1))) >> (2 * Q));
      int8_t* o = out + (size_t(y) * size + x) * 3;
      for (int c = 0; c < 3; c++) o[c] = int8_t(channel(RGB[c], yuv[0], yuv[1], yuv[2]) - 128);
    }
  return true;
}

}  // namespace pre
