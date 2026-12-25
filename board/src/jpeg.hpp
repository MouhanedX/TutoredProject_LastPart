// JPEG decoding to planar YUV 4:2:0, for the pictures sent by the PC (see stream.hpp) or given by the board's camera
// (camrun.hpp), and encoding of YUV 4:2:0 for the pictures the page shows (camrun.hpp).
//   jpg::Decoder  decodes one JPEG with libjpeg(-turbo) as raw YUV planes (no colour conversion, no upsampling: the
//                 cheapest way to decode), then makes the chroma 4:2:0, the layout preprocess.hpp reads.
//   jpg::Encoder  the reverse: raw YUV 4:2:0 planes in, a JPEG out (no colour conversion either).
// Colours: JPEG is full-range BT.601 (JFIF), unlike H.264 video: see pre::use_jpeg_colours().
#pragma once
extern "C" {
#include <jpeglib.h>
#include <libavutil/frame.h>
}
#include <arm_neon.h>

#include <algorithm>
#include <csetjmp>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace jpg {

// One decoder per thread. Each decode returns a new YUV 4:2:0 AVFrame, which the caller frees (av_frame_free).
class Decoder {
 public:
  Decoder() {
    cinfo_.err = jpeg_std_error(&err_.pub);
    err_.pub.error_exit = [](j_common_ptr c) {
      auto* e = reinterpret_cast<Err*>(c->err);
      (*c->err->format_message)(c, e->msg);
      longjmp(e->jump, 1);
    };
    err_.pub.emit_message = [](j_common_ptr, int) {};  // corrupt-data warnings: the picture is still used
    jpeg_create_decompress(&cinfo_);
  }
  ~Decoder() { jpeg_destroy_decompress(&cinfo_); }
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  // Throws on undecodable data. The result's data/linesize hold Y (W x H) and U, V ((W+1)/2 x (H+1)/2).
  AVFrame* decode(const uint8_t* data, size_t size) {
    if (setjmp(err_.jump)) {
      jpeg_abort_decompress(&cinfo_);
      if (work_) av_frame_free(&work_);
      throw std::runtime_error(std::string("jpeg: ") + err_.msg);
    }
    jpeg_mem_src(&cinfo_, data, (unsigned long)size);
    jpeg_read_header(&cinfo_, TRUE);
    if (cinfo_.num_components != 3) {
      jpeg_abort_decompress(&cinfo_);
      throw std::runtime_error("jpeg: not a colour picture");
    }
    const int hs = cinfo_.comp_info[0].h_samp_factor, vs = cinfo_.comp_info[0].v_samp_factor;
    if (hs != 2 || (vs != 1 && vs != 2) || cinfo_.comp_info[1].h_samp_factor != 1 || cinfo_.comp_info[1].v_samp_factor != 1 ||
        cinfo_.comp_info[2].h_samp_factor != 1 || cinfo_.comp_info[2].v_samp_factor != 1) {
      jpeg_abort_decompress(&cinfo_);
      throw std::runtime_error("jpeg: chroma layout not 4:2:2 or 4:2:0");
    }
    cinfo_.raw_data_out = TRUE;
    cinfo_.do_fancy_upsampling = FALSE;
    cinfo_.dct_method = JDCT_IFAST;
    jpeg_start_decompress(&cinfo_);
    const int W = int(cinfo_.output_width), H = int(cinfo_.output_height), rows = DCTSIZE * vs;  // luma rows per iMCU
    const int cw = (W + 1) / 2, ch = (H + 1) / 2;
    // 4:2:0 goes straight into the result; 4:2:2 goes to scratch planes padded to whole iMCU rows, then its chroma is halved.
    const int Hp = (H + rows - 1) / rows * rows, Wp = (W + 15) / 16 * 16, Cp = Wp / 2;
    if (vs == 2) {  // 4:2:0 (the PC's JPEGs): decoded straight into the result, padded to whole iMCU rows: no copy
      AVFrame* f;
      try {
        f = alloc(W, Hp);
      } catch (...) {
        jpeg_abort_decompress(&cinfo_);
        throw;
      }
      if (f->linesize[0] >= Wp && f->linesize[1] >= Cp && f->linesize[2] >= Cp) {
        work_ = f;  // freed by the error handler if libjpeg fails
        ry_.resize(rows);
        ru_.resize(DCTSIZE);
        rv_.resize(DCTSIZE);
        JSAMPARRAY planes[3] = {ry_.data(), ru_.data(), rv_.data()};
        for (int y = 0; y < Hp; y += rows) {
          for (int k = 0; k < rows; k++) ry_[k] = f->data[0] + size_t(y + k) * f->linesize[0];
          for (int k = 0; k < DCTSIZE; k++) {
            ru_[k] = f->data[1] + size_t(y / 2 + k) * f->linesize[1];
            rv_[k] = f->data[2] + size_t(y / 2 + k) * f->linesize[2];
          }
          jpeg_read_raw_data(&cinfo_, planes, rows);
        }
        jpeg_finish_decompress(&cinfo_);
        work_ = nullptr;
        f->height = H;  // the padding rows stay allocated, unused
        return f;
      }
      av_frame_free(&f);
    }
    sy_.resize(size_t(Wp) * Hp);
    const int crows = vs == 2 ? Hp / 2 : Hp;  // chroma rows decoded
    su_.resize(size_t(Cp) * crows);
    sv_.resize(size_t(Cp) * crows);
    // (no object with a destructor between setjmp and here: a libjpeg error jumps back over this code)
    ry_.resize(rows);
    ru_.resize(DCTSIZE);
    rv_.resize(DCTSIZE);
    JSAMPARRAY planes[3] = {ry_.data(), ru_.data(), rv_.data()};
    for (int y = 0; y < Hp; y += rows) {
      for (int k = 0; k < rows; k++) ry_[k] = &sy_[size_t(y + k) * Wp];
      const int c0 = vs == 2 ? y / 2 : y;
      for (int k = 0; k < DCTSIZE; k++) {
        ru_[k] = &su_[size_t(c0 + k) * Cp];
        rv_[k] = &sv_[size_t(c0 + k) * Cp];
      }
      jpeg_read_raw_data(&cinfo_, planes, rows);
    }
    jpeg_finish_decompress(&cinfo_);
    AVFrame* f = alloc(W, H);
    for (int y = 0; y < H; y++) std::memcpy(f->data[0] + size_t(y) * f->linesize[0], &sy_[size_t(y) * Wp], W);
    for (int y = 0; y < ch; y++) {
      uint8_t* du = f->data[1] + size_t(y) * f->linesize[1];
      uint8_t* dv = f->data[2] + size_t(y) * f->linesize[2];
      if (vs == 2) {
        std::memcpy(du, &su_[size_t(y) * Cp], cw);
        std::memcpy(dv, &sv_[size_t(y) * Cp], cw);
      } else {  // 4:2:2 -> 4:2:0: mean of two chroma rows
        const int a = 2 * y, b = std::min(2 * y + 1, H - 1);
        half_rows(&su_[size_t(a) * Cp], &su_[size_t(b) * Cp], du, cw);
        half_rows(&sv_[size_t(a) * Cp], &sv_[size_t(b) * Cp], dv, cw);
      }
    }
    return f;
  }

 private:
  static void half_rows(const uint8_t* a, const uint8_t* b, uint8_t* o, int n) {
    int x = 0;
    for (; x + 16 <= n; x += 16) vst1q_u8(o + x, vrhaddq_u8(vld1q_u8(a + x), vld1q_u8(b + x)));
    for (; x < n; x++) o[x] = uint8_t((a[x] + b[x] + 1) >> 1);
  }
  static AVFrame* alloc(int W, int H) {
    AVFrame* f = av_frame_alloc();
    if (!f) throw std::runtime_error("jpeg: out of memory");
    f->format = 0;  // AV_PIX_FMT_YUV420P
    f->width = W;
    f->height = H;
    if (av_frame_get_buffer(f, 32) < 0) {
      av_frame_free(&f);
      throw std::runtime_error("jpeg: out of memory");
    }
    return f;
  }
  struct Err {
    jpeg_error_mgr pub;
    jmp_buf jump;
    char msg[JMSG_LENGTH_MAX];
  };
  jpeg_decompress_struct cinfo_{};
  Err err_{};
  std::vector<uint8_t> sy_, su_, sv_;
  std::vector<JSAMPROW> ry_, ru_, rv_;
  AVFrame* work_ = nullptr;  // being decoded into
};

// One encoder per thread.
class Encoder {
 public:
  Encoder() {
    c_.err = jpeg_std_error(&err_.pub);
    err_.pub.error_exit = [](j_common_ptr c) {
      auto* e = reinterpret_cast<Err*>(c->err);
      (*c->err->format_message)(c, e->msg);
      longjmp(e->jump, 1);
    };
    jpeg_create_compress(&c_);
  }
  ~Encoder() { jpeg_destroy_compress(&c_); }
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  // Y: w x h, U and V: (w+1)/2 x (h+1)/2, each with its row stride. w must be a multiple of 16. Throws on error.
  void encode(const uint8_t* Y, int ys, const uint8_t* U, int us, const uint8_t* V, int vs, int w, int h, int quality,
              std::vector<uint8_t>& out) {
    if (w % 16 || w <= 0 || h <= 0) throw std::runtime_error("jpeg: bad picture size for the encoder");
    buf_ = nullptr;  // members, not locals: they survive the error handler's longjmp
    n_ = 0;
    if (setjmp(err_.jump)) {
      jpeg_abort_compress(&c_);
      std::free(buf_);
      buf_ = nullptr;
      throw std::runtime_error(std::string("jpeg: ") + err_.msg);
    }
    jpeg_mem_dest(&c_, &buf_, &n_);
    c_.image_width = JDIMENSION(w);
    c_.image_height = JDIMENSION(h);
    c_.input_components = 3;
    c_.in_color_space = JCS_YCbCr;
    jpeg_set_defaults(&c_);
    jpeg_set_colorspace(&c_, JCS_YCbCr);
    jpeg_set_quality(&c_, quality, TRUE);
    c_.raw_data_in = TRUE;
    c_.dct_method = JDCT_IFAST;
    c_.comp_info[0].h_samp_factor = c_.comp_info[0].v_samp_factor = 2;
    for (int k = 1; k < 3; k++) c_.comp_info[k].h_samp_factor = c_.comp_info[k].v_samp_factor = 1;
    jpeg_start_compress(&c_, TRUE);
    const int ch = (h + 1) / 2;
    JSAMPARRAY planes[3] = {ry_, ru_, rv_};
    for (int y = 0; y < h; y += 16) {  // 16 luma rows per call; past the bottom the last row is repeated
      for (int k = 0; k < 16; k++) ry_[k] = const_cast<uint8_t*>(Y + size_t(std::min(y + k, h - 1)) * ys);
      for (int k = 0; k < 8; k++) {
        const size_t r = size_t(std::min(y / 2 + k, ch - 1));
        ru_[k] = const_cast<uint8_t*>(U + r * us);
        rv_[k] = const_cast<uint8_t*>(V + r * vs);
      }
      jpeg_write_raw_data(&c_, planes, 16);
    }
    jpeg_finish_compress(&c_);
    out.assign(buf_, buf_ + n_);
    std::free(buf_);
    buf_ = nullptr;
  }

 private:
  struct Err {
    jpeg_error_mgr pub;
    jmp_buf jump;
    char msg[JMSG_LENGTH_MAX];
  };
  jpeg_compress_struct c_{};
  Err err_{};
  unsigned char* buf_ = nullptr;
  unsigned long n_ = 0;
  JSAMPROW ry_[16], ru_[8], rv_[8];
};

}  // namespace jpg
