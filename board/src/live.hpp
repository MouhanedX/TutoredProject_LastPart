// Live analysis of a video file on the SD card, just ahead of the browser's player. Everything runs on the board:
//   decode (FFmpeg) -> preprocess into the DPU buffer -> detector -> boxes -> crops -> classifier -> look-ahead smoothing
// Every frame is analysed while the board keeps up. Pacing, as in pc/pipeline.py: the analysis waits when it is
// AHEAD_MAX seconds ahead of the player, and skips frames only when it falls behind (see the decoder thread).
// Output: one JSON line per video frame, the format the web page reads:
//   {"t":time,"m":{per-frame measurements},"o":[{"i":track,"c":class or -1,"p":confidence,"b":[x1,y1,x2,y2 as 0..1]}]}
//   and last {"end":true,"error":"...","stopped":false}
#pragma once
#include <atomic>
#include <cstring>
#include <deque>
#include <mutex>
#include <fstream>
#include <functional>
#include <iomanip>
#include <map>
#include <sstream>
#include <thread>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include "dpu.hpp"
#include "gate.hpp"
#include "keeper.hpp"
#include "postprocess.hpp"
#include "power.hpp"
#include "preprocess.hpp"
#include "queue.hpp"
#include "smoother.hpp"
#include "video.hpp"

// Config (conf, iou, unknown, max_det) comes from main.cpp, which includes this file after defining it.

class LiveRun {
 public:
  // seconds decoded ahead of the player; the skip limits add the smoother's look-ahead (results come out that much later)
  static constexpr double AHEAD_MAX = 4.0;
  const double SKIP_HALF = env("TSR_SKIP_HALF", 1.0), SKIP_TWO_THIRDS = env("TSR_SKIP_TWO_THIRDS", 0.5);
  static double env(const char* k, double d) { const char* v = std::getenv(k); return v ? std::atof(v) : d; }

  LiveRun(Model& det, Model& cls, const Config& cfg, const smooth::Params& sp, const std::string& path, double start,
          std::function<bool(const std::string&)> emit)
      : det_(det), cls_(cls), cfg_(cfg), sp_(sp), path_(path), start_(std::max(0.0, start)), pos_(start_), ready_(start_),
        emit_(std::move(emit)) {}

  void set_pos(double t) { pos_ = t; }  // where the player is (seconds of video)
  void stop() { stop_ = true; }  // the decoder stops; frames already in the pipeline drain

  // Runs until the end of the file or stop(); then emits the "end" line.
  void run() {
    std::string error;
    try {
      analyse();
    } catch (const std::exception& e) {
      error = e.what();
    }
    std::ostringstream o;
    o << "{\"end\":true,\"error\":\"" << escape(error) << "\",\"stopped\":" << (stop_ ? "true" : "false") << "}";
    emit_(o.str());
  }

 private:
  struct Frame {
    AVFrame* f = nullptr;
    double t = 0, t0 = 0, ms_decode = 0, ms_pre = 0, ms_dpu = 0, ms_post = 0;
    std::vector<Box> boxes;
    std::vector<int8_t> crops;
    std::vector<char> ok;
  };

  void analyse() {
    VideoFile video(path_);
    W_ = video.width;
    H_ = video.height;
    if (start_ > 0) video.seek(start_);
    const int DH = det_.in_dims[1], DW = det_.in_dims[2], CS = cls_.in_dims[1];
    const pre::Detector prep(W_, H_, DW, DH, det_.in_fp);
    const size_t cb = cls_.slots[0]->in_bytes;
    Queue<int> tokens;  // at most 6 decoded frames alive
    for (int k = 0; k < 6; k++) tokens.push(k);
    Queue<Frame> frame_q, cls_q;
    Queue<Slot*> free_q, det_q, out_q;
    for (auto& s : det_.slots) free_q.push(s.get());
    std::map<Slot*, Frame> in_dpu;
    std::mutex m;
    Gate gate;
    MemoryKeeper keeper;
    smooth::Smoother smoother(sp_);

    std::thread decoder([&] {
      try {
        double t_last = -1, t_prev = -1, credit = 1;
        for (;!stop_;) {
          int tok;
          if (!tokens.pop(tok)) break;
          Frame v;
          for (;;) {  // next frame to analyse
            if (stop_) break;
            if (t_last - pos_ > AHEAD_MAX) {  // far enough ahead of the player: wait
              std::this_thread::sleep_for(std::chrono::milliseconds(20));
              continue;
            }
            // after a seek, decoding starts at the key frame before: frames before the start are only needed as references
            if (t_last < start_ - 0.25) video.discard_nonref(true);
            const double a = now();
            AVFrame* f = video.next(v.t);
            if (!f) break;
            t_last = v.t;
            if (v.t < start_ - 1e-3) { av_frame_free(&f); continue; }  // after a seek: frames before the start time
            // Behind the player: skip frames. Measured at the decoder, not at the results, which come out later
            // (look-ahead smoothing). Below SKIP_HALF s of results ahead, the decoder drops the frames no other
            // frame needs (most B-frames: that saves the decoding too) and at most every second video frame is
            // analysed; below SKIP_TWO_THIRDS, at most every third. Counted with the frame times, so that frames
            // the decoder dropped count as skipped.
            const double ahead = v.t - pos_ - sp_.lookahead_s;
            const int k = v.t <= start_ + 2 ? 1 : ahead < SKIP_TWO_THIRDS ? 3 : ahead < SKIP_HALF ? 2 : 1;
            video.discard_nonref(k > 1);
            const long gap = t_prev < 0 ? 1 : std::max(1L, std::lround((v.t - t_prev) * video.fps));
            t_prev = v.t;
            skipped_ += gap - 1;  // dropped by the decoder
            credit = k == 1 ? 1.0 : std::min(1.0, credit + double(gap) / k);
            if (credit < 1 - 1e-6) {
              skipped_++;
              av_frame_free(&f);
              continue;
            }
            credit -= 1;
            v.f = f;
            v.t0 = a;
            v.ms_decode = (now() - a) * 1e3;
            break;
          }
          if (!v.f) break;
          frame_q.push(std::move(v));
        }
      } catch (const std::exception& e) {
        set_error(e.what());
      }
      frame_q.close();
    });
    std::thread input([&] {
      Frame v;
      while (frame_q.pop(v)) {
        Slot* s;
        if (!free_q.pop(s)) break;
        const double a = now();
        prep.run(v.f, s->input, 0, DH);
        s->flush_input();
        v.ms_pre = (now() - a) * 1e3;
        { std::lock_guard<std::mutex> l(m); in_dpu[s] = std::move(v); }
        det_q.push(s);
      }
      det_q.close();
    });
    std::thread dpu([&] {
      Slot* s;
      while (det_q.pop(s)) {
        gate.wait();
        const double a = now();
        s->run();
        { std::lock_guard<std::mutex> l(m); in_dpu[s].ms_dpu = (now() - a) * 1e3; }
        out_q.push(s);
      }
      out_q.close();
    });
    std::thread output([&] {
      Slot* s;
      while (out_q.pop(s)) {
        const double a = now();
        Frame v;
        { std::lock_guard<std::mutex> l(m); v = std::move(in_dpu[s]); in_dpu.erase(s); }
        v.boxes = decode(*s, DH, cfg_.conf, cfg_.iou, cfg_.max_det);
        free_q.push(s);
        for (auto& b : v.boxes) {  // network pixels -> frame pixels
          b.x1 = std::clamp(float((b.x1 - prep.left) / prep.r), 0.f, float(W_));
          b.x2 = std::clamp(float((b.x2 - prep.left) / prep.r), 0.f, float(W_));
          b.y1 = std::clamp(float((b.y1 - prep.top) / prep.r), 0.f, float(H_));
          b.y2 = std::clamp(float((b.y2 - prep.top) / prep.r), 0.f, float(H_));
        }
        v.crops.resize(v.boxes.size() * cb);
        for (size_t k = 0; k < v.boxes.size(); k++)
          v.ok.push_back(pre::crop(v.f, W_, H_, &v.boxes[k].x1, CS, v.crops.data() + k * cb));
        v.ms_post = (now() - a) * 1e3;
        gate.add();
        cls_q.push(std::move(v));
      }
      cls_q.close();
    });

    // classifier + smoothing + output, on this thread
    Frame v;
    Slot& c = *cls_.slots[0];
    std::deque<double> times;  // analysed frames of the last 2 s (board rate)
    std::ofstream dump;
    if (const char* f = std::getenv("TSR_DUMP")) dump.open(f);
    while (cls_q.pop(v)) {
      const double a = now();
      std::vector<smooth::Detection> d;
      for (size_t k = 0; k < v.boxes.size(); k++) {
        if (!v.ok[k]) continue;  // too small to crop: dropped
        std::memcpy(c.input, v.crops.data() + k * cb, cb);
        c.flush_input();
        c.run();
        const ClassResult r = classify(c, cfg_.unknown);
        const Box& b = v.boxes[k];
        d.push_back({{b.x1, b.y1, b.x2, b.y2}, b.score, r.cls, r.conf, r.known != 0});
      }
      gate.done();
      const double done = now();
      auto out = smoother.push(v.t, d);
      // a picture of each sign for the page: from this exact frame and box, replaced when the sign is seen larger
      for (size_t j = 0; j < d.size(); j++) {
        const int id = smoother.last_ids()[j];
        const double area = (d[j].box[2] - d[j].box[0]) * (d[j].box[3] - d[j].box[1]);
        double& best = thumb_area_[id];
        if (area <= best * 1.25) continue;
        best = area;
        const std::string jpg = thumbnail(v.f, W_, H_, d[j].box);
        if (!jpg.empty()) emit_("{\"thumb\":" + std::to_string(id) + ",\"a\":" + std::to_string(std::lround(area)) + ",\"img\":\"" + jpg + "\"}");
      }
      av_frame_free(&v.f);
      tokens.push(0);
      times.push_back(done);
      while (times.size() > 1 && times.front() < done - 2) times.pop_front();
      std::ostringstream mo;
      mo << std::fixed << std::setprecision(1) << "{\"latency\":" << std::lround((done - v.t0) * 1e3) << ",\"decode\":" << v.ms_decode
         << ",\"preprocess\":" << v.ms_pre << ",\"detector\":" << v.ms_dpu << ",\"classifier\":" << (done - a) * 1e3
         << ",\"rate\":" << (times.size() > 5 ? (times.size() - 1) / (times.back() - times.front()) : 0.0)
         << ",\"skipped\":" << skipped_ << "}";
      meta_[v.t] = mo.str();
      if (dump) {  // TSR_DUMP=file: the smoother's input, in the "tsr video" results format (for tools/smooth_replay)
        dump << "{\"t\":" << std::setprecision(17) << v.t << ",\"o\":[";
        for (size_t k = 0; k < d.size(); k++)
          dump << (k ? "," : "") << "[" << d[k].box[0] << "," << d[k].box[1] << "," << d[k].box[2] << "," << d[k].box[3] << ","
               << d[k].score << "," << d[k].cls << "," << d[k].conf << "," << d[k].known << "]";
        dump << "]}" << std::endl;
      }
      if (!emit_frames(out)) stop();
    }
    tokens.close();
    decoder.join(); input.join(); dpu.join(); output.join();
    if (!error_.empty()) throw std::runtime_error(error_);
    if (!stop_) emit_frames(smoother.flush());
  }


 public:  // also used by stream.hpp
  // square around the box (1.3 x its larger side, kept inside the frame), 96 x 96, JPEG, base64
  static std::string thumbnail(const AVFrame* f, int W, int H, const smooth::Box4& b) {
    const double cx = (b[0] + b[2]) / 2, cy = (b[1] + b[3]) / 2;
    const double s = std::min({std::max({b[2] - b[0], b[3] - b[1], 8.0}) * 1.3, double(W), double(H)});
    const double x0 = std::clamp(cx - s / 2, 0.0, W - s), y0 = std::clamp(cy - s / 2, 0.0, H - s);
    const float box[4] = {float(x0), float(y0), float(x0 + s), float(y0 + s)};
    constexpr int N = 96;
    int8_t px[N * N * 3];
    if (!pre::crop(f, W, H, box, N, px)) return "";
    cv::Mat rgb(N, N, CV_8UC3), bgr;
    for (int k = 0; k < N * N * 3; k++) rgb.data[k] = uint8_t(int(px[k]) + 128);
    cv::cvtColor(rgb, bgr, cv::COLOR_RGB2BGR);
    std::vector<uint8_t> jpg;
    cv::imencode(".jpg", bgr, jpg, {cv::IMWRITE_JPEG_QUALITY, 88});
    static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string o;
    for (size_t i = 0; i < jpg.size(); i += 3) {
      const uint32_t n = (uint32_t(jpg[i]) << 16) | (i + 1 < jpg.size() ? jpg[i + 1] << 8 : 0) | (i + 2 < jpg.size() ? jpg[i + 2] : 0);
      o += T[n >> 18 & 63];
      o += T[n >> 12 & 63];
      o += i + 1 < jpg.size() ? T[n >> 6 & 63] : '=';
      o += i + 2 < jpg.size() ? T[n & 63] : '=';
    }
    return o;
  }

 private:
  bool emit_frames(const std::vector<std::pair<double, std::vector<smooth::Shown>>>& frames) {
    for (auto& [t, shown] : frames) {
      std::ostringstream o;
      o << "{\"t\":" << std::fixed << std::setprecision(4) << t << ",\"m\":";
      auto it = meta_.find(t);
      o << (it == meta_.end() ? "{}" : it->second) << ",\"o\":[";
      if (it != meta_.end()) meta_.erase(it);
      for (size_t k = 0; k < shown.size(); k++) {
        const auto& s = shown[k];
        o << (k ? "," : "") << "{\"i\":" << s.id << ",\"c\":" << s.cls << ",\"p\":" << std::setprecision(2) << s.conf
          << ",\"b\":[" << std::setprecision(5) << s.box[0] / W_ << "," << s.box[1] / H_ << "," << s.box[2] / W_ << ","
          << s.box[3] / H_ << "]}";
      }
      o << "]}";
      ready_ = t;
      if (!emit_(o.str())) return false;
    }
    return true;
  }

  void set_error(const std::string& e) {
    std::lock_guard<std::mutex> l(err_m_);
    if (error_.empty()) error_ = e;
    stop();
  }
  static std::string escape(const std::string& s) {
    std::string o;
    for (char ch : s) o += (ch == '"' || ch == '\\') ? std::string("\\") + ch : std::string(1, ch);
    return o;
  }

  Model &det_, &cls_;
  Config cfg_;
  smooth::Params sp_;
  std::string path_;
  double start_;
  std::atomic<double> pos_, ready_;
  std::function<bool(const std::string&)> emit_;
  std::atomic<bool> stop_{false};
  std::atomic<long> skipped_{0};
  std::map<double, std::string> meta_;
  std::map<int, double> thumb_area_;  // per track: box area of the picture sent
  std::mutex err_m_;
  std::string error_;
  int W_ = 0, H_ = 0;
};

// ---------------------------------------------------------------- one image, the same steps as the PC (tsr/preprocess.py)
// letterbox with OpenCV (linear if the scale is >= 0.5, else area; padding 114), RGB, pixel/255 at the detector's fix
// point; crops resized to the classifier's size (area when shrinking, else linear), pixel - 128. Returns one JSON line:
//   {"width":..,"height":..,"ms":..,"o":[{"c":class or -1,"p":confidence,"b":[x1,y1,x2,y2 as 0..1]}]}
inline std::string analyse_image(Model& det, Model& cls, const Config& cfg, const std::string& path) {
  const double t0 = now();
  const cv::Mat bgr = cv::imread(path, cv::IMREAD_COLOR);
  if (bgr.empty()) throw std::runtime_error("not a readable image");
  const int H = bgr.rows, W = bgr.cols, DH = det.in_dims[1], DW = det.in_dims[2], CS = cls.in_dims[1];
  const double r = std::min(double(DW) / W, double(DH) / H);
  const int nw = int(std::lround(W * r)), nh = int(std::lround(H * r)), left = (DW - nw) / 2, top = (DH - nh) / 2;
  cv::Mat rgb(DH, DW, CV_8UC3, cv::Scalar(114, 114, 114)), small;
  cv::resize(bgr, small, cv::Size(nw, nh), 0, 0, r >= 0.5 ? cv::INTER_LINEAR : cv::INTER_AREA);
  cv::cvtColor(small, rgb(cv::Rect(left, top, nw, nh)), cv::COLOR_BGR2RGB);
  uint8_t table[256];
  for (int i = 0; i < 256; i++) table[i] = (uint8_t)(int8_t)std::min(127.f, std::rint(i / 255.f * std::ldexp(1.f, det.in_fp)));
  Slot& s = *det.slots[0];
  cv::Mat dst(DH, DW, CV_8UC3, s.input);
  cv::LUT(rgb, cv::Mat(1, 256, CV_8U, table), dst);
  s.flush_input();
  s.run();
  std::vector<Box> boxes = decode(s, DH, cfg.conf, cfg.iou, cfg.max_det);
  Slot& c = *cls.slots[0];
  std::ostringstream o;
  o << "{\"width\":" << W << ",\"height\":" << H << ",\"o\":[";
  int n = 0;
  for (Box& b : boxes) {
    b.x1 = std::clamp(float((b.x1 - left) / r), 0.f, float(W));
    b.x2 = std::clamp(float((b.x2 - left) / r), 0.f, float(W));
    b.y1 = std::clamp(float((b.y1 - top) / r), 0.f, float(H));
    b.y2 = std::clamp(float((b.y2 - top) / r), 0.f, float(H));
    const int x1 = std::max(0, int(std::lround(b.x1))), y1 = std::max(0, int(std::lround(b.y1)));
    const int x2 = std::min(W, int(std::lround(b.x2))), y2 = std::min(H, int(std::lround(b.y2)));
    if (x2 - x1 < 2 || y2 - y1 < 2) continue;  // too small to crop: dropped, like the PC
    const cv::Mat crop = bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    cv::Mat sq, sign;
    cv::resize(crop, sq, cv::Size(CS, CS), 0, 0, std::min(crop.rows, crop.cols) > CS ? cv::INTER_AREA : cv::INTER_LINEAR);
    cv::cvtColor(sq, sign, cv::COLOR_BGR2RGB);
    auto* in = reinterpret_cast<int8_t*>(c.input);
    for (int k = 0; k < CS * CS * 3; k++) in[k] = int8_t(int(sign.data[k]) - 128);
    c.flush_input();
    c.run();
    const ClassResult q = classify(c, cfg.unknown);
    o << (n++ ? "," : "") << std::fixed << "{\"c\":" << (q.known ? q.cls : -1) << ",\"p\":" << std::setprecision(2) << q.conf
      << ",\"s\":" << b.score << ",\"b\":[" << std::setprecision(5) << b.x1 / W << "," << b.y1 / H << "," << b.x2 / W << ","
      << b.y2 / H << "]}";
  }
  o << "],\"ms\":" << std::setprecision(1) << (now() - t0) * 1e3 << "}";
  return o.str();
}
