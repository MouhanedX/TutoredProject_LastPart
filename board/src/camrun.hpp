// Live analysis of the camera plugged into the BOARD (camera.hpp). Everything runs on the board:
//   V4L2 capture (MJPEG) -> JPEG decode -> preprocess into the DPU buffer -> detector -> boxes -> crops
//   -> classifier -> smoothing (short delay) -> the final result of each picture, sent to the page WITH the picture
// The page connects with a WebSocket over the USB data cable; the camera streams while a page is connected.
// When the analysis is slower than the camera, only the newest picture waits for the decoder and the older ones are
// skipped: the camera cannot wait (isochronous USB), so nothing may pile up, and the delay stays short.
// Safety: a thread watches the kernel log; at the first USB host warning the camera and the DPU stop at once
// (camera.hpp, UsbWatch). The DDR settings (tools/qos.sh) must be applied first: run.sh does it.
// Messages, each one binary WebSocket message: an 8-byte header (JSON length, JPEG length: uint32 little-endian),
// the JSON, the JPEG (if any).
//   from the page:  {"start":1,"w":W,"h":H,"fps":F[,"view":V][,"jpeg":0][,"mains":M]}  the camera mode wanted; V: width
//                     of the pictures sent to the page (default 960, re-encoded from the decoded picture; 0: the
//                     camera's own JPEG, 3 to 4 times larger); jpeg 0: results without pictures (tests); M: the lights'
//                     frequency, 50 or 60 Hz, 0 for none (default TSR_MAINS_HZ, else 50)
//                   {"expose":{"e":E,"g":G}}                                   manual exposure (100 us units), gain
//                     0..255: the page measures the pictures and decides
//   to the page:    {"ready":{"w":W,"h":H,"fps":F,"camfps":C,"name":"...","maxe":E}}  the mode the camera gives (C: its
//                     own rate: 30 for 15, 10 and 5 FPS), its name, the longest exposure for that rate (100 us units:
//                     312.5 at 20 FPS and more, see Camera::max_exposure)
//                   {"auto":{"e":E,"g":G}}                                    after 1.5 s: the exposure and gain the
//                     camera's automatic found; the page takes over from there
//                   {"id":n,"t":s,"m":{measurements},"o":[{"i":track,"c":class or -1,"p":confidence,"b":[x1,y1,x2,y2 as 0..1]}]}
//                     + the JPEG of that picture (t: capture time, s, rising)
//                   {"thumb":track,"a":area,"img":"<base64 JPEG>"}                 picture of a sign
//                   {"end":true,"error":"...","stopped":bool}                      last
// Smaller pictures for the page (960 wide, 30-40 kB instead of the camera's 100-400 kB): less traffic on the data cable,
// and the page draws them faster. The pictures the camera loses come from its own automatic exposure (65 damaged
// packets in 15 s at 24 FPS, camera alone), not from the board: with a manual exposure, 0.
#pragma once
#include <sys/socket.h>
#include <sys/time.h>

#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include "camera.hpp"
#include "jpeg.hpp"
#include "ws.hpp"
#include "live.hpp"  // LiveRun::thumbnail

// The newest picture waiting for the decoder: a newer one replaces it (the older one is skipped).
template <class T>
class Latest {
 public:
  bool put(T v) {  // true when it replaced a picture nobody had taken
    bool replaced;
    {
      std::lock_guard<std::mutex> l(m_);
      replaced = has_;
      v_ = std::move(v);
      has_ = true;
    }
    cv_.notify_one();
    return replaced;
  }
  bool take(T& v) {  // false when closed
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { return closed_ || has_; });
    if (closed_) return false;
    v = std::move(v_);
    has_ = false;
    return true;
  }
  void close() {
    { std::lock_guard<std::mutex> l(m_); closed_ = true; }
    cv_.notify_all();
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  T v_;
  bool has_ = false, closed_ = false;
};

class CamRun {
 public:
  static constexpr int MAX_SIZE = 1920;
  static constexpr int VIEW_Q = 80;  // JPEG quality of the pictures for the page
  static constexpr double AUTO_S = 1.5;  // the camera's own automatic exposure first, for that long
  static constexpr int DECODERS = 2;     // JPEG decoding threads

  CamRun(Model& det, Model& cls, const Config& cfg, const smooth::Params& sp, int fd, std::string dev)
      : det_(det), cls_(cls), cfg_(cfg), sp_(sp), fd_(fd), dev_(std::move(dev)) {}

  // WebSocket handshake and the page's start message (waits 10 s at most). Called before the run takes the DPU.
  bool read_start() {
    timeval tv{10, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    std::string j;
    bool ok = false;
    try {
      ok = ws::handshake(fd_) && read_msg(j);
    } catch (const std::exception&) {
    }
    tv = {0, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    if (!ok) return false;
    W_ = int(num(j, "w", 1280));
    H_ = int(num(j, "h", 720));
    FPS_ = int(num(j, "fps", 30));
    send_jpeg_ = num(j, "jpeg", 1) != 0;
    view_ = int(num(j, "view", 960));
    mains_ = int(num(j, "mains", -1));
    start_ok_ = num(j, "start") >= 0 && W_ >= 160 && H_ >= 120 && W_ <= MAX_SIZE && H_ <= MAX_SIZE && FPS_ >= 5 && FPS_ <= 30;
    return true;
  }

  void stop() {
    stop_ = true;
    ::shutdown(fd_, SHUT_RD);  // the reader leaves its recv
    latest_.close();
    tokens_.close();
  }

  // Runs until the page leaves, stop() or an error; then sends the "end" message.
  void run() {
    std::string error;
    try {
      analyse();
    } catch (const std::exception& e) {
      error = e.what();
    }
    {
      std::lock_guard<std::mutex> l(err_m_);
      if (error.empty()) error = error_;
    }
    std::ostringstream o;
    o << "{\"end\":true,\"error\":" << json(error) << ",\"stopped\":" << (stop_ && error.empty() ? "true" : "false") << "}";
    emit(o.str());
  }

 private:
  struct In {
    long seq = 0;
    double t = 0, t_grab = 0;  // capture time (camera), time the board got the whole picture
    std::vector<uint8_t> jpeg;
  };
  struct Frame {
    AVFrame* f = nullptr;
    long seq = 0;
    double t = 0, t_grab = 0, ms_decode = 0, ms_pre = 0, ms_dpu = 0, ms_post = 0, ms_view = 0;
    std::vector<uint8_t> jpeg;  // the camera's, or the smaller one for the page
    std::vector<Box> boxes;
    std::vector<int8_t> crops;
    std::vector<char> ok;
  };
  struct Pending { long seq; double t, t_grab; std::string meta; std::vector<uint8_t> jpeg; };

  bool emit(const std::string& j, const std::vector<uint8_t>* jpeg = nullptr) {
    const uint32_t n[2] = {uint32_t(j.size()), jpeg ? uint32_t(jpeg->size()) : 0u};
    std::lock_guard<std::mutex> l(send_m_);
    if (jpeg) return ws::send_frame(fd_, 2, {{n, sizeof n}, {j.data(), j.size()}, {jpeg->data(), jpeg->size()}});
    return ws::send_frame(fd_, 2, {{n, sizeof n}, {j.data(), j.size()}});
  }
  // false when the page closed the connection
  bool read_msg(std::string& j) {
    if (!ws::read_message(fd_, msg_, 1u << 16, [this](const uint8_t* p, size_t n) {
          std::lock_guard<std::mutex> l(send_m_);
          ws::send_frame(fd_, 10, {{p, n}});
        }))
      return false;
    uint32_t n[2];
    if (msg_.size() < sizeof n) throw std::runtime_error("bad message from the page");
    std::memcpy(n, msg_.data(), sizeof n);
    if (n[0] > (1u << 15) || sizeof n + size_t(n[0]) + n[1] != msg_.size()) throw std::runtime_error("bad message from the page");
    j.assign(reinterpret_cast<const char*>(msg_.data()) + sizeof n, n[0]);
    return true;
  }
  static double num(const std::string& j, const char* key, double dflt = -1) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = j.find(k);
    return p == std::string::npos ? dflt : std::strtod(j.c_str() + p + k.size(), nullptr);
  }
  static double rate(const std::deque<double>& t) {
    return t.size() > 5 ? (t.size() - 1) / (t.back() - t.front()) : 0.0;
  }

  void analyse() {
    if (!start_ok_) throw std::runtime_error("the page did not start the camera properly");
    cam::UsbWatch usb;  // before the camera starts: no warning may be missed
    if (!usb.ok()) throw std::runtime_error("cannot read the kernel log (/dev/kmsg): the engine must run as root");
    // the lights' frequency, for the camera's own automatic exposure (the first 1.5 s): the page's "mains", else
    // TSR_MAINS_HZ, else 50 (Europe, Africa, most of Asia; 60 in the Americas); 0: none
    const char* mains = std::getenv("TSR_MAINS_HZ");
    // the C920e's slow modes lose pictures, also with a manual exposure (damaged packets in 30 s, 720p, 23 Dec: 10 FPS
    // 9-13, 15 FPS 0-11, 20 FPS 0, 24 FPS 1, 30 FPS 1 every time): for 15, 10 and 5 FPS it runs at 30 and one picture
    // in 2, 3 or 6 is kept, before decoding (the others cost only their copy)
    const int keep = FPS_ <= 15 && 30 % FPS_ == 0 ? 30 / FPS_ : 1;
    cam::Camera camera(dev_, W_, H_, FPS_ * keep, mains_ >= 0 ? mains_ : mains ? std::atoi(mains) : 50);
    W_ = camera.width();
    H_ = camera.height();
    // pictures for the page: a width that is a multiple of 16 (the encoder's need), at most the camera's
    const int VW = view_ <= 0 ? 0 : std::max(160, std::min(view_, W_) / 16 * 16), VH = VW ? (H_ * VW / W_ + 1) / 2 * 2 : 0;
    std::ostringstream ro_;
    ro_ << "{\"ready\":{\"w\":" << W_ << ",\"h\":" << H_ << ",\"fps\":" << std::setprecision(3) << camera.fps() / keep
        << ",\"camfps\":" << camera.fps()
        << ",\"name\":" << json(camera.name()) << ",\"maxe\":" << std::setprecision(5) << camera.max_exposure() << "}}";
    if (!emit(ro_.str())) return;
    pre::use_jpeg_colours();
    const int DH = det_.in_dims[1], DW = det_.in_dims[2], CS = cls_.in_dims[1];
    const pre::Detector prep(W_, H_, DW, DH, det_.in_fp);
    const size_t cb = cls_.slots[0]->in_bytes;
    for (int k = 0; k < 2 + 2 * DECODERS; k++) tokens_.push(k);  // decoded frames alive at once
    Queue<Frame> frame_q, cls_q;
    Queue<Slot*> free_q, det_q, out_q;
    for (auto& s : det_.slots) free_q.push(s.get());
    std::map<Slot*, Frame> in_dpu;
    std::mutex m;
    Gate gate;
    sp_.det_scale = prep.r;  // before the smoother: it copies the settings
    smooth::Smoother smoother(sp_);

    std::thread watch([&] {  // the kernel log: stop everything at the first USB host warning
      while (!stop_) {
        const std::string w = usb.wait(200);
        if (!w.empty()) {
          set_error(w.find("disconnect") != std::string::npos
                        ? "The camera was unplugged from the board"
                        : "USB warning from the kernel: \"" + w + "\". The camera and the DPU were stopped to protect the board.");
          break;
        }
      }
    });

    std::thread reader([&] {  // the page: the exposure it wants, and its leaving
      try {
        std::string j;
        while (!stop_ && read_msg(j)) {
          if (j.find("\"expose\"") != std::string::npos) {
            const double e = num(j, "e"), g = num(j, "g");
            if (e > 0 && g >= 0) camera.expose(int(std::lround(e)), int(std::lround(g)));
          }
        }
      } catch (const std::exception&) {
      }
      stop();
    });

    std::thread capture([&] {  // camera -> pictures; only the newest waits for the decoder
      try {
        long seq = 0, arrived = 0;
        std::vector<uint8_t> jpeg;
        const double t0 = now();
        bool told = false;
        while (!stop_) {
          const double t = camera.grab(jpeg, 200);
          if (t < 0) continue;
          const double got = now();
          if (!told && got - t0 > AUTO_S) {  // the camera's automatic has settled: the page starts from its level
            told = true;
            int e = camera.max_exposure(), g = 64;
            camera.current(e, g);
            emit("{\"auto\":{\"e\":" + std::to_string(e) + ",\"g\":" + std::to_string(g) + "}}");
          }
          {
            std::lock_guard<std::mutex> l(stat_m_);
            cam_times_.push_back(got);
            while (cam_times_.size() > 1 && cam_times_.front() < got - 2) cam_times_.pop_front();
          }
          if (jpeg.empty()) { bad_++; continue; }
          if (arrived++ % keep) continue;  // not kept (15, 10, 5 FPS)
          In in;
          in.seq = seq++;
          in.t = t;
          in.t_grab = got;
          in.jpeg.swap(jpeg);
          if (latest_.put(std::move(in))) skipped_++;
        }
      } catch (const std::exception& e) {
        set_error(e.what());
      }
      latest_.close();
    });

    // Decoders, DECODERS threads in turn: one 1080p picture takes 45-50 ms to decode, so a single one gives 20 FPS at
    // most. Each picture gets a number when it is taken; they go on in that order (a later one may finish first).
    std::mutex take_m, order_m;
    long taken = 0, next_out = 0;
    std::map<long, Frame> done_early;  // decoded (or failed: f null) before an older one
    int decoders_left = DECODERS;
    auto deliver = [&](long k, Frame v) {
      std::lock_guard<std::mutex> l(order_m);
      done_early.emplace(k, std::move(v));
      while (!done_early.empty() && done_early.begin()->first == next_out) {
        Frame f = std::move(done_early.begin()->second);
        done_early.erase(done_early.begin());
        next_out++;
        if (f.f) frame_q.push(std::move(f));
      }
    };
    std::vector<std::thread> decoders;
    for (int d = 0; d < DECODERS; d++)
      decoders.emplace_back([&] {
        try {
          jpg::Decoder dec;
          for (;;) {
            int tok;
            if (!tokens_.pop(tok)) break;
            In in;
            long k;
            {
              std::lock_guard<std::mutex> l(take_m);
              if (!latest_.take(in)) break;
              k = taken++;
            }
            Frame v;
            v.seq = in.seq;
            v.t = in.t;
            v.t_grab = in.t_grab;
            const double a = now();
            try {
              v.f = dec.decode(in.jpeg.data(), in.jpeg.size());
              if (v.f->width != W_ || v.f->height != H_) av_frame_free(&v.f);
            } catch (const std::exception&) {  // a damaged picture: skip it
            }
            v.ms_decode = (now() - a) * 1e3;
            if (!v.f) { bad_++; tokens_.push(0); }
            else v.jpeg = std::move(in.jpeg);
            deliver(k, std::move(v));
          }
        } catch (const std::exception& e) {
          set_error(e.what());
        }
        std::lock_guard<std::mutex> l(order_m);
        if (--decoders_left == 0) {  // the last one out: what still waits for an older picture is dropped
          for (auto& [k, f] : done_early) av_frame_free(&f.f);
          done_early.clear();
          frame_q.close();
        }
      });

    std::thread input([&] {  // preprocessing, straight into a free detector buffer
      Frame v;
      while (frame_q.pop(v)) {
        Slot* s;
        if (!free_q.pop(s)) { av_frame_free(&v.f); break; }
        const double a = now();
        prep.run(v.f, s->input, 0, DH);
        s->flush_input();
        v.ms_pre = (now() - a) * 1e3;
        { std::lock_guard<std::mutex> l(m); in_dpu[s] = std::move(v); }
        det_q.push(s);
      }
      while (frame_q.pop(v)) av_frame_free(&v.f);
      det_q.close();
    });

    std::thread dpu([&] {  // detector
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

    std::thread output([&] {  // boxes, NMS, crops for the classifier, the picture for the page
      jpg::Encoder enc;
      cv::Mat sy, su, sv;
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
        if (VW && send_jpeg_) {  // the picture for the page, from the decoded one
          const double b = now();
          const AVFrame* f = v.f;
          try {
            if (VW == W_) {
              enc.encode(f->data[0], f->linesize[0], f->data[1], f->linesize[1], f->data[2], f->linesize[2], W_, H_, VIEW_Q, v.jpeg);
            } else {
              const int it = W_ == 2 * VW ? cv::INTER_AREA : cv::INTER_LINEAR;
              cv::resize(cv::Mat(H_, W_, CV_8UC1, f->data[0], f->linesize[0]), sy, {VW, VH}, 0, 0, it);
              cv::resize(cv::Mat((H_ + 1) / 2, (W_ + 1) / 2, CV_8UC1, f->data[1], f->linesize[1]), su, {VW / 2, VH / 2}, 0, 0, it);
              cv::resize(cv::Mat((H_ + 1) / 2, (W_ + 1) / 2, CV_8UC1, f->data[2], f->linesize[2]), sv, {VW / 2, VH / 2}, 0, 0, it);
              enc.encode(sy.data, int(sy.step), su.data, int(su.step), sv.data, int(sv.step), VW, VH, VIEW_Q, v.jpeg);
            }
          } catch (const std::exception&) {  // keep the camera's own JPEG
          }
          v.ms_view = (now() - b) * 1e3;
        }
        gate.add();
        cls_q.push(std::move(v));
      }
      cls_q.close();
    });

    // classifier + smoothing + output, on this thread
    Frame v;
    Slot& c = *cls_.slots[0];
    std::deque<double> times;  // analysed pictures of the last 2 s
    double t_base = -1, t_last = -1;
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
      if (t_base < 0) t_base = v.t;
      double t = v.t - t_base;
      if (t <= t_last) t = t_last + 1e-4;  // the smoother needs rising times
      t_last = t;
      auto out = smoother.push(t, d);
      for (size_t j = 0; j < d.size() && !stop_; j++) {  // a picture of each sign, replaced when it is seen larger
        const int id = smoother.last_ids()[j];
        const double area = (d[j].box[2] - d[j].box[0]) * (d[j].box[3] - d[j].box[1]);
        double& best = thumb_area_[id];
        if (area <= best * 1.25) continue;
        best = area;
        const std::string jpgb64 = LiveRun::thumbnail(v.f, W_, H_, d[j].box);
        if (!jpgb64.empty() && !emit("{\"thumb\":" + std::to_string(id) + ",\"a\":" + std::to_string(std::lround(area)) +
                                     ",\"img\":\"" + jpgb64 + "\"}"))
          stop();
      }
      av_frame_free(&v.f);
      tokens_.push(0);
      times.push_back(done);
      while (times.size() > 1 && times.front() < done - 2) times.pop_front();
      double cam_rate;
      {
        std::lock_guard<std::mutex> l(stat_m_);
        cam_rate = rate(cam_times_) / keep;  // the pictures kept
      }
      std::ostringstream mo;
      mo << std::fixed << std::setprecision(1) << "\"decode\":" << v.ms_decode << ",\"preprocess\":" << v.ms_pre
         << ",\"detector\":" << v.ms_dpu << ",\"classifier\":" << (done - a) * 1e3 << ",\"rate\":" << rate(times)
         << ",\"camera\":" << cam_rate << ",\"skipped\":" << skipped_ << ",\"damaged\":" << bad_
         << ",\"usb\":" << std::lround((v.t_grab - v.t) * 1e3) << ",\"view\":" << v.ms_view;
      pending_[t] = {v.seq, v.t, v.t_grab, mo.str(), std::move(v.jpeg)};
      if (!stop_ && !emit_frames(out)) stop();
    }
    stop();
    watch.join();
    reader.join();
    capture.join();
    for (auto& d : decoders) d.join();
    input.join(); dpu.join(); output.join();
    if (!error_.empty()) throw std::runtime_error(error_);
  }

  bool emit_frames(const std::vector<std::pair<double, std::vector<smooth::Shown>>>& frames) {
    for (auto& [t, shown] : frames) {
      auto it = pending_.find(t);
      if (it == pending_.end()) continue;
      Pending p = std::move(it->second);
      pending_.erase(pending_.begin(), std::next(it));  // this one, and any older left over
      std::ostringstream o;
      o << "{\"id\":" << p.seq << ",\"t\":" << std::fixed << std::setprecision(4) << p.t << ",\"m\":{" << p.meta
        << ",\"board\":" << std::lround((now() - p.t) * 1e3) << "},\"o\":[";
      for (size_t k = 0; k < shown.size(); k++) {
        const auto& s = shown[k];
        o << (k ? "," : "") << "{\"i\":" << s.id << ",\"c\":" << s.cls << ",\"p\":" << std::setprecision(2) << s.conf
          << ",\"b\":[" << std::setprecision(5) << s.box[0] / W_ << "," << s.box[1] / H_ << "," << s.box[2] / W_ << ","
          << s.box[3] / H_ << "]}";
      }
      o << "]}";
      if (!emit(o.str(), send_jpeg_ ? &p.jpeg : nullptr)) return false;
    }
    return true;
  }

  static std::string json(const std::string& s) {
    std::string o = "\"";
    for (char ch : s) {
      if (ch == '"' || ch == '\\') o += '\\';
      if ((unsigned char)ch >= 32) o += ch;
    }
    return o + "\"";
  }
  void set_error(const std::string& e) {
    {
      std::lock_guard<std::mutex> l(err_m_);
      if (error_.empty()) error_ = e;
    }
    stop();
  }

  Model &det_, &cls_;
  Config cfg_;
  smooth::Params sp_;
  int fd_;
  std::string dev_;
  std::atomic<bool> stop_{false};
  std::atomic<long> bad_{0}, skipped_{0};
  Latest<In> latest_;
  Queue<int> tokens_;
  std::mutex send_m_, stat_m_, err_m_;
  std::deque<double> cam_times_;  // pictures from the camera in the last 2 s
  std::map<double, Pending> pending_;  // analysed pictures waiting for their final (smoothed) result
  std::map<int, double> thumb_area_;
  std::string error_;
  int W_ = 0, H_ = 0, FPS_ = 30;
  bool start_ok_ = false, send_jpeg_ = true;
  int view_ = 960, mains_ = -1;
  std::vector<uint8_t> msg_;  // last WebSocket message read (reader thread only)
};
