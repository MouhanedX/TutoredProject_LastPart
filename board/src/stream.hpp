// Live analysis of the pictures of a camera plugged into the PC. A page reads the camera and sends each picture as a
// JPEG over the USB cable, straight to the engine through a WebSocket (ws.hpp); everything else runs on the board:
//   JPEG decode -> preprocess into the DPU buffer -> detector -> boxes -> crops
//   -> classifier -> smoothing (short delay) -> the final result of each picture, back to the page
// The page sends a new picture only when a decoder has taken the previous ones ("ack"), so nothing piles up: when the
// board is slower than the camera, the page simply sends fewer pictures.
// Messages both ways, each one binary WebSocket message: an 8-byte header (JSON length, JPEG length: uint32
// little-endian), the JSON, the JPEG (if any).
//   from the page:  {"start":1,"w":W,"h":H}                                      first
//                   {"id":n,"t":s} + JPEG                                         one picture (t: capture time, s, rising)
//   to the page:    {"ready":{"w":W,"h":H,"decoders":k}}
//                   {"ack":n}                                                    picture n taken by a decoder
//                   {"id":n,"t":s,"m":{measurements},"o":[{"i":track,"c":class or -1,"p":confidence,"b":[x1,y1,x2,y2 as 0..1]}]}
//                   {"thumb":track,"a":area,"img":"<base64 JPEG>"}               picture of a sign
//                   {"end":true,"error":"...","stopped":bool}                    last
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
#include "jpeg.hpp"
#include "ws.hpp"
#include "live.hpp"  // LiveRun::thumbnail

class StreamRun {
 public:
  // JPEG decoder threads; TSR_DECODERS overrides. One: measured at 1080p, 1 decoder gives 25-29 analysed pictures/s,
  // 2 give 11 and 3 give 9: parallel decoding while the DPU runs makes the board's memory stalls far worse.
  static int decoders() {
    const char* e = std::getenv("TSR_DECODERS");
    const int n = e ? std::atoi(e) : 1;
    return n >= 1 && n <= 4 ? n : 1;
  }
  const int DECODERS = decoders();
  static constexpr int MAX_SIZE = 4096;

  StreamRun(Model& det, Model& cls, const Config& cfg, const smooth::Params& sp, int fd)
      : det_(det), cls_(cls), cfg_(cfg), sp_(sp), fd_(fd) {}

  // WebSocket handshake and the page's start message (waits 10 s at most). Called before the run takes the DPU: a
  // page that connects and leaves (or never starts) must not stop the running analysis.
  bool read_start() {
    timeval tv{10, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    std::string j;
    std::vector<uint8_t> none;
    bool ok = false;
    try {
      ok = ws::handshake(fd_) && read_msg(j, none);
    } catch (const std::exception&) {
    }
    tv = {0, 0};
    setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    if (!ok) return false;
    W_ = int(num(j, "w"));
    H_ = int(num(j, "h"));
    start_ok_ = num(j, "start") >= 0 && W_ >= 64 && H_ >= 64 && W_ <= MAX_SIZE && H_ <= MAX_SIZE;
    return true;
  }

  void stop() {
    stop_ = true;
    ::shutdown(fd_, SHUT_RD);  // the reader leaves its recv
    in_q_.close();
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
    std::ostringstream o;
    o << "{\"end\":true,\"error\":" << json(error) << ",\"stopped\":" << (stop_ && error.empty() ? "true" : "false") << "}";
    emit(o.str());
  }

 private:
  struct In {
    long seq = 0, id = 0;
    double t = 0, t_recv = 0;
    std::vector<uint8_t> jpeg;
  };
  struct Frame {
    AVFrame* f = nullptr;
    long id = 0;
    double t = 0, t_recv = 0, ms_decode = 0, ms_pre = 0, ms_dpu = 0, ms_post = 0;
    double mk[8] = {};  // timing marks (now()): decoder took it, decoded, preprocess, detector start/end, output, classifier start/end
    std::vector<Box> boxes;
    std::vector<int8_t> crops;
    std::vector<char> ok;
  };
  struct Pending { long id; double t, t_recv; std::string meta; };

  bool emit(const std::string& j) {
    const uint32_t n[2] = {uint32_t(j.size()), 0};
    std::lock_guard<std::mutex> l(send_m_);
    return ws::send_frame(fd_, 2, {{n, sizeof n}, {j.data(), j.size()}});
  }
  // false when the page closed the connection
  bool read_msg(std::string& j, std::vector<uint8_t>& jpeg) {
    if (!ws::read_message(fd_, msg_, 32u << 20, [this](const uint8_t* p, size_t n) {
          std::lock_guard<std::mutex> l(send_m_);
          ws::send_frame(fd_, 10, {{p, n}});
        }))
      return false;
    uint32_t n[2];
    if (msg_.size() < sizeof n) throw std::runtime_error("bad message from the page");
    std::memcpy(n, msg_.data(), sizeof n);
    if (n[0] > (1u << 16) || sizeof n + size_t(n[0]) + n[1] != msg_.size()) throw std::runtime_error("bad message from the page");
    j.assign(reinterpret_cast<const char*>(msg_.data()) + sizeof n, n[0]);
    jpeg.assign(msg_.begin() + sizeof n + n[0], msg_.end());
    return true;
  }
  static double num(const std::string& j, const char* key, double dflt = -1) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = j.find(k);
    return p == std::string::npos ? dflt : std::strtod(j.c_str() + p + k.size(), nullptr);
  }

  void analyse() {
    if (!start_ok_) throw std::runtime_error("the page did not start the stream properly");
    if (!emit("{\"ready\":{\"w\":" + std::to_string(W_) + ",\"h\":" + std::to_string(H_) +
              ",\"decoders\":" + std::to_string(DECODERS) + "}}"))
      return;
    pre::use_jpeg_colours();
    const int DH = det_.in_dims[1], DW = det_.in_dims[2], CS = cls_.in_dims[1];
    const pre::Detector prep(W_, H_, DW, DH, det_.in_fp);
    const size_t cb = cls_.slots[0]->in_bytes;
    for (int k = 0; k < DECODERS + 3; k++) tokens_.push(k);  // decoded frames alive at once
    Queue<Frame> frame_q, cls_q;
    Queue<Slot*> free_q, det_q, out_q;
    for (auto& s : det_.slots) free_q.push(s.get());
    std::map<Slot*, Frame> in_dpu;
    std::mutex m;
    Gate gate;
    MemoryKeeper keeper;
    sp_.det_scale = prep.r;  // before the smoother: it copies the settings
    smooth::Smoother smoother(sp_);

    std::thread reader([&] {  // page -> pictures, in arrival order
      try {
        std::string j;
        long seq = 0;
        for (;;) {
          In in;
          if (stop_ || !read_msg(j, in.jpeg)) break;
          if (in.jpeg.empty()) continue;
          in.seq = seq++;
          in.id = long(num(j, "id", 0));
          in.t = num(j, "t", 0);
          in.t_recv = now();
          {
            std::lock_guard<std::mutex> l(stat_m_);
            recv_times_.push_back(in.t_recv);
            while (recv_times_.size() > 1 && recv_times_.front() < in.t_recv - 2) recv_times_.pop_front();
          }
          in_q_.push(std::move(in));
        }
      } catch (const std::exception& e) {
        set_error(e.what());
      }
      in_q_.close();
    });

    // decoders: in parallel, then put back in arrival order (the smoother needs rising times)
    std::mutex ro_m;
    std::map<long, Frame> ro;  // decoded (or failed: f == nullptr), waiting for their turn
    long next_seq = 0;
    std::atomic<int> decoders_left{DECODERS};
    auto deliver = [&](long seq, Frame v) {
      std::lock_guard<std::mutex> l(ro_m);
      ro.emplace(seq, std::move(v));
      for (auto it = ro.find(next_seq); it != ro.end(); it = ro.find(next_seq)) {
        Frame f = std::move(it->second);
        ro.erase(it);
        next_seq++;
        if (f.f) frame_q.push(std::move(f));
        else tokens_.push(0);
      }
    };
    std::vector<std::thread> decoders;
    for (int k = 0; k < DECODERS; k++)
      decoders.emplace_back([&] {
        try {
          jpg::Decoder dec;
          for (;;) {
            int tok;
            if (!tokens_.pop(tok)) break;
            In in;
            if (!in_q_.pop(in)) break;
            if (!emit("{\"ack\":" + std::to_string(in.id) + "}")) stop();
            Frame v;
            v.id = in.id;
            v.t = in.t;
            v.t_recv = in.t_recv;
            const double a = now();
            v.mk[0] = a;
            try {
              v.f = dec.decode(in.jpeg.data(), in.jpeg.size());
              if (v.f->width != W_ || v.f->height != H_) {  // the camera changed size: skip
                av_frame_free(&v.f);
                bad_++;
              }
            } catch (const std::exception&) {  // a damaged picture: skip it
              bad_++;
            }
            v.mk[1] = now();
            v.ms_decode = (v.mk[1] - a) * 1e3;
            deliver(in.seq, std::move(v));
          }
        } catch (const std::exception& e) {
          set_error(e.what());
        }
        if (--decoders_left == 0) frame_q.close();
      });

    std::thread input([&] {  // preprocessing, straight into a free detector buffer
      Frame v;
      while (frame_q.pop(v)) {
        Slot* s;
        if (!free_q.pop(s)) { av_frame_free(&v.f); break; }
        const double a = now();
        v.mk[2] = a;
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
        { std::lock_guard<std::mutex> l(m); in_dpu[s].ms_dpu = (now() - a) * 1e3; in_dpu[s].mk[3] = a; in_dpu[s].mk[4] = now(); }
        out_q.push(s);
      }
      out_q.close();
    });

    std::thread output([&] {  // boxes, NMS, crops for the classifier
      Slot* s;
      while (out_q.pop(s)) {
        const double a = now();
        Frame v;
        { std::lock_guard<std::mutex> l(m); v = std::move(in_dpu[s]); in_dpu.erase(s); }
        v.mk[5] = a;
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
    std::deque<double> times;  // analysed pictures of the last 2 s
    double t_base = -1, t_last = -1;
    while (cls_q.pop(v)) {
      const double a = now();
      v.mk[6] = a;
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
      double recv_rate;
      {
        std::lock_guard<std::mutex> l(stat_m_);
        recv_rate = recv_times_.size() > 5 ? (recv_times_.size() - 1) / (recv_times_.back() - recv_times_.front()) : 0.0;
      }
      std::ostringstream mo;
      mo << std::fixed << std::setprecision(1) << "\"decode\":" << v.ms_decode << ",\"preprocess\":" << v.ms_pre
         << ",\"detector\":" << v.ms_dpu << ",\"classifier\":" << (done - a) * 1e3
         << ",\"rate\":" << (times.size() > 5 ? (times.size() - 1) / (times.back() - times.front()) : 0.0)
         << ",\"received\":" << recv_rate << ",\"damaged\":" << bad_ << ",\"marks\":[";
      for (int k = 0; k < 7; k++) mo << (k ? "," : "") << (v.mk[k] - v.t_recv) * 1e3;
      mo << "]";
      pending_[t] = {v.id, v.t, v.t_recv, mo.str()};
      if (!stop_ && !emit_frames(out)) stop();
    }
    stop();
    reader.join();
    for (auto& d : decoders) d.join();
    input.join(); dpu.join(); output.join();
    for (auto& [s, f] : ro) av_frame_free(&f.f);
    if (!error_.empty()) throw std::runtime_error(error_);
  }

  bool emit_frames(const std::vector<std::pair<double, std::vector<smooth::Shown>>>& frames) {
    for (auto& [t, shown] : frames) {
      auto it = pending_.find(t);
      if (it == pending_.end()) continue;
      Pending p = std::move(it->second);
      pending_.erase(pending_.begin(), std::next(it));  // this one, and any older left over
      std::ostringstream o;
      o << "{\"id\":" << p.id << ",\"t\":" << std::fixed << std::setprecision(4) << p.t << ",\"m\":{" << p.meta
        << ",\"board\":" << std::lround((now() - p.t_recv) * 1e3) << "},\"o\":[";
      for (size_t k = 0; k < shown.size(); k++) {
        const auto& s = shown[k];
        o << (k ? "," : "") << "{\"i\":" << s.id << ",\"c\":" << s.cls << ",\"p\":" << std::setprecision(2) << s.conf
          << ",\"b\":[" << std::setprecision(5) << s.box[0] / W_ << "," << s.box[1] / H_ << "," << s.box[2] / W_ << ","
          << s.box[3] / H_ << "]}";
      }
      o << "]}";
      if (!emit(o.str())) return false;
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
  std::atomic<bool> stop_{false};
  std::atomic<long> bad_{0};
  Queue<In> in_q_;
  Queue<int> tokens_;
  std::mutex send_m_, stat_m_, err_m_;
  std::deque<double> recv_times_;
  std::map<double, Pending> pending_;  // analysed pictures waiting for their final (smoothed) result
  std::map<int, double> thumb_area_;
  std::string error_;
  int W_ = 0, H_ = 0;
  bool start_ok_ = false;
  std::vector<uint8_t> msg_;  // last WebSocket message read (reader thread only)
};
