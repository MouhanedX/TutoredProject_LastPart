// Traffic-sign runtime for Ultra96-V2 (DPUCZDX8G B1600).
//
//   tsr serve  <detector.xmodel> <classifier.xmodel> <config.txt> [port]
//   tsr bench  <detector.xmodel> <classifier.xmodel> <config.txt> <frames.bin> <crops.bin> <mode> <out.json>
//                                                                  mode: pipeline | sequential
//   tsr video  <detector.xmodel> <classifier.xmodel> <config.txt> <file.mp4> <summary.json> <results.jsonl>
//              everything on the board: decoding, preprocessing, detector, crops, classifier
//   tsr stream <detector.xmodel> <classifier.xmodel> <config.txt> <smoother_camera.txt> [port] [address]
//              live analysis of the camera pictures the page sends (see serve_stream): WebSocket on the USB cable
//              address, default 192.168.3.1:8001
//   tsr camera <detector.xmodel> <classifier.xmodel> <config.txt> <smoother_camera.txt> [port] [address] [device]
//              live analysis of the camera plugged into the BOARD (see serve_camera, camrun.hpp): WebSocket on the
//              USB cable address, default 192.168.3.1:8101, camera /dev/video0. Apply tools/qos.sh first (run.sh does).
//   tsr live   <detector.xmodel> <classifier.xmodel> <config.txt> <smoother.txt> [port]
//              live analysis for the board's web app (see serve_live), on 127.0.0.1, default port 9100
//
// Three stages run at the same time on different frames:
//   1 input : receive an INT8 tensor straight into a DPU input buffer (zero copy)
//   2 DPU   : detector inference
//   3 output: decode + NMS, reply.  The classifier runs on its own thread and shares the DPU.
// The board does no image preprocessing: tensors arrive ready from the PC.
#include <arm_acle.h>
#include <arpa/inet.h>
#include <csignal>
#include <cstring>
#include <iostream>
#include <map>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <sstream>
#include <sys/socket.h>
#include <unistd.h>
#include "dpu.hpp"
#include "gate.hpp"
#include "keeper.hpp"
#include "postprocess.hpp"
#include "pool.hpp"
#include "power.hpp"
#include "preprocess.hpp"
#include "queue.hpp"
#include "smoother.hpp"
#include "video.hpp"

struct Config { float conf = .25f, iou = .7f, unknown = .5f; int max_det = 100; };

static Config load_config(const std::string& path) {
  Config c;
  std::ifstream f(path);
  std::string k;
  double v;
  while (f >> k >> v) {
    if (k == "conf") c.conf = v;
    else if (k == "iou") c.iou = v;
    else if (k == "unknown_threshold") c.unknown = v;
    else if (k == "max_det") c.max_det = (int)v;
  }
  return c;
}

#include "live.hpp"  // uses Config
#include "stream.hpp"
#include "camrun.hpp"

#pragma pack(push, 1)
struct Header { uint32_t magic, type; uint64_t id; uint32_t count, bytes, crc; };
#pragma pack(pop)
enum { MAGIC = 0x31525354, INFO = 1, DETECT = 2, CLASSIFY = 3, DETECT_JPEG = 4, METER_START = 5, METER_STOP = 6 };

// CRC-32 of the payload (same as zlib.crc32). Needed: the Wi-Fi driver of this board was seen delivering corrupted data.
static uint32_t crc32(const void* p, size_t n) {
  auto* b = static_cast<const uint8_t*>(p);
  uint32_t c = ~0u;
  for (; n >= 8; n -= 8, b += 8) { uint64_t v; std::memcpy(&v, b, 8); c = __crc32d(c, v); }
  for (; n; n--) c = __crc32b(c, *b++);
  return ~c;
}

static bool recv_all(int fd, void* p, size_t n) {
  auto* b = static_cast<char*>(p);
  while (n) {
    ssize_t k = ::recv(fd, b, n, 0);
    if (k <= 0) return false;
    b += k; n -= k;
  }
  return true;
}

// ---------------------------------------------------------------- server: one PC connection
struct ClsJob { uint64_t id; uint32_t count; std::vector<int8_t> data; double t0; };
struct JpegJob { uint64_t id; std::vector<uint8_t> data; double t0; };

class Session {
 public:
  Session(int fd, Model& det, Model& cls, const Config& cfg) : fd_(fd), det_(det), cls_(cls), cfg_(cfg) {}

  void run() {
    MemoryKeeper keeper;
    for (auto& s : det_.slots) free_.push(s.get());
    std::thread dpu([this] { guard([this] { dpu_stage(); }); });
    std::thread out([this] { guard([this] { output_stage(); }); });
    std::thread cls([this] { guard([this] { classify_stage(); }); });
    std::thread jpg([this] { guard([this] { jpeg_stage(); }); });
    guard([this] { input_stage(); });
    jpg_q_.close();
    jpg.join();
    det_q_.close();
    cls_q_.close();
    dpu.join();
    out_q_.close();
    out.join();
    cls.join();
  }

 private:
  template <class F> void guard(F f) {
    try { f(); } catch (const std::exception& e) {
      std::cerr << "error: " << e.what() << std::endl;
      ::shutdown(fd_, SHUT_RDWR);
      free_.close();
    }
  }

  void input_stage() {
    Header h;
    while (recv_all(fd_, &h, sizeof h)) {
      if (h.magic != MAGIC) throw std::runtime_error("bad magic");
      if (h.type == DETECT) {
        Slot* s;
        if (!free_.pop(s)) return;  // waits for a free buffer: natural back-pressure through TCP
        if (h.bytes != s->in_bytes) throw std::runtime_error("wrong detector tensor size");
        s->id = h.id;
        s->t_start = now();
        if (!recv_all(fd_, s->input, h.bytes)) return;
        if (crc32(s->input, h.bytes) != h.crc) { reject(DETECT, h.id); free_.push(s); continue; }
        s->flush_input();
        s->t_ready = now();
        det_q_.push(s);
      } else if (h.type == DETECT_JPEG) {
        if (h.bytes > 8u << 20) throw std::runtime_error("JPEG too large");
        JpegJob j{h.id, std::vector<uint8_t>(h.bytes), now()};
        if (!recv_all(fd_, j.data.data(), h.bytes)) return;
        if (crc32(j.data.data(), h.bytes) != h.crc) { reject(DETECT, h.id); continue; }
        jpg_q_.push(std::move(j));
      } else if (h.type == CLASSIFY) {
        const size_t one = cls_.slots[0]->in_bytes;
        if (h.count > 1000 || h.bytes != h.count * one) throw std::runtime_error("wrong classifier tensor size");
        ClsJob j{h.id, h.count, std::vector<int8_t>(h.bytes), now()};
        if (!recv_all(fd_, j.data.data(), h.bytes)) return;
        if (crc32(j.data.data(), h.bytes) != h.crc) { reject(CLASSIFY, h.id); continue; }
        gate_.add();
        cls_q_.push(std::move(j));
      } else if (h.type == INFO) {
        std::ostringstream o;
        o << "{\"det_fix_point\":" << det_.in_fp << ",\"cls_fix_point\":" << cls_.in_fp << ",\"det_h\":" << det_.in_dims[1]
          << ",\"det_w\":" << det_.in_dims[2] << ",\"slots\":" << det_.slots.size() << ",\"conf\":" << cfg_.conf
          << ",\"iou\":" << cfg_.iou << ",\"unknown_threshold\":" << cfg_.unknown << "}";
        send(INFO, h.id, 0, o.str().data(), o.str().size());
      } else if (h.type == METER_START) {
        meter_.start();
        send(METER_START, h.id, 0, nullptr, 0);
      } else if (h.type == METER_STOP) {
        meter_.stop();
        std::ostringstream o;
        o << "{\"watts\":" << meter_.watts() << ",\"samples\":" << meter_.samples() << ",\"rails\":" << meter_.rails() << "}";
        send(METER_STOP, h.id, 0, o.str().data(), o.str().size());
      } else throw std::runtime_error("unknown message type");
    }
  }

  // Optional link compression for slow networks (Wi-Fi): undo the JPEG only, no resize or other preprocessing.
  void jpeg_stage() {
    uint8_t table[256];
    for (int i = 0; i < 256; i++) table[i] = (uint8_t)(int8_t)std::min(127.f, std::rint(i / 255.f * std::ldexp(1.f, det_.in_fp)));
    const cv::Mat lut(1, 256, CV_8U, table);
    JpegJob j;
    while (jpg_q_.pop(j)) {
      cv::Mat bgr = cv::imdecode(j.data, cv::IMREAD_COLOR);
      if (bgr.rows != det_.in_dims[1] || bgr.cols != det_.in_dims[2]) throw std::runtime_error("wrong JPEG size");
      Slot* s;
      if (!free_.pop(s)) return;
      cv::Mat dst(bgr.rows, bgr.cols, CV_8UC3, s->input);
      cv::Mat rgb;
      cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
      cv::LUT(rgb, lut, dst);
      s->flush_input();
      s->id = j.id;
      s->t_start = j.t0;
      s->t_ready = now();
      det_q_.push(s);
    }
  }

  void dpu_stage() {
    Slot* s;
    while (det_q_.pop(s)) {
      gate_.wait();
      s->t_dpu0 = now();
      s->run();
      s->t_dpu1 = now();
      out_q_.push(s);
    }
  }

  void output_stage() {
    Slot* s;
    while (out_q_.pop(s)) {
      auto boxes = decode(*s, det_.in_dims[1], cfg_.conf, cfg_.iou, cfg_.max_det);
      const double t = now();
      // payload: 4 float ms (receive, wait for DPU, DPU, postprocess) then count x (x1,y1,x2,y2,score)
      std::vector<float> p = {float((s->t_ready - s->t_start) * 1e3), float((s->t_dpu0 - s->t_ready) * 1e3),
                              float((s->t_dpu1 - s->t_dpu0) * 1e3), float((t - s->t_dpu1) * 1e3)};
      for (auto& b : boxes) p.insert(p.end(), {b.x1, b.y1, b.x2, b.y2, b.score});
      const uint64_t id = s->id;
      free_.push(s);
      send(DETECT, id, boxes.size(), p.data(), p.size() * 4);
    }
  }

  void classify_stage() {
    ClsJob j;
    Slot& s = *cls_.slots[0];
    while (cls_q_.pop(j)) {
      const double t0 = now();
      std::vector<ClassResult> r;
      for (uint32_t i = 0; i < j.count; i++) {
        std::memcpy(s.input, j.data.data() + i * s.in_bytes, s.in_bytes);
        s.flush_input();
        s.run();
        r.push_back(classify(s, cfg_.unknown));
      }
      std::vector<char> p(4 + r.size() * sizeof(ClassResult));  // float ms, then results
      gate_.done();
      const float ms = float((now() - t0) * 1e3);
      std::memcpy(p.data(), &ms, 4);
      std::memcpy(p.data() + 4, r.data(), r.size() * sizeof(ClassResult));
      send(CLASSIFY, j.id, j.count, p.data(), p.size());
    }
  }

  // damaged message: answer with the negative time -1 and no result, so that the PC can skip the frame
  void reject(uint32_t type, uint64_t id) {
    std::cout << "CRC error, message skipped" << std::endl;
    const float p[4] = {-1, -1, -1, -1};
    send(type, id, 0, p, sizeof p);
  }

  void send(uint32_t type, uint64_t id, uint32_t count, const void* p, size_t n) {
    std::lock_guard<std::mutex> l(tx_);
    Header h{MAGIC, type, id, count, (uint32_t)n, crc32(p, n)};
    std::vector<char> b(sizeof h + n);
    std::memcpy(b.data(), &h, sizeof h);
    if (n) std::memcpy(b.data() + sizeof h, p, n);
    size_t o = 0;
    while (o < b.size()) {
      ssize_t k = ::send(fd_, b.data() + o, b.size() - o, MSG_NOSIGNAL);
      if (k <= 0) return;
      o += k;
    }
  }

  int fd_;
  Model &det_, &cls_;
  Config cfg_;
  Queue<Slot*> free_, det_q_, out_q_;
  Queue<ClsJob> cls_q_;
  Queue<JpegJob> jpg_q_;
  std::mutex tx_;
  Gate gate_;
  PowerMeter meter_;
};

static int serve(Model& det, Model& cls, const Config& cfg, int port) {
  int srv = ::socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (bind(srv, (sockaddr*)&a, sizeof a) || listen(srv, 1)) { perror("bind"); return 1; }
  std::cout << "listening on port " << port << std::endl;
  while (true) {
    int fd = accept(srv, nullptr, nullptr);
    if (fd < 0) continue;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    int idle = 5, intvl = 2, cnt = 3;  // notice a PC that disappeared
    unsigned user_ms = 10000;
    setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof one);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPIDLE, &idle, sizeof idle);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPINTVL, &intvl, sizeof intvl);
    setsockopt(fd, IPPROTO_TCP, TCP_KEEPCNT, &cnt, sizeof cnt);
    setsockopt(fd, IPPROTO_TCP, TCP_USER_TIMEOUT, &user_ms, sizeof user_ms);
    std::cout << "PC connected" << std::endl;
    Session(fd, det, cls, cfg).run();
    ::close(fd);
    std::cout << "PC disconnected" << std::endl;
  }
}

// ---------------------------------------------------------------- benchmark without network
static std::vector<char> read_file(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + p);
  return {std::istreambuf_iterator<char>(f), {}};
}

static std::string stats(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  double s = 0;
  for (double x : v) s += x;
  auto q = [&](double p) { return v[std::min(v.size() - 1, size_t(p * (v.size() - 1) + .5))]; };
  std::ostringstream o;
  o << "{\"mean\":" << s / v.size() << ",\"p50\":" << q(.5) << ",\"p95\":" << q(.95) << ",\"max\":" << v.back() << "}";
  return o.str();
}

// Frames and crops are read into RAM first; a frame "arrives" by memcpy into the DPU buffer, like a network receive.
static int bench(Model& det, Model& cls, const Config& cfg, char** av) {
  auto frames = read_file(av[0]), crops = read_file(av[1]);
  const bool pipe = std::string(av[2]) == "pipeline";
  const size_t fb = det.slots[0]->in_bytes, cb = cls.slots[0]->in_bytes, n = frames.size() / fb;
  std::vector<std::pair<uint32_t, const char*>> cr;  // crops.bin: for every frame: u32 count, count tensors
  for (size_t o = 0; o < crops.size();) {
    uint32_t k;
    std::memcpy(&k, &crops[o], 4);
    cr.push_back({k, &crops[o + 4]});
    o += 4 + k * cb;
  }
  if (cr.size() != n) throw std::runtime_error("frames and crops do not match");

  PowerMeter pm;
  pm.start();
  std::this_thread::sleep_for(std::chrono::seconds(5));
  pm.stop();
  const double idle = pm.watts();

  std::vector<double> t_in, t_dpu, t_post, t_cls, t_lat;
  std::mutex m;
  size_t signs = 0;
  auto classify_frame = [&](size_t i) {
    Slot& s = *cls.slots[0];
    const double a = now();
    for (uint32_t k = 0; k < cr[i].first; k++) {
      std::memcpy(s.input, cr[i].second + k * cb, cb);
      s.flush_input();
      s.run();
      classify(s, cfg.unknown);
      signs++;
    }
    t_cls.push_back((now() - a) * 1e3);
  };
  auto feed = [&](Slot* s, size_t i) {
    s->id = i;
    s->t_start = now();
    std::memcpy(s->input, &frames[i * fb], fb);
    s->flush_input();
    s->t_ready = now();
    t_in.push_back((s->t_ready - s->t_start) * 1e3);
  };
  auto post = [&](Slot* s) {
    const double a = now();
    decode(*s, det.in_dims[1], cfg.conf, cfg.iou, cfg.max_det);
    t_post.push_back((now() - a) * 1e3);
  };
  MemoryKeeper keeper;
  // warm up
  for (auto& s : det.slots) { std::memcpy(s->input, frames.data(), fb); s->flush_input(); s->run(); }

  pm.start();
  const double t0 = now();
  if (pipe) {
    Queue<Slot*> free_q, det_q, out_q;
    Queue<std::pair<size_t, double>> cls_q;
    Gate gate;
    for (auto& s : det.slots) free_q.push(s.get());
    std::thread in([&] { for (size_t i = 0; i < n; i++) { Slot* s; free_q.pop(s); feed(s, i); det_q.push(s); } det_q.close(); });
    std::thread dpu([&] {
      Slot* s;
      while (det_q.pop(s)) { gate.wait(); const double a = now(); s->run(); t_dpu.push_back((now() - a) * 1e3); out_q.push(s); }
      out_q.close();
    });
    std::thread out([&] {
      Slot* s;
      while (out_q.pop(s)) { post(s); size_t i = s->id; double a = s->t_start; free_q.push(s); gate.add(); cls_q.push({i, a}); }
      cls_q.close();
    });
    std::pair<size_t, double> j;
    while (cls_q.pop(j)) { classify_frame(j.first); gate.done(); t_lat.push_back((now() - j.second) * 1e3); }
    in.join(); dpu.join(); out.join();
  } else {
    Slot* s = det.slots[0].get();
    for (size_t i = 0; i < n; i++) {
      feed(s, i);
      const double a = now();
      s->run();
      t_dpu.push_back((now() - a) * 1e3);
      post(s);
      classify_frame(i);
      t_lat.push_back((now() - s->t_start) * 1e3);
    }
  }
  const double wall = now() - t0;
  pm.stop();
  std::ofstream o(av[3]);
  o << "{\"mode\":\"" << av[2] << "\",\"frames\":" << n << ",\"signs\":" << signs << ",\"fps\":" << n / wall
    << ",\"power_W\":" << pm.watts() << ",\"idle_W\":" << idle << ",\"power_samples\":" << pm.samples()
    << ",\"energy_mJ_per_frame\":" << pm.watts() * wall / n * 1e3 << ",\"ms\":{\"input_copy\":" << stats(t_in)
    << ",\"detector_dpu\":" << stats(t_dpu) << ",\"postprocess\":" << stats(t_post) << ",\"classify\":" << stats(t_cls)
    << ",\"latency\":" << stats(t_lat) << "}}\n";
  o.close();
  std::cout << std::ifstream(av[3]).rdbuf() << std::endl;
  return 0;
}

// ---------------------------------------------------------------- whole pipeline on the board, from a video file
// decode (FFmpeg, 4 threads) -> preprocess into the DPU buffer -> detector -> boxes -> crops -> classifier.
// Writes one JSON line per frame (time, boxes in frame pixels, class, confidence, known) and a timing summary.
struct VFrame {
  AVFrame* f = nullptr;
  double t = 0, t_dec = 0, t_pre = 0, t_dpu = 0, t_post = 0, t0 = 0;
  uint64_t i = 0;
  std::vector<Box> boxes;
  std::vector<int8_t> crops;
  std::vector<char> ok;  // per box: a crop was made
};

static int run_video(Model& det, Model& cls, const Config& cfg, const std::string& path, const std::string& json,
                     const std::string& lines) {
  // settings for measurements: TSR_DEC_THREADS (decoder, default 4), TSR_PRE_THREADS (preprocessing, default 1),
  // TSR_KEEPER (memory keeper against board freezes, default 1)
  auto env = [](const char* k, int d) { const char* v = std::getenv(k); return v ? std::atoi(v) : d; };
  const int dec_threads = env("TSR_DEC_THREADS", 4), pre_threads = env("TSR_PRE_THREADS", 1);
  VideoFile video(path, dec_threads);
  Pool pool(pre_threads);
  const int DH = det.in_dims[1], DW = det.in_dims[2], CS = cls.in_dims[1];
  const pre::Detector prep(video.width, video.height, DW, DH, det.in_fp);
  const size_t cb = cls.slots[0]->in_bytes;
  std::cout << path << ": " << video.codec_name << " " << video.width << "x" << video.height << " " << video.fps
            << " FPS, " << video.duration << " s" << std::endl;

  Queue<int> tokens;  // at most 6 decoded frames alive at once
  for (int k = 0; k < 6; k++) tokens.push(k);
  Queue<VFrame> frame_q, cls_q;
  Queue<Slot*> free_q, det_q, out_q;
  for (auto& s : det.slots) free_q.push(s.get());
  std::map<Slot*, VFrame> in_dpu;
  std::mutex m;
  Gate gate;
  std::unique_ptr<MemoryKeeper> keeper;
  if (env("TSR_KEEPER", 1)) keeper = std::make_unique<MemoryKeeper>();
  std::vector<double> t_dec, t_pre, t_dpu, t_post, t_cls, t_lat;
  size_t signs = 0, n = 0;
  std::ofstream out(lines);

  const double t0 = now();
  std::thread decoder([&] {
    for (uint64_t i = 0;; i++) {
      int tok;
      if (!tokens.pop(tok)) break;
      VFrame v;
      const double a = now();
      v.f = video.next(v.t);
      if (!v.f) break;
      v.t_dec = (now() - a) * 1e3;
      v.i = i;
      v.t0 = a;
      frame_q.push(std::move(v));
    }
    frame_q.close();
  });
  std::thread input([&] {
    VFrame v;
    while (frame_q.pop(v)) {
      Slot* s;
      if (!free_q.pop(s)) break;
      const double a = now();
      const int n = pool.size();
      pool.run([&](int k) { prep.run(v.f, s->input, DH * k / n, DH * (k + 1) / n); });
      s->flush_input();
      v.t_pre = (now() - a) * 1e3;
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
      { std::lock_guard<std::mutex> l(m); in_dpu[s].t_dpu = (now() - a) * 1e3; }
      out_q.push(s);
    }
    out_q.close();
  });
  std::thread output([&] {
    Slot* s;
    while (out_q.pop(s)) {
      const double a = now();
      VFrame v;
      { std::lock_guard<std::mutex> l(m); v = std::move(in_dpu[s]); in_dpu.erase(s); }
      v.boxes = decode(*s, DH, cfg.conf, cfg.iou, cfg.max_det);
      free_q.push(s);
      for (auto& b : v.boxes) {  // network pixels -> frame pixels (like tsr.preprocess.unletterbox)
        b.x1 = std::clamp(float((b.x1 - prep.left) / prep.r), 0.f, float(video.width));
        b.x2 = std::clamp(float((b.x2 - prep.left) / prep.r), 0.f, float(video.width));
        b.y1 = std::clamp(float((b.y1 - prep.top) / prep.r), 0.f, float(video.height));
        b.y2 = std::clamp(float((b.y2 - prep.top) / prep.r), 0.f, float(video.height));
      }
      v.crops.resize(v.boxes.size() * cb);
      for (size_t k = 0; k < v.boxes.size(); k++)
        v.ok.push_back(pre::crop(v.f, video.width, video.height, &v.boxes[k].x1, CS, v.crops.data() + k * cb));
      v.t_post = (now() - a) * 1e3;
      gate.add();
      cls_q.push(std::move(v));
    }
    cls_q.close();
  });
  VFrame v;
  Slot& c = *cls.slots[0];
  while (cls_q.pop(v)) {
    const double a = now();
    out << "{\"i\":" << v.i << ",\"t\":" << v.t << ",\"o\":[";
    for (size_t k = 0; k < v.boxes.size(); k++) {
      ClassResult r{-1, 0, 0};
      if (v.ok[k]) {
        std::memcpy(c.input, v.crops.data() + k * cb, cb);
        c.flush_input();
        c.run();
        r = classify(c, cfg.unknown);
        signs++;
      }
      const Box& b = v.boxes[k];
      out << (k ? "," : "") << "[" << b.x1 << "," << b.y1 << "," << b.x2 << "," << b.y2 << "," << b.score << "," << r.cls
          << "," << r.conf << "," << r.known << "]";
    }
    out << "]}\n";
    gate.done();
    t_cls.push_back((now() - a) * 1e3);
    t_dec.push_back(v.t_dec); t_pre.push_back(v.t_pre); t_dpu.push_back(v.t_dpu); t_post.push_back(v.t_post);
    t_lat.push_back((now() - v.t0) * 1e3);
    av_frame_free(&v.f);
    tokens.push(0);
    n++;
  }
  tokens.close();
  decoder.join(); input.join(); dpu.join(); output.join();
  const double wall = now() - t0;
  std::ofstream o(json);
  o << "{\"file\":\"" << path << "\",\"codec\":\"" << video.codec_name << "\",\"width\":" << video.width
    << ",\"height\":" << video.height << ",\"video_fps\":" << video.fps << ",\"decoder_threads\":" << dec_threads
    << ",\"preprocess_threads\":" << pre_threads << ",\"keeper\":" << (keeper ? 1 : 0) << ",\"frames\":" << n << ",\"signs\":" << signs
    << ",\"fps\":" << n / wall << ",\"ms\":{\"decode\":" << stats(t_dec) << ",\"preprocess\":" << stats(t_pre)
    << ",\"detector_dpu\":" << stats(t_dpu) << ",\"boxes_and_crops\":" << stats(t_post)
    << ",\"classify\":" << stats(t_cls) << ",\"latency\":" << stats(t_lat) << "}}\n";
  o.close();
  std::cout << std::ifstream(json).rdbuf() << std::endl;
  return 0;
}

// ---------------------------------------------------------------- live: the board's web app asks, the board does everything
// Text lines on 127.0.0.1 (only the web app on the board connects):
//   INFO <path>            -> {"codec":..,"h264":true,"width":..,"height":..,"fps":..,"duration":..}  or {"error":".."}
//   START <t> <path>       -> analysis from t on: one JSON line per frame (see live.hpp), {"end":..} last
//   POS <t>                    where the player is; the analysis stays at most 4 s ahead of it
//   STOP                       or closing the connection: ends the run
//   IMAGE <path>           -> {"width":..,"height":..,"o":[..],"ms":..}  or {"error":".."}  (see analyse_image)
// One run at a time (one DPU): a new START stops the running one, which ends with "stopped":true.
static bool send_line(int fd, const std::string& s) {
  std::string b = s + "\n";
  for (size_t o = 0; o < b.size();) {
    ssize_t k = ::send(fd, b.data() + o, b.size() - o, MSG_NOSIGNAL);
    if (k <= 0) return false;
    o += k;
  }
  return true;
}

static std::string json_str(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    if ((unsigned char)c >= 32) o += c;
  }
  return o + "\"";
}

static int serve_live(Model& det, Model& cls, const Config& cfg, const std::string& params, int port) {
  const smooth::Params sp = smooth::Params::load(params);
  std::mutex run_m;                  // held by the running analysis
  std::mutex cur_m;                  // protects cur
  std::shared_ptr<LiveRun> cur;      // the running analysis
  int srv = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(srv, (sockaddr*)&a, sizeof a) || listen(srv, 8)) { perror("bind"); return 1; }
  std::cout << "live engine on 127.0.0.1:" << port << std::endl;
  for (;;) {
    int fd = accept(srv, nullptr, nullptr);
    if (fd < 0) continue;
    std::thread([&, fd] {
      std::shared_ptr<LiveRun> mine;
      std::thread worker;
      std::string buf;
      char tmp[4096];
      auto end_run = [&] {
        if (!mine) return;
        mine->stop();
        worker.join();
        mine.reset();
      };
      for (;;) {
        size_t nl;
        while ((nl = buf.find('\n')) == std::string::npos) {
          ssize_t k = ::recv(fd, tmp, sizeof tmp, 0);
          if (k <= 0) goto closed;
          buf.append(tmp, k);
        }
        {
          std::string line = buf.substr(0, nl);
          buf.erase(0, nl + 1);
          if (!line.empty() && line.back() == '\r') line.pop_back();
          std::istringstream in(line);
          std::string cmd;
          in >> cmd;
          if (cmd == "POS") {
            double t;
            if (mine && in >> t) mine->set_pos(t);
          } else if (cmd == "STOP") {
            end_run();
          } else if (cmd == "INFO") {
            std::string path;
            std::getline(in >> std::ws, path);
            try {
              VideoFile v(path, 1);
              std::ostringstream o;
              o << "{\"codec\":" << json_str(v.codec_name) << ",\"h264\":" << (v.codec_name == "h264" ? "true" : "false")
                << ",\"width\":" << v.width << ",\"height\":" << v.height << ",\"fps\":" << v.fps << ",\"duration\":" << v.duration << "}";
              send_line(fd, o.str());
            } catch (const std::exception& e) {
              send_line(fd, "{\"error\":" + json_str(e.what()) + "}");
            }
          } else if (cmd == "IMAGE") {  // one image: the running video analysis, if any, is stopped first
            std::string path;
            std::getline(in >> std::ws, path);
            end_run();
            {
              std::lock_guard<std::mutex> l(cur_m);
              if (cur) cur->stop();
            }
            std::lock_guard<std::mutex> l(run_m);
            try {
              send_line(fd, analyse_image(det, cls, cfg, path));
            } catch (const std::exception& e) {
              send_line(fd, "{\"error\":" + json_str(e.what()) + "}");
            }
          } else if (cmd == "START") {
            double t = 0;
            std::string path;
            in >> t;
            std::getline(in >> std::ws, path);
            end_run();
            mine = std::make_shared<LiveRun>(det, cls, cfg, sp, path, t, [fd](const std::string& s) { return send_line(fd, s); });
            {
              std::lock_guard<std::mutex> l(cur_m);
              if (cur) cur->stop();  // another page's run: it ends with "stopped"
              cur = mine;
            }
            worker = std::thread([&, r = mine] {
              std::lock_guard<std::mutex> l(run_m);  // waits for the previous run to drain
              r->run();
              std::lock_guard<std::mutex> c(cur_m);
              if (cur == r) cur.reset();
            });
          }
        }
      }
    closed:
      end_run();
      ::close(fd);
    }).detach();
  }
}

// ---------------------------------------------------------------- stream: the camera is on the PC, the board does everything else
// The page opens a WebSocket straight to the engine (default 192.168.3.1:8001, the USB cable only) and sends its
// pictures (see stream.hpp). One run at a time: a new page stops the running one, which ends with "stopped":true.
static int serve_stream(Model& det, Model& cls, const Config& cfg, const std::string& params, int port, const std::string& addr) {
  smooth::Params sp = smooth::Params::load(params);
  std::mutex run_m;                  // held by the running analysis
  std::mutex cur_m;                  // protects cur
  std::shared_ptr<StreamRun> cur;
  int srv = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, addr.c_str(), &a.sin_addr) != 1) { std::cerr << "bad address " << addr << "\n"; return 1; }
  if (bind(srv, (sockaddr*)&a, sizeof a) || listen(srv, 8)) { perror("bind"); return 1; }
  std::cout << "stream engine on " << addr << ":" << port << std::endl;
  for (;;) {
    int fd = accept(srv, nullptr, nullptr);
    if (fd < 0) continue;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    std::thread([&, fd] {
      auto mine = std::make_shared<StreamRun>(det, cls, cfg, sp, fd);
      if (!mine->read_start()) {  // the page left before starting
        ::close(fd);
        return;
      }
      {
        std::lock_guard<std::mutex> l(cur_m);
        if (cur) cur->stop();  // another page's run
        cur = mine;
      }
      {
        std::lock_guard<std::mutex> l(run_m);  // waits for the previous run to release the DPU
        mine->run();
      }
      {
        std::lock_guard<std::mutex> c(cur_m);
        if (cur == mine) cur.reset();
      }
      ::shutdown(fd, SHUT_RDWR);
      ::close(fd);
    }).detach();
  }
}

// The board's camera: one page at a time (a new page takes over: the camera and the DPU go to the newest).
static int serve_camera(Model& det, Model& cls, const Config& cfg, const std::string& params, int port, const std::string& addr,
                        const std::string& dev) {
  smooth::Params sp = smooth::Params::load(params);
  std::mutex run_m;                  // held by the running analysis (it owns the camera and the DPU)
  std::mutex cur_m;                  // protects cur
  std::shared_ptr<CamRun> cur;
  int srv = socket(AF_INET, SOCK_STREAM, 0), one = 1;
  setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
  sockaddr_in a{};
  a.sin_family = AF_INET;
  a.sin_port = htons(port);
  if (inet_pton(AF_INET, addr.c_str(), &a.sin_addr) != 1) { std::cerr << "bad address " << addr << "\n"; return 1; }
  if (bind(srv, (sockaddr*)&a, sizeof a) || listen(srv, 8)) { perror("bind"); return 1; }
  // The C920e resets itself (kernel: "usb 1-1.1: reset high-speed USB device", no memory error before it) the first
  // time it streams after power-on (23 Dec): done here once, DPU idle and no page yet, so that the USB watch of the
  // first run (camrun.hpp), which stops everything at any reset, sees nothing.
  try {
    cam::Camera warm(dev, 1280, 720, 30);
    std::vector<uint8_t> j;
    int got = 0;
    for (const double end = now() + 3; got < 15 && now() < end;)
      if (warm.grab(j, 300) >= 0) got++;
    std::cout << "camera warmed up (" << got << " pictures)" << std::endl;
  } catch (const std::exception& e) {
    std::cout << "camera not warmed up: " << e.what() << std::endl;
  }
  std::this_thread::sleep_for(std::chrono::seconds(2));  // a reset takes about 1 s
  std::cout << "camera engine on " << addr << ":" << port << " (" << dev << ")" << std::endl;
  for (;;) {
    int fd = accept(srv, nullptr, nullptr);
    if (fd < 0) continue;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    std::thread([&, fd] {
      auto mine = std::make_shared<CamRun>(det, cls, cfg, sp, fd, dev);
      if (!mine->read_start()) {  // the page left before starting
        ::close(fd);
        return;
      }
      {
        std::lock_guard<std::mutex> l(cur_m);
        if (cur) cur->stop();  // another page's run
        cur = mine;
      }
      {
        std::lock_guard<std::mutex> l(run_m);  // waits for the previous run to release the camera and the DPU
        mine->run();
      }
      {
        std::lock_guard<std::mutex> c(cur_m);
        if (cur == mine) cur.reset();
      }
      ::shutdown(fd, SHUT_RDWR);
      ::close(fd);
    }).detach();
  }
}

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);
  if (argc < 5) { std::cerr << "see the header of main.cpp for usage\n"; return 2; }
  try {
    const std::string mode = argv[1];
    Model det(argv[2], 2), cls(argv[3], 1);  // 2 detector buffers: one is filled while the other runs
    const Config cfg = load_config(argv[4]);
    if (mode == "serve") return serve(det, cls, cfg, argc > 5 ? std::stoi(argv[5]) : 9000);
    if (mode == "bench" && argc == 9) return bench(det, cls, cfg, argv + 5);
    if (mode == "live" && argc >= 6) return serve_live(det, cls, cfg, argv[5], argc > 6 ? std::stoi(argv[6]) : 9100);
    if (mode == "video" && argc == 8) return run_video(det, cls, cfg, argv[5], argv[6], argv[7]);
    if (mode == "stream" && argc >= 6)
      return serve_stream(det, cls, cfg, argv[5], argc > 6 ? std::stoi(argv[6]) : 8001, argc > 7 ? argv[7] : "192.168.3.1");
    if (mode == "camera" && argc >= 6)
      return serve_camera(det, cls, cfg, argv[5], argc > 6 ? std::stoi(argv[6]) : 8101, argc > 7 ? argv[7] : "192.168.3.1",
                          argc > 8 ? argv[8] : "/dev/video0");
    std::cerr << "bad arguments\n";
    return 2;
  } catch (const std::exception& e) {
    std::cerr << "fatal: " << e.what() << std::endl;
    return 1;
  }
}
