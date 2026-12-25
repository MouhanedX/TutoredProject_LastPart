// The Logitech C920e plugged into the board's USB port, read with V4L2 (driver uvcvideo, /dev/video0).
// The camera compresses each picture itself (MJPEG), so capturing costs the board one copy of a JPEG per picture.
// Its data comes isochronously (a fixed slot every 125 us that cannot wait): the DDR settings of tools/qos.sh must
// be applied while the DPU runs, otherwise the USB controller cannot write the data in time (see results/stability/hang_investigation.md).
#pragma once
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace cam {

class Camera {
 public:
  // Opens the device and starts streaming MJPEG at the size and rate asked for (the camera may choose the nearest
  // ones: see width(), height(), fps()). The camera keeps that rate in dim light (exposure auto priority off).
  // mains_hz (50 or 60, 0: off) sets the anti-flicker filter to the lights' frequency. Measured with the C920e under
  // 50 Hz lights: the wrong setting (60 Hz) made the pictures 3 to 5 times larger (424 kB instead of 70-130 kB at
  // 720p), so more USB traffic, longer decoding and more lost frames.
  Camera(const std::string& dev, int w, int h, int fps, int mains_hz = 50) : mains_hz_(mains_hz) {
    fd_ = ::open(dev.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd_ < 0 && errno == ENOENT)
      throw std::runtime_error("No camera on the board's USB port. Plug the Logitech into the board: the picture then starts by itself");
    if (fd_ < 0) throw std::runtime_error("cannot open the camera " + dev + ": " + std::strerror(errno));
    try {
      setup(w, h, fps);
    } catch (...) {
      release();
      throw;
    }
  }
  ~Camera() { release(); }
  Camera(const Camera&) = delete;
  Camera& operator=(const Camera&) = delete;

  int width() const { return w_; }
  int height() const { return h_; }
  double fps() const { return fps_; }
  const std::string& name() const { return name_; }
  int mains_hz() const { return mains_hz_; }

  // The C920e's manual exposures, measured while streaming (23 Dec): 1/2^n s only (312.5, 156.25, 78.1... in 100 us
  // units); any other value goes to the nearest one (200 -> 156, 300 -> 312). The longest that keeps the frame rate,
  // and at most 1/16 s (moving signs blur): 312.5 above 15 FPS, else 625. The page halves it and adds gain (the same
  // steps as with the camera on the PC). Under 50 Hz lights both are close to whole flicker periods.
  double max_exposure() const {
    const double frame = 10000.0 / (fps_ > 0 ? fps_ : 30);
    double e = 625;
    while (e > frame + 1e-6 && e > e_min_) e /= 2;
    return std::min(e, double(e_max_));
  }

  // The exposure (100 us units) and gain the camera's own automatic chose: the starting point for the page, so that
  // it starts right in any place. false if the camera does not tell.
  bool current(int& e, int& gain) {
    v4l2_control ce{V4L2_CID_EXPOSURE_ABSOLUTE, 0}, cg{V4L2_CID_GAIN, 0};
    if (ioctl(fd_, VIDIOC_G_CTRL, &ce) < 0 || ioctl(fd_, VIDIOC_G_CTRL, &cg) < 0) return false;
    e = ce.value;
    gain = cg.value;
    return true;
  }

  // Manual exposure, set by the page from what it sees (e: 100 us units, gain 0..255). Called from another thread
  // than grab(): V4L2 allows it (the driver locks its controls). Sends only what changed.
  void expose(int e, int gain) {
    e = std::max(e_min_, std::min(int(std::lround(max_exposure())), e));
    gain = std::max(g_min_, std::min(g_max_, gain));
    if (!manual_) {
      set(V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_MANUAL);
      manual_ = true;
      e_set_ = g_set_ = -1;
    }
    if (e != e_set_ && set(V4L2_CID_EXPOSURE_ABSOLUTE, e)) e_set_ = e;
    if (gain != g_set_ && set(V4L2_CID_GAIN, gain)) g_set_ = gain;
  }

  // Waits at most timeout_ms for the next picture. Returns its capture time (s, steady clock: the same clock as
  // now()) and its JPEG in out, or -1 on timeout. A picture the driver marked damaged comes back with out empty.
  double grab(std::vector<uint8_t>& out, int timeout_ms) {
    pollfd p{fd_, POLLIN, 0};
    const int r = ::poll(&p, 1, timeout_ms);
    if (r < 0 && errno != EINTR) fail("poll");
    if (r <= 0) return -1;
    v4l2_buffer b{};
    b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    b.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd_, VIDIOC_DQBUF, &b) < 0) {
      if (errno == EAGAIN || errno == EINTR) return -1;
      fail("the camera stopped (VIDIOC_DQBUF)");
    }
    const auto* d = static_cast<const uint8_t*>(bufs_.at(b.index).p);
    if (b.flags & V4L2_BUF_FLAG_ERROR || b.bytesused < 4) out.clear();
    else out.assign(d, d + b.bytesused);
    const double t = b.timestamp.tv_sec + b.timestamp.tv_usec * 1e-6;
    if (ioctl(fd_, VIDIOC_QBUF, &b) < 0) fail("VIDIOC_QBUF");
    return t;
  }

 private:
  struct Buf { void* p = MAP_FAILED; size_t n = 0; };

  [[noreturn]] static void fail(const std::string& what) {
    throw std::runtime_error("camera: " + what + ": " + std::strerror(errno));
  }

  bool set(uint32_t id, int value) {
    v4l2_control c{id, value};
    return ioctl(fd_, VIDIOC_S_CTRL, &c) == 0;
  }
  // a control's range; false if the camera does not have it
  bool range(uint32_t id, int& lo, int& hi) {
    v4l2_queryctrl q{};
    q.id = id;
    if (ioctl(fd_, VIDIOC_QUERYCTRL, &q) < 0 || (q.flags & V4L2_CTRL_FLAG_DISABLED)) return false;
    lo = q.minimum;
    hi = q.maximum;
    return true;
  }

  void setup(int w, int h, int fps) {
    v4l2_capability cap{};
    if (ioctl(fd_, VIDIOC_QUERYCAP, &cap) == 0) name_ = reinterpret_cast<const char*>(cap.card);
    range(V4L2_CID_EXPOSURE_ABSOLUTE, e_min_, e_max_);
    range(V4L2_CID_GAIN, g_min_, g_max_);
    set(V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_APERTURE_PRIORITY);  // automatic until the page sets it (maybe left
                                                                   // manual by a run that was killed)
    v4l2_format f{};
    f.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    f.fmt.pix.width = w;
    f.fmt.pix.height = h;
    f.fmt.pix.pixelformat = V4L2_PIX_FMT_MJPEG;
    f.fmt.pix.field = V4L2_FIELD_ANY;
    if (ioctl(fd_, VIDIOC_S_FMT, &f) < 0) fail("cannot set MJPEG");
    if (f.fmt.pix.pixelformat != V4L2_PIX_FMT_MJPEG) throw std::runtime_error("camera: it does not offer MJPEG");
    w_ = int(f.fmt.pix.width);
    h_ = int(f.fmt.pix.height);

    v4l2_streamparm sp{};
    sp.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    sp.parm.capture.timeperframe = {1, unsigned(fps)};
    if (ioctl(fd_, VIDIOC_S_PARM, &sp) == 0 && sp.parm.capture.timeperframe.numerator)
      fps_ = double(sp.parm.capture.timeperframe.denominator) / sp.parm.capture.timeperframe.numerator;

    v4l2_control c{V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0};  // keep the frame rate in dim light (else 15 FPS)
    ioctl(fd_, VIDIOC_S_CTRL, &c);                       // not every camera has it: no error
    v4l2_control pl{V4L2_CID_POWER_LINE_FREQUENCY, mains_hz_ == 50 ? V4L2_CID_POWER_LINE_FREQUENCY_50HZ
                                                   : mains_hz_ == 60 ? V4L2_CID_POWER_LINE_FREQUENCY_60HZ
                                                                     : V4L2_CID_POWER_LINE_FREQUENCY_DISABLED};
    ioctl(fd_, VIDIOC_S_CTRL, &pl);

    v4l2_requestbuffers rb{};
    rb.count = 4;
    rb.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    rb.memory = V4L2_MEMORY_MMAP;
    if (ioctl(fd_, VIDIOC_REQBUFS, &rb) < 0 || rb.count < 2) fail("VIDIOC_REQBUFS");
    bufs_.resize(rb.count);
    for (unsigned i = 0; i < rb.count; i++) {
      v4l2_buffer b{};
      b.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      b.memory = V4L2_MEMORY_MMAP;
      b.index = i;
      if (ioctl(fd_, VIDIOC_QUERYBUF, &b) < 0) fail("VIDIOC_QUERYBUF");
      bufs_[i].n = b.length;
      bufs_[i].p = mmap(nullptr, b.length, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, b.m.offset);
      if (bufs_[i].p == MAP_FAILED) fail("mmap");
      if (ioctl(fd_, VIDIOC_QBUF, &b) < 0) fail("VIDIOC_QBUF");
    }
    v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (ioctl(fd_, VIDIOC_STREAMON, &t) < 0) fail("VIDIOC_STREAMON");
    streaming_ = true;
  }

  void release() {
    if (fd_ < 0) return;
    if (streaming_) {
      v4l2_buf_type t = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      ioctl(fd_, VIDIOC_STREAMOFF, &t);
    }
    for (auto& b : bufs_)
      if (b.p != MAP_FAILED) munmap(b.p, b.n);
    bufs_.clear();
    if (manual_) set(V4L2_CID_EXPOSURE_AUTO, V4L2_EXPOSURE_APERTURE_PRIORITY);  // give the camera its automatic back
    ::close(fd_);
    fd_ = -1;
  }

  int fd_ = -1, w_ = 0, h_ = 0, mains_hz_ = 50;
  int e_min_ = 3, e_max_ = 2047, g_min_ = 0, g_max_ = 255;  // the C920e's ranges; read from the camera
  int e_set_ = -1, g_set_ = -1;
  double fps_ = 0;
  bool streaming_ = false, manual_ = false;
  std::string name_ = "Camera";
  std::vector<Buf> bufs_;
};

// Watches the kernel log for the USB host controller's warnings ("HC couldn't access mem fast enough", device
// resets...). With the DDR settings applied none come; if one does, the caller stops the camera and the DPU at once:
// on 20 Dec such errors were followed by a frozen board.
class UsbWatch {
 public:
  UsbWatch() {
    fd_ = ::open("/dev/kmsg", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd_ >= 0) lseek(fd_, 0, SEEK_END);  // only new messages
  }
  ~UsbWatch() {
    if (fd_ >= 0) ::close(fd_);
  }
  UsbWatch(const UsbWatch&) = delete;
  UsbWatch& operator=(const UsbWatch&) = delete;
  bool ok() const { return fd_ >= 0; }

  // Waits at most timeout_ms; returns the first USB host / camera message seen, or "".
  std::string wait(int timeout_ms) {
    if (fd_ < 0) return "";
    pollfd p{fd_, POLLIN, 0};
    if (::poll(&p, 1, timeout_ms) <= 0) return "";
    char rec[2048];
    for (;;) {
      const ssize_t n = ::read(fd_, rec, sizeof rec - 1);
      if (n < 0) {
        if (errno == EPIPE) continue;  // records overwritten meanwhile
        return "";
      }
      rec[n] = 0;
      const char* msg = std::strchr(rec, ';');
      if (!msg) continue;
      std::string m(msg + 1);
      if (const size_t e = m.find('\n'); e != std::string::npos) m.resize(e);
      for (const char* k : {"xhci", "reset high-speed", "uvcvideo", "usb 1-"})
        if (m.find(k) != std::string::npos) return m;
    }
  }

 private:
  int fd_ = -1;
};

}  // namespace cam
