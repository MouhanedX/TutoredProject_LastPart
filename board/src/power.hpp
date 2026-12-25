// Board power: sum of the 10 output rails of the two IRPS5401 regulators (found by label; a full read takes ~22 ms).
#pragma once
#include <atomic>
#include <chrono>
#include <fstream>
#include <glob.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

inline double now() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

class PowerMeter {
 public:
  PowerMeter() {
    glob_t g;
    if (glob("/sys/class/hwmon/hwmon*/power*_label", 0, nullptr, &g) == 0)
      for (size_t i = 0; i < g.gl_pathc; i++) {
        std::string p = g.gl_pathv[i], label;
        std::ifstream(p) >> label;
        if (label.rfind("pout", 0) == 0) rails_.push_back(p.substr(0, p.size() - 5) + "input");
      }
    globfree(&g);
  }
  ~PowerMeter() { stop(); }
  void start() {
    stop();
    joules_ = 0; samples_ = 0; t0_ = last_t_ = now(); last_w_ = read();
    run_ = true;
    th_ = std::thread([this] {
      while (run_) {
        const double w = read(), t = now();
        joules_ += .5 * (w + last_w_) * (t - last_t_);
        last_w_ = w; last_t_ = t; samples_++;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
  }
  void stop() {
    run_ = false;
    if (th_.joinable()) th_.join();
  }
  double watts() const { return last_t_ > t0_ ? joules_ / (last_t_ - t0_) : 0; }
  int samples() const { return samples_; }
  size_t rails() const { return rails_.size(); }

 private:
  double read() {
    double w = 0, v;
    for (auto& r : rails_) { std::ifstream f(r); if (f >> v) w += v * 1e-6; }
    return w;
  }
  std::vector<std::string> rails_;
  std::thread th_;
  std::atomic<bool> run_{false};
  double joules_ = 0, t0_ = 0, last_t_ = 0, last_w_ = 0;
  int samples_ = 0;
};
