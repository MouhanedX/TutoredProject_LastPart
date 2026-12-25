// Measured on this board: while the DPU runs the detector, the whole board (DPU and all four CPU cores, even real-time
// threads) randomly freezes for 50-500 ms. Light, steady CPU memory traffic removes nearly all of these freezes
// (live rate 25-30 -> 37-38 FPS). Idle cores, USB alone, receive path and busy loops without memory access were ruled
// out; the hardware cause is not proven. This thread reads 256 KB, then sleeps 0.2 ms. See results/stability/board_stops.txt.
#pragma once
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

class MemoryKeeper {
 public:
  MemoryKeeper() : buf_(8 << 20, 1), t_([this] { loop(); }) {}
  ~MemoryKeeper() { stop_ = true; t_.join(); }

 private:
  void loop() {
    size_t o = 0;
    while (!stop_) {
      long x = 0;
      for (int i = 0; i < 4096; i++, o = (o + 64) % buf_.size()) x += buf_[o];  // 4096 cache lines of 64 bytes
      sink_ = x;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
    }
  }
  std::vector<char> buf_;
  volatile long sink_ = 0;
  std::atomic<bool> stop_{false};
  std::thread t_;  // last: starts when everything above is ready
};
