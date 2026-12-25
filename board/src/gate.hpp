// The classifier (1 ms per sign) goes before the next detector run (25 ms); otherwise every sign waits for a whole detector run.
#pragma once
#include <condition_variable>
#include <mutex>

class Gate {
 public:
  void add() { std::lock_guard<std::mutex> l(m_); pending_++; }  // a classifier job was queued
  void done() {
    { std::lock_guard<std::mutex> l(m_); pending_--; }
    cv_.notify_all();
  }
  void wait() {  // called before a detector run
    std::unique_lock<std::mutex> l(m_);
    cv_.wait_for(l, std::chrono::milliseconds(200), [&] { return pending_ <= 0; });  // limit: never block forever
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  int pending_ = 0;
};
