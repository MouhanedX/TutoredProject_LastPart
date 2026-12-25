// Small blocking queue used between the pipeline stages.
#pragma once
#include <condition_variable>
#include <deque>
#include <mutex>

template <class T>
class Queue {
 public:
  void push(T v) {
    { std::lock_guard<std::mutex> l(m_); q_.push_back(std::move(v)); }
    cv_.notify_one();
  }
  bool pop(T& v) {  // false when closed and empty
    std::unique_lock<std::mutex> l(m_);
    cv_.wait(l, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return false;
    v = std::move(q_.front());
    q_.pop_front();
    return true;
  }
  void close() {
    { std::lock_guard<std::mutex> l(m_); closed_ = true; }
    cv_.notify_all();
  }

 private:
  std::mutex m_;
  std::condition_variable cv_;
  std::deque<T> q_;
  bool closed_ = false;
};
