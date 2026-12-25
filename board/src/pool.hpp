// Persistent worker threads: run(f) calls f(k) for k = 0..n-1 (k = 0 on the calling thread) and waits for all of them.
// Used to split one frame's preprocessing over several cores without starting threads for every frame.
#pragma once
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class Pool {
 public:
  explicit Pool(int n) : n_(n < 1 ? 1 : n) {
    for (int k = 1; k < n_; k++) th_.emplace_back([this, k] { loop(k); });
  }
  ~Pool() {
    { std::lock_guard<std::mutex> l(m_); stop_ = true; gen_++; }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  void run(const std::function<void(int)>& f) {
    if (n_ == 1) return f(0);
    { std::lock_guard<std::mutex> l(m_); f_ = &f; left_ = n_ - 1; gen_++; }
    cv_.notify_all();
    f(0);
    std::unique_lock<std::mutex> l(m_);
    done_.wait(l, [this] { return left_ == 0; });
  }
  int size() const { return n_; }

 private:
  void loop(int k) {
    long seen = 0;
    for (;;) {
      const std::function<void(int)>* f;
      {
        std::unique_lock<std::mutex> l(m_);
        cv_.wait(l, [&] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
        f = f_;
      }
      (*f)(k);
      { std::lock_guard<std::mutex> l(m_); if (--left_ == 0) done_.notify_one(); }
    }
  }
  int n_;
  std::vector<std::thread> th_;
  std::mutex m_;
  std::condition_variable cv_, done_;
  const std::function<void(int)>* f_ = nullptr;
  int left_ = 0;
  long gen_ = 0;
  bool stop_ = false;
};
