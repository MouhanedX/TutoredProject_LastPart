// Look-ahead smoothing of the detections, on the board. C++ port of tsr/smoother.py (with the association part of
// tsr/tracker.py); same rules, same settings (smoother.txt is written from pc/smoother.json and pc/tracker.json).
//   push() one analysed frame (time in seconds, boxes in frame pixels); it returns the frames whose result is final:
//   those at least lookahead_s older than the newest frame, each with its shown signs (id, box, class or -1, confidence).
// Generic: times in seconds (any frame rate), distances relative to box size (any resolution).
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace smooth {

using Box4 = std::array<double, 4>;  // x1, y1, x2, y2

struct Params {
  // association (tracker.json)
  double iou = 0.25, centre = 0.8, drop_s = 0.5, smooth = 0.6;
  // look-ahead decision (smoother.json)
  double lookahead_s = 0.8, memory_s = 1.5, unknown_s = 0.5, min_density = 0.3, unknown_density = 0.75, min_votes = 1.2,
         min_share = 0.6, switch_ = 1.5, half_life_s = 0.8, box_s = 0.12;
  int min_hits = 3, unknown_hits = 6;
  // how old a frame is when its result is final; < 0: lookahead_s (video files). Live camera: short, the window then
  // holds mostly past frames (a causal decision but for this delay).
  double delay_s = -1;
  // "Unknown sign" is shown only when the detector itself is sure: mean detection score of the sign over the decision
  // window, and shorter side of its box in detector pixels (det_scale: detector pixels per frame pixel, set by the
  // caller). Signs with a name are not concerned. 0: no such rule (video files).
  double unknown_score = 0, unknown_side = 0, det_scale = 1;

  // "key value" lines; keys "tracker.<name>" and "smoother.<name>"; lines starting with # are comments
  static Params load(const std::string& path) {
    Params p;
    std::ifstream file(path);
    if (!file) throw std::runtime_error("cannot read " + path);
    std::stringstream f;
    for (std::string line; std::getline(file, line);)
      if (!line.empty() && line[0] != '#') f << line << '\n';
    std::string k;
    double v;
    std::map<std::string, double*> d = {{"tracker.iou", &p.iou}, {"tracker.centre", &p.centre}, {"tracker.drop_s", &p.drop_s},
                                        {"tracker.smooth", &p.smooth}, {"smoother.lookahead_s", &p.lookahead_s},
                                        {"smoother.memory_s", &p.memory_s}, {"smoother.unknown_s", &p.unknown_s},
                                        {"smoother.min_density", &p.min_density}, {"smoother.unknown_density", &p.unknown_density},
                                        {"smoother.min_votes", &p.min_votes}, {"smoother.min_share", &p.min_share},
                                        {"smoother.switch", &p.switch_}, {"smoother.half_life_s", &p.half_life_s},
                                        {"smoother.box_s", &p.box_s}, {"smoother.delay_s", &p.delay_s},
                                        {"smoother.unknown_score", &p.unknown_score},
                                        {"smoother.unknown_side", &p.unknown_side}};
    while (f >> k >> v) {
      if (d.count(k)) *d[k] = v;
      else if (k == "smoother.min_hits") p.min_hits = int(v);
      else if (k == "smoother.unknown_hits") p.unknown_hits = int(v);
    }
    return p;
  }
};

struct Detection { Box4 box; double score; int cls; double conf; bool known; };
struct Shown { int id; Box4 box; int cls; double conf; };

// ---------------------------------------------------------------- association (tsr/tracker.py)
class Tracker {
 public:
  explicit Tracker(const Params& p) : p_(p) {}
  // returns, for every detection, the id of its track
  std::vector<int> update(double t, const std::vector<Detection>& d) {
    std::vector<int> pairs = associate(d, t), ids(d.size());
    std::vector<int> seen;
    for (size_t j = 0; j < d.size(); j++) {
      Track* k;
      if (pairs[j] < 0) {
        tracks_.push_back(Track{next_id_++, d[j].box, {0, 0, 0, 0}, t});
        k = &tracks_.back();
      } else {
        k = &tracks_[pairs[j]];
        const double dt = std::max(t - k->t_seen, 1e-3);
        Box4 pr = k->predict(t), nb;
        for (int e = 0; e < 4; e++) {
          nb[e] = p_.smooth * d[j].box[e] + (1 - p_.smooth) * pr[e];
          k->vel[e] = .5 * k->vel[e] + .5 * std::clamp((nb[e] - k->box[e]) / dt, -4000.0, 4000.0);
        }
        k->box = nb;
      }
      k->t_seen = t;
      ids[j] = k->id;
    }
    std::vector<Track> alive;
    for (auto& k : tracks_)
      if (t - k.t_seen <= p_.drop_s) alive.push_back(k);
    tracks_ = std::move(alive);
    return ids;
  }

 private:
  struct Track {
    int id;
    Box4 box, vel;
    double t_seen;
    Box4 predict(double t) const {
      Box4 b;
      for (int e = 0; e < 4; e++) b[e] = box[e] + vel[e] * (t - t_seen);
      return b;
    }
  };
  // index of the matched track for every detection, -1 for none; best pairs first (IoU, else close centres)
  std::vector<int> associate(const std::vector<Detection>& d, double t) const {
    std::vector<int> out(d.size(), -1);
    const size_t T = tracks_.size(), D = d.size();
    if (!T || !D) return out;
    const double NEG = -1e300;  // "no pair"; not an infinity: the board is built with -ffast-math, which assumes none
    std::vector<double> s(T * D, NEG);
    for (size_t i = 0; i < T; i++) {
      const Box4 a = tracks_[i].predict(t);
      const double sa = std::sqrt(std::max(a[2] - a[0], 1.0) * std::max(a[3] - a[1], 1.0));
      for (size_t j = 0; j < D; j++) {
        const Box4& b = d[j].box;
        const double w = std::max(0.0, std::min(a[2], b[2]) - std::max(a[0], b[0]));
        const double h = std::max(0.0, std::min(a[3], b[3]) - std::max(a[1], b[1]));
        const double in = w * h, m = in / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - in + 1e-9);
        const double sb = std::sqrt(std::max(b[2] - b[0], 1.0) * std::max(b[3] - b[1], 1.0));
        const double dist = std::hypot((a[0] + a[2]) / 2 - (b[0] + b[2]) / 2, (a[1] + a[3]) / 2 - (b[1] + b[3]) / 2) / std::max(sa, sb);
        const bool similar = std::max(sa, sb) / std::min(sa, sb) < 1.6;
        s[i * D + j] = m >= p_.iou ? 1 + m : (dist < p_.centre && similar) ? 1 - dist : NEG;
      }
    }
    for (;;) {
      const size_t k = size_t(std::max_element(s.begin(), s.end()) - s.begin());  // first maximum, like numpy argmax
      if (s[k] <= NEG) break;
      const size_t i = k / D, j = k % D;
      out[j] = int(i);
      for (size_t x = 0; x < D; x++) s[i * D + x] = NEG;
      for (size_t x = 0; x < T; x++) s[x * D + j] = NEG;
    }
    return out;
  }
  const Params& p_;
  std::vector<Track> tracks_;
  int next_id_ = 0;
};

// ---------------------------------------------------------------- look-ahead decision (tsr/smoother.py)
class Smoother {
 public:
  explicit Smoother(const Params& p) : p_(p), tr_(p_) {}

  // track id of each detection of the last push (the id of the signs shown later)
  const std::vector<int>& last_ids() const { return last_ids_; }

  std::vector<std::pair<double, std::vector<Shown>>> push(double t, const std::vector<Detection>& d) {
    last_ids_ = tr_.update(t, d);
    const std::vector<int>& ids = last_ids_;
    for (size_t j = 0; j < d.size(); j++) {
      auto it = std::find_if(obs_.begin(), obs_.end(), [&](auto& o) { return o.first == ids[j]; });
      if (it == obs_.end()) { obs_.push_back({ids[j], {}}); it = obs_.end() - 1; }
      it->second.push_back({t, d[j].box, d[j].cls, d[j].conf, d[j].known, d[j].score});
    }
    frames_.push_back(t);
    waiting_.push_back(t);
    std::vector<std::pair<double, std::vector<Shown>>> out;
    const double delay = p_.delay_s < 0 ? p_.lookahead_s : p_.delay_s;
    while (!waiting_.empty() && waiting_.front() <= t - delay) {
      out.push_back({waiting_.front(), finish(waiting_.front())});
      waiting_.pop_front();
    }
    return out;
  }

  std::vector<std::pair<double, std::vector<Shown>>> flush() {
    std::vector<std::pair<double, std::vector<Shown>>> out;
    for (double t : waiting_) out.push_back({t, finish(t)});
    waiting_.clear();
    return out;
  }

 private:
  struct Obs { double t; Box4 box; int cls; double conf; bool known; double score; };

  std::vector<Shown> finish(double t) {
    const double old = t - std::max(p_.memory_s, p_.lookahead_s);
    while (!frames_.empty() && frames_.front() < old) frames_.pop_front();
    std::vector<Shown> shown;
    for (size_t q = 0; q < obs_.size();) {
      const int k = obs_[q].first;
      auto& o = obs_[q].second;
      while (!o.empty() && o.front().t < old) o.pop_front();
      if (o.empty()) {
        obs_.erase(obs_.begin() + q);
        cls_.erase(k);
        unk_.erase(k);
        continue;
      }
      q++;
      if (!(o.front().t <= t && t <= o.back().t)) continue;  // only between its observations: no start delay, no ghost
      std::vector<const Obs*> near;
      for (auto& x : o)
        if (std::abs(x.t - t) <= p_.lookahead_s) near.push_back(&x);
      if (int(near.size()) < p_.min_hits) continue;
      const double span = near.back()->t - near.front()->t;
      int n = 0;
      for (double f : frames_) n += f >= near.front()->t && f <= near.back()->t;
      if (near.size() < p_.min_density * n) continue;
      auto [c, conf] = vote(k, o, t);
      if (c < 0 && (near.size() < std::max<double>(p_.unknown_hits, p_.unknown_density * n) || span < p_.unknown_s)) continue;
      const Box4 b = box(o, t);
      if (c < 0 && !sure(k, near, b)) continue;
      shown.push_back({k, b, c, conf});
    }
    return dedupe(shown);
  }

  // An unknown sign the detector is sure of. Once shown it stays with a slightly lower score and size, so that it does
  // not blink around the limits.
  bool sure(int k, const std::vector<const Obs*>& near, const Box4& b) {
    double s = 0;
    for (auto* x : near) s += x->score;
    s /= near.size();
    const double side = std::min(b[2] - b[0], b[3] - b[1]) * p_.det_scale, f = unk_.count(k) ? .8 : 1;
    if (s < f * p_.unknown_score || side < f * p_.unknown_side) {
      unk_.erase(k);
      return false;
    }
    unk_.insert(k);
    return true;
  }

  std::pair<int, double> vote(int k, const std::deque<Obs>& o, double t) {
    std::vector<std::pair<int, double>> v;  // insertion order, like a Python dict
    for (auto& x : o) {
      if (!x.known) continue;
      auto it = std::find_if(v.begin(), v.end(), [&](auto& e) { return e.first == x.cls; });
      const double w = x.conf * std::pow(.5, std::abs(x.t - t) / p_.half_life_s);
      if (it == v.end()) v.push_back({x.cls, w});
      else it->second += w;
    }
    double total = 0;
    for (auto& e : v) total += e.second;
    auto get = [&](int c) { for (auto& e : v) if (e.first == c) return e.second; return -1.0; };
    int best = -1;
    double bv = -1;
    for (auto& e : v)
      if (e.second > bv) best = e.first, bv = e.second;
    const auto nit = cls_.find(k);
    const int now = nit == cls_.end() ? -1 : nit->second;
    const bool now_in = now >= 0 && get(now) >= 0;
    if (best >= 0 && bv >= p_.min_votes && bv >= p_.min_share * total) {
      if (now_in && best != now && bv < p_.switch_ * get(now)) best = now;
      cls_[k] = best;
    } else if (now_in && get(now) >= .25 * p_.min_votes && get(now) >= .4 * total) {
      best = now;
    } else {
      cls_.erase(k);
      return {-1, 0.0};
    }
    return {best, get(best) / total};
  }

  Box4 box(const std::deque<Obs>& o, double t) const {  // local linear fit of centre and log size, Gaussian weights in time
    const size_t n = o.size();
    std::vector<double> x(n), ax(n);
    std::vector<std::array<double, 4>> y(n);
    for (size_t i = 0; i < n; i++) {
      const Box4& b = o[i].box;
      x[i] = o[i].t - t;
      ax[i] = std::abs(x[i]);
      y[i] = {(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, std::log(std::max(b[2] - b[0], 1.0)), std::log(std::max(b[3] - b[1], 1.0))};
    }
    std::vector<double> sx = ax;
    std::sort(sx.begin(), sx.end());
    const double s = std::max(p_.box_s, 1.2 * sx[std::min<size_t>(2, n - 1)]);
    double sw = 0, mx = 0, var = 0;
    std::array<double, 4> my{0, 0, 0, 0}, slope{0, 0, 0, 0};
    std::vector<double> w(n);
    for (size_t i = 0; i < n; i++) { w[i] = std::exp(-.5 * (x[i] / s) * (x[i] / s)); sw += w[i]; mx += w[i] * x[i]; }
    mx /= sw;
    for (size_t i = 0; i < n; i++)
      for (int e = 0; e < 4; e++) my[e] += w[i] * y[i][e];
    for (int e = 0; e < 4; e++) my[e] /= sw;
    for (size_t i = 0; i < n; i++) var += w[i] * (x[i] - mx) * (x[i] - mx);
    if (var > 1e-9)
      for (int e = 0; e < 4; e++) {
        double c = 0;
        for (size_t i = 0; i < n; i++) c += w[i] * (x[i] - mx) * (y[i][e] - my[e]);
        slope[e] = c / var;
      }
    const double cx = my[0] - slope[0] * mx, cy = my[1] - slope[1] * mx;
    const double w2 = std::exp(my[2] - slope[2] * mx) / 2, h2 = std::exp(my[3] - slope[3] * mx) / 2;
    return {cx - w2, cy - h2, cx + w2, cy + h2};
  }

  static std::vector<Shown> dedupe(std::vector<Shown> s) {  // two tracks of one sign: keep the named / older one
    std::stable_sort(s.begin(), s.end(), [](const Shown& a, const Shown& b) {
      return std::make_pair(a.cls < 0, a.id) < std::make_pair(b.cls < 0, b.id);
    });
    std::vector<Shown> keep;
    for (auto& a : s) {
      const Box4& A = a.box;
      bool dup = false;
      for (auto& b : keep) {
        const Box4& B = b.box;
        const double w = std::min(A[2], B[2]) - std::max(A[0], B[0]), h = std::min(A[3], B[3]) - std::max(A[1], B[1]);
        if (w > 0 && h > 0 && w * h > .4 * std::min((A[2] - A[0]) * (A[3] - A[1]), (B[2] - B[0]) * (B[3] - B[1]))) { dup = true; break; }
      }
      if (!dup) keep.push_back(a);
    }
    return keep;
  }

  Params p_;
  Tracker tr_;
  std::vector<std::pair<int, std::deque<Obs>>> obs_;  // per track id, in order of first observation
  std::map<int, int> cls_;                            // class currently shown per track
  std::set<int> unk_;  // tracks now shown as unknown
  std::deque<double> frames_, waiting_;
  std::vector<int> last_ids_;
};

}  // namespace smooth
