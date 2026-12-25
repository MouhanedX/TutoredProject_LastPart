// DPU model wrapper: every Slot owns a VART runner with zero-copy (CMA) input and output buffers.
#pragma once
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <vart/runner_ext.hpp>
#include <vart/tensor_buffer.hpp>
#include <xir/attrs/attrs.hpp>
#include <xir/graph/graph.hpp>
#include <xir/tensor/tensor.hpp>

struct Slot {
  std::unique_ptr<vart::RunnerExt> runner;
  std::vector<vart::TensorBuffer*> in, out;
  int8_t* input = nullptr;
  std::vector<const int8_t*> output;
  size_t in_bytes = 0;
  std::vector<size_t> out_bytes;
  std::vector<std::vector<int>> out_dims;
  std::vector<int> out_fp;
  // frame bookkeeping
  uint64_t id = 0;
  double t_start = 0, t_ready = 0, t_dpu0 = 0, t_dpu1 = 0;

  void flush_input() { in[0]->sync_for_write(0, in_bytes); }
  void run() {
    auto job = runner->execute_async(in, out);
    if (runner->wait((int)job.first, -1) != 0) throw std::runtime_error("DPU execution failed");
    for (size_t i = 0; i < out.size(); i++) out[i]->sync_for_read(0, out_bytes[i]);
  }
};

class Model {
  // declared first so that they are destroyed after the runners
  std::unique_ptr<xir::Graph> graph_;
  std::unique_ptr<xir::Attrs> attrs_;

 public:
  Model(const std::string& path, int nslots) : graph_(xir::Graph::deserialize(path)), attrs_(xir::Attrs::create()) {
    const xir::Subgraph* dpu = nullptr;
    int n = 0;
    for (auto* s : graph_->get_root_subgraph()->children_topological_sort())
      if (s->has_attr("device") && s->get_attr<std::string>("device") == "DPU") dpu = s, n++;
    if (n != 1) throw std::runtime_error(path + ": expected exactly 1 DPU subgraph, found " + std::to_string(n));
    for (int k = 0; k < nslots; k++) {
      auto s = std::make_unique<Slot>();
      s->runner = vart::RunnerExt::create_runner(dpu, attrs_.get());
      s->in = s->runner->get_inputs();
      s->out = s->runner->get_outputs();
      auto* it = s->in[0]->get_tensor();
      s->in_bytes = it->get_data_size();
      in_dims = it->get_shape();
      in_fp = it->get_attr<int>("fix_point");
      std::vector<int> zero(it->get_shape().size(), 0);
      s->input = reinterpret_cast<int8_t*>(s->in[0]->data(zero).first);
      for (auto* o : s->out) {
        auto* t = o->get_tensor();
        s->out_dims.push_back(t->get_shape());
        s->out_bytes.push_back(t->get_data_size());
        s->out_fp.push_back(t->get_attr<int>("fix_point"));
        s->output.push_back(reinterpret_cast<const int8_t*>(o->data(std::vector<int>(t->get_shape().size(), 0)).first));
      }
      slots.push_back(std::move(s));
    }
  }
  std::vector<std::unique_ptr<Slot>> slots;
  std::vector<int> in_dims;
  int in_fp = 0;
};
