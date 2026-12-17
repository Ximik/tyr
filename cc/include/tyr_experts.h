#pragma once

#include <vector>

#include <ATen/ops/_grouped_mm.h>
#include <torch/torch.h>

#include "tyr_failure.h"

namespace tyr_ops {

enum class GatedActivation { Silu, GeluTanh };

inline torch::Tensor gated_activation(const torch::Tensor& x, GatedActivation activation) {
  switch (activation) {
    case GatedActivation::Silu: return at::silu(x);
    case GatedActivation::GeluTanh: return at::gelu(x, "tanh");
  }
  TYR_CONTRACT(false, "tyr::experts: unknown activation");
}

// Each (token, slot) pair's expert output, rows in pair order t * k + j, in x's
// dtype. X [T,H], gate/up [E,I,H], down [E,H,I], ids [T,k] below E.

// One grouped GEMM per projection over the pairs sorted by expert; group sizes
// stay on the device.
inline torch::Tensor expert_outputs_grouped(
    const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor& up,
    const torch::Tensor& down, const torch::Tensor& ids, GatedActivation activation) {
  const auto k = ids.size(1), experts = gate.size(0);
  const auto flat = ids.reshape({-1});
  const auto [sorted, perm] = torch::sort(flat, /*stable=*/true, 0, false);
  const auto rows = x.index_select(0, perm.div(k, "floor"));
  const auto counts = torch::zeros({experts}, flat.options())
      .scatter_add(0, sorted, torch::ones_like(sorted));
  const auto offsets = counts.cumsum(0).to(torch::kInt);
  const auto hidden = gated_activation(at::_grouped_mm(rows, gate.transpose(1, 2), offsets), activation) *
      at::_grouped_mm(rows, up.transpose(1, 2), offsets);
  const auto out = at::_grouped_mm(hidden, down.transpose(1, 2), offsets);
  return torch::empty_like(out).index_copy(0, perm, out);
}

// One GEMM chain per expert present, with the pairs of each expert read on the host.
inline torch::Tensor expert_outputs_looped(
    const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor& up,
    const torch::Tensor& down, const torch::Tensor& ids, GatedActivation activation) {
  const auto k = ids.size(1), experts = gate.size(0);
  const auto host = ids.reshape({-1}).to(torch::kCPU, torch::kLong).contiguous();
  const auto* id = host.data_ptr<int64_t>();
  std::vector<std::vector<int64_t>> pairs(experts);
  for (int64_t p = 0; p < host.numel(); ++p) {
    TYR_CONTRACT(id[p] >= 0 && id[p] < experts, "tyr::experts: expert id out of range");
    pairs[id[p]].push_back(p);
  }
  auto out = torch::empty({host.numel(), down.size(1)}, x.options());
  const auto index = torch::TensorOptions().dtype(torch::kLong);
  for (int64_t e = 0; e < experts; ++e) {
    if (pairs[e].empty()) continue;
    const auto members = torch::tensor(pairs[e], index).to(x.device());
    const auto rows = x.index_select(0, members.div(k, "floor"));
    const auto hidden = gated_activation(rows.matmul(gate[e].t()), activation) * rows.matmul(up[e].t());
    out.index_copy_(0, members, hidden.matmul(down[e].t()));
  }
  return out;
}

// Whether `_grouped_mm` computes these experts: libtorch 2.10 takes these dtypes
// on CPU and on an H100 and requires row strides of whole 16-byte units.
inline bool grouped_experts_supported(const torch::Tensor& x, const torch::Tensor& gate) {
  const auto dtype = x.scalar_type();
  const auto element = static_cast<int64_t>(x.element_size());
  return (x.is_cpu() || x.is_cuda()) &&
      (dtype == torch::kFloat || dtype == torch::kBFloat16 || dtype == torch::kHalf) &&
      (x.size(1) * element) % 16 == 0 && (gate.size(1) * element) % 16 == 0;
}

// out[t] = Σ_j weights[t, j] · down[e] (act (gate[e] x[t]) * up[e] x[t]), e = ids[t, j]:
// each expert output in x's dtype, the weighted sum in Float32, the result in x's dtype.
inline torch::Tensor gated_experts(
    const torch::Tensor& x, const torch::Tensor& gate, const torch::Tensor& up,
    const torch::Tensor& down, const torch::Tensor& ids, const torch::Tensor& weights,
    GatedActivation activation) {
  TYR_CONTRACT(x.dim() == 2 && gate.dim() == 3 && up.sizes() == gate.sizes() && down.dim() == 3 &&
      ids.dim() == 2 && weights.sizes() == ids.sizes(),
      "tyr::experts: X [T,H], gate/up [E,I,H], down [E,H,I], ids/weights [T,k] expected");
  TYR_CONTRACT(gate.size(2) == x.size(1) && down.size(0) == gate.size(0) &&
      down.size(1) == x.size(1) && down.size(2) == gate.size(1) && ids.size(0) == x.size(0),
      "tyr::experts: shape mismatch");
  TYR_CONTRACT(gate.scalar_type() == x.scalar_type() && up.scalar_type() == x.scalar_type() &&
      down.scalar_type() == x.scalar_type() && ids.scalar_type() == torch::kLong,
      "tyr::experts: experts must have X's dtype and ids must be Int64");
  const auto tokens = x.size(0), k = ids.size(1), hidden = x.size(1);
  if (tokens * k == 0) return torch::zeros({tokens, hidden}, x.options());
  const auto outputs = grouped_experts_supported(x, gate)
      ? expert_outputs_grouped(x, gate, up, down, ids, activation)
      : expert_outputs_looped(x, gate, up, down, ids, activation);
  return (outputs.to(torch::kFloat) * weights.reshape({-1, 1}).to(torch::kFloat))
      .view({tokens, k, hidden}).sum(1).to(x.scalar_type());
}

} // namespace tyr_ops
