#include <iostream>
#include <string>

#include "tyr_experts.h"

namespace {
using torch::Tensor;
using tyr_ops::GatedActivation;

Tensor activate(const Tensor& x, GatedActivation activation) {
  return activation == GatedActivation::Silu ? x * torch::sigmoid(x)
      : 0.5 * x * (1 + torch::tanh(0.7978845608028654 * (x + 0.044715 * x.pow(3))));
}

// Each pair's expert output, token by token and slot by slot, in Float64.
Tensor pair_outputs(const Tensor& x, const Tensor& gate, const Tensor& up, const Tensor& down,
                    const Tensor& ids, GatedActivation activation) {
  const auto x64 = x.to(torch::kDouble).cpu(), ids64 = ids.cpu();
  const auto g = gate.to(torch::kDouble).cpu(), u = up.to(torch::kDouble).cpu(), d = down.to(torch::kDouble).cpu();
  std::vector<Tensor> rows;
  for (int64_t t = 0; t < ids.size(0); ++t)
    for (int64_t j = 0; j < ids.size(1); ++j) {
      const auto e = ids64[t][j].item<int64_t>();
      const auto h = activate(g[e].matmul(x64[t]), activation) * u[e].matmul(x64[t]);
      rows.push_back(d[e].matmul(h));
    }
  return rows.empty() ? torch::zeros({0, down.size(1)}, torch::kDouble) : torch::stack(rows);
}

void close(const Tensor& actual, const Tensor& expected, double tolerance, const std::string& label) {
  TORCH_CHECK(actual.sizes() == expected.sizes(), label, ": shape");
  if (actual.numel() == 0) return;
  const auto error = (actual.to(torch::kDouble).cpu() - expected).abs().max().item<double>();
  TORCH_CHECK(error <= tolerance, label, ": max error ", error);
}

void check(const torch::Device& device, torch::ScalarType dtype, int64_t tokens, int64_t hidden,
           int64_t inter, GatedActivation activation, bool fused, const std::string& label) {
  constexpr int64_t experts = 6, k = 3;
  const auto options = torch::TensorOptions().dtype(dtype).device(device);
  const auto x = torch::randn({tokens, hidden}, options);
  Tensor gate, up;
  if (fused) {
    const auto gate_up = torch::randn({experts, 2 * inter, hidden}, options) / std::sqrt(hidden);
    gate = gate_up.slice(1, 0, inter);
    up = gate_up.slice(1, inter, 2 * inter);
  } else {
    gate = torch::randn({experts, inter, hidden}, options) / std::sqrt(hidden);
    up = torch::randn({experts, inter, hidden}, options) / std::sqrt(hidden);
  }
  const auto down = torch::randn({experts, hidden, inter}, options) / std::sqrt(inter);
  // Experts 4 and 5 receive no pair; token 0 sends two slots to the same expert.
  auto ids = torch::randint(0, 4, {tokens, k}, torch::TensorOptions().dtype(torch::kLong).device(device));
  if (tokens > 0) ids[0][1] = ids[0][0];
  const auto weights = torch::rand({tokens, k}, torch::TensorOptions().dtype(torch::kFloat).device(device));

  const auto expected_pairs = pair_outputs(x, gate, up, down, ids, activation);
  const auto expected = (expected_pairs * weights.to(torch::kDouble).cpu().reshape({-1, 1}))
      .view({tokens, k, hidden}).sum(1);
  const double tolerance = dtype == torch::kFloat ? 1e-4 : 0.05;
  // `gated_experts` takes neither backend without pairs.
  if (tokens > 0) {
    if (tyr_ops::grouped_experts_supported(x, gate))
      close(tyr_ops::expert_outputs_grouped(x, gate, up, down, ids, activation), expected_pairs, tolerance,
            label + " grouped");
    close(tyr_ops::expert_outputs_looped(x, gate, up, down, ids, activation), expected_pairs, tolerance,
          label + " looped");
  }
  const auto out = tyr_ops::gated_experts(x, gate, up, down, ids, weights, activation);
  TORCH_CHECK(out.scalar_type() == dtype && out.sizes() == x.sizes(), label, ": result dtype or shape");
  close(out, expected, tolerance, label);
}
} // namespace

int main(int argc, char** argv) {
  torch::manual_seed(29);
  const auto device = torch::Device(argc > 1 ? argv[1] : "cpu");
  for (const auto dtype : {torch::kFloat, torch::kBFloat16})
    for (const auto activation : {GatedActivation::Silu, GatedActivation::GeluTanh})
      for (const bool fused : {false, true}) {
        const auto label = std::string(c10::toString(dtype)) +
            (activation == GatedActivation::Silu ? " silu" : " gelu_tanh") + (fused ? " fused" : " separate");
        check(device, dtype, 7, 64, 32, activation, fused, label);
        check(device, dtype, 1, 64, 32, activation, fused, label + " one token");
        check(device, dtype, 0, 64, 32, activation, fused, label + " no tokens");
        check(device, dtype, 5, 60, 30, activation, fused, label + " unaligned");
      }
  std::cout << "Gated experts match the per-pair reference on " << device << '\n';
}
