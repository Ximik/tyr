#pragma once

#include <algorithm>
#include <optional>
#include <vector>

#include <ATen/SDPBackend.h>
#include <ATen/ops/_fused_sdp_choice.h>
#include <torch/torch.h>

#include "tyr_failure.h"

namespace tyr_ops {

enum class AttentionMaskKind { Padding, Edges };

// These bound temporary fallback scores/masks, rather than imposing a context
// limit. A single query row remains the minimum unit of work.
constexpr int64_t attention_query_chunk = 256;
constexpr int64_t attention_score_elements = 4 * 1024 * 1024;

inline bool has_fused_sdpa(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const std::optional<torch::Tensor>& mask, double dropout_p, bool causal,
    const std::optional<double>& scale, bool gqa) {
  // The selector has CPU/CUDA implementations. Other devices use the bounded
  // path below, letting their normal SDPA dispatcher choose the actual kernel.
  if (!q.is_cpu() && !q.is_cuda()) return false;
  const auto backend = at::_fused_sdp_choice(q, k, v, mask, dropout_p, causal, scale, gqa);
  return backend != static_cast<int64_t>(at::SDPBackend::math) &&
      backend != static_cast<int64_t>(at::SDPBackend::error);
}

// Q is [B, KV heads, G, Q, D]: the G query heads of a group attend their KV
// head of K/V [B, KV heads, K, D]; the result has Q's shape. The optional mask
// contains 0 for forbidden edges and nonzero for allowed edges: [B,K] padding or
// [B,Q,K] explicit edges, shared by all heads. Causality has SDPA's upper-left
// alignment, including rectangular Q/K lengths. A window is always causal and
// includes the current token (the historical GQAWindow contract).
inline torch::Tensor bounded_sdpa(
    const torch::Tensor& q, const torch::Tensor& k, const torch::Tensor& v,
    const std::optional<torch::Tensor>& mask, AttentionMaskKind mask_kind,
    double dropout_p, bool is_causal, const std::optional<double>& scale,
    std::optional<int64_t> window = std::nullopt) {
  TYR_CONTRACT(q.dim() == 5 && k.dim() == 4 && v.dim() == 4,
      "tyr::sdpa: Q must be rank-5 and K/V rank-4");
  TYR_CONTRACT(q.size(0) == k.size(0) && k.size(0) == v.size(0) &&
      q.size(1) == k.size(1) && k.size(1) == v.size(1) && k.size(2) == v.size(2),
      "tyr::sdpa: Q/K/V batch or KV shape mismatch");
  TYR_CONTRACT(!window || *window >= 0, "tyr::sdpa: window must be nonnegative");
  const auto batch = q.size(0), kv_heads = q.size(1), group = q.size(2);
  const auto q_len = q.size(3), kv_len = k.size(2), dim = q.size(4), value_dim = v.size(3);
  const bool causal = is_causal || window.has_value();
  std::optional<torch::Tensor> source_mask;
  if (mask && mask->defined()) {
    const bool padding = mask_kind == AttentionMaskKind::Padding;
    TYR_CONTRACT(mask->dim() == (padding ? 2 : 3) && mask->size(0) == batch &&
        mask->size(-1) == kv_len && (padding || mask->size(1) == q_len),
        "tyr::sdpa: mask must have shape [B,K] (padding) or [B,Q,K] (edges)");
    source_mask = mask->to(q.device());
  }
  const auto heads = q.flatten(1, 2);
  const auto ungroup = [&](const torch::Tensor& out, int64_t rows) {
    return out.view({batch, kv_heads, group, rows, value_dim});
  };
  // Keep implicit causality for fused kernels that accept native GQA. Backend
  // selection only reads user preferences; no process-global flags are changed.
  if (!source_mask && !window &&
      has_fused_sdpa(heads, k, v, std::nullopt, dropout_p, causal, scale, group > 1)) {
    return torch::scaled_dot_product_attention(
        heads, k, v, std::nullopt, dropout_p, causal, scale, group > 1)
        .unflatten(1, {kv_heads, group});
  }
  if (q_len == 0 || kv_len == 0 || batch == 0) {
    return torch::scaled_dot_product_attention(
        heads, k, v, std::nullopt, dropout_p, causal, scale, group > 1)
        .unflatten(1, {kv_heads, group});
  }
  // The math GQA implementation repeats K/V. With rows independent, a group's
  // query heads are query rows of its KV head: one call without GQA and without
  // a K/V copy. Implicit causality would misalign the stacked rows.
  if (!source_mask && !causal) {
    return ungroup(torch::scaled_dot_product_attention(
        q.reshape({batch, kv_heads, group * q_len, dim}), k, v,
        std::nullopt, dropout_p, false, scale), q_len);
  }
  // Account for scores across batch and heads. For window attention only the
  // keys reachable by this query chunk are passed to SDPA.
  const auto max_keys = window && *window > 0
      ? std::min(kv_len, *window + std::min(attention_query_chunk, q_len) - 1)
      : kv_len;
  const auto row_elements = std::max<int64_t>(1, batch * kv_heads * group * max_keys);
  const auto chunk = std::max<int64_t>(1,
      std::min(attention_query_chunk, attention_score_elements / row_elements));
  const auto index_options = torch::TensorOptions().dtype(torch::kLong).device(q.device());
  std::vector<torch::Tensor> pieces;
  for (int64_t start = 0; start < q_len; start += chunk) {
    const auto end = std::min(q_len, start + chunk);
    const auto rows_in_chunk = end - start;
    const auto key_end = causal ? std::min(kv_len, end) : kv_len;
    const auto key_start = window && *window > 0
        ? std::min(key_end, std::max<int64_t>(0, start - *window + 1)) : 0;
    std::optional<torch::Tensor> allowed;
    if (causal) {
      const auto rows = torch::arange(start, end, index_options).unsqueeze(1);
      const auto cols = torch::arange(key_start, key_end, index_options).unsqueeze(0);
      auto edges = cols <= rows;
      if (window) edges = edges & ((rows - cols) < *window);
      allowed = edges.unsqueeze(0).unsqueeze(0);
    }
    if (source_mask) {
      auto edges = source_mask->slice(-1, key_start, key_end);
      edges = mask_kind == AttentionMaskKind::Padding
          ? edges.unsqueeze(1).unsqueeze(2)
          : edges.slice(1, start, end).unsqueeze(1);
      edges = edges != 0;
      allowed = allowed ? (*allowed & edges) : edges;
    }
    // Stacked row g * rows_in_chunk + i is query position start + i of group head g.
    if (allowed && allowed->size(2) > 1 && group > 1) {
      const auto mask_batch = allowed->size(0), keys = allowed->size(3);
      allowed = allowed->unsqueeze(2)
          .expand({mask_batch, 1, group, rows_in_chunk, keys})
          .reshape({mask_batch, 1, group * rows_in_chunk, keys});
    }
    pieces.push_back(ungroup(torch::scaled_dot_product_attention(
        q.slice(3, start, end).reshape({batch, kv_heads, group * rows_in_chunk, dim}),
        k.slice(2, key_start, key_end), v.slice(2, key_start, key_end),
        allowed, dropout_p, false, scale), rows_in_chunk));
  }
  return torch::cat(pieces, 3);
}

} // namespace tyr_ops
