// Invalid calls into pure and checked exports, and contract violations in
// effectful ones, which `ioCall` does not turn into errors. Each must abort
// through Tyr's terminate handler;
// `tests/suites/native/run.py --tests tensor_errors` runs every case in its own process.
// Without arguments, prints `NAME<TAB>FRAGMENT` per case; with `--abort-case NAME`,
// runs that case.
#include "tensor_test_support.h"
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>

namespace {
struct AbortCase {
  std::string name;
  std::string fragment;
  std::function<void()> call;
};

Object notATensor() { return Object(lean_mk_string("not a tensor"), lean_dec); }

void crossEntropy(bool unreduced, bool integralLogits) {
  Object logits(integralLogits ? lean_torch_full_int(shape({2, 2}), 0)
                               : lean_torch_full(shape({2, 2}), 0, 0, cpuDevice()), lean_dec);
  Object labels(lean_torch_full_int(shape({2}), integralLogits ? 0 : 2), lean_dec);
  Object result(unreduced ? lean_torch_cross_entropy_none(logits.get(), labels.get())
                          : lean_torch_cross_entropy_2d(logits.get(), labels.get()), lean_dec);
}

void argmax(lean_object* input, uint64_t dim) {
  Object result(lean_torch_argmax(input, Nat(dim)), lean_dec);
}

void maxLast3d(Object input) {
  Object result(lean_torch_max_dim_3d(input.get(), Nat(2)), lean_dec);
}

void topK(Object input, uint64_t k) {
  Object result(lean_torch_topk_2d(input.get(), Nat(k), Nat(1)), lean_dec);
}

void reduce(lean_object* (*operation)(lean_object*, lean_object*, uint8_t), Object input, uint64_t axis) {
  Object result(operation(input.get(), some(shape({axis})), 0), lean_dec);
}

void binaryShapes(Binary operation) {
  auto a = full({2}, 6), b = full({3}, 2);
  Object result(operation(a.get(), b.get()), lean_dec);
}

void scalarFloat8(lean_object* (*operation)(lean_object*, double)) {
  auto input = cast(full({2}, 6).get(), tyr::lean::DType::Float8E4M3FN);
  Object result(operation(input.get(), 2), lean_dec);
}

void indexSelect(Object indices) {
  auto input = full({2}, 3.25);
  Object result(lean_torch_index_select(input.get(), Nat(0), indices.get()), lean_dec);
}

void attention(Object q, Object kv) {
  Object result(lean_torch_sdpa_gqa(q.get(), kv.get(), kv.get(), 0), lean_dec);
}

void resample(size_t count, uint64_t from, uint64_t to) {
  Object input(lean_alloc_array(count, count), lean_dec);
  for (size_t i = 0; i < count; ++i) lean_array_set_core(input.get(), i, lean_box_float(0.25));
  Object result(lean_torch_resample_soxr_hq(input.get(), Nat(from), Nat(to)), lean_dec);
}

void affineDType(bool weight) {
  auto input = full({1, 2, 2}, 3);
  auto w = weight ? cast(full({2, 2}, 2).get(), tyr::lean::DType::Float64) : full({2, 2}, 2);
  auto b = weight ? full({2}, 1) : cast(full({2}, 1).get(), tyr::lean::DType::Float64);
  Object result(lean_torch_affine3d(input.get(), w.get(), b.get()), lean_dec);
}

lean_object* cudaDevice(uint64_t index) {
  auto* device = lean_alloc_ctor(static_cast<unsigned>(tyr::lean::DeviceKind::CUDA), 1, 0);
  lean_ctor_set(device, 0, lean_uint64_to_nat(index));
  return device;
}

void dropout(lean_object* input, double probability) {
  Object result(lean_torch_dropout(input, probability, 1), lean_dec);
}

std::vector<AbortCase> cases() {
  std::vector<AbortCase> all;
  auto add = [&](std::string name, std::string fragment, std::function<void()> call) {
    all.push_back({std::move(name), std::move(fragment), std::move(call)});
  };
  for (bool unreduced : {false, true}) {
    const std::string loss = unreduced ? "crossEntropyNone" : "crossEntropy";
    add(loss + "-dtype", "real floating logits", [=] { crossEntropy(unreduced, true); });
    add(loss + "-label", "outside the class range", [=] { crossEntropy(unreduced, false); });
  }
  add("argmax-complex", "does not support complex", [] { argmax(cast(full({2, 3}, 7).get(), tyr::lean::DType::Complex64).get(), 1); });
  add("argmax-empty", "non-zero size", [] { argmax(full({2, 0}, 7).get(), 1); });
  add("argmax-wrapped-axis", "dim exceeds", [] { argmax(full({2, 3}, 7).get(), std::numeric_limits<uint64_t>::max()); });
  add("argmax-not-a-tensor", "borrowTensor", [] { argmax(notATensor().get(), 1); });
  add("maxLast3d-complex", "does not support complex", [] { maxLast3d(cast(full({1, 2, 3}, 7).get(), tyr::lean::DType::Complex64)); });
  add("maxLast3d-empty", "non-zero size", [] { maxLast3d(full({1, 2, 0}, 7)); });
  add("topKLast2d-complex", "does not support complex", [] { topK(cast(full({2, 3}, 7).get(), tyr::lean::DType::Complex64), 2); });
  add("topKLast2d-range", "k out of range", [] { topK(full({2, 3}, 7), 4); });
  add("topKLast2d-wrapped-k", "k exceeds", [] { topK(full({2, 3}, 7), std::numeric_limits<uint64_t>::max()); });
  add("sum-axis", "Dimension out of range", [] { reduce(lean_torch_sum, full({2}, 3), 1); });
  add("mean-axis", "Dimension out of range", [] { reduce(lean_torch_mean, full({2}, 3), 1); });
  add("mean-integral", "floating point or complex", [] { reduce(lean_torch_mean, Object(lean_torch_full_int(shape({2}), 3), lean_dec), 0); });
  add("sum-not-a-tensor", "borrowTensor", [] { reduce(lean_torch_sum, notATensor(), 0); });
  add("maxAll-empty", "numel() == 0", [] { auto input = full({0}, 3); Object r(lean_torch_max_all(input.get()), lean_dec); });
  add("relu-complex", "not supported for complex", [] {
    auto input = cast(full({2}, 3).get(), tyr::lean::DType::Complex64);
    Object r(lean_torch_tensor_relu(input.get()), lean_dec);
  });
  add("add-shape", "must match the size", [] { binaryShapes(lean_torch_tensor_add); });
  add("sub-shape", "must match the size", [] { binaryShapes(lean_torch_tensor_sub); });
  add("mul-shape", "must match the size", [] { binaryShapes(lean_torch_tensor_mul); });
  add("div-shape", "must match the size", [] { binaryShapes(lean_torch_div); });
  add("addScalar-float8", "not implemented for 'Float8_e4m3fn'", [] { scalarFloat8(lean_torch_add_scalar); });
  add("subScalar-float8", "not implemented for 'Float8_e4m3fn'", [] { scalarFloat8(lean_torch_sub_scalar); });
  add("mulScalar-float8", "not implemented for 'Float8_e4m3fn'", [] { scalarFloat8(lean_torch_mul_scalar); });
  add("divScalar-float8", "not implemented for 'Float8_e4m3fn'", [] { scalarFloat8(lean_torch_div_scalar); });
  add("where-float-condition", "boolean tensor", [] {
    auto a = full({2}, 3), b = full({2}, 8);
    Object r(lean_torch_where(a.get(), a.get(), b.get()), lean_dec);
  });
  for (const auto& [name, operation] : matrixOps)
    add(std::string(name) + "-bool", "not implemented for 'Bool'", [operation = operation] {
      auto input = cast(full({2, 2}, 2).get(), tyr::lean::DType::Bool);
      Object r(operation(input.get(), input.get()), lean_dec);
    });
  add("div-complex32-kernel", "ComplexHalf", [] {
    auto input = cast(full({2}, 3).get(), tyr::lean::DType::Complex32);
    Object r(lean_torch_div(input.get(), input.get()), lean_dec);
  });
  add("mm-mixed-dtype", "dtype", [] {
    auto real = full({2, 2}, 3);
    auto other = cast(real.get(), tyr::lean::DType::Float64);
    Object r(lean_torch_mm(real.get(), other.get()), lean_dec);
  });
  add("indexSelect-negative", "indexSelect index is out of range",
      [] { indexSelect(Object(lean_torch_full_int(shape({1}), std::numeric_limits<uint64_t>::max()), lean_dec)); });
  add("indexSelect-bounds", "indexSelect index is out of range",
      [] { indexSelect(Object(lean_torch_full_int(shape({1}), 2), lean_dec)); });
  add("indexSelect-float-indices", "requires Int64 or Int32 indices", [] { indexSelect(full({1}, 0)); });
  add("logicalAnd-shape", "must match the size", [] {
    auto a = full({2}, 6), b = full({3}, 2);
    Object r(lean_torch_logical_and(a.get(), b.get()), lean_dec);
  });
  add("cat-shape", "Sizes of tensors must match", [] {
    auto a = full({2, 2}, 3), b = full({3, 2}, 3);
    Object r(lean_torch_cat2(a.get(), b.get(), Nat(1)), lean_dec);
  });
  add("transpose-axis", "dimension out of range", [] {
    auto input = full({2, 3}, 4);
    Object r(lean_torch_transpose(input.get(), Nat(0), Nat(9)), lean_dec);
  });
  add("transpose-wrapped-axis", "dim1 exceeds", [] {
    auto input = full({2, 3}, 4);
    Object r(lean_torch_transpose(input.get(), Nat(0), Nat(std::numeric_limits<uint64_t>::max())), lean_dec);
  });
  add("svd-try-integral", "floating point or complex", [] {
    Object input(lean_torch_full_int(shape({2, 2}), 3), lean_dec);
    Object r(lean_torch_svd_try(input.get()), lean_dec);
  });
  add("svd-try-missing-kernel", "not implemented for", [] {
    auto input = cast(full({2, 2}, 1).get(), tyr::lean::DType::Complex32);
    Object r(lean_torch_svd_try(input.get()), lean_dec);
  });
  add("attention-rank", "rank-4", [] { attention(full({1, 1, 1, 2, 2}, 1), full({2, 2}, 1)); });
  add("attention-dtype", "Long", [] {
    attention(Object(lean_torch_full_int(shape({1, 1, 1, 2, 2}), 1), lean_dec),
              Object(lean_torch_full_int(shape({1, 1, 2, 2}), 1), lean_dec));
  });
  add("affine-weight-dtype", "must have the same dtype", [] { affineDType(true); });
  add("affine-bias-dtype", "must have the same dtype", [] { affineDType(false); });
  add("spectralNorm-integral", "floating point or complex", [] {
    Object input(lean_torch_full_int(shape({2, 2}), 3), lean_dec);
    Object r(lean_torch_spectral_norm_try(input.get()), lean_dec);
  });
  add("nuclearNorm-integral", "floating point or complex", [] {
    Object input(lean_torch_full_int(shape({2, 2}), 3), lean_dec);
    Object r(lean_torch_nuclear_norm_try(input.get()), lean_dec);
  });
  for (const auto& [name, operation] : unaryOps)
    add(std::string(name) + "-not-a-tensor", "borrowTensor", [operation = operation] {
      Object r(operation(notATensor().get()), lean_dec);
    });
  add("softmax-axis", "dimension out of range", [] { auto input = full({2}, 1); Object r(lean_torch_tensor_softmax(input.get(), Nat(9)), lean_dec); });
  add("logSoftmax-axis", "dimension out of range", [] { auto input = full({2}, 1); Object r(lean_torch_log_softmax(input.get(), Nat(9)), lean_dec); });
  add("gelu-complex", "not implemented for 'ComplexFloat'", [] {
    auto input = cast(full({2}, 1).get(), tyr::lean::DType::Complex64);
    Object r(lean_torch_tensor_gelu(input.get()), lean_dec);
  });
  add("pow-float8", "not implemented for 'Float8_e4m3fn'", [] {
    auto input = cast(full({2}, 1).get(), tyr::lean::DType::Float8E4M3FN);
    Object r(lean_torch_pow(input.get(), 2), lean_dec);
  });
  add("xxt-rank", "xxt requires a 2D or 3D tensor", [] { auto v = full({2}, 1); Object r(lean_torch_xxt(v.get()), lean_dec); });
  add("baPlusCaa-rank", "baPlusCaa requires a 2D or 3D tensor", [] { auto v = full({2}, 1); Object r(lean_torch_ba_plus_cAA(v.get(), 1, 1), lean_dec); });
  add("baPlusCaa-square", "requires square matrices", [] { auto m = full({2, 3}, 1); Object r(lean_torch_ba_plus_cAA(m.get(), 1, 1), lean_dec); });
  add("newtonSchulzStep-rank", "newtonSchulzStep requires a 2D or 3D tensor", [] {
    auto v = full({2}, 1); Object r(lean_torch_newton_schulz_step(v.get(), 1, 1, 1), lean_dec);
  });
  add("muonOrthogonalize-rank", "muonOrthogonalize requires tensor rank >= 2", [] {
    auto v = full({2}, 1); Object r(lean_torch_muon_orthogonalize(v.get(), Nat(1)), lean_dec);
  });
  add("resample-zero-source-rate", "sample rates must be non-zero", [] { resample(1, 0, 24000); });
  add("resample-zero-target-rate", "sample rates must be non-zero", [] { resample(1, 24000, 0); });
  add("resample-wrapped-rate", "target_sr exceeds", [] { resample(1, 1, std::numeric_limits<uint64_t>::max()); });
  add("resample-output-length", "output length exceeds the native array limit", [] {
    resample(1, 1, (std::numeric_limits<size_t>::max() - sizeof(lean_array_object)) / sizeof(void*) + 1);
  });
  add("lt-shape", "must match the size", [] { binaryShapes(lean_torch_lt); });
  add("ge-shape", "must match the size", [] { binaryShapes(lean_torch_ge); });
  add("rmsNormWeighted-shape", "must match the size", [] {
    auto input = full({2, 2}, 3), weight = full({3}, 2);
    Object r(lean_torch_rms_norm_weighted(input.get(), weight.get(), 0), lean_dec);
  });
  add("ioCall-contract", "contract test error", [] {
    Object r(tyr::ioCall("test", []() -> lean_object* {
      TYR_CONTRACT(false, "contract test error");
    }), lean_dec);
  });
  add("ioCall-standard-exception", "standard test error", [] {
    Object r(tyr::ioCall("test", []() -> lean_object* {
      throw std::runtime_error("standard test error");
    }), lean_dec);
  });
  add("randint-empty-range", "expects 'from' to be less than 'to'", [] {
    Object r(lean_torch_randint(3, 3, shape({4}), cpuDevice()), lean_dec);
  });
  add("randint-device", "CUDA device index exceeds", [] {
    Object r(lean_torch_randint(3, 4, shape({4}), cudaDevice(std::numeric_limits<uint64_t>::max())), lean_dec);
  });
  add("randn-device", "CUDA device index exceeds", [] {
    Object r(lean_torch_randn(shape({4}), 0, cudaDevice(std::numeric_limits<uint64_t>::max())), lean_dec);
  });
  add("randn-size", "Storage size calculation overflowed", [] {
    Object r(lean_torch_randn(shape({std::numeric_limits<uint64_t>::max()}), 0, cpuDevice()), lean_dec);
  });
  add("uniformLike-reversed-bounds", "finite bounds with lo <= hi", [] {
    auto reference = full({2}, 0);
    Object r(lean_torch_uniform_like(shape({2}), reference.get(), 1, -1), lean_dec);
  });
  add("dropout-negative-probability", "dropout probability has to be between 0 and 1", [] { dropout(full({4}, 7).get(), -0.5); });
  add("dropout-excessive-probability", "dropout probability has to be between 0 and 1", [] { dropout(full({4}, 7).get(), 1.5); });
  add("dropout-nan-probability", "dropout probability has to be between 0 and 1", [] {
    dropout(full({4}, 7).get(), std::numeric_limits<double>::quiet_NaN());
  });
  add("dropout-not-a-tensor", "borrowTensor", [] { dropout(notATensor().get(), 0.5); });
  add("attentionIO-probability", "dropout must be finite and in [0, 1]", [] {
    auto q = full({1, 1, 2, 2}, 1);
    Object r(lean_torch_sdpa_4d_io(q.get(), q.get(), q.get(), 1.5, 0), lean_dec);
  });
  add("backward-cotangent-shape", "the cotangent must have the output's shape", [] {
    auto output = full({2}, 1), cotangent = full({3}, 1);
    Object r(lean_torch_backward_unit(output.get(), cotangent.get(), 0, 0), lean_dec);
  });
  add("grad-cotangent-shape", "the cotangent must have the output's shape", [] {
    auto output = full({2}, 1), input = full({2}, 1), cotangent = full({3}, 1);
    Object r(lean_torch_tensor_grad(output.get(), input.get(), cotangent.get(), 0, 0), lean_dec);
  });
  add("savePPM-channels", "PPM requires 3 channels", [] {
    auto image = full({1, 2, 2, 2}, 0);
    Object path(lean_mk_string("/tyr-nonexistent-runtime-test-directory/image.ppm"), lean_dec);
    Object r(lean_torch_save_ppm(image.get(), path.get()), lean_dec);
  });
  add("audioInput-zero-sample-rate", "sample_rate/channels must be > 0", [] {
    Object r(lean_tyr_audio_input_start(lean_box(0), lean_box(1), lean_box(100)), lean_dec);
  });
  auto integral = [] { return Object(lean_torch_full_int(shape({2, 2}), 3), lean_dec); };
  add("rowNorms-integral", "floating point or complex", [=] { auto i = integral(); Object r(lean_torch_row_norms(i.get()), lean_dec); });
  add("svdvals-integral", "floating point or complex", [=] { auto i = integral(); Object r(lean_torch_svdvals_try(i.get()), lean_dec); });
  add("l2Norm-integral", "floating point or complex", [=] { auto i = integral(); lean_torch_l2_norm(i.get()); });
  add("frobeniusNorm-integral", "floating point or complex", [=] { auto i = integral(); lean_torch_frobenius_norm(i.get()); });
  add("maxRowNorm-integral", "floating point or complex", [=] { auto i = integral(); lean_torch_max_row_norm(i.get()); });
  return all;
}
}  // namespace

int main(int argc, char** argv) {
  lean_initialize();
  const auto all = cases();
  if (argc == 1) {
    for (const auto& c : all) std::cout << c.name << '\t' << c.fragment << '\n';
    return 0;
  }
  if (argc == 3 && std::string(argv[1]) == "--abort-case") {
    for (const auto& c : all)
      if (c.name == argv[2]) { c.call(); return 0; }
    std::cerr << "unknown abort case: " << argv[2] << '\n';
    return 2;
  }
  std::cerr << "usage: " << argv[0] << " [--abort-case NAME]\n";
  return 2;
}
