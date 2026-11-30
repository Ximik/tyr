#pragma once

#include <stdexcept>
#include <utility>

#include <lean/lean.h>
#include <torch/torch.h>

#include "tyr_c_api.h"

namespace tyr::ext {

// Borrow a Lean RawTensor from a downstream native library linked against libTyrC.
inline torch::Tensor borrowTensor(b_lean_obj_arg o) {
  const char* err = nullptr;
  void* raw = tyr_c_borrow_tensor_impl(o, &err);
  if (err != nullptr) {
    throw std::runtime_error(err);
  }
  if (raw == nullptr) {
    return torch::Tensor();
  }
  auto* impl = static_cast<c10::TensorImpl*>(raw);
  auto ptr = c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>::reclaim(impl);
  return torch::Tensor(std::move(ptr));
}

// Transfer a torch::Tensor to Lean from a downstream native library linked against libTyrC.
inline lean_object* giveTensor(torch::Tensor t) {
  auto* impl = t.unsafeGetTensorImpl();
  if (impl != nullptr) {
    c10::raw::intrusive_ptr::incref(impl);
  }
  return tyr_c_give_tensor_impl(static_cast<void*>(impl));
}

}  // namespace tyr::ext
