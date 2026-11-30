#pragma once

#include <lean/lean.h>

#ifdef __cplusplus
extern "C" {
#endif

// Borrow a Lean RawTensor handle across a shared-library boundary.
// On success, sets *err_out (if non-NULL) to NULL and returns an owning
// c10::TensorImpl* (refcount incremented) as void*, or NULL for an undefined
// tensor. On failure (e.g. non-tensor Lean object), sets *err_out to a static
// diagnostic message and returns NULL without throwing across the C ABI.
void* tyr_c_borrow_tensor_impl(b_lean_obj_arg o, const char** err_out);

// Wrap an owning c10::TensorImpl* (passed as void*, or NULL for an undefined
// tensor) in a Lean RawTensor external object. Transfers one strong reference
// from the caller to Lean (does not incref; Lean's finalizer will decref it)
// and increments Tyr's live-tensor gauge.
lean_object* tyr_c_give_tensor_impl(void* impl);

// Return Tyr's registered external class for RawTensor objects.
lean_external_class* tyr_c_tensor_external_class(void);

#ifdef __cplusplus
}
#endif
