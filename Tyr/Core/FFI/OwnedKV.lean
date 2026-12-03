import Tyr.Core.FFI.Basic

/-! Native KV-cache update bindings wrapped by `Tyr.Core.Typed.Inplace`. -/

namespace Tyr.Data.Native

/-- Checked native slice update, consuming the destination reference. -/
@[extern "lean_torch_copy_slice_io"]
opaque copySliceIORaw (dst : RawTensor)
    (dim start : @& Nat) (src : @& RawTensor) : IO RawTensor

/-- Raw ABI for the effectful inference clone. The shape argument is passed
for ABI compatibility only; the native side never reads it. -/
@[extern "lean_torch_clone_inference_io"]
opaque cloneInferenceIORaw (src : @& RawTensor) : IO RawTensor

@[extern "lean_torch_value_update_copies"]
opaque valueUpdateCopiesRaw : IO UInt64

@[extern "lean_torch_value_update_copy_bytes"]
opaque valueUpdateCopyBytesRaw : IO UInt64

end Tyr.Data.Native
