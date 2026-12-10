import Tyr.Core.FFI.Basic

/-! Native bindings wrapped by `Tyr.Core.Typed.Inplace`. -/

namespace Tyr.Data.Native

/-- Raw ABI for the effectful inference clone. The shape argument is passed
for ABI compatibility only; the native side never reads it. -/
@[extern "lean_torch_clone_inference_io"]
opaque cloneInferenceIORaw (src : @& RawTensor) : IO RawTensor

@[extern "lean_torch_value_update_copies"]
opaque valueUpdateCopiesRaw : IO UInt64

@[extern "lean_torch_value_update_copy_bytes"]
opaque valueUpdateCopyBytesRaw : IO UInt64

end Tyr.Data.Native
