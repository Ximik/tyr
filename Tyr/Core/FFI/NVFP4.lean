import Tyr.Core.FFI.RawTensor

namespace Tyr.RawTensor

/-- Raw FFI binding. Call `Tyr.Quantization.NVFP4.GatedExperts.sum`, whose types
    carry the shapes, dtypes, device and sizes the kernel requires. Returns BF16
    `[tokens, hidden]`. -/
@[extern "lean_torch_nvfp4_expert_sum"]
opaque nvfp4ExpertSum!
    (x : @& RawTensor) (topIdx : @& RawTensor) (topW : @& RawTensor)
    (gatePacked : @& RawTensor) (gateScale : @& RawTensor) (gateGlobal : @& RawTensor)
    (upPacked : @& RawTensor) (upScale : @& RawTensor) (upGlobal : @& RawTensor)
    (downPacked : @& RawTensor) (downScale : @& RawTensor) (downGlobal : @& RawTensor)
    (numExperts : @& Nat) (moeInt : @& Nat) (hidden : @& Nat) (nativePrefill : Bool) : RawTensor

end Tyr.RawTensor
