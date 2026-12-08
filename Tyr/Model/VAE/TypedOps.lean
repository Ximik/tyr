import Tyr.Core.Typed.Neural
import Tyr.Core.FFI.Neural
import Tyr.Core.TensorStruct.DeriveCast

namespace Tyr.VAE

variable {device : Device} {dtype : DType}
def groupNorm {b c h w : Nat} [DType.RealFloating dtype] (x : Tensor { dtype := dtype, device := device, shape := #[b, c, h, w] })
    (groups : Nat) (weight bias : Tensor { dtype := dtype, device := device, shape := #[c] }) (eps : Float)
    (_groups : 0 < groups ∧ groups ∣ c := by decide) : Tensor { dtype := dtype, device := device, shape := #[b, c, h, w] } :=
  Tensor.ofRaw! (RawTensor.groupNorm x.raw groups (some weight.raw) (some bias.raw) eps)

def upsample2 {b c h w : Nat} (x : Tensor { dtype := dtype, device := device, shape := #[b, c, h, w] }) : Tensor { dtype := dtype, device := device, shape := #[b, c, h * 2, w * 2] } :=
  if hEmpty : Shape.numel #[b, c, h * 2, w * 2] = 0 then Tensor.empty _ hEmpty
  else Tensor.ofRaw! (RawTensor.interpolate x.raw #[h * 2, w * 2] .nearest false)

end Tyr.VAE
