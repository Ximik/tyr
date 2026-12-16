import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct.DeriveCast

namespace Tyr.VAE

variable {device : Device} {dtype : DType}
def upsample2 {b c h w : Nat} (x : Tensor { dtype := dtype, device := device, shape := #[b, c, h, w] }) : Tensor { dtype := dtype, device := device, shape := #[b, c, h * 2, w * 2] } :=
  Tensor.resize2d x (h * 2) (w * 2) .nearest

end Tyr.VAE
