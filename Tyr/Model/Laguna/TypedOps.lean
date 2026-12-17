import Tyr.Core.Typed.Neural

namespace Tyr.Laguna

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
def transposeMatrixBatch {b m n : Nat} {d : DType}
    (x : Tensor { device := device, shape := #[b, m, n], dtype := d }) : Tensor { device := device, shape := #[b, n, m], dtype := d } := x.transpose 1 2

def transposeAttention {b s h d : Nat} {dt : DType}
    (x : Tensor { device := device, shape := #[b, s, h, d], dtype := dt }) : Tensor { device := device, shape := #[b, h, s, d], dtype := dt } := x.transpose 1 2

def randnDynamic (shape : Shape) (device : Device := .CPU) (dtype : DType := .Float32) [DType.RealFloating dtype] : IO (Tensor { dtype := dtype, device := device, shape := shape }) := do
  pure ((← Tensor.randn (device := device) shape).castDType dtype)

end Tyr.Laguna
