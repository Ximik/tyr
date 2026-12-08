import Tyr.Core.Typed.Neural

namespace Tyr.Gemma4

variable {device : Device} {dtype : DType}

def transposeAttention {b s h d : Nat} {dt : DType}
    (x : Tensor { device := device, shape := #[b, s, h, d], dtype := dt }) : Tensor { device := device, shape := #[b, h, s, d], dtype := dt } := x.transpose 1 2

def softcap {σ : StaticSpec} [DType.RealFloating σ.dtype] (x : Tensor σ) (cap : Float) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.softcap x.raw cap)

def onesFloatOn {s : Shape} (device : Device) : Tensor { device := device, shape := s, dtype := .Float32 } :=
  (Tensor.ones s).to device

def zerosFloatOn {s : Shape} (device : Device) : Tensor { device := device, shape := s, dtype := .Float32 } :=
  Tensor.zeros s false device

def avgPool2d {b c h w : Nat} [DType.RealFloating dtype]
    (x : Tensor { device := device, shape := #[b, c, h, w], dtype := dtype }) (pool : Nat)
    (_pool : 0 < pool := by first | exact of_decide_eq_true rfl | omega) :
    Tensor { device := device, shape := #[b, c, h / pool, w / pool], dtype := dtype } :=
  if hEmpty : Shape.numel #[b, c, h / pool, w / pool] = 0 then Tensor.empty _ hEmpty
  else Tensor.ofRaw! (RawTensor.avgPool2d x.raw #[pool, pool] #[pool, pool] #[0, 0])

end Tyr.Gemma4
