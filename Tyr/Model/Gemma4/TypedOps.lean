import Tyr.Core.Typed.Neural

namespace Tyr.Gemma4

variable {device : Device} {dtype : DType}

def transposeAttention {b s h d : Nat} {dt : DType}
    (x : Tensor { device := device, shape := #[b, s, h, d], dtype := dt }) : Tensor { device := device, shape := #[b, h, s, d], dtype := dt } := x.transpose 1 2

def onesFloatOn {s : Shape} (device : Device) : Tensor { device := device, shape := s, dtype := .Float32 } :=
  (Tensor.ones s).to device

def zerosFloatOn {s : Shape} (device : Device) : Tensor { device := device, shape := s, dtype := .Float32 } :=
  Tensor.zeros s false device

end Tyr.Gemma4
