import Tyr.Core.Typed.Neural
import Tyr.Core.FFI.Neural
import Tyr.Lib.Module.LayerNorm
import Tyr.Core.TensorStruct.DeriveCast
open Tyr.Module

namespace Tyr.Flux

variable {device : Device} {dtype : DType}
def randomWeight (s : Shape) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Tensor { dtype := dtype, device := device, shape := s }) := do
  pure ((← Tensor.randn (device := device) s).castDType dtype)

def initLayerNorm (dim : Nat) (eps : Float := 1e-5) (train : Bool := true) (device : Device := .CPU) (dtype : DType := .Float32) :
    IO (LayerNorm (device := device) dim dtype) := do
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let weight := Tensor.onesFor { shape := #[dim], dtype, device }
  let bias := Tensor.zerosFor { shape := #[dim], dtype, device }
  if train then
    pure { weight := (← weight.parameter), bias := (← bias.parameter), eps := ⟨eps⟩ }
  else
    pure { weight, bias, eps := ⟨eps⟩ }

def transposeAttention {b s h d : Nat} {dt : DType} (x : Tensor { device := device, shape := #[b, s, h, d], dtype := dt }) : Tensor { device := device, shape := #[b, h, s, d], dtype := dt } := x.transpose 1 2

def fromAttention {b h s d : Nat} {dt : DType} (x : Tensor { device := device, shape := #[b, h, s, d], dtype := dt }) : Tensor { device := device, shape := #[b, s, h, d], dtype := dt } := x.transpose 1 2

def saveImagePPM {b h w : Nat} (image : Tensor { dtype := dtype, device := device, shape := #[b, 3, h, w] }) (path : System.FilePath) : IO Unit :=
  RawTensor.savePPM (image.to .CPU).raw path.toString

end Tyr.Flux
