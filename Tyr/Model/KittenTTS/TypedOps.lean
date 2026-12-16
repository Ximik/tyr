import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct

namespace Tyr.KittenTTS

variable {device : Device}

def affine2d {batch input output : Nat}
    (x : Tensor { shape := #[batch, input], dtype := .Float32, device := device }) (w : Tensor { shape := #[output, input], dtype := .Float32, device := device })
    (bias : Tensor { shape := #[output], dtype := .Float32, device := device }) : Tensor { shape := #[batch, output], dtype := .Float32, device := device } :=
  Tensor.linear x w + (bias.reshape #[1, output]).broadcastTo #[batch, output]

def bmm {batch rows inner cols : Nat} (a : Tensor { shape := #[batch, rows, inner], dtype := .Float32, device := device })
    (b : Tensor { shape := #[batch, inner, cols], dtype := .Float32, device := device }) : Tensor { shape := #[batch, rows, cols], dtype := .Float32, device := device } :=
  (Tensor.bmm4d (a.reshape #[batch, 1, rows, inner])
    (b.reshape #[batch, 1, inner, cols])).reshape #[batch, rows, cols]

def uniformTensor (shape : Shape) (bounds : Interval) : IO (Tensor { shape := shape, dtype := .Float32, device := device }) := do
  Tensor.uniformLike (Tensor.zeros shape (device := device)) bounds

def randTensor (shape : Shape) (requiresGrad : Bool := false) (device : Device := .CPU) :
    IO (Tensor { shape := shape, dtype := .Float32, device := device }) := do
  let sample ← Tensor.uniformLike (Tensor.zeros shape (device := device))
  if requiresGrad then sample.parameter else pure sample

end Tyr.KittenTTS
