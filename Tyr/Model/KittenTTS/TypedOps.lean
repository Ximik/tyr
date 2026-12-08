import Tyr.Core.Typed.Neural
import Tyr.Core.FFI.Neural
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

def uniformTensor (shape : Shape) (lo hi : Float) : IO (Tensor { shape := shape, dtype := .Float32, device := device }) := do
  Tensor.uniformLike (Tensor.zeros shape (device := device)) lo hi

def randTensor (shape : Shape) (requiresGrad : Bool := false) (device : Device := .CPU) :
    IO (Tensor { shape := shape, dtype := .Float32, device := device }) := do
  let sample ← Tensor.uniformLike (Tensor.zeros shape (device := device))
  if requiresGrad then sample.parameter else pure sample

def leakyRelu {s : Shape} (x : Tensor { shape := s, dtype := .Float32, device := device }) (slope : Float := 0.01) : Tensor { shape := s, dtype := .Float32, device := device } :=
  Tensor.ofRaw! (RawTensor.leakyRelu x.raw slope)
def floorTensor {s : Shape} (x : Tensor { shape := s, dtype := .Float32, device := device }) : Tensor { shape := s, dtype := .Float32, device := device } := Tensor.ofRaw! (RawTensor.floor x.raw)
def atan2Tensor {s : Shape} (y x : Tensor { shape := s, dtype := .Float32, device := device }) : Tensor { shape := s, dtype := .Float32, device := device } := Tensor.ofRaw! (RawTensor.atan2 y.raw x.raw)
def cumsumTensor {s : Shape} (x : Tensor { shape := s, dtype := .Float32, device := device }) (dim : Nat)
    (_axis : dim < s.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range")) :
    Tensor { shape := s, dtype := .Float32, device := device } := Tensor.ofRaw! (RawTensor.cumsum x.raw dim)

/-- How a 1-D resize reads between input frames. -/
inductive ResizeMode where
  | nearest
  | linear

def ResizeMode.toInterpolateMode : ResizeMode → InterpolateMode
  | .nearest => .nearest
  | .linear => .linear

def resizeTensor {batch channels frames : Nat} (x : Tensor { shape := #[batch, channels, frames], dtype := .Float32, device := device })
    (outFrames : Nat) (mode : ResizeMode)
    (_nonempty : outFrames = 0 ∨ 0 < frames := by omega) : Tensor { shape := #[batch, channels, outFrames], dtype := .Float32, device := device } :=
  if hEmpty : Shape.numel #[batch, channels, outFrames] = 0 then Tensor.empty _ hEmpty
  else Tensor.ofRaw! (RawTensor.interpolate x.raw #[outFrames] mode.toInterpolateMode false)

/-- Inverse of a one-sided STFT whose real and imaginary parts are packed in
the last axis. Frames `hopLength` apart overlap-add under windows of
`winLength`, so the hop is at most the window; native code rejects a window
whose overlapped squares sum to zero at a sample, and a rejection aborts. -/
def istftTensor (nFft hopLength winLength : Nat) {frames : Nat}
    (input : Tensor { shape := #[nFft / 2 + 1, frames, 2], dtype := .Float32, device := device })
    (window : Tensor { shape := #[winLength], dtype := .Float32, device := device }) (center normalized : Bool) (length : Nat)
    (_valid : 0 < hopLength ∧ hopLength ≤ winLength ∧ winLength ≤ nFft := by
      first | exact of_decide_eq_true rfl | (refine ⟨?_, ?_, ?_⟩ <;> omega)) :
    Tensor { shape := #[length], dtype := .Float32, device := device } :=
  Tensor.ofRaw! (RawTensor.istft input.raw nFft hopLength winLength window.raw center normalized length)

end Tyr.KittenTTS
