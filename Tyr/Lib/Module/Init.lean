/-
  Tyr/Lib/Module/Init.lean

  Parameter initialization.
-/
import Tyr.Core.Typed
import Tyr.Core.Typed.Neural

namespace Tyr.Module

open Tyr

/-- Kaiming-like weight init: randn scaled by sqrt(2 / fanIn).
    The runtime factory produces Float32; the result is cast to `dtype`. -/
def initWeight (shape : Shape) (fanIn : Nat) (dtype : DType := .Float32) [DType.RealFloating dtype] (device : Device := .CPU) : IO (Tensor { device := device, shape := shape, dtype := dtype }) := do
  let std := Float.sqrt (2.0 / fanIn.toFloat)
  let w ← Tensor.randn shape (device := device)
  let w := Tensor.mulScalar w std
  let w := w.castDType dtype
  Tensor.parameter w

/-- Zero bias tensor with requires_grad=true. -/
def initBias (shape : Shape) (dtype : DType := .Float32) [DType.RealFloating dtype] (device : Device := .CPU) : IO (Tensor { device := device, shape := shape, dtype := dtype }) := do
  Tensor.parameter (Tensor.zerosFor { shape, dtype, device })

end Tyr.Module
