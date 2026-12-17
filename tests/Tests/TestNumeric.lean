import Tests.Assertions
import Tyr.Core.Typed
import Tyr.Core.Torch

open Tyr

example : DType.Numeric .Float32 := inferInstance
example : DType.Numeric .Complex128 := inferInstance
example {dtype : DType} [DType.RealFloating dtype] : DType.Numeric dtype := inferInstance

-- A quantized value needs a scale, and E8M0 has no zero.
example : True := by
  fail_if_success
    have _ : DType.Numeric .QInt8 := inferInstance
  fail_if_success
    have _ : DType.Numeric .QInt8 := ⟨by trivial⟩
  fail_if_success
    have _ : DType.Numeric .Float8E8M0FNU := inferInstance
  trivial

namespace Tests.TestNumeric

@[test]
def testConstantFactoriesOnCpu : IO Unit := do
  for dtype in DType.all do
    match DType.numeric? dtype with
    | .error _ => pure ()
    | .ok support =>
      let _ := support.down
      let zeros := Tensor.zerosFor ⟨#[2], dtype, .CPU⟩
      let ones := Tensor.onesFor ⟨#[2], dtype, .CPU⟩
      let eye := Tensor.eyeFor (n := 2) dtype
      LeanTest.assertEqual zeros.raw.dtype dtype
      LeanTest.assertEqual ones.raw.dtype dtype
      LeanTest.assertEqual eye.raw.dtype dtype
      LeanTest.assertEqual (zeros.toFloatArray) #[0.0, 0.0]
      LeanTest.assertEqual (ones.toFloatArray) #[1.0, 1.0]
      LeanTest.assertEqual (eye.toFloatArray) #[1.0, 0.0, 0.0, 1.0]

@[test]
def testConstantFactoriesOnAccelerators : IO Unit := do
  let check (device : Device) : IO Unit := do
    let tensor := Tensor.onesFor ⟨#[2], .Float32, device⟩
    LeanTest.assertTrue (tensor.raw.device == device)
    LeanTest.assertEqual (tensor.toFloatArray) #[1.0, 1.0]
  if ← cudaIsAvailable then check (← Device.cuda 0)
  if ← mpsIsAvailableStable then check (← Device.mps)

end Tests.TestNumeric
