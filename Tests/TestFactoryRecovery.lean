import Tests.Assertions
import LeanTest
import Tyr.Lib.Module.RMSNorm
import Tyr.Model.Flux.TypedOps
import Tyr.Model.KittenTTS.TypedOps
import Tyr.Core.Torch

open Tyr

example : True := by
  fail_if_success have _ := Tensor.onesFor ⟨#[2], .QInt8, .CPU⟩
  fail_if_success have _ := Tensor.eyeFor (n := 2) .Float8E8M0FNU .CPU
  trivial

namespace Tests.TestFactoryRecovery

/-- Effectful factories reject shapes whose extents, contiguous strides or
element count leave the native int64 range; a zero extent does not exempt the
other axes' strides. -/
@[test]
def testEffectfulFactoryShapeValidation : IO Unit := do
  let invalid : Nat := 18446744073709551615
  Tests.assertThrows (Tensor.randn #[invalid])
  Tests.assertThrows (Tensor.randn #[0, 4294967296, 4294967296])
  let empty ← Tensor.randn #[4294967296, 0, 4294967296]
  LeanTest.assertEqual empty.runtimeShape #[4294967296, 0, 4294967296]

@[test]
def testModelConstantInitializers : IO Unit := do
  let norm ← Flux.initLayerNorm 2
  LeanTest.assertEqual (← norm.weight.toFloatArray) #[1.0, 1.0]
  LeanTest.assertEqual (← norm.bias.toFloatArray) #[0.0, 0.0]
  LeanTest.assertTrue norm.weight.requiresGrad

@[test]
def testRandomTemplateFactories : IO Unit := do
  let values ← KittenTTS.uniformTensor (device := .CPU) #[2] 0 1
  LeanTest.assertTrue ((← values.toFloatArray).all fun x => x >= 0 && x <= 1)
  LeanTest.assertEqual values.runtimeShape #[2]

/-- Device validation is a separate acquisition, before constructing tensors. -/
@[test]
def testDeviceAcquisitionPrecedesInitialization : IO Unit := do
  Tests.assertThrows (Device.cuda 128)

@[test]
def testPureConstantFactoriesPreserveSpecification : IO Unit := do
  let zeros := Tensor.zerosFor { shape := #[2], dtype := .Float64, device := .CPU }
  let ones := Tensor.onesFor { shape := #[2], dtype := .BFloat16, device := .CPU }
  LeanTest.assertEqual zeros.raw.dtype .Float64
  LeanTest.assertEqual ones.raw.dtype .BFloat16
  LeanTest.assertEqual (← zeros.toFloatArray) #[0.0, 0.0]
  LeanTest.assertEqual (← ones.toFloatArray) #[1.0, 1.0]
  LeanTest.assertTrue (!zeros.requiresGrad && !ones.requiresGrad)
  let single := Tensor.ones #[2]
  LeanTest.assertEqual single.raw.dtype .Float32
  Tests.assertThrows (DType.QInt8.acquireConstantSupport .CPU)
  let norm ← Module.RMSNorm.init 2 (dtype := .Float64)
  LeanTest.assertEqual norm.weight.raw.dtype .Float64
  LeanTest.assertTrue norm.weight.requiresGrad
  let identity := Tensor.eyeFor (n := 2) .Float64
  LeanTest.assertEqual identity.raw.dtype .Float64
  LeanTest.assertEqual (← identity.toFloatArray) #[1.0, 0.0, 0.0, 1.0]

end Tests.TestFactoryRecovery
