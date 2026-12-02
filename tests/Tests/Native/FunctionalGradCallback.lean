import Tyr.Core.FFI.RawTensor

-- Callbacks for `tests/suites/native/test_functional_grad_callback.cpp`, compiled by Lean so
-- they carry its real ownership code.

open Tyr

@[export tyr_test_callback_sum] private def sumCallback
    (fallback : RawTensor) (inputs : Array RawTensor) : RawTensor :=
  match inputs[0]? with
  | some input => RawTensor.sum! input none false
  | none => fallback

@[export tyr_test_callback_identity] private def identityCallback
    (fallback : RawTensor) (inputs : Array RawTensor) : RawTensor :=
  inputs[0]?.getD fallback

@[export tyr_test_callback_throw] private def throwingCallback
    (fallback : RawTensor) (inputs : Array RawTensor) : RawTensor :=
  match inputs[0]? with
  | some input => RawTensor.reshape! input #[3]
  | none => fallback
