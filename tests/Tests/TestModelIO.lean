/-
  Tests/TestModelIO.lean

  Tests for Model Parameter serialization and structure traversal using TensorStruct.
-/
import Tests.Assertions
import Tyr.Core.Typed.Neural
import Tyr.Lib.Checkpoint.Snapshot
import Examples.NanoChat.GPT
import LeanTest

open Tyr
open Examples.NanoChat.GPT

/-- Helper to flatten model to a list of tensors -/
def flattenModel [TensorStruct α] (model : α) : List (Sigma Tensor) :=
  TensorStruct.fold (fun {s} t acc => (⟨s, t⟩ : Sigma Tensor) :: acc) [] model |>.reverse

/-- Helper to count elements in flattened model -/
def countElements (flat : List (Sigma Tensor)) : Nat :=
  flat.foldl (fun acc ⟨s, _⟩ => acc + s.shape.foldl (fun p d => p * d) 1) 0

/-- A model small enough to build in a test. -/
private def tinyConfig : Config := {
  sequenceLen := 8, vocabSize := 10, nLayer := 1, nHead := 1, nKvHead := 1, halfHeadDim := 12 }

@[test]
def testParameterUpdate : IO Unit := do
  -- Verify we can map over parameters to update them (simulating optimizer step or loading)
  let cfg := tinyConfig

  let params ← GPT.init cfg .Float32 .CPU
  
  -- Apply update: p = p + 1
  let updatedParams := FloatingTensorStruct.map (fun t => Tensor.addScalar t 1.0) params
  
  -- Check one tensor to verify update
  let embedSumOriginal := Tensor.item (Tensor.sumAll params.wte)
  let embedSumUpdated := Tensor.item (Tensor.sumAll updatedParams.wte)
  
  let diff := embedSumUpdated - embedSumOriginal
  let expectedDiff := (cfg.paddedVocab * cfg.modelDim).toFloat -- adding 1.0 to each element
  
  LeanTest.assertTrue (Float.abs (diff - expectedDiff) < 1e-4) "Parameters should be updated"

@[test]
def testStateDictSimulation : IO Unit := do
  -- Simulate saving to a state dict (list of tensors) and loading back
  let cfg := tinyConfig

  let params ← GPT.init cfg .Float32 .CPU
  
  -- "Save" to list
  let stateList := flattenModel params
  
  -- "Load" from list (Mock implementation of loading logic)
  -- We use mapM with a stateful iterator to consume the list
  let loadFromList (list : List (Sigma Tensor)) (model : GPT cfg .Float32)
      : IO (GPT cfg .Float32) := do
    let ref ← IO.mkRef list
    TensorStruct.mapM (fun {σ} _oldT => do
      let remaining ← ref.get
      match remaining with
      | [] => throw $ IO.userError "Not enough tensors in state list"
      | ⟨s', t⟩ :: rest =>
        if s' != σ then
          throw $ IO.userError s!"State tensor spec {reprStr s'} does not match the model's {reprStr σ}"
        ref.set rest
        pure (Tensor.ofRaw! t.raw)
    ) model

  let loadedParams ← loadFromList stateList params
  let malformed : Sigma Tensor := ⟨_, Tensor.zeros #[1]⟩
  Tests.assertThrows (loadFromList (malformed :: stateList.drop 1) params) (some "shape")
  
  -- Verify loaded matches original
  let diff := FloatingTensorStruct.zipWith Tensor.sub params loadedParams
  let totalDiff := FloatingTensorStruct.fold (fun t acc => acc + Tensor.item (Tensor.sumAll (Tensor.abs t))) 0.0 diff
  
  LeanTest.assertTrue (totalDiff < 1e-6) "Loaded parameters should match saved ones"
