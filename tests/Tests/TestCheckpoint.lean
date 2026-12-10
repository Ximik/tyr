/-
  Tests/TestCheckpoint.lean

  Tests for checkpointing functionality and TensorStruct integration.
-/
import Tyr.Core.Typed.Neural
import Tyr.Lib.Checkpoint.Snapshot
import Examples.GPT.GPT
import Tyr.Lib.Optim.DistAdam
import Tyr.Lib.Optim.NorMuon
import LeanTest

open Tyr
open Tyr.Optim
open Tyr.Checkpoint

@[test]
def testCheckpointMetaParsesFloatLosses : IO Unit := do
  let ts ← IO.monoMsNow
  let path := s!"/tmp/tyr_checkpoint_meta_{ts}.txt"
  let checkpointMeta : CheckpointMeta := {
    iteration := 17
    bestValLoss := 0.625
    trainLoss := 1.75
    optimCount := 3
  }
  saveCheckpointMeta checkpointMeta path
  let loaded ← loadCheckpointMeta path
  LeanTest.assertEqual loaded.iteration checkpointMeta.iteration
  LeanTest.assertEqual loaded.optimCount checkpointMeta.optimCount
  LeanTest.assertTrue (Float.abs (loaded.bestValLoss - checkpointMeta.bestValLoss) < 1e-6)
    s!"bestValLoss should round-trip: {loaded.bestValLoss} vs {checkpointMeta.bestValLoss}"
  LeanTest.assertTrue (Float.abs (loaded.trainLoss - checkpointMeta.trainLoss) < 1e-6)
    s!"trainLoss should round-trip: {loaded.trainLoss} vs {checkpointMeta.trainLoss}"

@[test]
def testDistAdamCheckpointing : IO Unit := do
  -- Test that DistAdam.ParamState implements TensorStruct correctly
  let shape : Shape := #[10, 10]
  let param := Tensor.zeros shape
  let state := DistAdam.initParamState param
  
  -- Verify structure traversal
  let numTensors := TensorStruct.fold (fun {_s} _t acc => acc + 1) 0 state
  LeanTest.assertEqual numTensors 2 "DistAdam state should have 2 tensors (expAvg, expAvgSq)"
  
  let totalElements := TensorStruct.fold (fun {s} _t acc => acc + Shape.numel s.shape) 0 state
  LeanTest.assertEqual totalElements 200 "DistAdam state should have 200 elements"

  -- Verify map works
  let stateOnes := FloatingTensorStruct.map (fun t => Tensor.addScalar t 1.0) state
  let sumOnes := FloatingTensorStruct.fold (fun t acc => acc + Tensor.item (Tensor.sumAll t)) 0.0 stateOnes
  LeanTest.assertEqual sumOnes 200.0 "Mapped state should sum to 200"

@[test]
def testNorMuonCheckpointing : IO Unit := do
  -- Test that NorMuon.ParamState implements TensorStruct correctly
  let shape : Shape := #[10, 10]
  let param := Tensor.zeros shape
  let state := NorMuon.initParamState param
  
  -- Initial state has no tensors (Options are none)
  let numTensors := TensorStruct.fold (fun {_s} _t acc => acc + 1) 0 state
  LeanTest.assertEqual numTensors 0 "Initial NorMuon state should have 0 tensors"
  
  -- Simulate state update
  let momentum := Tensor.ones shape
  let secondMoment := Tensor.ones #[]
  let stateWithData : NorMuon.ParamState ⟨shape, .Float32, .CPU⟩ := {
    momentumBuffer := some momentum
    secondMoment := some secondMoment
    step := 1
  }
  
  -- Verify structure traversal with data
  let numTensorsFilled := TensorStruct.fold (fun {_s} _t acc => acc + 1) 0 stateWithData
  LeanTest.assertEqual numTensorsFilled 2 "Filled NorMuon state should have 2 tensors"
  
  let totalElements := TensorStruct.fold (fun {s} _t acc => acc + Shape.numel s.shape) 0 stateWithData
  LeanTest.assertEqual totalElements 101 "Filled NorMuon state should have 101 elements (100 + 1)"
