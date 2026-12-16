/-
  Tests for Diffusion Model Implementation
-/
import Tyr
import Examples.Diffusion.Diffusion
import Examples.Diffusion.DiffusionSchedule
import Examples.Diffusion.DiffusionTrain
import LeanTest
import Tests.Assertions

namespace Tests.Diffusion

open Tyr
open Examples.Diffusion

private def ids (vocab : Nat) (values : Array Nat) : IO (Indices #[values.size] vocab .CPU) :=
  IO.ofExcept (Indices.ofArray? values vocab)

/-- Uniform tokens in `[1, vocab)`. -/
private def nonMaskTokens (vocab : Nat) (shape : Shape) : IO (Indices shape vocab .CPU) := do
  if h : (1 : Int64) < vocab.toInt64 then
    IO.ofExcept (Indices.ofTensor? (← Tensor.randint 1 vocab.toInt64 shape (_range := h)) vocab)
  else throw (IO.userError "nonMaskTokens: the vocabulary has no token but the mask")

private def values {s : Shape} {n : Nat} (ix : Indices s n .CPU) : IO (Array Nat) := do
  return (ix.toFinArray).map (·.val)

@[test]
def testMaskSchedule : IO Unit := do
  let schedule := MaskedDiffusionSchedule.init 64 (0 : Fin 128) 16
  -- Verify mask_probs goes from 1/64 to ~1.0
  let firstProb := (schedule.mask_probs.slice 0 0 1 |>.reshape #[]).item
  let lastProb := (schedule.mask_probs.slice 0 63 1 |>.reshape #[]).item
  LeanTest.assertTrue (firstProb > 0.01) "First prob > 0.01"
  LeanTest.assertTrue (firstProb < 0.05) "First prob < 0.05"
  LeanTest.assertTrue (lastProb > 0.95) "Last prob > 0.95"

@[test]
def testMaskPreservesContext : IO Unit := do
  let schedule := MaskedDiffusionSchedule.init 64 (0 : Fin 128) 16  -- context_len=16
  -- Create random tokens (avoiding 0 which is mask)
  let x_0 ← nonMaskTokens 128 #[2, 128]
  -- High timestep = lots of masking
  let t := Indices.full #[2] (63 : Fin 64)
  let x_t ← schedule.addMasks x_0 t
  -- Count total masks and check some were added
  let numMasked := Tensor.item (Tensor.sumAll ((x_t.eq 0).toFloat32))
  -- With context_len=16 and seq=128, we have 112 non-context positions per sample
  -- At timestep 63 with linear schedule, mask_prob ~= 1.0, so most should be masked
  LeanTest.assertTrue (numMasked > 50) "Many positions are masked"
  let originalContext := x_0.toTensor.slice 1 0 16
  let maskedContext := x_t.toTensor.slice 1 0 16
  LeanTest.assertEqual (Tensor.toUInt64Array maskedContext) (Tensor.toUInt64Array originalContext)

@[test]
def testMaskedLoss : IO Unit := do
  -- Create dummy logits and targets
  let logits ← Tensor.randn #[(2 : Nat), 32, 128] false
  let targets ← Indices.randint 128 #[2, 32]
  let x_t := Indices.full #[2, 32] (0 : Fin 128)  -- All masked
  let loss := maskedCrossEntropyLoss logits targets x_t 0
  let lossVal := Tensor.item loss
  LeanTest.assertTrue (not lossVal.isNaN) "Loss not NaN"
  LeanTest.assertTrue (lossVal > 0) "Loss positive"
  -- Test with no masked positions
  let x_t_none ← nonMaskTokens 128 #[2, 32]  -- No masks
  let loss_none := maskedCrossEntropyLoss logits targets x_t_none 0
  let lossValNone := Tensor.item loss_none
  -- When no positions are masked, loss should be ~0 (masked loss / small epsilon)
  LeanTest.assertTrue (lossValNone < 1.0) "Loss with no masks is small"

@[test]
def testDiffusionForward : IO Unit := do
  let cfg := Config.tiny
  let params ← DiffusionParams.init cfg
  let rotaryCache ← RotaryCache.init cfg.seq_len cfg.half_head_dim
  -- Create input tensors
  let x_t ← Indices.randint cfg.vocab_size #[2, cfg.seq_len]
  let t ← Indices.randint cfg.diffusion_steps #[2]
  let logits := forward params x_t t rotaryCache
  -- Verify output is finite
  let sum := Tensor.item (Tensor.sumAll logits)
  LeanTest.assertTrue (not sum.isNaN) "Output not NaN"
  LeanTest.assertTrue (not sum.isInf) "Output not Inf"

@[test]
def testSampleConfidence : IO Unit := do
  let cfg := Config.tiny
  let params ← DiffusionParams.init cfg
  let rotaryCache ← RotaryCache.init cfg.seq_len cfg.half_head_dim
  let result ← sampleConfidence (batch := 1) params rotaryCache (confidenceThreshold := 0.3) (maxSteps := 50)
  -- Check if any positions still masked
  let _anyMasked := Tensor.any (result.eq cfg.mask_token_id)
  -- Note: with random weights, sampling may not fully decode
  -- Just verify it doesn't crash and produces valid output
  let sum := Tensor.item (Tensor.sumAll (result.toTensor.toFloat32))
  LeanTest.assertTrue (not sum.isNaN) "Output not NaN"

@[test]
def testSampleTopK : IO Unit := do
  let cfg := Config.tiny
  let params ← DiffusionParams.init cfg
  let rotaryCache ← RotaryCache.init cfg.seq_len cfg.half_head_dim
  let result ← sampleTopK (batch := 1) params rotaryCache (k := 8) (maxSteps := 50)
  -- Verify output is valid
  let sum := Tensor.item (Tensor.sumAll (result.toTensor.toFloat32))
  LeanTest.assertTrue (not sum.isNaN) "Output not NaN"

@[test]
def testTrainStep : IO Unit := do
  manualSeed 20260908
  let modelCfg := Config.tiny
  let trainCfg : Examples.Diffusion.Train.TrainConfig := { maxIters := 1, batchSize := 2 }
  let params ← DiffusionParams.init modelCfg
  let rotaryCache ← RotaryCache.init modelCfg.seq_len modelCfg.half_head_dim
  let schedule := MaskedDiffusionSchedule.init modelCfg.diffusion_steps modelCfg.mask_token_id modelCfg.context_len
  -- Initialize optimizer
  let opt := Optim.adamw (lr := 1e-4)
  let optState := opt.init params
  -- Create dummy batch
  let x_0 ← nonMaskTokens modelCfg.vocab_size #[trainCfg.batchSize, modelCfg.seq_len]
  let (params', _optState', loss) ← Examples.Diffusion.Train.trainStep trainCfg params optState schedule x_0 rotaryCache 1e-4
  let params' : DiffusionParams modelCfg := params'
  LeanTest.assertTrue (not (Float.isNaN loss)) "Loss not NaN"
  LeanTest.assertTrue (loss > 0) "Loss positive"
  -- Verify parameters changed
  let diffTensor := params.token_emb - params'.token_emb
  let diffSum := Tensor.item (Tensor.sumAll (Tensor.abs diffTensor))
  
  -- Parameters should change after training step
  LeanTest.assertTrue (diffSum > 1e-6) s!"Parameters updated (diff={diffSum})"
  -- The zero-initialized output head receives the first step's learning signal;
  -- embedding changes alone can be explained by decoupled weight decay.
  let headDiff := Tensor.item (Tensor.sumAll (Tensor.abs (params.output_head - params'.output_head)))
  LeanTest.assertTrue (headDiff > 1e-6) s!"Output head learned (diff={headDiff})"

set_option linter.unusedVariables false in
example (n : Nat) (params : MLPParams n) : True := by
  fail_if_success
    have _ : MLPParams n := { params with c_proj := Tensor.zeros #[n, 4*n + 1] }
  trivial

set_option linter.unusedVariables false in
example (cfg : Config) (params : DiffusionParams cfg) (x : Activation #[1, cfg.seq_len])
    (t : Tokens #[1] cfg.diffusion_steps) (rotary : RotaryCache cfg.seq_len cfg.half_head_dim) : True := by
  fail_if_success
    have _ := forward params x t rotary
  trivial

private def checkpointConfig : Config := {
  seq_len := 4, vocab_size := 8, n_layer := 1, n_head := 1, half_head_dim := 2,
  diffusion_steps := 1, context_len := 2
}

@[test] def testDiffusionCheckpointResumeAndShape : IO Unit := IO.FS.withTempDir fun dir => do
  let cfg := checkpointConfig
  let params ← DiffusionParams.init cfg
  let rotary ← RotaryCache.init cfg.seq_len cfg.half_head_dim
  let schedule := MaskedDiffusionSchedule.init cfg.diffusion_steps cfg.mask_token_id 2
  let x := (← ids cfg.vocab_size #[1, 2, 3, 4]).reshape #[1, 4]
  let opt := Optim.adamw (α := DiffusionParams cfg) (lr := 0.001)
  let trainCfg : Examples.Diffusion.Train.TrainConfig := { gradClip := 0 }
  let (trained, state, loss) ← Examples.Diffusion.Train.trainStep trainCfg params (opt.init params) schedule x rotary 0.001
  Checkpoint.saveFullCheckpoint trained state 1 loss loss dir.toString
  let (loaded, loadedState, ckptMeta) ← Checkpoint.loadFullCheckpoint cfg dir.toString
  LeanTest.assertEqual ckptMeta.iteration 1
  LeanTest.assertEqual loadedState.fst.count state.fst.count
  LeanTest.assertTrue (Tensor.allclose loaded.output_head trained.output_head 0 0)
  LeanTest.assertTrue (Tensor.allclose loadedState.fst.mu.output_head state.fst.mu.output_head 0 0)
  let (expected, _, _) ← Examples.Diffusion.Train.trainStep trainCfg trained state schedule x rotary 0.001
  let (resumed, _, _) ← Examples.Diffusion.Train.trainStep trainCfg loaded loadedState schedule x rotary 0.001
  LeanTest.assertTrue (Tensor.allclose expected.output_head resumed.output_head 0 0)
    "Resuming restores the optimizer update exactly"
  Tyr.Checkpoint.publishSnapshot dir "CURRENT" fun snapshot => do
    RawTensor.saveSafeTensors (Tyr.Checkpoint.stateFile snapshot) #[("param.output_head", (Tensor.zeros #[4, 8]).raw)]
    Tyr.Checkpoint.saveCheckpointMeta { iteration := 2, bestValLoss := 0, trainLoss := 0 } (snapshot / "meta.txt")
  -- Same number of elements as the [8, 4] head: the layout must not change silently.
  Tests.assertThrows (discard <| Checkpoint.loadDiffusionParams cfg dir.toString)
    (some "'param.output_head': shape mismatch")

@[test] def testDiffusionSamplingContextAndBounds : IO Unit := do
  let cfg := { checkpointConfig with n_layer := 0 }
  let params ← DiffusionParams.init cfg
  let head := Tensor.fromFloatArray #[0,0,0,0, 1,1,1,1, 0,0,0,0, 0,0,0,0,
    0,0,0,0, 0,0,0,0, 0,0,0,0, 0,0,0,0] |>.reshape #[8,4]
  let params := { params with token_emb := Tensor.ones #[8,4], time_emb := Tensor.ones #[1,4], output_head := head }
  let rotary ← RotaryCache.init cfg.seq_len cfg.half_head_dim
  let contextIds := (← ids cfg.vocab_size #[0,3]).reshape #[1,2]
  let topk ← sampleTopK params rotary 2 1.0 4 (some contextIds)
  let confidence ← sampleConfidence params rotary 0.99 1.0 4 (some contextIds)
  LeanTest.assertEqual (← values topk) #[0,3,1,1]
  LeanTest.assertEqual (← values confidence) #[0,3,1,1]
    "Even mask-valued context tokens survive confidence fallback decoding"
  for k in #[0,5] do
    let rejected ← try
      let _ ← sampleTopK (batch := 1) params rotary k
      pure false
    catch _ => pure true
    LeanTest.assertTrue rejected
  let stream ← ids 8 #[1,2,3,4]
  let batch ← Examples.Diffusion.Train.getBatch stream 2 2
  LeanTest.assertEqual (← values batch) #[1,2,3,4]

end Tests.Diffusion
