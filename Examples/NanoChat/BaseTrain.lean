/-
  Examples/NanoChat/BaseTrain.lean

  The arithmetic of nanochat's `scripts/base_train.py`: the model of a given
  depth, the training horizon, batch size, learning-rate and weight-decay
  scaling, and the schedules of the learning rate, Muon momentum and weight
  decay.
-/
import Examples.NanoChat.GPT
import Examples.NanoChat.Optim
import Tyr.Lib.Optim.Scheduler

namespace Examples.NanoChat.BaseTrain

open Tyr Tyr.Optim Examples.NanoChat

/-- Python's `round`: halves go to the even neighbour. -/
def roundHalfEven (x : Float) : Int :=
  let f := x.floor
  let d := x - f
  let n : Int := if f < 0 then -((-f).toUInt64.toNat : Int) else (f.toUInt64.toNat : Int)
  if d > 0.5 then n + 1 else if d < 0.5 then n else if n % 2 == 0 then n else n + 1

/-- How the number of optimization steps is chosen. -/
inductive Horizon where
  | iterations (n : Nat)
  /-- Steps whose total FLOPs reach this target. -/
  | flops (target : Float)
  /-- `targetParamDataRatio` tokens per scaling parameter. -/
  | ratio

/-- The arguments of `base_train.py` that the arithmetic reads. -/
structure Args where
  depth : Nat := 20
  aspectRatio : Nat := 64
  headDim : Nat := 128
  maxSeqLen : Nat := 2048
  windowPattern : Array GPT.Window := #[.short, .short, .short, .long]
  horizon : Horizon := .ratio
  targetParamDataRatio : Float := 12.0
  /-- `none`: from the horizon, as the Power Lines rule. -/
  totalBatchSize : Option Nat := none
  embeddingLr : Float := 0.3
  unembeddingLr : Float := 0.008
  weightDecay : Float := 0.28
  matrixLr : Float := 0.02
  scalarLr : Float := 0.5
  warmupSteps : Nat := 40
  warmdownRatio : Float := 0.65
  finalLrFrac : Float := 0.05

/-- `build_model_meta`: `depth * aspectRatio` rounded up to a multiple of
`headDim`, in heads of `headDim` channels. -/
def modelConfig (a : Args) (vocabSize depth : Nat) : Except String GPT.Config :=
  let modelDim := (depth * a.aspectRatio + a.headDim - 1) / a.headDim * a.headDim
  let heads := modelDim / a.headDim
  GPT.Config.make? a.maxSeqLen vocabSize depth heads heads modelDim a.windowPattern

/-- `get_scaling_params`: the transformer matrices and `lm_head`. -/
def scalingParams (cfg : GPT.Config) : Nat :=
  let p := cfg.numScalingParams
  p.transformerMatrices + p.lmHead

/-- The batch size at the reference depth 12. -/
def referenceBatchSize : Nat := 2 ^ 19

/-- Everything `base_train.py` derives before training. -/
structure Plan where
  config : GPT.Config
  flopsPerToken : Nat
  targetTokens : Nat
  /-- Tokens of the reference depth-12 horizon. -/
  referenceTokens : Float
  totalBatchSize : Nat
  batchLrScale : Float
  weightDecay : Float
  numIterations : Nat
  /-- `round(warmdownRatio * numIterations)`. -/
  warmdownSteps : Nat
  warmdownLe : warmdownSteps ≤ numIterations

def plan (a : Args) (vocabSize : Nat) : Except String Plan := do
  let config ← modelConfig a vocabSize a.depth
  let reference ← modelConfig a vocabSize 12
  let targetTokens := (a.targetParamDataRatio * (scalingParams config).toFloat).toUInt64.toNat
  let referenceTokens := a.targetParamDataRatio * (scalingParams reference).toFloat
  let totalBatchSize ← match a.totalBatchSize with
    | some b => pure b
    | none =>
      let predicted := referenceBatchSize.toFloat * Float.pow (targetTokens.toFloat / referenceTokens) 0.383
      let e := roundHalfEven (Float.log2 predicted)
      if e < 0 then throw s!"predicted batch size {predicted} is below one token"
      pure (2 ^ e.toNat)
  let batchRatio := totalBatchSize.toFloat / referenceBatchSize.toFloat
  let batchLrScale := if batchRatio != 1.0 then Float.pow batchRatio 0.5 else 1.0
  let weightDecay := a.weightDecay * Float.sqrt batchRatio * (referenceTokens / targetTokens.toFloat)
  let flopsPerToken := config.estimateFlops
  let numIterations ← match a.horizon with
    | .iterations n => pure n
    | .flops target =>
      let n := roundHalfEven (target / (flopsPerToken * totalBatchSize).toFloat)
      if n < 0 then throw "negative FLOPs target" else pure n.toNat
    | .ratio => pure (targetTokens / totalBatchSize)
  let warmdownSteps := (roundHalfEven (a.warmdownRatio * numIterations.toFloat)).toNat
  let ⟨warmdownLe⟩ ← if h : warmdownSteps ≤ numIterations then pure (PLift.up h) else
    throw s!"warmdown ratio {a.warmdownRatio} exceeds 1"
  pure { config, flopsPerToken, targetTokens, referenceTokens, totalBatchSize, batchLrScale,
         weightDecay, numIterations, warmdownSteps, warmdownLe }

/-- `setup_optimizer`'s arguments: the learning rates scaled for the batch size. -/
def Plan.setup (p : Plan) (a : Args) : Optim.Setup :=
  { unembeddingLr := a.unembeddingLr * p.batchLrScale, embeddingLr := a.embeddingLr * p.batchLrScale,
    matrixLr := a.matrixLr * p.batchLrScale, scalarLr := a.scalarLr * p.batchLrScale }

/-- `get_lr_multiplier`: linear warmup, 1, then linear to `finalLrFrac` over
the last `warmdownSteps` steps. -/
def lrMultiplier (a : Args) (p : Plan) : Schedule :=
  let n := p.numIterations
  let w := p.warmdownSteps
  let rest : Schedule :=
    if h : 0 < w then
      Scheduler.join (Scheduler.constant 1.0)
        (Scheduler.linear (n - w) n 1.0 a.finalLrFrac (by have := p.warmdownLe; omega)) (n - w + 1)
    else Scheduler.constant 1.0
  Scheduler.join (Scheduler.warmup 1.0 a.warmupSteps) rest a.warmupSteps

/-- `get_muon_momentum`: 0.85 to 0.97 over 400 steps, then 0.97, then to 0.90
over the learning rate's warmdown. -/
def muonMomentum (p : Plan) : Schedule :=
  let n := p.numIterations
  let w := p.warmdownSteps
  let rest : Schedule :=
    if h : 0 < w then
      Scheduler.join (Scheduler.constant 0.97)
        (Scheduler.linear (n - w) n 0.97 0.90 (by have := p.warmdownLe; omega)) (n - w)
    else Scheduler.constant 0.97
  Scheduler.join (Scheduler.linear 0 400 0.85 0.97 (by decide)) rest 400

/-- `get_weight_decay`: cosine from the scaled weight decay to 0 over `n` steps. -/
def weightDecay (p : Plan) : Schedule :=
  Scheduler.cosineWeightDecay p.weightDecay p.numIterations

/-- What the optimizer takes at `step`. -/
def schedule (a : Args) (p : Plan) (step : Nat) : Optim.Schedule :=
  { lrMultiplier := lrMultiplier a p step
    muonMomentum := muonMomentum p step
    muonWeightDecay := weightDecay p step }

/-- What the optimizer holds before the first step: every group's initial
learning rate, momentum 0.95 and the scaled weight decay. -/
def initialSchedule (p : Plan) : Optim.Schedule :=
  { muonWeightDecay := p.weightDecay }

end Examples.NanoChat.BaseTrain
