/-
  Examples/Parity/NanoChatBaseTrain.lean

  Parity probe for `tests/suites/parity/tests/nanochat_base_train.py`. The request holds the
  arguments of nanochat's `base_train.py` (`-1` for unset) and `vocab_size`.
  The result holds the model configuration, the parameter counts, FLOPs per
  token, the horizon and batch size as integers, and the scaling factors and
  every step's schedules as the bit patterns of their Float64 values.
-/
import Examples.Parity.Common
import Examples.NanoChat.BaseTrain

namespace Examples.Parity.NanoChatBaseTrain

open Lean Tyr Examples.NanoChat

structure Request where
  vocab_size : Nat
  depth : Nat
  aspect_ratio : Nat
  head_dim : Nat
  max_seq_len : Nat
  window_pattern : String
  num_iterations : Int
  target_flops : Float
  target_param_data_ratio : Float
  total_batch_size : Int
  embedding_lr : Float
  unembedding_lr : Float
  weight_decay : Float
  matrix_lr : Float
  scalar_lr : Float
  warmup_steps : Nat
  warmdown_ratio : Float
  final_lr_frac : Float
  deriving FromJson

/-- The script's precedence: an explicit step count, else a FLOPs target, else
the data:param ratio. -/
def Request.args (r : Request) : Except String BaseTrain.Args := do
  let horizon : BaseTrain.Horizon :=
    if r.num_iterations > 0 then .iterations r.num_iterations.toNat
    else if r.target_flops > 0 then .flops r.target_flops
    else .ratio
  if r.num_iterations ≤ 0 && r.target_flops ≤ 0 && r.target_param_data_ratio ≤ 0 then
    throw "no training horizon"
  pure {
    depth := r.depth, aspectRatio := r.aspect_ratio, headDim := r.head_dim, maxSeqLen := r.max_seq_len,
    windowPattern := ← GPT.Config.parseWindowPattern r.window_pattern, horizon,
    targetParamDataRatio := r.target_param_data_ratio,
    totalBatchSize := if r.total_batch_size > 0 then some r.total_batch_size.toNat else none,
    embeddingLr := r.embedding_lr, unembeddingLr := r.unembedding_lr, weightDecay := r.weight_decay,
    matrixLr := r.matrix_lr, scalarLr := r.scalar_lr, warmupSteps := r.warmup_steps,
    warmdownRatio := r.warmdown_ratio, finalLrFrac := r.final_lr_frac }

private def bits (values : Array Float) : Json := toJson (values.map (·.toBits.toNat))

def probe (_ : Examples.Parity.Args) (_ : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let args ← IO.ofExcept request.args
  let p ← IO.ofExcept (BaseTrain.plan args request.vocab_size)
  let c := p.config
  let counts := c.numScalingParams
  let steps := Array.range p.numIterations
  let sched := steps.map (BaseTrain.schedule args p)
  pure { json := Json.mkObj [
    ("model_config", toJson #[c.sequenceLen, c.vocabSize, c.nLayer, c.nHead, c.nKvHead, c.modelDim]),
    ("scaling_params", toJson #[counts.wte, counts.valueEmbeds, counts.lmHead, counts.transformerMatrices,
      counts.scalars, counts.total]),
    ("flops_per_token", toJson #[p.flopsPerToken]),
    ("target_tokens", toJson #[p.targetTokens]),
    ("total_batch_size", toJson #[p.totalBatchSize]),
    ("num_iterations", toJson #[p.numIterations]),
    ("reference_tokens", bits #[p.referenceTokens]),
    ("batch_lr_scale", bits #[p.batchLrScale]),
    ("weight_decay", bits #[p.weightDecay]),
    ("lr_multiplier", bits (sched.map (·.lrMultiplier))),
    ("muon_momentum", bits (sched.map (·.muonMomentum))),
    ("muon_weight_decay", bits (sched.map (·.muonWeightDecay)))] }

end Examples.Parity.NanoChatBaseTrain

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatBaseTrain.probe
