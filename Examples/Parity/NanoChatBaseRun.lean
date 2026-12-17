/-
  Examples/Parity/NanoChatBaseRun.lean

  Parity probe for `tests/suites/parity/tests/nanochat_base_run.py`. `NANOCHAT_BASE_DIR`
  holds the shards, the tokenizer and the initial model and metadata of step 0
  under `base_checkpoints/<tag>/`. The probe saves step 0 with a fresh
  optimizer, trains with the request's `base_train.py` arguments from step 0
  and again from `resume_at`, and writes each run's smoothed losses and
  validation bits per byte (as Float64 bit patterns) and its model at `steps`.
-/
import Examples.Parity.Common
import Examples.NanoChat.BaseTrainRun

namespace Examples.Parity.NanoChatBaseRun

open Lean Tyr Examples.NanoChat Examples.NanoChat.BaseTrainRun

structure Request where
  args : List String
  resume_at : Nat
  steps : Nat
  deriving FromJson

private def bits (xs : Array Float) : Json := toJson (xs.map (·.toBits.toNat))

/-- The run's losses and bits per byte. -/
private def runFrom (o : BaseTrainRun.Options) (step : Nat) : IO (Array Float × Array Float) := do
  let events ← IO.mkRef (#[] : Array Event)
  train { o with resumeFromStep := some step } fun e => events.modify (·.push e)
  let es ← events.get
  pure (es.filterMap (fun | .trainLoss _ l => some l | _ => none),
        es.filterMap (fun | .valBpb _ b => some b | _ => none))

private def modelTensors (dir : System.FilePath) (step : Nat) (cfg : GPT.Config) (dtype : DType) [DType.Numeric dtype]
    (pre : String) :
    IO (Array (String × RawTensor)) := do
  let m ← Checkpoint.loadModel dir step cfg dtype .CPU
  pure (m.namedTensors.map fun (n, t) => (s!"{pre}{n}", RawTensor.castDType! t .Float32))

def probe (_ : Examples.Parity.Args) (_ : Device) (json : Json) : IO Output := do
  let r : Request ← IO.ofExcept (fromJson? json)
  let o ← IO.ofExcept (BaseTrainRun.Options.parse r.args)
  let dir := (← Data.baseDir) / "base_checkpoints" / (o.modelTag.getD s!"d{o.args.depth}")
  let m0 ← Checkpoint.loadMeta dir 0
  let ⟨numeric⟩ ← IO.ofExcept (DType.numeric? o.dtype)
  have : DType.Numeric o.dtype := numeric
  let model ← Checkpoint.loadModel dir 0 m0.modelConfig o.dtype .CPU
  let plan ← IO.ofExcept (BaseTrain.plan o.args m0.modelConfig.vocabSize)
  Checkpoint.save dir model (Optim.State.init (Optim.Sharding.single m0.modelConfig) model)
    (BaseTrain.initialSchedule plan) m0
  let (lossFull, bpbFull) ← runFrom o 0
  let full ← modelTensors dir r.steps m0.modelConfig o.dtype "param.full."
  let (lossResumed, bpbResumed) ← runFrom o r.resume_at
  let resumed ← modelTensors dir r.steps m0.modelConfig o.dtype "param.resumed."
  pure { json := Json.mkObj [("loss_full", bits lossFull), ("bpb_full", bits bpbFull),
           ("loss_resumed", bits lossResumed), ("bpb_resumed", bits bpbResumed)]
         tensors := full ++ resumed }

end Examples.Parity.NanoChatBaseRun

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatBaseRun.probe
