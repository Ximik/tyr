/-
  Examples/Parity/NanoChatRL.lean

  Parity probe for `tests/suites/parity/tests/nanochat_rl.py`. `NANOCHAT_BASE_DIR` holds
  the tokenizer, GSM8K's hub files and the SFT checkpoint. The request gives
  `chat_rl.py`'s arguments, the training and test rows in the reference's
  order, and the reference's samples in the order it drew them, each with its
  prompt; a sample whose prompt differs is an error. The result is each
  pass's loss, each step's mean reward and pass@k (Float64 bit patterns) and
  the saved model.
-/
import Examples.Parity.Common
import Examples.NanoChat.ChatRL

namespace Examples.Parity.NanoChatRL

open Lean Tyr Tyr.Data.TaskClass Examples.NanoChat

structure Draw where
  prompt : Array Nat
  sequences : Array (Array Nat)
  masks : Array (Array Nat)
  deriving FromJson

structure Request where
  args : List String
  train : Array Nat
  test : Array Nat
  draws : Array Draw
  deriving FromJson

def ordered (base : System.FilePath) (split : String) (order : Array Nat) : IO (Dataset Tasks.Example) := do
  let data ← Tasks.loadPreparedRows base "openai/gsm8k" "main" split Tasks.gsm8kOfRow?
  Dataset.ofArray <$> order.mapM fun i =>
    if h : i < data.size then pure (data.get ⟨i, h⟩) else throw <| IO.userError s!"GSM8K {split} has no row {i}"

private def bits (xs : Array Float) : Json := toJson (xs.map (·.toBits.toNat))

def probe (_ : Args) (_ : Device) (json : Json) : IO Output := do
  let r : Request ← IO.ofExcept (fromJson? json)
  let o ← IO.ofExcept (ChatRL.Options.parse r.args)
  let next ← IO.mkRef 0
  let sampler : ChatRL.Sampler := fun prompt _ _ _ _ => do
    let i ← next.modifyGet fun i => (i, i + 1)
    let some d := r.draws[i]? | throw <| IO.userError s!"no sample {i} from the reference"
    if d.prompt != prompt.map (·.toNat) then throw <| IO.userError s!"sample {i} was drawn for another prompt"
    pure (d.sequences.map (·.map (·.toUInt32)), d.masks.map (·.map (· != 0)))
  let events ← IO.mkRef (#[] : Array ChatRL.Event)
  ChatRL.train o (fun base => do pure (← ordered base "train" r.train, ← ordered base "test" r.test)) sampler
    (fun e => events.modify (·.push e))
  let es ← events.get
  let dir := (← Data.baseDir) / "chatrl_checkpoints" / (o.modelTag.getD "d2")
  let step ← Checkpoint.lastStep dir
  let m ← Checkpoint.loadMeta dir step
  let ⟨numeric⟩ ← IO.ofExcept (DType.numeric? o.dtype)
  have : DType.Numeric o.dtype := numeric
  let model ← Checkpoint.loadModel dir step m.modelConfig o.dtype .CPU
  pure { json := Json.mkObj [
           ("loss", bits (es.filterMap fun | .passLoss _ _ _ l => some l | _ => none)),
           ("reward", bits (es.filterMap fun | .reward _ r _ => some r | _ => none)),
           ("pass_at_k", bits (es.flatMap fun | .passAtK _ rates => rates | _ => #[]))]
         tensors := model.namedTensors.map fun (n, t) => (s!"param.{n}", RawTensor.castDType! t .Float32) }

end Examples.Parity.NanoChatRL

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatRL.probe
