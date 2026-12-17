/-
  Examples/Parity/NanoChatSFT.lean

  Parity probe for `tests/suites/parity/tests/nanochat_sft.py`. `NANOCHAT_BASE_DIR` holds
  the tokenizer, the tasks' hub files and the base checkpoint. The request
  gives `chat_sft.py`'s arguments and the training and validation mixtures as
  rows `[task, row]` in the reference's order, a task being an index into
  `tasks`, `{repo, subset, split}` of the hub files; the result is each step's
  smoothed loss and each validation bits per byte (Float64 bit patterns) and
  the saved model.
-/
import Examples.Parity.Common
import Examples.NanoChat.ChatSFT

namespace Examples.Parity.NanoChatSFT

open Lean Tyr Tyr.Data.TaskClass Examples.NanoChat

structure Source where
  repo : String
  subset : String
  split : String
  deriving FromJson

structure Request where
  args : List String
  tasks : Array Source
  train : Array (Nat × Nat)
  val : Array (Nat × Nat)
  deriving FromJson

def parser : String → Except String (Json → Except String Tasks.Example)
  | "HuggingFaceTB/smol-smoltalk" => pure Tasks.smolTalkOfRow?
  | "cais/mmlu" => pure Tasks.mmluOfRow?
  | "openai/gsm8k" => pure Tasks.gsm8kOfRow?
  | r => throw s!"no task for {r}"

/-- The rows in `order` of the tasks' unshuffled rows. -/
def ordered (base : System.FilePath) (tasks : Array Source) (order : Array (Nat × Nat)) :
    IO (Dataset Tasks.Example) := do
  let data ← tasks.mapM fun t => do Tasks.loadPreparedRows base t.repo t.subset t.split (← IO.ofExcept (parser t.repo))
  let rows ← order.mapM fun (t, i) => do
    let some d := data[t]? | throw <| IO.userError s!"no task {t}"
    if h : i < d.size then pure (d.get ⟨i, h⟩) else throw <| IO.userError s!"task {t} has no row {i}"
  pure (Dataset.ofArray rows)

private def bits (xs : Array Float) : Json := toJson (xs.map (·.toBits.toNat))

def probe (_ : Args) (_ : Device) (json : Json) : IO Output := do
  let r : Request ← IO.ofExcept (fromJson? json)
  let o ← IO.ofExcept (ChatSFT.Options.parse r.args)
  let events ← IO.mkRef (#[] : Array ChatSFT.Event)
  ChatSFT.train o (fun base => do pure (← ordered base r.tasks r.train, ← ordered base r.tasks r.val))
    (fun e => events.modify (·.push e))
  let es ← events.get
  let base ← Data.baseDir
  let dir := base / "chatsft_checkpoints" / (o.modelTag.getD "d2")
  let step ← Checkpoint.lastStep dir
  let m ← Checkpoint.loadMeta dir step
  let ⟨numeric⟩ ← IO.ofExcept (DType.numeric? o.dtype)
  have : DType.Numeric o.dtype := numeric
  let model ← Checkpoint.loadModel dir step m.modelConfig o.dtype .CPU
  pure { json := Json.mkObj [("loss", bits (es.filterMap fun | .trainLoss _ l => some l | _ => none)),
           ("bpb", bits (es.filterMap fun | .valBpb _ b => some b | _ => none))]
         tensors := model.namedTensors.map fun (n, t) => (s!"param.{n}", RawTensor.castDType! t .Float32) }

end Examples.Parity.NanoChatSFT

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatSFT.probe
