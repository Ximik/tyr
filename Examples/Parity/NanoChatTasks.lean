/-
  Examples/Parity/NanoChatTasks.lean

  Parity probe for `parity/tests/nanochat_tasks.py`. `--weights` is the base
  directory with `tokenizer/tokenizer.tiktoken` and the tasks' hub files. The
  request gives, per task, its hub dataset and the order of its rows, and
  `replies` per generative task; the result has, per task, each row's
  rendered `ids` and `mask`, its `completion` ids and, except for SmolTalk,
  its `scores` (1 for a correct reply) over its letters or the task's replies.
-/
import Examples.Parity.Common
import Examples.NanoChat.Tasks
import Examples.NanoChat.Tokenizer

namespace Examples.Parity.NanoChatTasks

open Lean Tyr Tyr.Data.Task Tyr.Data.TaskClass Examples.NanoChat Examples.NanoChat.Tasks

structure Source where
  repo : String
  subset : String
  split : String
  order : Array Nat
  deriving FromJson

def parsers : List (String × (Json → Except String Example)) :=
  [("smoltalk", smolTalkOfRow?), ("arc", arcOfRow?), ("mmlu", mmluOfRow?), ("gsm8k", gsm8kOfRow?),
   ("humaneval", humanEvalOfRow?)]

def probe (args : Args) (_ : Device) (json : Json) : IO Output := do
  let tok ← Tokenizer.load (args.weights / "tokenizer" / "tokenizer.tiktoken")
  let special (name : String) : IO UInt32 := match tok.specialId? name with
    | some id => pure id
    | none => throw <| IO.userError s!"the tokenizer has no {name}"
  let chat : ChatTokens := {
    bos := ← special "<|bos|>", userStart := ← special "<|user_start|>", userEnd := ← special "<|user_end|>"
    assistantStart := ← special "<|assistant_start|>", assistantEnd := ← special "<|assistant_end|>"
    pythonStart := ← special "<|python_start|>", pythonEnd := ← special "<|python_end|>"
    outputStart := ← special "<|output_start|>", outputEnd := ← special "<|output_end|>" }
  let encode := Tyr.Tokenizer.encode tok
  let tasks ← IO.ofExcept (json.getObjVal? "tasks")
  let replies ← IO.ofExcept (json.getObjVal? "replies")
  let mut fields : Array (String × Json) := #[]
  for (name, ofRow?) in parsers do
    let src : Source ← IO.ofExcept (fromJson? (← IO.ofExcept (tasks.getObjVal? name)))
    let data ← loadRows args.weights src.repo src.subset src.split ofRow?
    let rows ← src.order.mapM fun i =>
      if h : i < data.size then pure (data.get ⟨i, h⟩) else throw <| IO.userError s!"{name} has no row {i}"
    let rendered := rows.map fun e => render chat encode e.conversation
    let completions ← rows.mapM fun e =>
      if h : e.conversation.next = none then pure (renderForCompletion chat encode e.conversation h)
      else throw <| IO.userError s!"a {name} row ends with a user message"
    fields := fields ++ #[(s!"{name}.ids", toJson (rendered.map (·.ids.map (·.toNat)))),
      (s!"{name}.mask", toJson (rendered.map (·.mask.map fun b => if b then 1 else 0))),
      (s!"{name}.completion", toJson (completions.map (·.map (·.toNat))))]
    if name != "smoltalk" then
      let scores ← rows.mapM fun e => do
        let rs ← match e.grading with
          | .choice letters _ => pure letters
          | _ => IO.ofExcept (replies.getObjValAs? (Array String) name)
        rs.mapM fun r => do pure (if ← evaluate e r then 1 else 0)
      fields := fields.push (s!"{name}.scores", toJson scores)
  pure { json := Json.mkObj fields.toList }

end Examples.Parity.NanoChatTasks

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatTasks.probe
