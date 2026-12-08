/-
  Examples/NanoChat/Eval/CORE.lean

  nanochat's CORE evaluation (`nanochat/core_eval.py`): each example is
  rendered with its few-shot examples, tokenized after BOS, and scored by
  the model. A multiple choice or schema example is correct when its gold
  option has the least mean loss over its continuation; a language modeling
  example when the model's argmax predicts its whole continuation. Prompts
  are not cropped (upstream's GPT has no `max_seq_len`).
-/
import Examples.NanoChat.GPT
import Tyr.Lib.Tokenizer
import Tyr.Lib.Data.TaskClass
import Tyr.Lib.Distributed

namespace Examples.NanoChat.Eval.CORE

open Lean Tyr Tyr.Tokenizer Examples.NanoChat.GPT

inductive TaskType where
  | multipleChoice
  | schema
  | languageModeling
  deriving Repr, BEq

def TaskType.ofString? : String → Option TaskType
  | "multiple_choice" => some .multipleChoice
  | "schema" => some .schema
  | "language_modeling" => some .languageModeling
  | _ => none

/-- A task of `core.yaml`. -/
structure TaskMeta where
  label : String
  taskType : TaskType
  datasetUri : String
  numFewshot : Nat
  delimiter : String := " "

structure MCItem where
  query : String
  choices : Array String
  gold : Fin choices.size

structure SchemaItem where
  contextOptions : Array String
  continuation : String
  gold : Fin contextOptions.size

structure LMItem where
  context : String
  continuation : String

/-- The items of a task type. -/
abbrev Item : TaskType → Type
  | .multipleChoice => MCItem
  | .schema => SchemaItem
  | .languageModeling => LMItem

private def gold? (n : Nat) (j : Json) : Except String (Fin n) := do
  let g ← j.getObjValAs? Nat "gold"
  if h : g < n then pure ⟨g, h⟩ else throw s!"gold {g} of {n} options"

def Item.ofJson? : (t : TaskType) → Json → Except String (Item t)
  | .multipleChoice, j => do
    let choices ← j.getObjValAs? (Array String) "choices"
    pure { query := ← j.getObjValAs? String "query", choices, gold := ← gold? choices.size j }
  | .schema, j => do
    let contextOptions ← j.getObjValAs? (Array String) "context_options"
    pure { contextOptions, continuation := ← j.getObjValAs? String "continuation", gold := ← gold? contextOptions.size j }
  | .languageModeling, j => do
    pure { context := ← j.getObjValAs? String "context", continuation := ← j.getObjValAs? String "continuation" }

/-- Python's `str.isspace` for one character. -/
private def isPySpace (c : Char) : Bool :=
  let n := c.toNat
  (9 ≤ n && n ≤ 13) || (28 ≤ n && n ≤ 32) || n == 0x85 || n == 0xA0 || n == 0x1680 ||
  (0x2000 ≤ n && n ≤ 0x200A) || n == 0x2028 || n == 0x2029 || n == 0x202F || n == 0x205F || n == 0x3000

/-- Python's `str.strip()`. -/
def strip (s : String) : String :=
  String.ofList ((s.toList.dropWhile isPySpace).reverse.dropWhile isPySpace).reverse

/-! ## Prompts (`render_prompts_*`) -/

def renderMC (item : MCItem) (delimiter : String) (fewshot : Array MCItem) : Array String :=
  let shots := String.join (fewshot.toList.map fun e => e.query ++ delimiter ++ e.choices[e.gold] ++ "\n")
  item.choices.map fun c => shots ++ item.query ++ delimiter ++ c

def renderSchema (item : SchemaItem) (delimiter : String) (fewshot : Array SchemaItem) : Array String :=
  let shots := String.join (fewshot.toList.map fun e => e.contextOptions[e.gold] ++ delimiter ++ e.continuation ++ "\n")
  item.contextOptions.map fun c => shots ++ c ++ delimiter ++ item.continuation

/-- The prompt without the continuation (stripped) and with it. -/
def renderLM (item : LMItem) (delimiter : String) (fewshot : Array LMItem) : String × String :=
  let shots := String.join (fewshot.toList.map fun e => strip e.context ++ delimiter ++ e.continuation ++ "\n")
  let without := shots ++ strip item.context ++ delimiter
  (strip without, without ++ item.continuation)

/-! ## Token sequences (`batch_sequences_*`) -/

/-- The length of the common prefix (`fromEnd := false`) or suffix of `seqs`. -/
def commonLength (seqs : Array (Array UInt32)) (fromEnd : Bool) : Nat := Id.run do
  let n := seqs.foldl (fun m s => min m s.size) (seqs[0]?.map (·.size) |>.getD 0)
  let at_ (s : Array UInt32) (i : Nat) := if fromEnd then s[s.size - 1 - i]! else s[i]!
  for i in [:n] do
    let t := at_ seqs[0]! i
    if !seqs.all (at_ · i == t) then return i
  return n

/-- Each option's tokens and the range `[start, stop)` of its continuation. -/
structure Sequences where
  tokens : Array (Array UInt32)
  start : Array Nat
  stop : Array Nat

def sequences (tok : BPETokenizer) (bos : UInt32) : (t : TaskType) → Item t → Array (Item t) → String →
    Except String Sequences
  | .multipleChoice, item, fewshot, d =>
    let tokens := (renderMC item d fewshot).map fun p => #[bos] ++ encode tok p
    let start := commonLength tokens false
    pure { tokens, start := tokens.map fun _ => start, stop := tokens.map (·.size) }
  | .schema, item, fewshot, d =>
    let tokens := (renderSchema item d fewshot).map fun p => #[bos] ++ encode tok p
    let suffix := commonLength tokens true
    pure { tokens, start := tokens.map (·.size - suffix), stop := tokens.map (·.size) }
  | .languageModeling, item, fewshot, d => do
    let (without, with_) := renderLM item d fewshot
    let a := #[bos] ++ encode tok without
    let b := #[bos] ++ encode tok with_
    if !(a.size < b.size && a == b.extract 0 a.size) then
      throw "prompt without is supposed to be a prefix of prompt with"
    pure { tokens := #[b], start := #[a.size], stop := #[b.size] }

/-! ## Scoring -/

variable {device : Device}

/-- Whether the example is answered correctly: the options padded with BOS
into one batch through the model. -/
def correct {cfg : Config} {dtype : DType} [Compute dtype] (m : GPT (device := device) cfg dtype)
    (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim) (bos : UInt32) (t : TaskType)
    (gold : Option Nat) (s : Sequences) : IO Bool := do
  let width := s.tokens.foldl (fun w x => max w x.size) 0
  let B := s.tokens.size
  let ⟨hW⟩ ← if h : width ≤ cfg.rotaryLen then pure (PLift.up h) else
    throw <| IO.userError s!"a prompt of {width} tokens exceeds the rotary tables"
  let rows := s.tokens.map fun x => x ++ Array.replicate (width - x.size) bos
  let flat := rows.flatMap (·.map (·.toNat))
  let shifted := rows.flatMap fun x => ((x.extract 1 width).push x[0]!).map (·.toNat)
  let toIdx (a : Array Nat) : IO (Indices #[B, width] cfg.vocabSize device) := do
    let ids ← IO.ofExcept (Indices.ofArray? a cfg.vocabSize)
    if h : a.size = B * width then pure ((ids.reshape #[B, width] (by simp [h])).to device)
    else throw <| IO.userError "ragged batch"
  let inputs ← toIdx flat
  let logits ← m.forward rope inputs hW
  match t with
  | .languageModeling =>
    let pred := (((Tensor.argmax logits 2 (by simp) (by simp; exact cfg.vocabSize.property)).reshape #[B * width]).to .CPU).toFinArray
    let si := s.start[0]!
    let ei := s.stop[0]!
    pure ((List.range (ei - si)).all fun k => (pred[si - 1 + k]?.map (·.val)) == some rows[0]![si + k]!.toNat)
  | _ =>
    let losses := (lossPerToken logits (← toIdx shifted)).reshape #[B, width]
    let mut means : Array Float := #[]
    for i in [:B] do
      let si := s.start[i]!
      let ei := s.stop[i]!
      let ⟨hi⟩ ← if h : i < B ∧ si - 1 + (ei - si) ≤ width then pure (PLift.up h) else
        throw <| IO.userError "a continuation outside the batch"
      let row := (losses.slice 0 i 1 (by simp) (by simp; omega)).reshape #[width]
      let part := row.slice 0 (si - 1) (ei - si) (by simp) (by simp; omega)
      means := means.push (Tensor.item (Tensor.meanAll part))
    let best := (Array.range means.size).foldl (fun b j => if means[j]! < means[b]! then j else b) 0
    pure (gold == some best)

/-- `evaluate_task`: the share of `data` answered correctly, this rank taking
every world-th example from its own; `fewshot i` are the examples shown
before example `i`, and `onExample` receives each example this rank scores. -/
def evaluateTask {cfg : Config} {dtype : DType} [Compute dtype] (m : GPT (device := device) cfg dtype)
    (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim) (tok : BPETokenizer) (bos : UInt32)
    (task : TaskMeta) (data : Array (Item task.taskType)) (fewshot : Nat → Array Nat) (rank world : Nat)
    (onExample : Nat → Bool → IO Unit := fun _ _ => pure ()) : IO Float := do
  let mut flags := Array.replicate data.size 0.0
  for h : idx in [:data.size] do
    if idx < rank || (idx - rank) % world != 0 then continue
    let shots ← (fewshot idx).mapM fun j => match data[j]? with
      | some x => pure x
      | none => throw <| IO.userError s!"no few-shot example {j}"
    let item := data[idx]
    let s ← IO.ofExcept (sequences tok bos task.taskType item shots task.delimiter)
    let gold := match task.taskType, item with
      | .multipleChoice, (x : MCItem) => some x.gold.val
      | .schema, (x : SchemaItem) => some x.gold.val
      | .languageModeling, _ => none
    let ok ← correct m rope bos task.taskType gold s
    onExample idx ok
    if ok then flags := flags.set! idx 1.0
  let mut t := (Tensor.fromFloatArray flags).to device
  if ← Distributed.isInitialized then t ← Distributed.allReduce t .sum
  pure (Tensor.item (Tensor.meanAll t))

/-- `num_fewshot` other examples drawn for example `i` by `TaskClass.shuffle`
with seed `1234 + i` (upstream draws them with Python's `random`). -/
def fewshotOf (size count i : Nat) : Array Nat :=
  (Tyr.Data.TaskClass.shuffle ((Array.range size).filter (· != i)) (1234 + i).toUInt64).extract 0 count

/-- `(accuracy - baseline) / (1 - baseline)` with the baseline a fraction. -/
def centered (accuracy randomBaselinePercent : Float) : Float :=
  (accuracy - 0.01 * randomBaselinePercent) / (1.0 - 0.01 * randomBaselinePercent)

end Examples.NanoChat.Eval.CORE
