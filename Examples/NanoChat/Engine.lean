/-
  Examples/NanoChat/Engine.lean

  nanochat's `Engine` (`nanochat/engine.py`): generation from a prompt with
  the KV cache, several samples from one prefill, and the calculator tool: an
  expression between `<|python_start|>` and `<|python_end|>` is evaluated and
  its result forced into the row as `<|output_start|> … <|output_end|>`.
  Sampling draws from the global generator.
-/
import Examples.NanoChat.GPT
import Examples.NanoChat.Calculator
import Tyr.Lib.Tokenizer
import Tyr.Lib.Inference.Generation

namespace Examples.NanoChat.Engine

open Tyr Tyr.Tokenizer Examples.NanoChat.GPT

/-- The special tokens the engine acts on. -/
structure Specials where
  pythonStart : UInt32
  pythonEnd : UInt32
  outputStart : UInt32
  outputEnd : UInt32
  assistantEnd : UInt32
  bos : UInt32

def Specials.of? (tok : BPETokenizer) : Except String Specials := do
  let get (name : String) : Except String UInt32 :=
    match tok.specialId? name with
    | some id => pure id
    | none => throw s!"the tokenizer has no {name}"
  pure { pythonStart := ← get "<|python_start|>", pythonEnd := ← get "<|python_end|>",
         outputStart := ← get "<|output_start|>", outputEnd := ← get "<|output_end|>",
         assistantEnd := ← get "<|assistant_end|>", bos := ← get "<|bos|>" }

/-- `RowState`. -/
structure Row where
  tokens : Array UInt32
  forced : Array UInt32 := #[]
  inPython : Bool := false
  expr : Array UInt32 := #[]
  completed : Bool := false

/-- Take the row's next token (forced or `sampled`) and track the tool:
the token, and whether it was sampled. -/
def Row.advance (tok : BPETokenizer) (sp : Specials) (row : Row) (sampled : UInt32) : Row × UInt32 × Bool :=
  let forced := !row.forced.isEmpty
  let next := if forced then row.forced[0]! else sampled
  let row := { row with forced := row.forced.extract 1 row.forced.size, tokens := row.tokens.push next }
  let row := if next == sp.assistantEnd || next == sp.bos then { row with completed := true } else row
  let row :=
    if next == sp.pythonStart then { row with inPython := true, expr := #[] }
    else if next == sp.pythonEnd && row.inPython then
      let result := if row.expr.isEmpty then none else
        match decode? tok row.expr with
        | .ok text => Calculator.use text
        | .error _ => none
      let forcedNew := match result with
        | some r => #[sp.outputStart] ++ encode tok r ++ #[sp.outputEnd]
        | none => #[]
      { row with inPython := false, expr := #[], forced := row.forced ++ forcedNew }
    else if row.inPython then { row with expr := row.expr.push next }
    else row
  (row, next, !forced)

private def toRows {n : Nat} {vocab : Nat} {device : Device} (column : Array UInt32) :
    IO (Indices #[n, 1] vocab device) := do
  let ids ← IO.ofExcept (Indices.ofArray? (column.map (·.toNat)) vocab)
  if h : column.size = n then pure ((ids.reshape #[n, 1] (by simp [h])).to device)
  else throw <| IO.userError s!"{column.size} tokens for {n} rows"

/-- `Engine.generate`: `onStep` receives each step's token of every row and
whether it was sampled; generation stops after `maxTokens` steps or once
every row has ended. -/
def generate {cfg : Config} {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (tok : BPETokenizer) (prompt : Array UInt32) (numSamples : PosNat) (maxTokens : Nat)
    (temperature : Float) (topK : TopK) (onStep : Array UInt32 → Array Bool → IO Unit) : IO Unit := do
  let sp ← IO.ofExcept (Specials.of? tok)
  let T := prompt.size
  let cap := T + maxTokens
  let ⟨hT⟩ ← if h : 0 < T then pure (PLift.up h) else throw <| IO.userError "empty prompt"
  let ⟨hCap⟩ ← if h : cap ≤ cfg.rotaryLen then pure (PLift.up h) else
    throw <| IO.userError s!"{T} prompt tokens and {maxTokens} new ones exceed the {cfg.rotaryLen} positions"
  have hVocab := cfg.vocabSize.property
  let ids ← IO.ofExcept (Indices.ofArray? (prompt.map (·.toNat)) cfg.vocabSize)
  let idx := (ids.reshape #[1, T] (by simp [T])).to device
  let (logits, cache) ← m.prefill rope idx cap (by omega) hCap hT
  let last : Tensor ⟨#[1, cfg.vocabSize], .Float32, device⟩ :=
    (logits.slice 1 (T - 1) 1 (by simp) (by simp; omega)).reshape #[1, cfg.vocabSize]
  let n := numSamples.val
  let logits : Tensor ⟨#[n, cfg.vocabSize], .Float32, device⟩ := last.broadcastTo #[n, cfg.vocabSize]
  let cache ← cache.expandIO n
  let rows : Array Row := Array.replicate n { tokens := prompt }
  let rec loop (k len : Nat) (fits : len + k = cap) (logits : Tensor ⟨#[n, cfg.vocabSize], .Float32, device⟩)
      (cache : Cache (device := device) cfg dtype n cap len) (rows : Array Row) : IO Unit := do
    match k with
    | 0 => pure ()
    | k + 1 =>
      if rows.all (·.completed) then return
      let sampled := (← Inference.sampleNextToken logits temperature topK hVocab).toTensor.toUInt64Array
      let stepped := (rows.zip sampled).map fun (row, s) => row.advance tok sp s.toUInt32
      let column := stepped.map (·.2.1)
      onStep column (stepped.map (·.2.2))
      let ids ← toRows (n := n) (vocab := cfg.vocabSize) (device := device) column
      let (next, cache) := m.decode rope ids cache (by omega) hCap
      loop k (len + 1) (by omega) (next.reshape #[n, cfg.vocabSize]) cache (stepped.map (·.1))
  loop maxTokens T (by omega) logits cache rows

/-- `Engine.generate_batch`: each row's tokens and masks (1 sampled, 0 forced
or prompt), without the token that ended it. -/
def generateBatch {cfg : Config} {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (tok : BPETokenizer) (prompt : Array UInt32) (numSamples : PosNat) (maxTokens : Nat)
    (temperature : Float) (topK : TopK) : IO (Array (Array UInt32) × Array (Array Bool)) := do
  let sp ← IO.ofExcept (Specials.of? tok)
  let results ← IO.mkRef (Array.replicate numSamples.val prompt)
  let masks ← IO.mkRef (Array.replicate numSamples.val (Array.replicate prompt.size false))
  let done ← IO.mkRef (Array.replicate numSamples.val false)
  generate m rope tok prompt numSamples maxTokens temperature topK fun column sampled => do
    for h : i in [:column.size] do
      if !(← done.get)[i]! then
        if column[i] == sp.assistantEnd || column[i] == sp.bos then done.modify (·.set! i true)
        else
          results.modify fun r => r.modify i (·.push column[i])
          masks.modify fun r => r.modify i (·.push sampled[i]!)
  pure (← results.get, ← masks.get)

end Examples.NanoChat.Engine
