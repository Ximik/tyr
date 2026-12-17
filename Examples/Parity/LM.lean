/-
  Examples/Parity/LM.lean

  The request and result of the parity probes for models that emit tokens
  (`tests/suites/parity/lib/lm.py`). Request:
  `{"dtype", "prompts": [[token]], "max_new_tokens", "forced": [[token]]}`.
  Prompts of different lengths are padded on the left. Result: the greedy
  continuation of each prompt (`tokens`, without the prompt)
  and the Float32 logits of feeding `forced` through the KV cache (`logits`,
  `[batch, steps, vocab]`).
-/
import Examples.Parity.Common
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices

namespace Examples.Parity.LM

open Lean Tyr

structure Request where
  dtype : String
  prompts : Array (Array Nat)
  max_new_tokens : Nat
  forced : Array (Array Nat)
  deriving FromJson

/-- The request's dtype, which must be a real floating dtype. -/
def Request.realDType (request : Request) : IO RealFloatingDType := do
  let some dtype := DType.ofString? request.dtype
    | throw <| IO.userError s!"unknown dtype '{request.dtype}'"
  IO.ofExcept (RealFloatingDType.ofDType? dtype)

/-- `batch` rows of `width` tokens below `vocab` as indices on `device`. -/
def tokenMatrix (rows : Array (Array Nat)) (batch width vocab : Nat) (device : Device) :
    IO (Indices #[batch, width] vocab device) := do
  if rows.size != batch then
    throw <| IO.userError s!"{rows.size} rows where {batch} are expected"
  if let some row := rows.find? (·.size != width) then
    throw <| IO.userError s!"a row of {row.size} tokens where {width} are expected"
  let flat := rows.flatten
  let ids ← IO.ofExcept (Indices.ofArray? flat vocab)
  let ⟨hSize⟩ ← if h : flat.size = batch * width then pure (PLift.up h) else
    throw <| IO.userError s!"{flat.size} tokens where {batch * width} are expected"
  pure ((ids.reshape #[batch, width] (by simp [hSize])).to device)

/-- `tokenMatrix` of the rows each padded on the left with token 0 to `width`,
and the number of padded positions of each row. -/
def paddedTokenMatrix (rows : Array (Array Nat)) (batch width vocab : Nat) (device : Device) :
    IO (Indices #[batch, width] vocab device × Vector Nat batch) := do
  let ⟨hRows⟩ ← if h : rows.size = batch then pure (PLift.up h) else
    throw <| IO.userError s!"{rows.size} rows where {batch} are expected"
  if let some row := rows.find? (·.size > width) then
    throw <| IO.userError s!"a row of {row.size} tokens where at most {width} are expected"
  let padded := rows.map fun row => Array.replicate (width - row.size) 0 ++ row
  pure (← tokenMatrix padded batch width vocab device, ⟨rows.map (width - ·.size), by simp [hRows]⟩)

/-- The parsed request with its prompts and forced tokens as tensors; `pad`
gives each prompt's padded positions when the prompts differ in length. -/
structure Inputs (device : Device) (vocab : Nat) where
  request : Request
  batch : Nat
  seq : Nat
  steps : Nat
  prompts : Indices #[batch, seq] vocab device
  pad : Option (Vector (Fin seq) batch)
  forced : Indices #[batch, steps] vocab device

def Inputs.parse (json : Json) (device : Device) (vocab : Nat) : IO (Inputs device vocab) := do
  let request : Request ← IO.ofExcept (fromJson? json)
  if request.prompts.isEmpty then
    throw <| IO.userError "request has no prompts"
  if request.prompts.any (·.isEmpty) then
    throw <| IO.userError "request has an empty prompt"
  let batch := request.prompts.size
  let seq := request.prompts.foldl (fun width row => max width row.size) 0
  let steps := request.forced[0]?.map (·.size) |>.getD 0
  let (prompts, pad) ← paddedTokenMatrix request.prompts batch seq vocab device
  let forced ← tokenMatrix request.forced batch steps vocab device
  let pad ← pad.mapM fun p => if h : p < seq then pure ⟨p, h⟩ else
    throw <| IO.userError "request has an empty prompt"
  pure {
    request, batch, seq, steps, prompts, forced
    pad := if pad.toArray.all (·.val == 0) then none else some pad
  }

/-- The result for generated ids `[batch, outSeq]` that start with the `seq`
prompt tokens, and the forced-run logits. -/
def output {batch outSeq steps vocab : Nat} {dtype : DType} [DType.Numeric dtype] {device : Device} (seq : Nat)
    {bound : Nat} (generated : Indices #[batch, outSeq] bound device)
    (logits : Tensor { device := device, shape := #[batch, steps, vocab], dtype := dtype }) :
    IO Output := do
  let flat := (generated.toFinArray).map (·.val)
  let tokens := (Array.range batch).map fun row =>
    flat.extract (row * outSeq + seq) ((row + 1) * outSeq)
  pure {
    json := Json.mkObj [("tokens", toJson tokens)]
    tensors := #[("logits", Tensor.toTensor (Tensor.castDType logits .Float32))]
  }

end Examples.Parity.LM
