/-
  Tyr/Lib/Inference/Generation.lean

  Shared generation infrastructure for causal language models:
  sampling strategies, logits filtering, and token-selection helpers.

  Sampled tokens are indices below the vocabulary size.
-/
import Tyr.Lib.Tokenizer.Types
import Tyr.Core.Torch
import Tyr.Core.Typed
import Tyr.Core.Typed.Indices

namespace Tyr.Inference

variable {device : Device}
open Tyr

/-! ## Sampling Strategy -/

inductive SamplingStrategy where
  | greedy
  | multinomial (temperature : Float := 1.0) (topK : TopK := none) (topP : Float := 1.0)
  deriving Repr

/-- Callback invoked on every generated token during streaming decode. -/
abbrev StreamCallback (batch vocab : Nat) := Nat → Indices #[batch] vocab device → IO Unit

/-! ## Token Selection -/

/-- Sample a batch of next tokens from logits according to a strategy. -/
def sampleFromLogits {batch vocab : Nat}
    (logits : Tensor { device := device, shape := #[batch, vocab], dtype := .Float32 })
    (strategy : SamplingStrategy)
    : IO (Indices #[batch] vocab device) := do
  match strategy with
  | .greedy =>
    let ⟨_hVocab⟩ ← if h : 0 < vocab then pure (PLift.up h) else
      throw <| IO.userError "greedy sampling requires a nonempty vocabulary"
    pure ((Tensor.argmax logits 1).reshape #[batch])
  | .multinomial temperature topK topP =>
    if temperature <= 0.0 then
      throw <| IO.userError s!"multinomial sampling requires temperature > 0, got {temperature}"
    let scaled :=
      if temperature == 1.0 then logits
      else Tensor.mulScalar logits (1.0 / temperature)
    let filtered := topK.filter scaled
    let filtered :=
      if topP >= 1.0 then filtered
      else Tensor.topPFilter filtered topP
    let probs := Tensor.softmax filtered
    pure ((← Tensor.multinomial probs 1 false).reshape #[batch])

/-- One token per row: the argmax at temperature 0; otherwise, with `topK`, the `topK` largest logits divided by
the temperature, softmax, one draw among them, mapped back to the vocabulary;
without, softmax of all logits divided by the temperature and one draw. -/
def sampleNextToken {batch vocab : Nat}
    (logits : Tensor { device := device, shape := #[batch, vocab], dtype := .Float32 })
    (temperature : Float) (topK : TopK) (hVocab : 0 < vocab) : IO (Indices #[batch, 1] vocab device) := do
  if temperature < 0.0 then
    throw <| IO.userError s!"temperature must be non-negative, got {temperature}"
  if temperature == 0.0 then
    return (Tensor.argmax logits 1 (by simp) (by simpa using hVocab)).reshape #[batch, 1]
  match topK with
  | some k =>
    let k := min k.val vocab
    let (values, ids) := Tensor.topKLast2d logits k (Nat.min_le_right _ _)
    let probs := Tensor.softmax (Tensor.divScalar values temperature)
    let choice ← Tensor.multinomial probs 1
    pure (ids.gather 1 choice)
  | none =>
    Tensor.multinomial (Tensor.softmax (Tensor.divScalar logits temperature)) 1

/-! ## EOS / Finish Helpers -/

/-- The token ids as indices below `vocab`; fails on an id outside the vocabulary. -/
def eosIndices? (ids : Array UInt32) (vocab : Nat) : Except String (Array (Fin vocab)) :=
  ids.mapM fun id =>
    if h : id.toNat < vocab then .ok ⟨id.toNat, h⟩
    else .error s!"EOS token {id} outside the vocabulary of {vocab}"

/-- Where `tokens` is one of `values`. -/
def tokenInSet {n vocab : Nat}
    (tokens : Indices #[n] vocab device)
    (values : Array (Fin vocab))
    : Tensor { device := device, shape := #[n], dtype := .Bool } :=
  values.foldl (fun mask value => Tensor.logicalOr mask (tokens.eq value)) (Tensor.falseMask (n := n) device)

/-- `eosToken` wherever `finished` is true, `tokens` elsewhere. -/
def applyFinishedEos {n vocab : Nat}
    (tokens : Indices #[n] vocab device)
    (finished : Tensor { device := device, shape := #[n], dtype := .Bool })
    (eosToken : Fin vocab)
    : Indices #[n] vocab device :=
  Indices.whereSelect finished (Indices.full #[n] eosToken device) tokens

/-! ## Forced decoding -/

private def forcedByStepLoop {m : Type → Type} [Monad m] {batch steps vocab outVocab seq : Nat}
    {dtype : DType} {C : Nat → Type}
    (step : {len : Nat} → Indices #[batch, 1] vocab device → C len → len < seq + steps →
      m (Tensor { device := device, shape := #[batch, outVocab], dtype := dtype } × C (len + 1)))
    (forced : Indices #[batch, steps] vocab device)
    (i : Nat) (hi : i < steps)
    (state : C (seq + i))
    (last : Tensor { device := device, shape := #[batch, outVocab], dtype := dtype })
    (acc : Vector (Tensor { device := device, shape := #[batch, 1, outVocab], dtype := dtype }) i)
    : m (Vector (Tensor { device := device, shape := #[batch, 1, outVocab], dtype := dtype }) steps) := do
  let acc := acc.push (last.reshape #[batch, 1, outVocab])
  if h : i + 1 = steps then
    return h ▸ acc
  else
    let (next, state) ← step (forced.slice 1 i 1) state (by omega)
    forcedByStepLoop step forced (i + 1) (by omega) state next acc
termination_by steps - i

/-- The logits at each forced position, one decode step per token: `first`
scores `forced[:, 0]` after a prompt of `seq` positions held by `state`, and
`step` feeds `forced[:, i]` to give the logits scoring `forced[:, i + 1]`. -/
def forcedByStep {m : Type → Type} [Monad m] {batch steps vocab outVocab seq : Nat}
    {dtype : DType} {C : Nat → Type}
    (step : {len : Nat} → Indices #[batch, 1] vocab device → C len → len < seq + steps →
      m (Tensor { device := device, shape := #[batch, outVocab], dtype := dtype } × C (len + 1)))
    (forced : Indices #[batch, steps] vocab device) (hSteps : 0 < steps)
    (state : C seq)
    (first : Tensor { device := device, shape := #[batch, outVocab], dtype := dtype })
    : m (Tensor { device := device, shape := #[batch, steps, outVocab], dtype := dtype }) := do
  let rows ← forcedByStepLoop step forced 0 hSteps state first #v[]
  have hShape : Shape.catVector #[batch, 1, outVocab] 1 steps = #[batch, steps, outVocab] := by simp
  return hShape ▸ Tensor.catVector rows 1 ⟨by simp, hSteps⟩

end Tyr.Inference
