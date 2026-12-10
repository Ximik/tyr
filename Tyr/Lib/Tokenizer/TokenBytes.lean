/-
  Tyr/Lib/Tokenizer/TokenBytes.lean

  The number of bytes of each token, 0 for special tokens, and the sums of
  bits-per-byte evaluation: the loss in nats of the targets that have bytes,
  and their bytes.
-/
import Tyr.Lib.Tokenizer.Types
import Tyr.Core.Typed
import Tyr.Core.Typed.Indices
import Tyr.IO.SafeTensors.Execute
import Tyr.IO.SafeTensors.File

namespace Tyr.Tokenizer

open Tyr

structure TokenBytes (vocab : Nat) (device : Device) where
  bytes : Tensor ⟨#[vocab], .Int32, device⟩

/-- Each id below `vocabSize`: 0 for a special token, else the length of its
bytes. An id that is no token is an error. -/
def TokenBytes.ofTokenizer (tok : BPETokenizer) : Except String (TokenBytes tok.vocabSize .CPU) := do
  let counts ← (Array.range tok.vocabSize).mapM fun i =>
    let id := i.toUInt32
    if tok.isSpecialToken id then pure (0 : Int64)
    else match tok.rankBytes.get? id with
      | some b => pure b.size.toInt64
      | none => throw s!"token id {id} has no bytes"
  let ⟨h⟩ ← if h : counts.size = tok.vocabSize then pure (PLift.up h) else throw "token count mismatch"
  pure { bytes := (Tensor.fromInt64ArrayShaped counts #[tok.vocabSize] (by simp [h])).castDType .Int32 }

def TokenBytes.to {vocab : Nat} {dev : Device} (tb : TokenBytes vocab dev) (device : Device) :
    TokenBytes vocab device :=
  { bytes := tb.bytes.to device }

def TokenBytes.save {vocab : Nat} {dev : Device} (tb : TokenBytes vocab dev) (path : System.FilePath) : IO Unit :=
  (tb.bytes.to .CPU).saveSafeTensor path.toString "token_bytes"

def TokenBytes.load (path : System.FilePath) (vocab : Nat) (device : Device) : IO (TokenBytes vocab device) := do
  let src ← SafeTensors.Source.open path.toString
  pure { bytes := ← src.loadAs "token_bytes" { shape := #[vocab], dtype := .Int32 } device }

/-- The running sums of bits-per-byte evaluation on `device`. -/
structure BpbSums (device : Device) where
  nats : Tensor ⟨#[], .Float32, device⟩
  bytes : Tensor ⟨#[], .Int64, device⟩

def BpbSums.zero (device : Device) : BpbSums device :=
  { nats := Tensor.zeros #[] (device := device), bytes := (Tensor.zeros #[] (device := device)).toInt64 }

/-- Add the per-target `loss` of `targets`; where `valid` is false the target
counts no bytes. -/
def BpbSums.add {vocab n : Nat} {device : Device} (s : BpbSums device) (tb : TokenBytes vocab device)
    (loss : Tensor ⟨#[n], .Float32, device⟩) (targets : Indices #[n] vocab device)
    (valid : Option (Tensor ⟨#[n], .Bool, device⟩) := none) : BpbSums device :=
  let numBytes := Tensor.indexSelect tb.bytes targets
  let numBytes := match valid with
    | some v => Tensor.whereSelect v numBytes (Tensor.zerosLike numBytes)
    | none => numBytes
  let counted := Tensor.logicalNot (Tensor.ltScalar numBytes 1.0)
  { nats := s.nats + Tensor.sumAll (loss * counted.castDType .Float32)
    bytes := s.bytes + Tensor.sumAll numBytes }

/-- `nats / (ln 2 * bytes)`; `none` when no byte was counted. -/
def BpbSums.bpb? {device : Device} (s : BpbSums device) : Option Float :=
  let bytes := Tensor.itemInt s.bytes
  if bytes == 0 then none else some (Tensor.item s.nats / (Float.log 2.0 * bytes.toFloat))

end Tyr.Tokenizer
