/-
  Tyr/Lib/Tokenizer/Types.lean

  The byte-pair tokenizer in tiktoken's form: a rank for each mergeable byte
  string, special tokens after them, and the pre-tokenizer split
  (`WordSplit` with digit runs up to `maxDigits`).
-/
import Std.Data.HashMap
import Tyr.Core.FFI.Basic.PosNat

namespace Tyr.Tokenizer

/-- Token ids below `byteTokenCount` are the single bytes. -/
def byteTokenCount : Nat := UInt8.size

/-- Merges in order, each a pair of token ids; merge `i` names only the single
bytes and the merges before it, and creates token `byteTokenCount + i`. -/
structure Merges where
  pairs : Array (Nat × Nat)
  valid : ∀ i (h : i < pairs.size),
    pairs[i].1 < byteTokenCount + i ∧ pairs[i].2 < byteTokenCount + i

/-- The byte strings of the single bytes and of each merge, with their
ranks: rustbpe's `get_mergeable_ranks`. -/
def mergeableRanks (merges : Merges) : Array (ByteArray × UInt32) :=
  let singleBytes : Array ByteArray :=
    (Array.range byteTokenCount).map fun b => ByteArray.mk #[b.toUInt8]
  (go 0 singleBytes (by simp [singleBytes])).mapIdx fun i b => (b, i.toUInt32)
where
  go (i : Nat) (bytes : Array ByteArray) (hs : bytes.size = byteTokenCount + i) : Array ByteArray :=
    if hi : i < merges.pairs.size then
      have hv := merges.valid i hi
      let left := bytes[merges.pairs[i].1]'(by omega)
      let right := bytes[merges.pairs[i].2]'(by omega)
      go (i + 1) (bytes.push (left ++ right)) (by simp [hs]; omega)
    else bytes
  termination_by merges.pairs.size - i

structure BPETokenizer where
  private mk ::
  /-- Mergeable byte string → rank (its token id). -/
  ranks : Std.HashMap ByteArray UInt32
  /-- Rank → byte string. -/
  rankBytes : Std.HashMap UInt32 ByteArray
  /-- The rank of each single byte. -/
  byteRanks : Vector UInt32 UInt8.size
  /-- Special token text → id. -/
  specialTokens : Std.HashMap String UInt32
  /-- Special token id → text. -/
  idToSpecial : Std.HashMap UInt32 String
  /-- Longest run of digits in one pre-tokenized piece. -/
  maxDigits : PosNat

namespace BPETokenizer

/-- One more than the largest token id. -/
def vocabSize (tok : BPETokenizer) : Nat :=
  let top := fun (m : Nat) (id : UInt32) => max m (id.toNat + 1)
  tok.specialTokens.fold (fun m _ id => top m id) (tok.rankBytes.fold (fun m id _ => top m id) 0)

def isSpecialToken (tok : BPETokenizer) (id : UInt32) : Bool :=
  tok.idToSpecial.contains id

/-- The bytes of a mergeable token, or the text of a special one. -/
def getTokenBytes (tok : BPETokenizer) (id : UInt32) : Option ByteArray :=
  match tok.rankBytes.get? id with
  | some bytes => some bytes
  | none => (tok.idToSpecial.get? id).map (·.toUTF8)

/-- The id of a special token. -/
def specialId? (tok : BPETokenizer) (name : String) : Option UInt32 :=
  tok.specialTokens.get? name

private def encoderOf (ranks : Array (ByteArray × UInt32)) : Std.HashMap ByteArray UInt32 :=
  ranks.foldl (fun m (bytes, rank) => m.insert bytes rank) {}

/-- `encoder` with `specials` numbered from its number of byte strings. -/
private def build (encoder : Std.HashMap ByteArray UInt32) (byteRanks : Vector UInt32 UInt8.size)
    (specials : Array String) (maxDigits : PosNat) : BPETokenizer :=
  let decoder := encoder.fold (fun m bytes rank => m.insert rank bytes) {}
  let offset := encoder.size
  let (byName, byId) := specials.foldl (init := (({} : Std.HashMap String UInt32), ({} : Std.HashMap UInt32 String), 0))
    (fun (byName, byId, i) name =>
      let id := (offset + i).toUInt32
      (byName.insert name id, byId.insert id name, i + 1)) |> fun (a, b, _) => (a, b)
  { ranks := encoder, rankBytes := decoder, byteRanks, specialTokens := byName, idToSpecial := byId, maxDigits }

/-- The tokenizer of `ranks` (byte string → rank, a later duplicate replacing an
earlier one) with `specials` numbered from the number of distinct byte
strings. A single byte without a rank is an error. -/
def ofRanks? (ranks : Array (ByteArray × UInt32)) (specials : Array String) (maxDigits : PosNat) :
    Except String BPETokenizer := do
  let encoder := encoderOf ranks
  let byteRanks ← (Vector.ofFn (n := UInt8.size) id).mapM fun b =>
    match encoder.get? (ByteArray.mk #[b.val.toUInt8]) with
    | some rank => pure rank
    | none => throw s!"byte {b.val} has no rank"
  pure (build encoder byteRanks specials maxDigits)

/-- The tokenizer of trained merges with `specials` after them. Single byte
`b` has rank `b`, and no merge is a single byte. -/
def ofMerges (merges : Merges) (specials : Array String) (maxDigits : PosNat) : BPETokenizer :=
  build (encoderOf (mergeableRanks merges)) (Vector.ofFn fun b => b.val.toUInt32) specials maxDigits

end BPETokenizer

end Tyr.Tokenizer
