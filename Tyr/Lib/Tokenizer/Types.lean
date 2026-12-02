/-
  Tyr/Lib/Tokenizer/Types.lean

  The byte-pair tokenizer in tiktoken's form: a rank for each mergeable byte
  string, special tokens after them, and the pre-tokenizer split
  (`WordSplit` with digit runs up to `maxDigits`).
-/
import Std.Data.HashMap
import Tyr.Core.FFI.Basic.PosNat

namespace Tyr.Tokenizer

/-- A BPE merge rule: left + right → result -/
structure MergeRule where
  left : UInt32
  right : UInt32
  result : UInt32
  deriving Repr, BEq

structure BPETokenizer where
  /-- Mergeable byte string → rank (its token id). -/
  ranks : Std.HashMap ByteArray UInt32
  /-- Rank → byte string. -/
  rankBytes : Std.HashMap UInt32 ByteArray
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

/-- The tokenizer of `ranks` (byte string → rank, a later duplicate replacing an
earlier one) with `specials` numbered from the number of distinct byte
strings. -/
def ofRanks (ranks : Array (ByteArray × UInt32)) (specials : Array String) (maxDigits : PosNat) :
    BPETokenizer :=
  let encoder := ranks.foldl (fun m (bytes, rank) => m.insert bytes rank) {}
  let decoder := encoder.fold (fun m bytes rank => m.insert rank bytes) {}
  let offset := encoder.size
  let (byName, byId) := specials.foldl (init := (({} : Std.HashMap String UInt32), ({} : Std.HashMap UInt32 String), 0))
    (fun (byName, byId, i) name =>
      let id := (offset + i).toUInt32
      (byName.insert name id, byId.insert id name, i + 1)) |> fun (a, b, _) => (a, b)
  { ranks := encoder, rankBytes := decoder, specialTokens := byName, idToSpecial := byId, maxDigits }

end BPETokenizer

end Tyr.Tokenizer
