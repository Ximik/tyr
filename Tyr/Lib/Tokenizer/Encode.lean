/-
  Tyr/Lib/Tokenizer/Encode.lean

  tiktoken's ordinary encoding: split the text with `WordSplit`; a piece that
  is itself a mergeable string is one token; otherwise its bytes are merged
  pairwise, each time the adjacent pair whose concatenation has the lowest
  rank (the leftmost on a tie), until no adjacent concatenation has a rank.
  Text that spells a special token is encoded as ordinary text.
-/
import Tyr.Lib.Tokenizer.Types
import Tyr.Lib.Tokenizer.WordSplit

namespace Tyr.Tokenizer

/-- The adjacent pair of parts whose concatenation has the lowest rank, the
leftmost on a tie, with that rank. Part `k` starts at `parts[k].1` and ends
where part `k + 1` starts, or at the end of the piece. -/
private def bestPair (tok : BPETokenizer) (piece : ByteArray) (parts : Array (Nat × UInt32)) :
    Option (Fin (parts.size - 1) × UInt32) := Id.run do
  let mut best : Option (Fin (parts.size - 1) × UInt32) := none
  for h : k in [:parts.size - 1] do
    have hk : k < parts.size - 1 := h.upper
    let stop := if h2 : k + 2 < parts.size then parts[k + 2].1 else piece.size
    if let some r := tok.ranks.get? (piece.extract parts[k].1 stop) then
      if best.all (fun (_, b) => r < b) then best := some (⟨k, hk⟩, r)
  best

/-- Merge the best pair until no adjacent concatenation has a rank. -/
private def mergeParts (tok : BPETokenizer) (piece : ByteArray) (parts : Array (Nat × UInt32)) :
    Array (Nat × UInt32) :=
  match bestPair tok piece parts with
  | none => parts
  | some (k, r) =>
    have := k.isLt
    let merged := (parts.set k (parts[k].1, r) (by omega)).eraseIdx (k + 1) (by simp; omega)
    have : merged.size < parts.size := by simp [merged]; omega
    mergeParts tok piece merged
termination_by parts.size

/-- The tokens of one piece by pairwise merging (`byte_pair_encode`). -/
def bytePairEncode (tok : BPETokenizer) (piece : ByteArray) : Array UInt32 :=
  let singles := Array.ofFn (n := piece.size) fun i => (i.val, tok.byteRanks[piece[i].toNat]'(UInt8.toNat_lt _))
  (mergeParts tok piece singles).map (·.2)

/-- `encode_ordinary`. -/
def encode (tok : BPETokenizer) (text : String) : Array UInt32 := Id.run do
  let mut out : Array UInt32 := #[]
  for piece in WordSplit.splitWords text.toList.toArray 0 tok.maxDigits do
    let bytes := piece.toUTF8
    match tok.ranks.get? bytes with
    | some r => out := out.push r
    | none => out := out ++ bytePairEncode tok bytes
  out

end Tyr.Tokenizer
