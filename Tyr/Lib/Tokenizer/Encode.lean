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

/-- The rank of `piece[lo, hi)`. -/
private def rankOf (tok : BPETokenizer) (piece : ByteArray) (lo hi : Nat) : Option UInt32 :=
  tok.ranks.get? (piece.extract lo hi)

/-- The tokens of one piece by pairwise merging (`byte_pair_encode`). -/
def bytePairEncode (tok : BPETokenizer) (piece : ByteArray) : Array UInt32 := Id.run do
  -- Part boundaries; part `k` is `piece[bounds[k], bounds[k+1])`.
  let mut bounds : Array Nat := Array.range (piece.size + 1)
  repeat
    let mut best : Option (Nat × UInt32) := none
    for h : k in [:bounds.size - 2] do
      have := h.upper
      match rankOf tok piece bounds[k] bounds[k + 2] with
      | some r =>
        match best with
        | some (_, b) => if r < b then best := some (k, r)
        | none => best := some (k, r)
      | none => pure ()
    match best with
    | some (k, _) => bounds := bounds.eraseIdxIfInBounds (k + 1)
    | none => break
  let mut out := Array.mkEmpty (bounds.size - 1)
  for h : k in [:bounds.size - 1] do
    have := h.upper
    match rankOf tok piece bounds[k] bounds[k + 1] with
    | some r => out := out.push r
    | none => pure ()
  out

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
