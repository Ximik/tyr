/-
  Tyr/Lib/Tokenizer/Training.lean

  Byte-level BPE training as rustbpe 0.1.0 does it: texts are split into
  pieces by `WordSplit`, equal pieces are counted once with their number of
  occurrences, and each merge takes the adjacent pair with the most
  occurrences, the smallest pair on a tie. Pairs occurring once are merged
  too; training stops after the requested number of merges or when no pair is
  left. Merge `i` creates token `byteTokenCount + i`.
-/
import Std.Data.HashMap
import Std.Data.HashSet
import Std.Data.TreeSet
import Tyr.Lib.Tokenizer.Types
import Tyr.Lib.Tokenizer.WordSplit

namespace Tyr.Tokenizer

/-- Token ids below `byteTokenCount` are the single bytes. -/
def byteTokenCount : Nat := UInt8.size

/-- Each distinct piece and its number of occurrences. -/
abbrev PieceCounts := Std.HashMap String Nat

/-- Add the pieces of `text`. -/
def PieceCounts.add (counts : PieceCounts) (text : String) (maxDigits : PosNat) : PieceCounts :=
  (WordSplit.splitWords text.toList.toArray 0 maxDigits).foldl
    (fun m piece => m.insert piece (m.getD piece 0 + 1)) counts

private abbrev Pair := UInt32 × UInt32

/-- Most occurrences first, then the smaller pair. -/
private def cmpEntry (x y : Int × Pair) : Ordering :=
  if x.1 != y.1 then compare y.1 x.1
  else if x.2.1 != y.2.1 then compare x.2.1 y.2.1
  else compare x.2.2 y.2.2

/-- Merge every non-overlapping occurrence of `pair` in `ids`, left to right;
the changes of pair counts, per occurrence of the word. -/
private def mergeWord (ids : Array UInt32) (pair : Pair) (newId : UInt32) :
    Array UInt32 × Array (Pair × Int) := Id.run do
  let (a, b) := pair
  let mut out : Array UInt32 := #[]
  let mut deltas : Array (Pair × Int) := #[]
  let mut i := 0
  while h : i < ids.size do
    if ids[i] == a && ids[i + 1]? == some b then
      if let some x := out.back? then
        deltas := deltas.push ((x, a), -1) |>.push ((x, newId), 1)
      deltas := deltas.push ((a, b), -1)
      if let some y := ids[i + 2]? then
        deltas := deltas.push ((b, y), -1) |>.push ((newId, y), 1)
      out := out.push newId
      i := i + 2
    else
      out := out.push ids[i]
      i := i + 1
  (out, deltas)

/-- Up to `numMerges` merges of the pieces in `counts`, in order. -/
def trainMerges (counts : PieceCounts) (numMerges : Nat) : Array Pair := Id.run do
  let entries := counts.toArray
  let mut words : Vector (Array UInt32) entries.size := entries.toVector.map fun (piece, _) =>
    piece.toUTF8.toList.toArray.map (·.toUInt32)
  let weights : Vector Int entries.size := entries.toVector.map fun (_, c) => (c : Int)
  let mut pairCounts : Std.HashMap Pair Int := {}
  let mut wordsOf : Std.HashMap Pair (Std.HashSet (Fin entries.size)) := {}
  for h : w in [:entries.size] do
    let w : Fin entries.size := ⟨w, h.upper⟩
    let ids := words[w]
    for h : k in [:ids.size - 1] do
      have := h.upper
      let p := (ids[k], ids[k + 1])
      pairCounts := pairCounts.insert p (pairCounts.getD p 0 + weights[w])
      wordsOf := wordsOf.insert p ((wordsOf.getD p {}).insert w)
  let mut queue : Std.TreeSet (Int × Pair) cmpEntry := {}
  for (p, c) in pairCounts.toArray do
    if c > 0 then queue := queue.insert (c, p)
  let mut merges : Array Pair := #[]
  while merges.size < numMerges do
    let some (_, top) := queue.min? | break
    let newId : UInt32 := (byteTokenCount + merges.size).toUInt32
    merges := merges.push top
    let mut changed : Std.HashMap Pair Int := {}
    for w in (wordsOf.getD top {}).toArray do
      let (ids, deltas) := mergeWord words[w] top newId
      words := words.set w ids
      for (p, d) in deltas do
        let total := d * weights[w]
        if total != 0 then
          let before := changed.getD p (pairCounts.getD p 0)
          let old := pairCounts.getD p 0
          pairCounts := pairCounts.insert p (old + total)
          changed := changed.insert p before
          if d > 0 then
            wordsOf := wordsOf.insert p ((wordsOf.getD p {}).insert w)
    for (p, before) in changed.toArray do
      if before > 0 then queue := queue.erase (before, p)
      let now := pairCounts.getD p 0
      if now > 0 then queue := queue.insert (now, p)
  merges

/-- The byte strings of the single bytes and of each merge, with their
ranks: rustbpe's `get_mergeable_ranks`. A merge may name only the single bytes
and the merges before it; any other pair is returned as an error. -/
def mergeableRanks? (merges : Array Pair) : Except String (Array (ByteArray × UInt32)) := do
  let mut bytes : Array ByteArray := (Array.range byteTokenCount).map fun b => ByteArray.mk #[b.toUInt8]
  for (l, r) in merges do
    let some left := bytes[l.toNat]? | throw s!"merge ({l}, {r}) names token {l}, not yet defined"
    let some right := bytes[r.toNat]? | throw s!"merge ({l}, {r}) names token {r}, not yet defined"
    bytes := bytes.push (left ++ right)
  pure (bytes.mapIdx fun i b => (b, i.toUInt32))

end Tyr.Tokenizer
