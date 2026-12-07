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

/-- A pair of token ids below `n`. -/
private abbrev TokenPair (n : Nat) := Fin n × Fin n

/-- Most occurrences first, then the smaller pair. -/
private def cmpEntry {n : Nat} (x y : Int × TokenPair n) : Ordering :=
  if x.1 != y.1 then compare y.1 x.1
  else if x.2.1 != y.2.1 then compare x.2.1 y.2.1
  else compare x.2.2 y.2.2

/-- Merge every non-overlapping occurrence of `pair` in `ids`, left to right;
the changes of pair counts, per occurrence of the word. -/
private def mergeWord {n : Nat} (ids : Array (Fin n)) (pair : TokenPair n) (newId : Fin n) :
    Array (Fin n) × Array (TokenPair n × Int) := Id.run do
  let (a, b) := pair
  let mut out : Array (Fin n) := #[]
  let mut deltas : Array (TokenPair n × Int) := #[]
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

/-- Training state when the ids below `n` exist: the pieces as ids, the
weighted count of each adjacent pair, the pieces containing each pair, and the
pairs with a positive count in merge order. -/
private structure State (pieces n : Nat) where
  words : Vector (Array (Fin n)) pieces
  pairCounts : Std.HashMap (TokenPair n) Int
  wordsOf : Std.HashMap (TokenPair n) (Std.HashSet (Fin pieces))
  queue : Std.TreeSet (Int × TokenPair n) cmpEntry

private def castPair {n : Nat} (p : TokenPair n) : TokenPair (n + 1) :=
  (p.1.castSucc, p.2.castSucc)

private unsafe def State.widenUnsafe {pieces n : Nat} (s : State pieces n) : State pieces (n + 1) :=
  unsafeCast s

/-- The same state with one more id allowed. `Fin n` has the runtime
representation of its `Nat`, and hashes and comparisons read only that value,
so the state is reused as it is. -/
@[implemented_by State.widenUnsafe]
private def State.widen {pieces n : Nat} (s : State pieces n) : State pieces (n + 1) where
  words := s.words.map (·.map Fin.castSucc)
  pairCounts := s.pairCounts.fold (fun m p c => m.insert (castPair p) c) {}
  wordsOf := s.wordsOf.fold (fun m p ws => m.insert (castPair p) ws) {}
  queue := s.queue.foldl (fun q (c, p) => q.insert (c, castPair p)) {}

/-- Replace every occurrence of `top` by the id `n`. -/
private def State.merge {pieces n : Nat} (weights : Vector Int pieces) (s : State pieces (n + 1))
    (top : TokenPair (n + 1)) : State pieces (n + 1) := Id.run do
  let newId : Fin (n + 1) := Fin.last n
  let mut words := s.words
  let mut pairCounts := s.pairCounts
  let mut wordsOf := s.wordsOf
  let mut queue := s.queue
  let mut changed : Std.HashMap (TokenPair (n + 1)) Int := {}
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
  { words, pairCounts, wordsOf, queue }

/-- Merges in order, each a pair of token ids; merge `i` names only the single
bytes and the merges before it, and creates token `byteTokenCount + i`. -/
structure Merges where
  pairs : Array (Nat × Nat)
  valid : ∀ i (h : i < pairs.size),
    pairs[i].1 < byteTokenCount + i ∧ pairs[i].2 < byteTokenCount + i

private def Merges.push (m : Merges) {n : Nat} (p : TokenPair n)
    (h : byteTokenCount + m.pairs.size = n) : Merges where
  pairs := m.pairs.push (p.1.val, p.2.val)
  valid i hi := by
    rw [Array.size_push] at hi
    by_cases hlt : i < m.pairs.size
    · rw [Array.getElem_push_lt hlt]
      exact m.valid i hlt
    · have hi' : i = m.pairs.size := by omega
      subst hi'
      rw [Array.getElem_push_eq]
      exact ⟨by have := p.1.isLt; omega, by have := p.2.isLt; omega⟩

private def train {pieces : Nat} (weights : Vector Int pieces) :
    (remaining n : Nat) → State pieces n → (merges : Merges) →
    byteTokenCount + merges.pairs.size = n → Merges
  | 0, _, _, merges, _ => merges
  | remaining + 1, n, s, merges, h =>
    match s.queue.min? with
    | none => merges
    | some (_, top) =>
      train weights remaining (n + 1) (s.widen.merge weights (castPair top))
        (merges.push top h) (by simp [Merges.push]; omega)

/-- Up to `numMerges` merges of the pieces in `counts`, in order. -/
def trainMerges (counts : PieceCounts) (numMerges : Nat) : Merges := Id.run do
  let entries := counts.toArray
  let words : Vector (Array (Fin byteTokenCount)) entries.size := entries.toVector.map fun (piece, _) =>
    piece.toUTF8.toList.toArray.map (·.toFin)
  let weights : Vector Int entries.size := entries.toVector.map fun (_, c) => (c : Int)
  let mut pairCounts : Std.HashMap (TokenPair byteTokenCount) Int := {}
  let mut wordsOf : Std.HashMap (TokenPair byteTokenCount) (Std.HashSet (Fin entries.size)) := {}
  for h : w in [:entries.size] do
    let w : Fin entries.size := ⟨w, h.upper⟩
    let ids := words[w]
    for h : k in [:ids.size - 1] do
      have := h.upper
      let p := (ids[k], ids[k + 1])
      pairCounts := pairCounts.insert p (pairCounts.getD p 0 + weights[w])
      wordsOf := wordsOf.insert p ((wordsOf.getD p {}).insert w)
  let mut queue : Std.TreeSet (Int × TokenPair byteTokenCount) cmpEntry := {}
  for (p, c) in pairCounts.toArray do
    if c > 0 then queue := queue.insert (c, p)
  train weights numMerges byteTokenCount { words, pairCounts, wordsOf, queue }
    { pairs := #[], valid := fun _ h => absurd h (Nat.not_lt_zero _) } rfl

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

end Tyr.Tokenizer
