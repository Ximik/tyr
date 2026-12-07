/-
  Tyr/Lib/Tokenizer/MergeTable.lean

  The merges of a byte-pair vocabulary: for each pair of token ids, its rank
  and the id it merges into.
-/
import Std.Data.HashMap
import Lean.Data.Json

namespace Tyr.Tokenizer

/-- Pair of token ids → (rank, merged id). -/
abbrev MergeTable := Std.HashMap (UInt32 × UInt32) (Nat × UInt32)

namespace MergeTable

open Lean

/-- The merges of a `tokenizer.json` `model.merges` list, each a `"left right"`
string or a `[left, right]` pair; a merge's rank is its position in the list. -/
def ofJson (tokenToId : Std.HashMap String UInt32) (merges : Array Json) : Except String MergeTable := do
  let mut table : MergeTable := {}
  let mut rank : Nat := 0
  for entry in merges do
    let (leftStr, rightStr) ←
      match entry with
      | .str mergeStr =>
        match mergeStr.splitOn " " with
        | l :: r :: _ => pure (l, r)
        | _ => throw s!"Invalid merge entry: {mergeStr}"
      | .arr arr =>
        if h : arr.size >= 2 then
          match arr[0].getStr?.toOption, arr[1].getStr?.toOption with
          | some l, some r => pure (l, r)
          | _, _ => throw "Invalid merge entry: non-string pair"
        else
          throw "Invalid merge entry: array too short"
      | _ => throw "Invalid merge entry: unsupported JSON type"
    match tokenToId.get? leftStr, tokenToId.get? rightStr with
    | some leftId, some rightId =>
      let resultStr := leftStr ++ rightStr
      match tokenToId.get? resultStr with
      | some resultId =>
        table := table.insert (leftId, rightId) (rank, resultId)
        rank := rank + 1
      | none => throw s!"Missing merge result token: {resultStr}"
    | _, _ => throw s!"Missing merge pair tokens: {leftStr} {rightStr}"
  pure table

/-- The leftmost adjacent pair of lowest rank, with the id it merges into. -/
private def best (table : MergeTable) (tokens : Array UInt32) :
    Option (Fin (tokens.size - 1) × UInt32) := Id.run do
  let mut found : Option (Nat × Fin (tokens.size - 1) × UInt32) := none
  for h : i in [:tokens.size - 1] do
    have : i < tokens.size - 1 := h.upper
    if let some (rank, result) := table.get? (tokens[i], tokens[i + 1]) then
      if found.all (fun (r, _, _) => rank < r) then
        found := some (rank, ⟨i, this⟩, result)
  found.map fun (_, i, result) => (i, result)

/-- Merge the lowest-ranked adjacent pair, leftmost first, until no pair has a merge. -/
def apply (table : MergeTable) (tokens : Array UInt32) : Array UInt32 :=
  match best table tokens with
  | none => tokens
  | some (i, result) =>
    apply table ((tokens.extract 0 i).push result ++ tokens.extract (i + 2) tokens.size)
termination_by tokens.size
decreasing_by
  have := i.isLt
  simp only [Array.size_append, Array.size_push, Array.size_extract]
  omega

end MergeTable

end Tyr.Tokenizer
