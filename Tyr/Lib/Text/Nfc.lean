/-
  Tyr/Lib/Text/Nfc.lean

  Unicode Normalization Form C (UAX #15): full canonical decomposition,
  canonical ordering of combining marks, then canonical composition. Tables
  are in `NfcData.lean`; Hangul syllables are decomposed and composed
  algorithmically.
-/
import Std.Data.HashMap
import Tyr.Lib.Text.NfcData

namespace Tyr.Text.NFC

private def classTable : Std.HashMap Nat Nat :=
  combiningClasses.foldl (init := {}) fun table run =>
    (List.range' run.first (run.last + 1 - run.first)).foldl (fun table cp => table.insert cp run.combiningClass) table

private def decompositionTable : Std.HashMap Nat (Array Nat) :=
  decompositions.foldl (init := {}) fun table d => table.insert d.codePoint d.full

private def compositionTable : Std.HashMap (Nat × Nat) Nat :=
  compositions.foldl (init := {}) fun table c => table.insert (c.first, c.second) c.composite

private def sBase : Nat := 0xAC00
private def lBase : Nat := 0x1100
private def vBase : Nat := 0x1161
private def tBase : Nat := 0x11A7
private def lCount : Nat := 19
private def vCount : Nat := 21
private def tCount : Nat := 28
private def nCount : Nat := vCount * tCount
private def sCount : Nat := lCount * nCount

def combiningClass (cp : Nat) : Nat :=
  classTable.getD cp 0

private def decompose (cp : Nat) (out : Array Nat) : Array Nat :=
  if sBase ≤ cp && cp < sBase + sCount then
    let s := cp - sBase
    let out := out.push (lBase + s / nCount) |>.push (vBase + (s % nCount) / tCount)
    if s % tCount == 0 then out else out.push (tBase + s % tCount)
  else
    match decompositionTable.get? cp with
    | some full => out ++ full
    | none => out.push cp

/-- Stable sort of each run of nonzero combining class by class. -/
private def reorder (cps : Array Nat) : Array Nat := Id.run do
  let mut out : Vector Nat cps.size := ⟨cps, rfl⟩
  for h : i in [1:cps.size] do
    let c := combiningClass (out[i]'h.upper)
    if c != 0 then
      let mut j := i
      while hj : 0 < j ∧ j < cps.size do
        if combiningClass out[j - 1] > c then
          out := out.swap j (j - 1)
          j := j - 1
        else
          break
  out.toArray

private def composePair (a b : Nat) : Option Nat :=
  if lBase ≤ a && a < lBase + lCount && vBase ≤ b && b < vBase + vCount then
    some (sBase + ((a - lBase) * vCount + (b - vBase)) * tCount)
  else if sBase ≤ a && a < sBase + sCount && (a - sBase) % tCount == 0 && tBase < b && b < tBase + tCount then
    some (a + (b - tBase))
  else
    compositionTable.get? (a, b)

private def compose (cps : Array Nat) : Array Nat := Id.run do
  let mut out : Array Nat := #[]
  let mut starter : Option Nat := none
  -- Characters after `starter`, which is not yet in `out`.
  let mut tail : Array Nat := #[]
  -- Combining class of the last character appended after the starter.
  let mut lastClass : Nat := 0
  for cp in cps do
    let c := combiningClass cp
    if let some s := starter then
      let unblocked := tail.isEmpty || (lastClass != 0 && lastClass < c)
      if unblocked then
        if let some composite := composePair s cp then
          starter := some composite
          continue
    if c == 0 then
      out := (match starter with | some s => out.push s | none => out) ++ tail
      starter := some cp
      tail := #[]
      lastClass := 0
    else
      lastClass := c
      tail := tail.push cp
  (match starter with | some s => out.push s | none => out) ++ tail

def normalize (text : String) : String :=
  -- No character below U+0300 decomposes into or composes with another.
  if text.all (fun c : Char => c.toNat < 0x300) then text else
    let decomposed := text.foldl (fun (out : Array Nat) (c : Char) => decompose c.toNat out) #[]
    String.ofList ((compose (reorder decomposed)).toList.map Char.ofNat)

end Tyr.Text.NFC
