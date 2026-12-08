/-
  Tyr/Lib/Text/Utf8.lean

  UTF-8 decoding that replaces each maximal subpart of an ill-formed sequence
  with U+FFFD (Unicode 15, section 3.9, "U+FFFD Substitution of Maximal
  Subparts"), as Python's `bytes.decode("utf-8", errors="replace")` does.
-/

namespace Tyr.Text.Utf8

/-- The allowed range of the second byte after `lead`, and the number of
continuation bytes; `none` for a byte that cannot start a sequence. -/
private def leadInfo (lead : UInt8) : Option (UInt8 × UInt8 × Nat) :=
  if lead < 0x80 then some (0, 0, 0)
  else if 0xC2 ≤ lead && lead ≤ 0xDF then some (0x80, 0xBF, 1)
  else if lead == 0xE0 then some (0xA0, 0xBF, 2)
  else if lead == 0xED then some (0x80, 0x9F, 2)
  else if 0xE1 ≤ lead && lead ≤ 0xEF then some (0x80, 0xBF, 2)
  else if lead == 0xF0 then some (0x90, 0xBF, 3)
  else if lead == 0xF4 then some (0x80, 0x8F, 3)
  else if 0xF1 ≤ lead && lead ≤ 0xF3 then some (0x80, 0xBF, 3)
  else none

def decodeLossy (bytes : ByteArray) : String := Id.run do
  let mut out : String := ""
  let mut i := 0
  while h : i < bytes.size do
    let lead := bytes[i]
    match leadInfo lead with
    | none =>
      out := out.push '�'
      i := i + 1
    | some (_, _, 0) =>
      out := out.push (Char.ofNat lead.toNat)
      i := i + 1
    | some (lo, hi, count) =>
      let mut code := lead.toNat % (2 ^ (6 - count))
      let mut j := i + 1
      let mut ok := true
      for k in [:count] do
        if ok then
          let (a, b) := if k == 0 then (lo, hi) else ((0x80 : UInt8), (0xBF : UInt8))
          match bytes[j]? with
          | some byte =>
            if a ≤ byte && byte ≤ b then
              code := code * 64 + (byte.toNat % 64)
              j := j + 1
            else
              ok := false
          | none => ok := false
      out := out.push (if ok then Char.ofNat code else '�')
      i := j
  out

end Tyr.Text.Utf8
