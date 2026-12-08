/-
  Tyr/Lib/Text/Base64.lean

  Base64 (RFC 4648). Decoding accepts the standard and the URL-safe
  alphabets, ignores whitespace and accepts missing trailing padding.
-/

namespace Tyr.Text.Base64

private def value? (c : Char) : Option UInt8 :=
  let n := c.toNat
  if 'A'.toNat <= n && n <= 'Z'.toNat then some (UInt8.ofNat (n - 'A'.toNat))
  else if 'a'.toNat <= n && n <= 'z'.toNat then some (UInt8.ofNat (26 + (n - 'a'.toNat)))
  else if '0'.toNat <= n && n <= '9'.toNat then some (UInt8.ofNat (52 + (n - '0'.toNat)))
  else if c == '+' || c == '-' then some 62
  else if c == '/' || c == '_' then some 63
  else none

private def digit (c : Char) : Except String UInt8 :=
  match value? c with
  | some v => pure v
  | none => throw s!"invalid base64 character: {c}"

def decode? (input : String) : Except String ByteArray := do
  let mut chars := (input.toList.filter (fun c => !c.isWhitespace)).toArray
  while chars.size % 4 != 0 do
    chars := chars.push '='
  let mut out := ByteArray.empty
  let mut i : Nat := 0
  while h : i + 3 < chars.size do
    let c2 := chars[i + 2]
    let c3 := chars[i + 3]
    let v0 ← digit chars[i]
    let v1 ← digit chars[i + 1]
    out := out.push ((v0 <<< 2) ||| (v1 >>> 4))
    if c2 != '=' then
      let v2 ← digit c2
      out := out.push (((v1 &&& 0x0f) <<< 4) ||| (v2 >>> 2))
      if c3 != '=' then
        let v3 ← digit c3
        out := out.push (((v2 &&& 0x03) <<< 6) ||| v3)
    else if c3 != '=' then
      throw "invalid base64: third char padding requires fourth char padding"
    i := i + 4
  pure out

private def alphabet : Vector Char 64 :=
  ⟨"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/".toList.toArray, by decide⟩

/-- The standard alphabet, padded with `=`. -/
def encode (bytes : ByteArray) : String := Id.run do
  let mut out : Array Char := #[]
  let mut i := 0
  while h : i < bytes.size do
    let b0 := bytes[i].toNat
    let b1 := if h1 : i + 1 < bytes.size then bytes[i + 1].toNat else 0
    let b2 := if h2 : i + 2 < bytes.size then bytes[i + 2].toNat else 0
    let n := b0 * 65536 + b1 * 256 + b2
    out := out.push alphabet[n / 262144 % 64]
    out := out.push alphabet[n / 4096 % 64]
    out := out.push (if i + 1 < bytes.size then alphabet[n / 64 % 64] else '=')
    out := out.push (if i + 2 < bytes.size then alphabet[n % 64] else '=')
    i := i + 3
  String.ofList out.toList

end Tyr.Text.Base64
