/-
  Tyr/Lib/Tokenizer/WordSplit.lean

  The pre-tokenizer split
  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,k}|
   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  with Unicode character classes, each match its own piece; `k` is
  `maxDigits`.
-/

import Tyr.Lib.Text.Unicode
import Tyr.Core.FFI.Basic.PosNat

namespace Tyr.Tokenizer.WordSplit

def isCRLF (c : Char) : Bool := c == '\r' || c == '\n'

def sliceChars (chars : Array Char) (lo hi : Nat) : String :=
  String.ofList (chars.extract lo hi).toList

/-! ## Pre-tokenizer step 2: GPT-2-style Split with Isolated behavior

  `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}|
   ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
  Alternatives are tried in pattern order (leftmost-first semantics). -/

/-- The first position from `j` at which `p` fails or `chars` ends. -/
private def scanWhile (chars : Array Char) (p : Char → Bool) (j : Nat) : Nat :=
  if h : j < chars.size then
    if p chars[j] then scanWhile chars p (j + 1) else j
  else j
termination_by chars.size - j

/-- Match contraction `(?i:'s|'t|'re|'ve|'m|'ll|'d)` (ASCII case fold). -/
private def matchContraction (chars : Array Char) (i : Nat) : Option Nat := Id.run do
  let some c := chars[i]? | return none
  if c != '\'' then return none
  let opts := #["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
  for opt in opts do
    let pat := opt.toList
    let len := pat.length
    if i + len <= chars.size then
      if (chars.extract i (i + len)).toList.map Char.toLower == pat.map Char.toLower then
        return some len
  none

/-- Match `[^\r\n\p{L}\p{N}]?\p{L}+`. -/
private def matchWord (chars : Array Char) (i : Nat) : Option Nat :=
  if h : i < chars.size then
    let c := chars[i]
    if Text.Unicode.isLetter c then
      some (scanWhile chars Text.Unicode.isLetter i - i)
    else if !isCRLF c && !Text.Unicode.isLetter c && !Text.Unicode.isNumber c then
      if h1 : i + 1 < chars.size then
        if Text.Unicode.isLetter chars[i + 1] then
          some (scanWhile chars Text.Unicode.isLetter (i + 1) - i)
        else none
      else none
    else none
  else none

private def isPunct (c : Char) : Bool :=
  !Text.Unicode.isWhitespace c && !Text.Unicode.isLetter c && !Text.Unicode.isNumber c

/-- Match ` ?[^\s\p{L}\p{N}]+[\r\n]*`. -/
private def matchPunct (chars : Array Char) (i : Nat) : Option Nat :=
  if h : i < chars.size then
    let j := if chars[i] == ' ' then i + 1 else i
    if h1 : j < chars.size then
      if !isPunct chars[j] then none
      else
        let j := scanWhile chars isCRLF (scanWhile chars isPunct j)
        some (j - i)
    else none
  else none

/-- Match `\s*[\r\n]+` (longest ws prefix ending right after its last newline). -/
private def matchWhitespaceNewline (chars : Array Char) (i : Nat) : Option Nat := Id.run do
  let mut j := i
  let mut lastNewline : Option Nat := none
  while h : j < chars.size do
    let c := chars[j]
    if !Text.Unicode.isWhitespace c then break
    if isCRLF c then
      lastNewline := some j
    j := j + 1
  match lastNewline with
  | some idx => return some (idx + 1 - i)
  | none => return none

/-- Match `\s+(?!\S)`: longest whitespace run whose end is *not* followed by a
    non-whitespace char (regex backtracking semantics: a run not reaching the
    end of input leaves its last whitespace char for the next match). -/
private def matchWhitespaceEnd (chars : Array Char) (i : Nat) : Option Nat :=
  if h : i < chars.size then
    if !Text.Unicode.isWhitespace chars[i] then none
    else
      let j := scanWhile chars Text.Unicode.isWhitespace i
      let run := j - i
      if j == chars.size then some run
      else if run >= 2 then some (run - 1)
      else none
  else none

/-- Match `\s+`. -/
private def matchWhitespace (chars : Array Char) (i : Nat) : Option Nat :=
  if h : i < chars.size then
    if !Text.Unicode.isWhitespace chars[i] then none
    else some (scanWhile chars Text.Unicode.isWhitespace i - i)
  else none

/-- Match `\p{N}{1,maxDigits}`. -/
private def matchDigits (chars : Array Char) (i : Nat) (maxDigits : Tyr.PosNat) : Option Nat := Id.run do
  let mut j := i
  while h : j < chars.size do
    if j - i < maxDigits.val && Text.Unicode.isNumber chars[j] then
      j := j + 1
    else break
  if j == i then none else some (j - i)

/-- Split `chars` from `start` by the pattern above, each match its own piece. -/
def splitWords (chars : Array Char) (start : Nat := 0) (maxDigits : Tyr.PosNat := 1) : Array String := Id.run do
  let mut out : Array String := #[]
  let mut i : Nat := start
  while i < chars.size do
    let len :=
      match matchContraction chars i with
      | some n => n
      | none =>
        match matchWord chars i with
        | some n => n
        | none =>
          match matchDigits chars i maxDigits with
          | some n => n
          | none =>
          match matchPunct chars i with
          | some n => n
          | none =>
            match matchWhitespaceNewline chars i with
            | some n => n
            | none =>
              match matchWhitespaceEnd chars i with
              | some n => n
              | none =>
                match matchWhitespace chars i with
                | some n => n
                | none => 1
    out := out.push (sliceChars chars i (i + len))
    i := i + len
  out

end Tyr.Tokenizer.WordSplit
