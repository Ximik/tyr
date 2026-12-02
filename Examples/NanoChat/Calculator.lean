/-
  Examples/NanoChat/Calculator.lean

  nanochat's `use_calculator` (`nanochat/engine.py`): after removing commas,
  either an arithmetic expression over digits, `+`, `-`, `*`, `/`, `.`,
  parentheses and spaces without `**`, evaluated as Python evaluates it
  (integers of any size, `/` true division correctly rounded, `//` floor
  division), or a string literal's `.count` of a string literal; the result
  is Python's `str` of the value. Anything Python would reject, or the
  engine's checks reject, is `none`.
-/

import Tyr.Lib.Text.Decimal

namespace Examples.NanoChat.Calculator

open Tyr.Text.Decimal

/-! ## Arithmetic -/

inductive Value where
  | int (i : Int)
  | float (x : Float)
  | emptyTuple

def Value.toPython : Value → String
  | .int i => toString i
  | .float x => floatRepr x
  | .emptyTuple => "()"

private def Value.toFloat? : Value → Option Float
  | .int i => intToFloat i
  | .float x => some x
  | .emptyTuple => none

/-- A finite Float as `m * 2^e` exactly. -/
private def exact (x : Float) : Int × Int :=
  let bits := x.toBits
  let expField := ((bits >>> 52) &&& 0x7FF).toNat
  let frac := (bits &&& 0xFFFFFFFFFFFFF).toNat
  let (m, e) : Nat × Int := if expField == 0 then (frac, -1074) else (frac + 2 ^ 52, (expField : Int) - 1075)
  ((if bits >>> 63 == 1 then -(m : Int) else m), e)

/-- C's `fmod`, exactly: `a - n * b` with `n` the quotient truncated toward zero. -/
private def fmod (a b : Float) : Float :=
  let (ma, ea) := exact a
  let (mb, eb) := exact b
  let e := min ea eb
  let r := Int.tmod (ma * 2 ^ (ea - e).toNat) (mb * 2 ^ (eb - e).toNat)
  let mag := Float.ofBinaryScientific r.natAbs e
  if r < 0 || (r == 0 && a < 0.0) then -mag else mag

/-- CPython's `float_floor_div`. -/
private def floatFloorDiv (a b : Float) : Option Float :=
  if b == 0.0 then none else
  let m := fmod a b
  let div := (a - m) / b
  let div := if m != 0.0 && ((b < 0.0) != (m < 0.0)) then div - 1.0 else div
  let fl := div.floor
  some (if div - fl > 0.5 then fl + 1.0 else fl)

private def binary (op : Char) (doubled : Bool) (a b : Value) : Option Value :=
  match op, doubled, a, b with
  | '+', _, .emptyTuple, .emptyTuple => some .emptyTuple
  | '*', _, .emptyTuple, .int _ => some .emptyTuple
  | '*', _, .int _, .emptyTuple => some .emptyTuple
  | _, _, .emptyTuple, _ | _, _, _, .emptyTuple => none
  | '+', _, .int x, .int y => some (.int (x + y))
  | '-', _, .int x, .int y => some (.int (x - y))
  | '*', _, .int x, .int y => some (.int (x * y))
  | '/', false, .int x, .int y =>
    if y == 0 then none else
    (ratioToFloat x.natAbs y.natAbs).map fun q => .float (if (x < 0) != (y < 0) then -q else q)
  | '/', true, .int x, .int y => if y == 0 then none else some (.int (x.fdiv y))
  | op, doubled, a, b => do
    let x ← a.toFloat?
    let y ← b.toFloat?
    match op, doubled with
    | '+', _ => some (.float (x + y))
    | '-', _ => some (.float (x - y))
    | '*', _ => some (.float (x * y))
    | '/', false => if y == 0.0 then none else some (.float (x / y))
    | '/', true => (floatFloorDiv x y).map .float
    | _, _ => none

private structure Parser where
  chars : Array Char
  pos : Nat

private def Parser.skip (p : Parser) : Parser := Id.run do
  let mut i := p.pos
  while i < p.chars.size && p.chars[i]! == ' ' do i := i + 1
  { p with pos := i }

private def Parser.peek (p : Parser) : Option Char := p.chars[p.pos]?

/-- An integer or float literal. -/
private def Parser.number (p : Parser) : Option (Value × Parser) := Id.run do
  let mut i := p.pos
  let start := i
  while i < p.chars.size && p.chars[i]!.isDigit do i := i + 1
  let whole := String.ofList (p.chars.extract start i).toList
  if i < p.chars.size && p.chars[i]! == '.' then
    i := i + 1
    let fstart := i
    while i < p.chars.size && p.chars[i]!.isDigit do i := i + 1
    let frac := String.ofList (p.chars.extract fstart i).toList
    if whole.isEmpty && frac.isEmpty then return none
    let digits := (whole ++ frac).toNat!
    return some (.float (Float.ofScientific digits true frac.length), { p with pos := i })
  if whole.isEmpty then return none
  if whole.length > 1 && whole.front == '0' && whole.any (· != '0') then return none
  return some (.int whole.toNat!, { p with pos := i })

mutual

partial def Parser.expr (p : Parser) : Option (Value × Parser) := do
  let (v, p) ← p.term
  loop v p
where
  loop (v : Value) (p : Parser) : Option (Value × Parser) :=
    let p := p.skip
    match p.peek with
    | some c =>
      if c == '+' || c == '-' then do
        let (w, p') ← ({ p with pos := p.pos + 1 } : Parser).term
        loop (← binary c false v w) p'
      else some (v, p)
    | none => some (v, p)

partial def Parser.term (p : Parser) : Option (Value × Parser) := do
  let (v, p) ← p.factor
  loop v p
where
  loop (v : Value) (p : Parser) : Option (Value × Parser) :=
    let p := p.skip
    match p.peek with
    | some '*' =>
      do let (w, p') ← ({ p with pos := p.pos + 1 } : Parser).factor; loop (← binary '*' false v w) p'
    | some '/' =>
      let doubled := p.chars[p.pos + 1]? == some '/'
      do let (w, p') ← ({ p with pos := p.pos + (if doubled then 2 else 1) } : Parser).factor
         loop (← binary '/' doubled v w) p'
    | _ => some (v, p)

partial def Parser.factor (p : Parser) : Option (Value × Parser) := do
  let p := p.skip
  match p.peek with
  | some '-' =>
    let (v, p) ← ({ p with pos := p.pos + 1 } : Parser).factor
    match v with
    | .int i => some (.int (-i), p)
    | .float x => some (.float (-x), p)
    | .emptyTuple => none
  | some '+' =>
    let (v, p) ← ({ p with pos := p.pos + 1 } : Parser).factor
    match v with
    | .emptyTuple => none
    | v => some (v, p)
  | some '(' =>
    let q := ({ p with pos := p.pos + 1 } : Parser).skip
    if q.peek == some ')' then some (.emptyTuple, { q with pos := q.pos + 1 }) else
    let (v, q) ← q.expr
    let q := q.skip
    if q.peek == some ')' then some (v, { q with pos := q.pos + 1 }) else none
  | _ => p.number

end

private def evalArithmetic (expr : String) : Option Value := do
  let (v, p) ← (Parser.expr { chars := expr.toList.toArray, pos := 0 })
  if p.skip.pos == p.chars.size then some v else none

/-! ## `'<text>'.count('<text>')` -/

/-- A string literal (or adjacent ones, concatenated) from `i`. -/
private partial def stringAt (cs : Array Char) (i : Nat) : Option (String × Nat) := do
  let skip (i : Nat) : Nat := Id.run do
    let mut j := i
    while j < cs.size && cs[j]! == ' ' do j := j + 1
    j
  let i := skip i
  let q ← cs[i]?
  if q != '\'' && q != '"' then none
  let close ← (List.range (cs.size - i - 1)).find? fun k => cs[i + 1 + k]! == q
  let text := String.ofList (cs.extract (i + 1) (i + 1 + close)).toList
  let next := i + 2 + close
  match stringAt cs next with
  | some (more, j) => some (text ++ more, j)
  | none => some (text, next)

private def countOccurrences (s sub : String) : Nat :=
  if sub.isEmpty then s.length + 1 else (s.splitOn sub).length - 1

private def evalCount (expr : String) : Option Value := do
  let cs := expr.toList.toArray
  let (s, i) ← stringAt cs 0
  let rest := String.ofList (cs.extract i cs.size).toList
  let rest := String.ofList (rest.toList.filter (· != ' '))
  if !rest.startsWith ".count(" then none
  let afterParen := (((List.range (cs.size - i)).find? fun k => cs[i + k]! == '(').getD 0) + i + 1
  let (sub, j) ← stringAt cs afterParen
  let tail := String.ofList ((cs.extract j cs.size).toList.filter (· != ' '))
  if tail != ")" then none
  some (.int (countOccurrences s sub))

/-- `use_calculator`. -/
def use (expr : String) : Option String :=
  let expr := String.ofList (expr.toList.filter (· != ','))
  if expr.toList.all ("0123456789*+-/.() ".contains ·) then
    if (expr.splitOn "**").length > 1 then none else (evalArithmetic expr).map (·.toPython)
  else
    let allowed := "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'\"()._ "
    if !expr.toList.all (allowed.contains ·) then none else
    let lower := expr.toLower
    let dangerous := ["__", "import", "exec", "eval", "compile", "open", "file", "input", "raw_input",
      "globals", "locals", "vars", "dir", "getattr", "setattr", "delattr", "hasattr"]
    if dangerous.any (fun pat => (lower.splitOn pat).length > 1) then none
    else if (expr.splitOn ".count(").length ≤ 1 then none
    else (evalCount expr).map (·.toPython)

end Examples.NanoChat.Calculator
