/-
  Tyr/Lib/Text/Decimal.lean

  Decimal text and Floats: correctly rounded conversion of ratios, and the
  shortest decimal text that reads back as a Float.
-/
import Lean.Data.Json

namespace Tyr.Text.Decimal

private def bitLength (n : Nat) : Nat := if n = 0 then 0 else Nat.log2 n + 1

/-- `n / d` correctly rounded to the nearest Float, halves to even; `none` on overflow. -/
def ratioToFloat (n d : Nat) : Option Float :=
  if n = 0 then some 0.0 else
  let s : Int := 55 - ((bitLength n : Int) - (bitLength d : Int))
  let (q, r) :=
    if s ≥ 0 then let num := n <<< s.toNat; (num / d, num % d)
    else let den := d <<< (-s).toNat; (n / den, n % den)
  let extra := bitLength q - 53
  let mant := q >>> extra
  let rest := q % (2 ^ extra)
  let half := 2 ^ (extra - 1)
  let up := extra > 0 && (rest > half || (rest == half && (r != 0 || mant % 2 == 1)))
  let mant := if up then mant + 1 else mant
  let value := Float.ofBinaryScientific mant ((extra : Int) - s)
  if value.isInf then none else some value

def intToFloat (i : Int) : Option Float :=
  (ratioToFloat i.natAbs 1).map fun x => if i < 0 then -x else x

private def digitCount (n : Nat) : Nat := (toString n).length

/-- The exact decimal digits of a finite nonzero Float's magnitude, and the
position of the decimal point: the value is `0.digits * 10^point`. -/
private def exactDigits (x : Float) : Nat × Int :=
  let bits := x.toBits
  let expField := ((bits >>> 52) &&& 0x7FF).toNat
  let frac := (bits &&& 0xFFFFFFFFFFFFF).toNat
  let (m, e) : Nat × Int := if expField == 0 then (frac, -1074) else (frac + 2 ^ 52, (expField : Int) - 1075)
  if e ≥ 0 then
    let digits := m * 2 ^ e.toNat
    (digits, digitCount digits)
  else
    let k := (-e).toNat
    let digits := m * 5 ^ k
    (digits, (digitCount digits : Int) - k)

/-- `digits` rounded to `p` digits, halves to even. -/
private def roundDigits (digits : Nat) (point : Int) (p : Nat) : Nat × Int :=
  let len := digitCount digits
  if len ≤ p then (digits, point) else
  let scale := 10 ^ (len - p - 1)
  let keep := digits / (scale * 10)
  let rest := digits % (scale * 10)
  let first := rest / scale
  let tailNonzero := rest % scale != 0
  let up := first > 5 || (first == 5 && (tailNonzero || keep % 2 == 1))
  let keep := if up then keep + 1 else keep
  if digitCount keep > p then (keep / 10, point + 1) else (keep, point)

private def parsesTo (digits : Nat) (point : Int) (x : Float) : Bool :=
  let e : Int := point - digitCount digits
  let y := if e ≥ 0 then Float.ofScientific digits false e.toNat else Float.ofScientific digits true e.natAbs
  y.toBits == x.abs.toBits

/-- The shortest digits that read back as `x` (`x` finite), in fixed notation
when the decimal exponent is from -4 to 15 (`0.0001`, `1e+16`), else
scientific with a signed exponent of at least two digits (`1e-05`). -/
def floatRepr (x : Float) : String := Id.run do
  let sign := if x.toBits >>> 63 == 1 then "-" else ""
  if x == 0.0 then return sign ++ "0.0"
  let (all, point) := exactDigits x.abs
  let mut best := (all, point)
  for p in [1:18] do
    let (d, e) := roundDigits all point p
    if parsesTo d e x then
      best := (d, e)
      break
  let (d, e) := best
  let d := String.ofList ((toString d).toList.reverse.dropWhile (· == '0')).reverse
  let d := if d.isEmpty then "0" else d
  if -4 < e && e ≤ 16 then
    if e ≤ 0 then return sign ++ "0." ++ "".pushn '0' e.natAbs ++ d
    if e.toNat ≥ d.length then return sign ++ d ++ "".pushn '0' (e.toNat - d.length) ++ ".0"
    return sign ++ (d.take e.toNat).toString ++ "." ++ (d.drop e.toNat).toString
  let mantissa := if d.length > 1 then (d.take 1).toString ++ "." ++ (d.drop 1).toString else d
  let exp := e - 1
  let expStr := toString exp.natAbs
  let expStr := if expStr.length < 2 then "0" ++ expStr else expStr
  sign ++ mantissa ++ "e" ++ (if exp < 0 then "-" else "+") ++ expStr

/-- `x` as a JSON number with the digits of `floatRepr`; JSON has no infinities or NaN. -/
def floatJson (x : Float) : Except String Lean.Json :=
  if x.isFinite then Lean.Json.parse (floatRepr x) else throw s!"{x} is not a JSON number"

end Tyr.Text.Decimal
