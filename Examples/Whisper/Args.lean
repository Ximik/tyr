/-
  Examples/Whisper/Args.lean

  Command-line value parsers of the Whisper examples.
-/
import Tyr.Core.FFI.Basic.PosNat

namespace Examples.Whisper

open Tyr (PosNat)

def parseNatArg (name : String) (v : String) : IO Nat :=
  match v.toNat? with
  | some n => pure n
  | none => throw <| IO.userError s!"Invalid {name}: {v}"

def parsePosNatArg (name : String) (v : String) : IO PosNat :=
  match v.toNat? with
  | some (n + 1) => pure ⟨n + 1, Nat.succ_pos n⟩
  | _ => throw <| IO.userError s!"Invalid {name}: {v}; expected a positive count"

def parseFloatLit? (s : String) : Option Float :=
  match s.splitOn "." with
  | [whole] =>
      whole.toNat?.map (·.toFloat)
  | [whole, frac] =>
      match whole.toNat?, frac.toNat? with
      | some w, some f =>
          let denom : Float := (Nat.pow 10 frac.length).toFloat
          some (w.toFloat + f.toFloat / denom)
      | _, _ => none
  | _ => none

def parseFloatArg (name : String) (v : String) : IO Float :=
  match parseFloatLit? v with
  | some x => pure x
  | none => throw <| IO.userError s!"Invalid {name}: {v}"

end Examples.Whisper
