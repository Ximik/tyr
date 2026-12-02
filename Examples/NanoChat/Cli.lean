/-
  Examples/NanoChat/Cli.lean

  Command lines of nanochat's scripts: `--name value` or `--name=value` for
  each option the script declares, or `-x value` for a short name it maps to
  an option; any other argument is an error.
-/
import Std.Data.HashMap
import Tyr.Core.Torch

namespace Examples.NanoChat.Cli

structure Args where
  private values : Std.HashMap String String

def parse (argv : List String) (options : List String) (short : List (String × String) := []) :
    Except String Args := do
  let argv := argv.map fun a => match short.lookup a with
    | some name => s!"--{name}"
    | none => a
  let rec go : List String → Std.HashMap String String → Except String (Std.HashMap String String)
    | [], m => pure m
    | arg :: rest, m =>
      if !arg.startsWith "--" then throw s!"unexpected argument '{arg}'" else
      let body := (arg.drop 2).toString
      match body.splitOn "=" with
      | [name] =>
        match rest with
        | value :: rest' =>
          if !options.contains name then throw s!"unknown option --{name}" else go rest' (m.insert name value)
        | [] => throw s!"missing value for --{name}"
      | name :: value =>
        if !options.contains name then throw s!"unknown option --{name}"
        else go rest (m.insert name (String.intercalate "=" value))
      | [] => throw s!"bad argument '{arg}'"
  pure { values := ← go argv {} }

def Args.string (a : Args) (name : String) (default : String) : String :=
  a.values.getD name default

def Args.nat (a : Args) (name : String) (default : Nat) : Except String Nat :=
  match a.values.get? name with
  | none => pure default
  | some v => match v.toNat? with
    | some n => pure n
    | none => throw s!"--{name}: '{v}' is not a natural number"

def Args.int (a : Args) (name : String) (default : Int) : Except String Int :=
  match a.values.get? name with
  | none => pure default
  | some v => match v.toInt? with
    | some n => pure n
    | none => throw s!"--{name}: '{v}' is not an integer"

/-- A decimal number such as `0.3`, `-1`, `1e17` or `2.5e-3`. -/
def parseFloat? (s : String) : Option Float :=
  let (sign, body) := if s.startsWith "-" then (-1.0, (s.drop 1).toString) else (1.0, s)
  let (mantissa, exponent) := match body.splitOn "e" ++ [] with
    | [m, e] => (m, e.toInt?)
    | [m] => (m, some 0)
    | _ => (body, none)
  match exponent with
  | none => none
  | some e =>
    let (whole, frac) := match mantissa.splitOn "." with
      | [w, f] => (w, f)
      | [w] => (w, "")
      | _ => ("x", "")
    match (if whole.isEmpty then some 0 else whole.toNat?), (if frac.isEmpty then some 0 else frac.toNat?) with
    | some w, some f =>
      if whole.isEmpty && frac.isEmpty then none else
      let digits := w * 10 ^ frac.length + f
      let e := e - frac.length
      some (sign * (if e ≥ 0 then Float.ofScientific (digits * 10 ^ e.toNat) false 0
                    else Float.ofScientific digits true e.natAbs))
    | _, _ => none

def Args.float (a : Args) (name : String) (default : Float) : Except String Float :=
  match a.values.get? name with
  | none => pure default
  | some v => match parseFloat? v with
    | some x => pure x
    | none => throw s!"--{name}: '{v}' is not a number"

/-- `--device-type`: a device, or `none` when empty. -/
def Args.deviceType (a : Args) : Except String (Option Tyr.DeviceKind) :=
  match a.string "device-type" "" with
  | "" => pure none
  | name => match Tyr.DeviceKind.ofString? name with
    | some d => pure (some d)
    | none => throw s!"--device-type: unknown device '{name}'"

/-- `autodetect_device_type`: CUDA, else MPS, else the CPU. -/
def autodetect : IO Tyr.DeviceKind := do
  if ← Tyr.cuda_is_available then pure (.CUDA 0)
  else if ← Tyr.mps_is_available_stable then pure .MPS
  else pure .CPU

end Examples.NanoChat.Cli
