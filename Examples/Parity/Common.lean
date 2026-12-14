/-
  Examples/Parity/Common.lean

  Command line, request and result files shared by the parity probes that
  `tests/suites/parity/run.py` launches. Every probe takes
  `--request <file> --weights <dir> --device <device> --out <dir> [--speed <runs>]`,
  reads the JSON request, and writes `result.json` and, when it has tensors,
  `tensors.safetensors` into the output directory, and `stats.json` with the
  wall time of each part timed with `part` and the value updates in it that
  copied instead of writing in place (`Tyr.Data.valueUpdateCopies`).
-/
import Tyr.Core.Torch
import Tyr.IO.SafeTensors.File
import Tyr.Core.Typed.Inplace

namespace Examples.Parity

open Lean Tyr

structure Args where
  request : System.FilePath
  weights : System.FilePath
  device : DeviceKind
  out : System.FilePath
  speedRuns : Nat

/-- What a probe writes: integers go to `result.json`, real-valued tensors to
`tensors.safetensors`. -/
structure Output where
  json : Json
  tensors : Array (String × RawTensor) := #[]

private def flags : List String := ["--request", "--weights", "--device", "--out", "--speed"]

def parseArgs (argv : List String) : Except String Args := do
  let rec collect : List String → List (String × String) → Except String (List (String × String))
    | [], acc => pure acc
    | flag :: value :: rest, acc =>
      if flags.contains flag && !(acc.any (·.1 == flag)) then collect rest ((flag, value) :: acc)
      else throw s!"unexpected argument '{flag}'"
    | [flag], _ => throw s!"missing value for '{flag}'"
  let given ← collect argv []
  let get (flag : String) : Except String String :=
    match given.lookup flag with
    | some value => pure value
    | none => throw s!"missing {flag}"
  let device ← get "--device"
  let some kind := DeviceKind.ofString? device
    | throw s!"invalid --device '{device}'"
  pure {
    request := ← get "--request", weights := ← get "--weights", device := kind, out := ← get "--out"
    speedRuns := ← match given.lookup "--speed" with
      | none => pure 0
      | some runs => match runs.toNat? with
        | some n => pure n
        | none => throw s!"invalid --speed '{runs}'" }

/-- A timed part of a probe's run. -/
structure PartStats where
  name : String
  seconds : Float
  copies : Data.ValueUpdateCopies

initialize partStats : IO.Ref (Array PartStats) ← IO.mkRef #[]

/-- Whether every part is timed warm: set by `run` when `--speed` is given. -/
initialize warmParts : IO.Ref Bool ← IO.mkRef false

/-- `act`, its wall time and its value-update copies recorded as the part
`name`. On CUDA the device is synchronized before and after, so work `act`
queues counts in `act`. Under `--speed` and with `warm`, `act` first runs once
untimed and its result is dropped, so the timed run finds files, kernels and
allocator warm; a load is then timed as the second load of the same files. -/
def part (device : Device) (name : String) (act : IO α) (warm : Bool := true) : IO α := do
  if warm && (← warmParts.get) then
    discard act
  let sync : IO Unit := match device.val with
    | .CUDA _ => cuda_synchronize
    | _ => pure ()
  sync
  let copiesBefore ← Data.valueUpdateCopies
  let start ← IO.monoNanosNow
  let result ← act
  sync
  let elapsed := (← IO.monoNanosNow) - start
  let copiesAfter ← Data.valueUpdateCopies
  partStats.modify (·.push {
    name, seconds := elapsed.toFloat / 1e9
    copies := { count := copiesAfter.count - copiesBefore.count, bytes := copiesAfter.bytes - copiesBefore.bytes } })
  return result

/-- `act` run `args.speedRuns` times, timed as the parts `speed_generate_1`
and on, after one untimed run, its results dropped. -/
def speedPart (args : Args) (device : Device) (act : IO α) : IO Unit := do
  for run in [1:args.speedRuns + 1] do
    discard (part device s!"speed_generate_{run}" act (warm := run == 1))

/-- Parse the command line, run `body` on the acquired device and the parsed
request, and write its output. -/
def run (argv : List String) (body : Args → Device → Json → IO Output) : IO UInt32 := do
  let args ← match parseArgs argv with
    | .ok args => pure args
    | .error message =>
      IO.eprintln s!"{message}\nusage: --request <file> --weights <dir> --device <device> --out <dir> [--speed <runs>]"
      return 2
  let device ← Device.acquire args.device
  warmParts.set (args.speedRuns > 0)
  let request ← IO.ofExcept (Json.parse (← IO.FS.readFile args.request))
  let output ← body args device request
  IO.FS.createDirAll args.out
  part device "write" do
    IO.FS.writeFile (args.out / "result.json") output.json.compress
    unless output.tensors.isEmpty do
      RawTensor.saveSafeTensors (args.out / "tensors.safetensors").toString output.tensors
  let parts := (← partStats.get).map fun p => (p.name, Json.mkObj [
    ("seconds", toJson p.seconds), ("copies", toJson p.copies.count), ("copy_bytes", toJson p.copies.bytes)])
  IO.FS.writeFile (args.out / "stats.json") (Json.mkObj parts.toList).compress
  return 0

end Examples.Parity
