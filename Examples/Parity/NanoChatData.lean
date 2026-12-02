/-
  Examples/Parity/NanoChatData.lean

  Parity probe for `tests/suites/parity/tests/nanochat_data.py`. `--weights` is the
  reference's directory: `base_data_climbmix` and `tokenizer/tokenizer.tiktoken`. The
  request is the case; the result holds the batches' inputs, targets and
  positions, and the batches read after resuming.
-/
import Examples.Parity.Common
import Examples.NanoChat.Data
import Examples.NanoChat.Tokenizer

namespace Examples.Parity.NanoChatData

open Lean Tyr Tyr.Data.Loader Examples.NanoChat

structure Request where
  split : String
  B : Nat
  T : Nat
  batches : Nat
  rank : Nat
  world : Nat
  resume_at : Nat
  resume_batches : Nat
  deriving FromJson

private def ids (rows : Array (Array UInt32)) : Json := toJson (rows.map (·.map (·.toNat)))

private def positionJson (p : DocumentPosition) : Json := toJson #[p.file, p.rowGroup, p.epoch]

private def read (b : BestFit) (r : Request) (count : Nat) :
    IO (Array Json × Array Json × Array DocumentPosition) := do
  let mut b := b
  let mut xs := #[]
  let mut ys := #[]
  let mut ps := #[]
  for _ in [:count] do
    let (x, y, p, b') ← Data.batch b r.B r.T
    xs := xs.push (ids x)
    ys := ys.push (ids y)
    ps := ps.push p
    b := b'
  pure (xs, ys, ps)

def probe (args : Args) (_ : Device) (json : Json) : IO Output := do
  let r : Request ← IO.ofExcept (fromJson? json)
  let split ← match r.split with
    | "train" => pure Data.Split.train
    | "val" => pure Data.Split.val
    | s => throw <| IO.userError s!"unknown split {s}"
  let world : PosNat ← if h : 0 < r.world then pure ⟨r.world, h⟩ else
    throw <| IO.userError "world must be positive"
  let tok ← Tokenizer.load (args.weights / "tokenizer" / "tokenizer.tiktoken")
  let (xs, ys, ps) ← read (← Data.loader args.weights tok split r.rank world) r r.batches
  let some resume := ps[r.resume_at]? | throw <| IO.userError "resume_at is beyond the batches read"
  let (rxs, _, rps) ← read (← Data.loader args.weights tok split r.rank world resume) r r.resume_batches
  pure { json := Json.mkObj [
    ("inputs", toJson xs), ("targets", toJson ys), ("positions", toJson (ps.map positionJson)),
    ("resumed_inputs", toJson rxs), ("resumed_positions", toJson (rps.map positionJson))] }

end Examples.Parity.NanoChatData

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatData.probe
