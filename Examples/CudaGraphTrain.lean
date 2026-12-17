/-
  Examples/CudaGraphTrain.lean

  Experiment: whether a whole training step records as one CUDA graph, and what
  replaying it gives.

  1. A two-layer MLP step (forward, loss, `gradMany`, SGD written in place) run
     op by op for `steps` batches, then recorded once and replayed on the same
     batches from the same initial parameters: the losses of the two runs are
     compared, and their times.
  2. Dropout recorded in a graph: whether each replay draws a new mask.

  `CudaGraphTrain [steps]`
-/
import Tyr.Core.FFI.CudaGraph
import Tyr.Core.FFI.RawTensor
import Tyr.Core.Torch
import Tyr.Core.FFI.OwnedKV
import Tyr.Core.FFI.Neural

namespace Examples.CudaGraphTrain

open Tyr

structure Params where
  w1 : RawTensor
  w2 : RawTensor

def batch : Nat := 64
def inDim : Nat := 512
def hidden : Nat := 2048
def outDim : Nat := 512
def lr : Float := 1e-3

/-- A trainable leaf of `shape` with values `randn * scale`. -/
def leaf (shape : Shape) (scale : Float) (device : Device) : IO RawTensor := do
  let values := RawTensor.mulScalar! (← RawTensor.randn shape false device) scale
  RawTensor.setRequiresGrad values true

/-- One step: the loss of `x` against `t`, and the parameters moved against
their gradients in place. Returns the loss. -/
def step (p : Params) (x t one : RawTensor) (dropout : Option Float) : IO RawTensor := do
  let x ← CudaGraph.pass x
  let h := RawTensor.relu! (RawTensor.mm! x p.w1)
  let h ← match dropout with
    | some rate => RawTensor.dropout h rate true
    | none => pure h
  let d := RawTensor.sub! (RawTensor.mm! h p.w2) t
  let loss := RawTensor.mean! (RawTensor.mul! d d) none false
  let grads ← RawTensor.gradMany loss #[p.w1, p.w2] one false false
  let some g1 := grads[0]? | throw <| IO.userError "missing gradient"
  let some g2 := grads[1]? | throw <| IO.userError "missing gradient"
  CudaGraph.assign p.w1 (RawTensor.sub! p.w1 (RawTensor.mulScalar! g1 lr))
  CudaGraph.assign p.w2 (RawTensor.sub! p.w2 (RawTensor.mulScalar! g2 lr))
  pure loss

def seconds (start : Nat) : IO Float := do
  cudaSynchronize
  return ((← IO.monoNanosNow) - start).toFloat / 1e9

def maxAbsDiff (a b : Array Float) : Float :=
  (a.zip b).foldl (fun m (x, y) => max m (x - y).abs) 0

def training (device : Device) (steps : Nat) : IO Unit := do
  let p0 : Params := { w1 := ← leaf #[inDim, hidden] 0.02 device, w2 := ← leaf #[hidden, outDim] 0.02 device }
  let p : Params := { w1 := ← leaf #[inDim, hidden] 1 device, w2 := ← leaf #[hidden, outDim] 1 device }
  let xs ← (Array.range steps).mapM fun _ => RawTensor.randn #[batch, inDim] false device
  let ts ← (Array.range steps).mapM fun _ => RawTensor.randn #[batch, outDim] false device
  let xBuf ← RawTensor.randn #[batch, inDim] false device
  let tBuf ← RawTensor.randn #[batch, outDim] false device
  -- Buffers are made by actions: a pure `let` may be evaluated at its first
  -- use, inside the recording, where a host-to-device copy is not allowed.
  let lossBuf ← CudaGraph.pass (RawTensor.toDevice (RawTensor.zeros #[] false .CPU) device)
  let one ← CudaGraph.pass (RawTensor.toDevice (RawTensor.ones #[] false .CPU) device)
  let reset : IO Unit := do
    CudaGraph.assign p.w1 p0.w1
    CudaGraph.assign p.w2 p0.w2

  -- Warm-up on the stream capture uses, with and without dropout, then op by op from `p0`.
  reset
  CudaGraph.sideStreamBegin
  for (x, t) in (xs.zip ts).extract 0 3 do
    CudaGraph.assign xBuf x
    CudaGraph.assign tBuf t
    discard <| step p xBuf tBuf one none
    discard <| step p xBuf tBuf one (some 0.1)
  CudaGraph.sideStreamEnd
  reset
  cudaSynchronize
  let mut eager : Array Float := #[]
  let mut eagerSeconds := 0.0
  for (x, t) in xs.zip ts do
    CudaGraph.assign xBuf x
    CudaGraph.assign tBuf t
    cudaSynchronize
    let start ← IO.monoNanosNow
    let loss ← step p xBuf tBuf one none
    CudaGraph.use loss
    eagerSeconds := eagerSeconds + (← seconds start)
    eager := eager.push (RawTensor.item! loss)

  -- Recorded once, replayed on the same batches from `p0`.
  reset
  CudaGraph.captureBegin
  let loss ← step p xBuf tBuf one none
  CudaGraph.assign lossBuf loss
  CudaGraph.captureEnd
  IO.println "recorded one training step"
  let mut graph : Array Float := #[]
  let mut graphSeconds := 0.0
  for (x, t) in xs.zip ts do
    CudaGraph.assign xBuf x
    CudaGraph.assign tBuf t
    cudaSynchronize
    let start ← IO.monoNanosNow
    CudaGraph.replay
    graphSeconds := graphSeconds + (← seconds start)
    graph := graph.push (RawTensor.item! lossBuf)

  IO.println s!"losses op by op: first {eager[0]?} last {eager.back?}"
  IO.println s!"losses replayed: first {graph[0]?} last {graph.back?}"
  IO.println s!"max |op by op - replayed| over {steps} losses: {maxAbsDiff eager graph}"
  IO.println s!"op by op: {eagerSeconds * 1000 / steps.toFloat} ms per step"
  IO.println s!"replayed: {graphSeconds * 1000 / steps.toFloat} ms per step"
  IO.println s!"speed-up: {eagerSeconds / graphSeconds}x"

  -- The same step with dropout: it records and replays, and the loss stays finite.
  CudaGraph.captureBegin
  let loss ← step p xBuf tBuf one (some 0.1)
  CudaGraph.assign lossBuf loss
  CudaGraph.captureEnd
  for _ in [0:3] do CudaGraph.replay
  cudaSynchronize
  IO.println s!"training step with dropout replayed, loss {RawTensor.item! lossBuf}"

def dropoutMasks (device : Device) : IO Unit := do
  let n := 4096
  let ones ← CudaGraph.pass (RawTensor.toDevice (RawTensor.ones #[n] false .CPU) device)
  let out ← CudaGraph.pass (RawTensor.toDevice (RawTensor.zeros #[n] false .CPU) device)
  CudaGraph.captureBegin
  let dropped ← RawTensor.dropout ones 0.5 true
  CudaGraph.assign out dropped
  CudaGraph.captureEnd
  -- Snapshots by an action: two equal pure copies would be merged into one.
  CudaGraph.replay
  let first := RawTensor.toDevice (← Data.Native.cloneInferenceIORaw out) .CPU
  CudaGraph.replay
  let second := RawTensor.toDevice (← Data.Native.cloneInferenceIORaw out) .CPU
  cudaSynchronize
  let kept := RawTensor.item! (RawTensor.mean! (RawTensor.mulScalar! first 0.5) none false)
  let differing := RawTensor.item! (RawTensor.mean! (RawTensor.mulScalar! (RawTensor.abs! (RawTensor.sub! first second)) 0.5) none false)
  let keptSecond := RawTensor.item! (RawTensor.mean! (RawTensor.mulScalar! second 0.5) none false)
  let keptBoth := RawTensor.item! (RawTensor.mean! (RawTensor.mulScalar! (RawTensor.mul! first second) 0.25) none false)
  IO.println s!"dropout: kept fraction of the first mask {kept} (expected about 0.5)"
  IO.println s!"dropout: kept fraction of the second mask {keptSecond} (expected about 0.5)"
  IO.println s!"dropout: fraction kept in both {keptBoth} (about 0.25 if independent, 0.5 if equal, 0 if complementary)"
  IO.println s!"dropout: fraction of positions that differ between two replays {differing} (0 means the mask repeats)"

/-- One `gatedExperts` call of a Gemma 4 MoE layer's sizes, recorded: whether the
grouped GEMM path records, or reads its group sizes on the host. -/
def experts (device : Device) : IO Unit := do
  let (e, hidden, inter, k) := (128, 2816, 704, 8)
  let bf16 (shape : Shape) : IO RawTensor := do
    let t ← RawTensor.randn shape false device
    CudaGraph.pass (RawTensor.castDType (RawTensor.mulScalar! t 0.02) .BFloat16)
  let x ← bf16 #[1, hidden]
  let gate ← bf16 #[e, inter, hidden]
  let up ← bf16 #[e, inter, hidden]
  let down ← bf16 #[e, hidden, inter]
  let ids ← CudaGraph.pass (RawTensor.toDevice (RawTensor.reshape! (RawTensor.fromInt64Array
    ((Array.range k).map fun i => (i * 13 % e).toInt64)) #[1, k]) device)
  let weights ← CudaGraph.pass (RawTensor.mulScalar! (RawTensor.toDevice (RawTensor.ones #[1, k] false .CPU) device) 0.125)
  CudaGraph.sideStreamBegin
  CudaGraph.use (RawTensor.gatedExperts! x gate up down ids weights .geluTanh)
  CudaGraph.sideStreamEnd
  IO.println "experts: op by op ran"
  (← IO.getStdout).flush
  CudaGraph.captureBegin
  CudaGraph.use (RawTensor.gatedExperts! (← CudaGraph.pass x) gate up down ids weights .geluTanh)
  CudaGraph.captureEnd
  CudaGraph.replay
  cudaSynchronize
  IO.println "experts: recorded and replayed"

/-- An out-of-range `indexSelect!` index: how the device-side check fails. -/
def badIndex (device : Device) : IO Unit := do
  let data ← CudaGraph.pass (RawTensor.toDevice (RawTensor.ones #[4] false .CPU) device)
  let index ← CudaGraph.pass (RawTensor.toDevice (RawTensor.fromInt64Array #[1, 7]) device)
  CudaGraph.use (RawTensor.indexSelect! data 0 index)
  IO.println "bad index: launched"
  (← IO.getStdout).flush
  cudaSynchronize
  IO.println "bad index: synchronized without failure"

/-- An out-of-range index in operations Tyr does not check itself: whether
libtorch's own check ends in Tyr's fatal report. -/
def libtorchBadIndex (device : Device) (embedding : Bool) : IO Unit := do
  let data ← CudaGraph.pass (RawTensor.toDevice (RawTensor.ones #[4, 3] false .CPU) device)
  let index ← CudaGraph.pass (RawTensor.toDevice (RawTensor.reshape! (RawTensor.fromInt64Array #[1, 7]) #[2, 1]) device)
  let out := if embedding then RawTensor.embedding! (RawTensor.reshape! index #[2]) data
    else RawTensor.gather! data 0 index
  CudaGraph.use out
  IO.println s!"libtorch bad index (embedding {embedding}): launched"
  (← IO.getStdout).flush
  cudaSynchronize
  IO.println s!"libtorch bad index: synchronized; value {RawTensor.item! (RawTensor.mean! out none false)}"

def run (steps : Nat) (mode : Option String) : IO Unit := do
  let device ← Device.acquire (.CUDA 0)
  match mode with
  | some "experts" => experts device
  | some "badIndex" => badIndex device
  | some "badGather" => libtorchBadIndex device false
  | some "badEmbedding" => libtorchBadIndex device true
  | some "dropout" => dropoutMasks device
  | _ =>
    training device steps
    dropoutMasks device

end Examples.CudaGraphTrain

def main (argv : List String) : IO UInt32 := do
  let steps := (argv[0]?.bind String.toNat?).getD 100
  Examples.CudaGraphTrain.run steps argv[1]?
  return 0
