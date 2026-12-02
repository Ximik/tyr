import LeanTest
import Tests.Assertions
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Distributed
import Examples.NanoChat.Optim

namespace Tests.DistributedValues

open Tyr

-- Pending collectives cannot be used as completed tensors or tensor trees.
example {σ : StaticSpec} (_input : Tensor σ) : True := by
  fail_if_success
    have _ : IO (Tensor σ) := Distributed.allReduceAsync _input
  fail_if_success
    have _ : IO (Tensor σ × Tensor σ) := Distributed.allReduceGradsAsync (_input, _input)
  trivial

@[test]
def testUninitializedCollectivesReturnErrors : IO Unit := do
  if ← Distributed.isInitialized then
    return
  let input := Tensor.fromFloatArray #[2.0, 3.0]
  let rejected ← try
    let _ ← Distributed.allReduce input
    pure false
  catch error =>
    LeanTest.assertTrue (error.toString.containsSubstr "not initialized")
    pure true
  LeanTest.assertTrue rejected "An uninitialized collective must return an IO error"
  let rejectedAsync ← try
    let _ ← Distributed.allReduceAsync input
    pure false
  catch error =>
    LeanTest.assertTrue (error.toString.containsSubstr "not initialized")
    pure true
  LeanTest.assertTrue rejectedAsync "An async launch failure must return an IO error"
  LeanTest.assertEqual (← input.toFloatArray) #[2.0, 3.0]

@[test]
def testInvalidDistributedDeviceIndicesReturnErrors : IO Unit := do
  for index in #[128, 256, 18446744073709551615] do
    Tests.assertThrows (Distributed.setCudaDevice index) (some "device")

@[test]
def testInvalidDistributedInitMetadataReturnsErrors : IO Unit := do
  LeanTest.assertFalse (← Distributed.isInitialized)
  -- Every case is rejected before opening a rendezvous socket, including when
  -- the selected backend is unavailable in the native build.
  let cases : Array (String × Nat × Nat × Nat × String) := #[
    ("gloo", 65536, 0, 1, "master_port"),
    ("gloo", 0, 0, 0, "world_size"),
    ("gloo", 0, 0, 2147483648, "world_size"),
    ("gloo", 0, 1, 1, "rank"),
    ("gloo", 0, 18446744073709551615, 1, "rank"),
    ("unsupported", 0, 0, 1, "backend")]
  for (backend, port, rank, worldSize, detail) in cases do
    Tests.assertThrows (Distributed.initProcessGroup backend "127.0.0.1" port rank worldSize)
      (some detail)
    LeanTest.assertFalse (← Distributed.isInitialized)
    Distributed.destroyProcessGroup
  LeanTest.assertFalse (← Distributed.isInitialized)

/-- Run on each of exactly two ranks in an initialized CPU process group.
    Retained inputs and earlier results detect writes into shared storage. -/
def checkTwoRankValues (rank : Nat) : IO Unit := do
  let rankValue := rank.toFloat + 1.0
  let input ← (Tensor.fromFloatArray #[rankValue]).setRequiresGrad true
  let reduced ← Distributed.allReduce input .sum
  LeanTest.assertEqual (← input.toFloatArray) #[rankValue]
  LeanTest.assertEqual (← reduced.toFloatArray) #[3.0]
  LeanTest.assertTrue (input.requiresGrad && reduced.requiresGrad && reduced.isLeaf)
    "Completed reductions preserve trainability without changing the input"
  let broadcast ← Distributed.broadcast input 0
  LeanTest.assertEqual (← input.toFloatArray) #[rankValue]
  LeanTest.assertEqual (← broadcast.toFloatArray) #[1.0]
  LeanTest.assertTrue (broadcast.requiresGrad && broadcast.isLeaf)
    "Broadcast results retain the input's trainability"

  let template ← (Tensor.zeros #[1]).setRequiresGrad true
  let gathered ← Distributed.allGatherList #[template, template] input
  LeanTest.assertEqual (← template.toFloatArray) #[0.0]
  LeanTest.assertEqual (← (← Tests.get gathered 0).toFloatArray) #[1.0]
  LeanTest.assertEqual (← (← Tests.get gathered 1).toFloatArray) #[2.0]
  LeanTest.assertTrue (gathered.all Tensor.requiresGrad)
  let next ← Distributed.allGatherList #[template, template] (Tensor.fromFloatArray #[rankValue + 10.0])
  LeanTest.assertEqual (← (← Tests.get next 0).toFloatArray) #[11.0]
  LeanTest.assertEqual (← (← Tests.get next 1).toFloatArray) #[12.0]
  LeanTest.assertEqual (← (← Tests.get gathered 0).toFloatArray) #[1.0]
  LeanTest.assertEqual (← (← Tests.get gathered 1).toFloatArray) #[2.0]

  let scattered ← Distributed.reduceScatterList template
    #[input, Tensor.fromFloatArray #[rankValue + 10.0]] .sum
  LeanTest.assertEqual (← template.toFloatArray) #[0.0]
  LeanTest.assertEqual (← scattered.toFloatArray) #[if rank == 0 then 3.0 else 23.0]
  LeanTest.assertTrue scattered.requiresGrad

  -- A dynamic static dtype must not turn native integer collectives into FP32.
  let integerInput := (Tensor.fromInt64Array #[(rank + 1).toInt64])
  let integerGathered ← Distributed.allGather 2 integerInput
  LeanTest.assertEqual integerGathered.raw.dtype .Int64
  LeanTest.assertEqual (← integerGathered.toFloatArray) #[1.0, 2.0]
  let integerChunks := (Tensor.fromInt64Array
    #[(rank + 1).toInt64, (rank + 11).toInt64])
  let integerScattered ← Distributed.reduceScatter 2 integerChunks .sum
  LeanTest.assertEqual integerScattered.raw.dtype .Int64
  LeanTest.assertEqual (← integerScattered.toFloatArray) #[if rank == 0 then 3.0 else 23.0]

  let awaiting ← Distributed.allReduceAsync input .sum
  LeanTest.assertEqual (← input.toFloatArray) #[rankValue]
  let completed ← awaiting
  LeanTest.assertEqual (← completed.toFloatArray) #[3.0]
  LeanTest.assertTrue (completed.requiresGrad && completed.isLeaf)
  let awaitingTree ← Distributed.allReduceGradsAsync (input, input) .sum
  LeanTest.assertEqual (← input.toFloatArray) #[rankValue]
  let completedTree ← awaitingTree
  LeanTest.assertEqual (← completedTree.1.toFloatArray) #[3.0]
  LeanTest.assertEqual (← completedTree.2.toFloatArray) #[3.0]
  LeanTest.assertTrue (completedTree.1.requiresGrad && completedTree.2.requiresGrad)

open Examples.NanoChat in
/-- Two optimizer steps of a small nanochat GPT: across the two ranks, each on
one of the two rows of the batch, and on one rank on the whole batch, from the
same initial weights. The weights are mixed with noise, as zero output projections
leave gradients so close to zero that their rounding decides AdamW's first
steps. Three layers put the backout layer before the last: taken from the last
layer, the backout only scales the input of the final norm, `backout_lambda`
has no gradient and AdamW steps on its rounding. -/
def checkNanoChatOptimizer (rank : Nat) : IO Unit := do
  let cfg : GPT.Config := { sequenceLen := 8, vocabSize := 100, nLayer := 3, nHead := 2, nKvHead := 2,
                            halfHeadDim := 12, windowPattern := #[.long] }
  let rows : Array (Array Nat) := #[(Array.range 9).map (· * 7 % 100), (Array.range 9).map (· * 13 % 100 + 1)]
  let ids (sel : Array (Array Nat)) (b : Nat) (drop : Nat) : IO (Indices #[b, 8] 100 .CPU) := do
    let flat := sel.flatMap (·.extract drop (drop + 8))
    let ix ← IO.ofExcept (Indices.ofArray? flat 100)
    if h : flat.size = b * 8 then pure (ix.reshape #[b, 8] (by simp [h]))
    else throw (IO.userError "row length")
  let rope ← cfg.rope .CPU
  let setup : Optim.Setup := {}
  let sched : Optim.Schedule := { muonWeightDecay := 0.1 }
  let run (sh : Optim.Sharding cfg) (sel : Array (Array Nat)) (b : Nat) (hb : 0 < b * 8) :
      IO (GPT.GPT cfg .Float32) := do
    Tyr.manualSeed 7
    let model ← GPT.GPT.init cfg .Float32 .CPU
    let mut model ← FloatingTensorStruct.mapM (fun t => do
      Tensor.parameter (Tensor.lerp (Tensor.detach t) (← Tensor.uniformLike t (-1.0) 1.0) 0.05)) model
    let mut state := Optim.State.init sh model
    for _ in [:2] do
      let loss := GPT.loss (← model.forward rope (← ids sel b 0) (by decide)) (← ids sel b 1) hb
      Tensor.backwardLoss loss
      (model, state) ← Optim.step setup sched model (← TensorStruct.grads model) state
    pure model
  let whole ← run (Optim.Sharding.single cfg) rows 2 (by decide)
  let sh ← IO.ofExcept (Optim.Sharding.make? cfg ⟨2, by decide⟩ rank)
  let split ← run sh #[rows[rank]!] 1 (by decide)
  let pairs := whole.namedTensors.zip split.namedTensors
  for ((name, a), (_, b)) in pairs do
    let xs ← RawTensor.toFloatArray (RawTensor.castDType a .Float32)
    let ys ← RawTensor.toFloatArray (RawTensor.castDType b .Float32)
    let diff := (xs.zip ys).foldl (fun m (x, y) => max m (Float.abs (x - y))) 0.0
    LeanTest.assertTrue (diff ≤ 2e-3) s!"{name} differs by {diff} between one rank and two"

/-- Exercise normal cleanup, reinitialization, and cleanup after an action error
    on a real two-rank Gloo group. This is run by the bounded separate launcher. -/
def checkTwoRankSession (rank port restartPort : Nat) : IO Unit := do
  let result ← Distributed.withDistributed "gloo" "127.0.0.1" port rank 2 do
    checkTwoRankValues rank
    checkNanoChatOptimizer rank
    Distributed.barrier
    pure (rank + 7)
  LeanTest.assertEqual result (rank + 7)
  LeanTest.assertFalse (← Distributed.isInitialized)
    "A successful distributed action must release its process group"

  -- Cleanup is local: the first barrier does not guarantee that rank 0 has
  -- closed its TCPStore before rank 1 starts rendezvous again.
  let failure ← try
    Distributed.withDistributed "gloo" "127.0.0.1" restartPort rank 2 do
      Distributed.barrier
      throw (IO.userError "intentional distributed action failure")
    pure none
  catch error => pure (some error.toString)
  let retained ← Distributed.isInitialized
  -- Also clean up the unfixed baseline, so a failing regression leaves no peer.
  if retained then Distributed.destroyProcessGroup
  LeanTest.assertEqual failure (some "intentional distributed action failure")
  LeanTest.assertFalse retained
    "A failing distributed action must release its process group"

end Tests.DistributedValues
