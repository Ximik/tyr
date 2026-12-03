import Tyr.Core.Typed
import Tyr.Model.Qwen3
import LeanTest

open Tyr
open Tyr.Qwen3

private def tinyCfg : Config := {
  vocab_size := 64
  hidden_size := 32
  intermediate_size := 64
  num_hidden_layers := 2
  num_attention_heads := 4
  num_key_value_heads := 2
  half_head_dim := 4
  rope_theta := 10000.0
  rms_norm_eps := 1e-6
}

private def flattenIds {batch seq : Nat} (ids : Tensor { shape := #[batch, seq], dtype := .Int64, device := .CPU }) : Array UInt64 :=
  let flat : Tensor { shape := #[batch * seq], dtype := .Int64, device := .CPU } := Tensor.reshape (Tensor.toInt64 ids) #[batch * seq]
  Tensor.toUInt64Array flat

private def rowToken (vals : Array UInt64) (seq : Nat) (row col : Nat) : UInt64 :=
  vals.getD (row * seq + col) 0

@[test]
def testQwen3InitAndForward : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[1, 2, 3, 4]) #[1, 4]) _)
  let logits := model.forward ids
  LeanTest.assertEqual logits.runtimeShape #[1, 4, tinyCfg.vocab_size]
    "forward should return [batch, seq, vocab]"

@[test]
def testQwen3GreedyCachedUncachedParity : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[3, 2, 1]) #[1, 3]) _)

  let ⟨outSeqCached, outCached⟩ ← model.generateGreedy ids 4 #[]
  let ⟨outSeqUncached, outUncached⟩ ← model.generateGreedyUncached ids 4 #[]

  LeanTest.assertEqual outSeqCached (3 + 4)
    "cached generation should append maxNewTokens"
  LeanTest.assertEqual outSeqUncached (3 + 4)
    "uncached generation should append maxNewTokens"

  let cachedFlat : Tensor { shape := #[outSeqCached], dtype := .Int64, device := .CPU } := Tensor.reshape (Tensor.toInt64 outCached.toTensor) #[outSeqCached]
  let uncachedFlat : Tensor { shape := #[outSeqUncached], dtype := .Int64, device := .CPU } := Tensor.reshape (Tensor.toInt64 outUncached.toTensor) #[outSeqUncached]
  let cachedIds := Tensor.toUInt64Array cachedFlat
  let uncachedIds := Tensor.toUInt64Array uncachedFlat

  LeanTest.assertEqual cachedIds uncachedIds
    "cached and uncached greedy decoding should produce identical tokens"

@[test]
def testQwen3ConfigLoad : IO Unit := do
  let path := "/tmp/qwen3_config_test.json"
  let json :=
    "{\"model_type\":\"qwen3\",\"vocab_size\":128,\"hidden_size\":48,\"intermediate_size\":96," ++
    "\"num_hidden_layers\":3,\"num_attention_heads\":6,\"num_key_value_heads\":2," ++
    "\"rope_theta\":500000.0,\"max_position_embeddings\":4096}"
  IO.FS.writeFile path json
  let cfg ← Config.loadFromFile path
  LeanTest.assertEqual cfg.vocab_size 128 "vocab_size should load from json"
  LeanTest.assertEqual cfg.hidden_size 48 "hidden_size should load from json"
  LeanTest.assertEqual cfg.num_attention_heads 6 "num_attention_heads should load from json"
  LeanTest.assertEqual cfg.head_dim 8 "head_dim should default to hidden_size / num_attention_heads"

@[test]
def testQwen3ConfigLoadRejectsInvalidInvariants : IO Unit := do
  let path := "/tmp/qwen3_config_invalid_test.json"
  let json :=
    "{\"model_type\":\"qwen3\",\"vocab_size\":128,\"hidden_size\":49,\"intermediate_size\":96," ++
    "\"num_hidden_layers\":3,\"num_attention_heads\":6,\"num_key_value_heads\":2}"
  IO.FS.writeFile path json
  let threw ←
    try
      let _ ← Config.loadFromFile path
      pure false
    catch _ =>
      pure true
  LeanTest.assertTrue threw "config loader should reject invalid hidden/heads divisibility"

@[test]
def testQwen3GreedyUncachedEmptyPromptThrows : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[]) #[1, 0]) _)
  let threw ←
    try
      let _ ← model.generateGreedyUncached ids 1 #[]
      pure false
    catch _ =>
      pure true
  LeanTest.assertTrue threw "generateGreedyUncached should reject empty prompt"

@[test]
def testQwen3GreedyCachedEmptyPromptThrows : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[]) #[1, 0]) _)
  let rejected ←
    try
      let _ ← model.generateGreedy ids 1 #[]
      pure false
    catch e => pure ((toString e).contains "non-empty prompt")
  LeanTest.assertTrue rejected "cached generateGreedy should reject an empty prompt before sizing its cache"

set_option linter.unusedVariables false in
example : True := by
  fail_if_success
    have := KVCache.init (batch := 1) (heads := 1) (headDim := 4) 0
  trivial

set_option linter.unusedVariables false in
example (layer : Qwen.QwenLayer (device := .CPU) 8 2 1 4 16 .Float32)
    (x : Tensor { shape := #[1, 1, 8], dtype := .Float32, device := .CPU })
    (cos sin : Tensor { shape := #[1, 2], dtype := .Float32, device := .CPU }) : True := by
  let fresh : KVCache 1 1 4 2 0 .Float32 := KVCache.init 2
  -- A step on a fresh cache writes slot 0 and attends over it alone.
  have : _ × KVCache 1 1 4 2 1 .Float32 := layer.forwardCached (by decide) x cos sin fresh (by decide)
  -- Writing slot 1 of a fresh cache would attend over the unwritten slot 0.
  fail_if_success
    have : _ × KVCache 1 1 4 2 2 .Float32 := layer.forwardCached (by decide) x cos sin fresh (by decide)
  trivial

@[test]
def testQwen3GreedyZeroNewTokensIdentity : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[4, 5, 6]) #[1, 3]) _)
  let ⟨seqCached, outCached⟩ ← model.generateGreedy ids 0 #[]
  let ⟨seqUncached, outUncached⟩ ← model.generateGreedyUncached ids 0 #[]
  LeanTest.assertEqual seqCached 3 "cached generation with maxNewTokens=0 should preserve prompt length"
  LeanTest.assertEqual seqUncached 3 "uncached generation with maxNewTokens=0 should preserve prompt length"
  let flatCached : Tensor { shape := #[seqCached], dtype := .Int64, device := .CPU } := Tensor.reshape outCached.toTensor #[seqCached]
  let flatUncached : Tensor { shape := #[seqUncached], dtype := .Int64, device := .CPU } := Tensor.reshape outUncached.toTensor #[seqUncached]
  let gotCached := Tensor.toUInt64Array flatCached
  let gotUncached := Tensor.toUInt64Array flatUncached
  LeanTest.assertEqual gotCached #[4, 5, 6] "cached generation should return identity sequence when no new tokens requested"
  LeanTest.assertEqual gotUncached #[4, 5, 6] "uncached generation should return identity sequence when no new tokens requested"

@[test]
def testQwen3BatchedEosIsRowAware : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let promptRows : Array (Array Int64) := #[
    #[1, 2, 3],
    #[3, 2, 1],
    #[4, 5, 6],
    #[6, 5, 4],
    #[7, 8, 9],
    #[9, 8, 7]
  ]

  let mut selected : Option (Tensor { shape := #[2, 3], dtype := .Int64, device := .CPU } × UInt64) := none
  for i in [:promptRows.size] do
    if selected.isNone then
      for j in [:promptRows.size] do
        if selected.isNone then
          let row0 := promptRows.getD i #[1, 2, 3]
          let row1 := promptRows.getD j #[3, 2, 1]
          let ids : Tensor { shape := #[2, 3], dtype := .Int64, device := .CPU } := (← IO.ofExcept (Tensor.fromInt64ArrayAs? (row0 ++ row1) #[2, 3]))
          let ⟨seqBase, outBase⟩ ← model.generateGreedy (← IO.ofExcept (Indices.ofTensor? ids _)) 2 #[]
          let baseVals := flattenIds outBase.toTensor
          let row0Step1 := rowToken baseVals seqBase 0 3
          let row0Step2 := rowToken baseVals seqBase 0 4
          let row1Step1 := rowToken baseVals seqBase 1 3
          if row0Step1 != row1Step1 && row0Step2 != row0Step1 then
            selected := some (ids, row0Step1)

  match selected with
  | none =>
    LeanTest.assertTrue false
      "failed to find a deterministic prompt pair for batched row-aware EOS validation"
  | some (ids, eosTok) =>
    let ⟨seqCached, outCached⟩ ← model.generateGreedy (← IO.ofExcept (Indices.ofTensor? ids _)) 4 #[eosTok.toUInt32]
    let ⟨seqUncached, outUncached⟩ ← model.generateGreedyUncached (← IO.ofExcept (Indices.ofTensor? ids _)) 4 #[eosTok.toUInt32]
    LeanTest.assertEqual seqCached seqUncached
      "cached and uncached EOS-aware decode should stop at same sequence length"

    let cachedVals := flattenIds outCached.toTensor
    let uncachedVals := flattenIds outUncached.toTensor
    LeanTest.assertEqual cachedVals uncachedVals
      "cached and uncached EOS-aware decode should match token-by-token"

    let row0First := rowToken cachedVals seqCached 0 3
    let row1First := rowToken cachedVals seqCached 1 3
    LeanTest.assertEqual row0First eosTok
      "row 0 should emit EOS at its finishing step"
    LeanTest.assertTrue (row1First != eosTok)
      "row 1 should still be active when row 0 first reaches EOS"

    for t in [3:seqCached] do
      let tok := rowToken cachedVals seqCached 0 t
      LeanTest.assertEqual tok eosTok
        "once finished, a row should stay on EOS for subsequent decode steps"

private def mropeConfig (ropeScaling : String) : Lean.Json :=
  match Lean.Json.parse ("{\"vocab_size\":8,\"hidden_size\":8,\"num_attention_heads\":2," ++
      "\"num_key_value_heads\":1,\"head_dim\":4,\"rope_scaling\":" ++ ropeScaling ++ "}") with
  | .ok j => j
  | .error e => panic! e

@[test]
def testQwenConfigRecordsTheMRopeLayout : IO Unit := do
  let omni ← IO.ofExcept <| Qwen.QwenConfig.parseJson
    (mropeConfig "{\"type\":\"default\",\"mrope_section\":[1,1,0]}") {} (allowMRope := true)
  LeanTest.assertTrue (omni.mrope == some { sections := #[1, 1, 0], interleaved := false })
    "type default with mrope_section is recorded"
  let asr ← IO.ofExcept <| Qwen.QwenConfig.parseJson
    (mropeConfig "{\"rope_type\":\"default\",\"mrope_section\":[1,0,1],\"interleaved\":true,\"mrope_interleaved\":true}")
    {} (allowMRope := true)
  LeanTest.assertTrue (asr.mrope == some { sections := #[1, 0, 1], interleaved := true })
    "the interleaved layout is recorded"
  let plain ← IO.ofExcept <| Qwen.QwenConfig.parseJson (mropeConfig "null") {}
  LeanTest.assertTrue plain.mrope.isNone "no rope_scaling records no layout"

@[test]
def testQwenConfigRejectsRopeScalingItDoesNotImplement : IO Unit := do
  let rejected (ropeScaling : String) (allowMRope : Bool := true) : Bool :=
    (Qwen.QwenConfig.parseJson (mropeConfig ropeScaling) {} (allowMRope := allowMRope)).toOption.isNone
  LeanTest.assertTrue (rejected "{\"type\":\"default\",\"mrope_section\":[1,1,0]}" (allowMRope := false))
    "multimodal RoPE needs allowMRope"
  LeanTest.assertTrue (rejected "{\"type\":\"yarn\",\"mrope_section\":[1,1,0]}") "another type with mrope_section"
  LeanTest.assertTrue (rejected "{\"type\":\"default\",\"mrope_section\":[1,1,0],\"factor\":2.0}") "an unread key"
  LeanTest.assertTrue (rejected "{\"type\":\"default\",\"mrope_section\":[1,1,1]}") "sections not summing to head_dim / 2"
  LeanTest.assertTrue (rejected "{\"type\":\"mrope\"}") "mrope without sections"
  LeanTest.assertTrue (rejected "{\"type\":\"default\",\"mrope_section\":[1,1,0],\"interleaved\":true,\"mrope_interleaved\":false}")
    "contradicting interleave flags"

private def tinyIds (vals : Array Nat) (batch seq : Nat) : IO (Indices #[batch, seq] tinyCfg.vocab_size .CPU) := do
  let ids ← IO.ofExcept (Indices.ofArray? vals tinyCfg.vocab_size)
  let ⟨h⟩ ← if h : vals.size = batch * seq then pure (PLift.up h) else
    throw <| IO.userError s!"{vals.size} ids for a [{batch}, {seq}] batch"
  pure (ids.reshape #[batch, seq] (by simp [h]))

private def assertClose {σ τ : StaticSpec} (actual : Tensor σ) (expected : Tensor τ) (what : String) : IO Unit := do
  let a := actual.toFloatArray
  let b := expected.toFloatArray
  LeanTest.assertEqual a.size b.size what
  for i in [:a.size] do
    LeanTest.assertTrue ((a[i]! - b[i]!).abs <= 1e-4) s!"{what}: element {i}: {a[i]!} vs {b[i]!}"

/-- Each row of a batch padded on the left gives what it gives alone: the
logits of forced tokens and the greedy continuation. -/
@[test]
def testQwen3PaddedBatchMatchesRows : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let long : Array Nat := #[5, 9, 1, 33, 7]
  let short : Array Nat := #[12, 40, 3]
  let forced : Array Nat := #[8, 2, 17]
  let batchIds ← tinyIds (long ++ #[0, 0] ++ short) 2 5
  let pad : Vector (Fin 5) 2 := #v[0, 2]
  let batched ← model.forcedLogits batchIds (← tinyIds (forced ++ forced) 2 3) pad
  let alone0 ← model.forcedLogits (← tinyIds long 1 5) (← tinyIds forced 1 3)
  let alone1 ← model.forcedLogits (← tinyIds short 1 3) (← tinyIds forced 1 3)
  assertClose (batched.slice 0 0 1) alone0 "long row's forced logits"
  assertClose (batched.slice 0 1 1) alone1 "short row's forced logits"
  let ⟨n, generated⟩ ← model.generateGreedy batchIds 4 (pad := pad)
  let ⟨n0, generated0⟩ ← model.generateGreedy (← tinyIds long 1 5) 4
  let ⟨n1, generated1⟩ ← model.generateGreedy (← tinyIds short 1 3) 4
  let rows := flattenIds generated.toTensor
  let row0 := flattenIds generated0.toTensor
  let row1 := flattenIds generated1.toTensor
  LeanTest.assertEqual (rows.extract 5 n) (row0.extract 5 n0) "long row's continuation"
  LeanTest.assertEqual (rows.extract (n + 5) (2 * n)) (row1.extract 3 n1) "short row's continuation"
