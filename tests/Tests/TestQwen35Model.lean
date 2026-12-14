import Tyr.Model.Qwen35.ConfigIO
import Tyr.Model.Qwen35.Weights
import LeanTest
import Tests.Assertions

open Tyr
open Tyr.Inference
open Tyr.Qwen35

private def floatArrayDynamic (values : Array Float) := (Tensor.fromFloatArray values)

private def tinyDenseCfg : Config := {
  vocab_size := 64
  hidden_size := 32
  intermediate_size := 64
  num_hidden_layers := 3
  num_attention_heads := 4
  num_key_value_heads := 2
  head_dim := 8
  rope_theta := 10000.0
  half_rotary_dim := 4
  rms_norm_eps := 1e-6
  linear_conv_kernel_dim := 4
  linear_key_head_dim := 4
  linear_value_head_dim := 4
  linear_num_key_heads := 2
  linear_num_value_heads := 4
  layer_types := #[.linearAttention, .fullAttention, .linearAttention]
  moe_intermediate_size := 16
  shared_expert_intermediate_size := 16
  num_experts_per_tok := 2
  num_experts := 0
  tie_word_embeddings := false
  eos_token_id := some 2
}

private def tinyMoeCfg : Config := {
  tinyDenseCfg with
  intermediate_size := 0
  moe_intermediate_size := 8
  shared_expert_intermediate_size := 16
  num_experts_per_tok := 2
  num_experts := 4
  expertsValid := by decide, moeWidthPos := by decide
}

private def tinyBatchedEosCfg : Config := {
  vocab_size := 4
  hidden_size := 4
  intermediate_size := 4
  num_hidden_layers := 0
  num_attention_heads := 1
  num_key_value_heads := 1
  head_dim := 4
  rope_theta := 10000.0
  half_rotary_dim := 2
  rms_norm_eps := 1e-6
  linear_conv_kernel_dim := 1
  linear_key_head_dim := 1
  linear_value_head_dim := 1
  linear_num_key_heads := 1
  linear_num_value_heads := 1
  layer_types := #[]
  moe_intermediate_size := 4
  shared_expert_intermediate_size := 4
  num_experts_per_tok := 1
  num_experts := 0
  tie_word_embeddings := false
  eos_token_id := some 2
}

private def tinyAttentionCfg : Config := {
  vocab_size := 8
  hidden_size := 4
  intermediate_size := 8
  num_hidden_layers := 1
  num_attention_heads := 2
  num_key_value_heads := 2
  head_dim := 2
  rope_theta := 10000.0
  half_rotary_dim := 1
  rms_norm_eps := 1e-6
  linear_conv_kernel_dim := 1
  linear_key_head_dim := 1
  linear_value_head_dim := 1
  linear_num_key_heads := 1
  linear_num_value_heads := 1
  layer_types := #[.fullAttention]
  moe_intermediate_size := 4
  shared_expert_intermediate_size := 4
  num_experts_per_tok := 1
  num_experts := 0
  tie_word_embeddings := false
  eos_token_id := some 2
}

private def approxEq (a b : Float) (tol : Float := 1e-4) : Bool :=
  Float.abs (a - b) <= tol

private def batchedEosDeterministicModel : IO (Qwen35ForCausalLM (device := .CPU) tinyBatchedEosCfg) := do
  let base ← Qwen35ForCausalLM.init tinyBatchedEosCfg false
  let embedVals : Array Int64 := #[
    1, 0, 0, 0,
    0, 1, 0, 0,
    0, 0, 1, 0,
    0, 0, 0, 1
  ]
  let lmHeadVals : Array Int64 := #[
    0, 0, 0, 0,
    0, 1, 1, 1,
    1, 0, 0, 0,
    0, 0, 0, 0
  ]
  let embed : Tensor { shape := #[4, 4], device := .CPU, dtype := .Float32 } := Tensor.toFloat32 (Tensor.reshape (Tensor.fromInt64Array embedVals) #[4, 4])
  let lmHead : Tensor { shape := #[4, 4], device := .CPU, dtype := .Float32 } := Tensor.toFloat32 (Tensor.reshape (Tensor.fromInt64Array lmHeadVals) #[4, 4])
  pure {
    base with
    model := { base.model with embed_tokens := embed }
    lmHead := lmHead
  }

private def rowTokenIds {seq : Nat}
    (tokens : Tensor { shape := #[2, seq], dtype := .Int64, device := .CPU })
    (row : Fin 2)
    : Array UInt64 :=
  let row2d : Tensor { shape := #[1, seq], dtype := .Int64, device := .CPU } :=
    Tensor.slice tokens 0 row 1 (_bounds := by simp; omega)
  let flat : Tensor { shape := #[seq], dtype := .Int64, device := .CPU } := Tensor.reshape (id row2d) #[seq]
  Tensor.toUInt64Array flat

@[test]
def testQwen35DenseInitAndForward : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyDenseCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[1, 2, 3, 4, 5]) #[1, 5]) _)
  let logits := model.forward tinyDenseCfg ids
  LeanTest.assertEqual logits.runtimeShape #[1, 5, tinyDenseCfg.vocab_size]
    "dense forward should return [batch, seq, vocab]"

@[test]
def testQwen35GreedyCachedEmptyPromptThrows : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyDenseCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[]) #[1, 0]) _)
  let rejected ←
    try
      let _ ← model.generateGreedy tinyDenseCfg ids 1 #[]
      pure false
    catch e => pure ((toString e).contains "non-empty prompt")
  LeanTest.assertTrue rejected "cached generate should reject an empty prompt before sizing its cache"

@[test]
def testQwen35DenseGreedyCachedUncachedParity : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyDenseCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[3, 1, 2, 4]) #[1, 4]) _)

  let ⟨seqCached, outCached⟩ ← model.generateGreedy tinyDenseCfg ids 4 #[]
  let ⟨seqUncached, outUncached⟩ ←
    model.generateUncached tinyDenseCfg ids 4 .greedy #[]

  LeanTest.assertEqual seqCached (4 + 4)
    "cached greedy should append maxNewTokens"
  LeanTest.assertEqual seqUncached (4 + 4)
    "uncached greedy should append maxNewTokens"

  let cachedFlat : Tensor { shape := #[seqCached], dtype := .Int64, device := .CPU } := Tensor.reshape (id outCached.toTensor) #[seqCached]
  let uncachedFlat : Tensor { shape := #[seqUncached], dtype := .Int64, device := .CPU } := Tensor.reshape (id outUncached.toTensor) #[seqUncached]
  let cachedIds := Tensor.toUInt64Array cachedFlat
  let uncachedIds := Tensor.toUInt64Array uncachedFlat

  LeanTest.assertEqual cachedIds uncachedIds
    "cached and uncached greedy should produce the same tokens"

@[test]
def testQwen35AttentionUsesPerHeadQGateLayout : IO Unit := do
  let cfg := tinyAttentionCfg
  let qProj : Tensor { shape := #[cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size], device := .CPU, dtype := .Float32 } :=
    Tensor.reshape (floatArrayDynamic #[
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      10.0, 0.0, 0.0, 0.0,
      0.0, 10.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0,
      0.0, 0.0, -10.0, 0.0,
      0.0, 0.0, 0.0, -10.0
    ]) #[cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size]
  let ident : Tensor { shape := #[cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size], device := .CPU, dtype := .Float32 } :=
    Tensor.reshape (floatArrayDynamic #[
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0
    ]) #[cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size]
  let oProj : Tensor { shape := #[cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim], device := .CPU, dtype := .Float32 } :=
    Tensor.reshape (floatArrayDynamic #[
      1.0, 0.0, 0.0, 0.0,
      0.0, 1.0, 0.0, 0.0,
      0.0, 0.0, 1.0, 0.0,
      0.0, 0.0, 0.0, 1.0
    ]) #[cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim]
  let attn : Qwen35Attention cfg := {
    q_proj := qProj
    k_proj := ident
    v_proj := ident
    o_proj := oProj
    q_norm := ← Qwen35RMSNorm.initZeroCentered cfg.head_dim cfg.rms_norm_eps
    k_norm := ← Qwen35RMSNorm.initZeroCentered cfg.head_dim cfg.rms_norm_eps
  }
  let x : Tensor { shape := #[1, 1, cfg.hidden_size], device := .CPU, dtype := .Float32 } :=
    Tensor.reshape (floatArrayDynamic #[1.0, 2.0, 3.0, 4.0]) #[1, 1, cfg.hidden_size]
  let (cos, sin) := Tensor.rotaryFreqs 1 (Config.rotaryHalfDim cfg) cfg.rope_theta x.device
  let out : Tensor { shape := #[1, 1, cfg.hidden_size], device := .CPU, dtype := .Float32 } := attn.forward cfg x cos sin true
  let vals := Tensor.toFloatArray (id out)
  LeanTest.assertTrue (approxEq vals[0]! (1.0 / (1.0 + Float.exp (-10.0))) 1e-4)
    "head 0 dim 0 should use the head-local gate rows"
  LeanTest.assertTrue (approxEq vals[1]! (2.0 / (1.0 + Float.exp (-20.0))) 1e-4)
    "head 0 dim 1 should use the head-local gate rows"
  LeanTest.assertTrue (Float.abs vals[2]! < 1e-4)
    "head 1 dim 0 should be suppressed by its negative gate rows"
  LeanTest.assertTrue (Float.abs vals[3]! < 1e-4)
    "head 1 dim 1 should be suppressed by its negative gate rows"

@[test]
def testQwen35RMSNormCheckpointWeightIsZeroCentered : IO Unit := do
  let raw : Tensor { shape := #[2], device := .CPU, dtype := .Float32 } := floatArrayDynamic #[0.25, -0.5]
  let norm := Qwen35RMSNorm.fromCheckpointWeight ⟨.Float32, raw⟩
  let x : Tensor { shape := #[1, 2], device := .CPU, dtype := .Float32 } := Tensor.reshape (floatArrayDynamic #[1.0, 1.0]) #[1, 2]
  let out := norm.forward2d x
  let vals := Tensor.toFloatArray (id out)
  LeanTest.assertTrue (approxEq vals[0]! 1.25 1e-5)
    "checkpoint RMSNorm weight should be preserved directly"
  LeanTest.assertTrue (approxEq vals[1]! 0.5 1e-5)
    "Qwen3.5 RMSNorm checkpoint weights are already zero-centered"

@[test]
def testQwen35DenseGreedyStreamParity : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyDenseCfg
  let ids : Tensor { shape := #[1, 4], dtype := .Int64, device := .CPU } := Tensor.reshape (Tensor.fromInt64Array #[7, 2, 5, 1]) #[1, 4]

  let streamedRef ← IO.mkRef (#[] : Array UInt64)
  let onStep : StreamCallback 1 _ := fun _ nextTok => do
    let flat : Tensor { shape := #[1], dtype := .Int64, device := .CPU } := nextTok.toTensor
    let vals := Tensor.toUInt64Array flat
    streamedRef.modify (fun xs => xs ++ vals)

  let ⟨seqStream, outStream⟩ ←
    model.generateStream tinyDenseCfg (← IO.ofExcept (Indices.ofTensor? ids _)) onStep 4 .greedy #[]
  let ⟨seqPlain, outPlain⟩ ←
    model.generate tinyDenseCfg (← IO.ofExcept (Indices.ofTensor? ids _)) 4 .greedy #[]

  LeanTest.assertEqual seqStream seqPlain
    "streaming and non-streaming cached generation should have equal output length"

  let streamFlat : Tensor { shape := #[seqStream], dtype := .Int64, device := .CPU } := Tensor.reshape (id outStream.toTensor) #[seqStream]
  let plainFlat : Tensor { shape := #[seqPlain], dtype := .Int64, device := .CPU } := Tensor.reshape (id outPlain.toTensor) #[seqPlain]
  let streamIds := Tensor.toUInt64Array streamFlat
  let plainIds := Tensor.toUInt64Array plainFlat
  LeanTest.assertEqual streamIds plainIds
    "streaming and non-streaming cached generation should produce identical token ids"

  let streamed ← streamedRef.get
  LeanTest.assertEqual streamed.size 4
    "stream callback should be invoked once per generated token"

@[test]
def testQwen35BatchedEosStopsPerRow : IO Unit := do
  let model ← batchedEosDeterministicModel
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[0, 3]) #[2, 1]) _)
  let eos := #[2]

  let ⟨seqCached, outCached⟩ ← model.generate tinyBatchedEosCfg ids 2 .greedy eos
  let ⟨seqUncached, outUncached⟩ ← model.generateUncached tinyBatchedEosCfg ids 2 .greedy eos

  LeanTest.assertEqual seqCached 3
    "cached generation should append maxNewTokens when at least one row is unfinished"
  LeanTest.assertEqual seqUncached 3
    "uncached generation should append maxNewTokens when at least one row is unfinished"

  let row0Cached := rowTokenIds outCached.toTensor 0
  let row1Cached := rowTokenIds outCached.toTensor 1
  let row0Uncached := rowTokenIds outUncached.toTensor 0
  let row1Uncached := rowTokenIds outUncached.toTensor 1

  LeanTest.assertEqual row0Cached #[0, 2, 2]
    "cached path should keep finished rows at EOS while other rows continue"
  LeanTest.assertEqual row1Cached #[3, 1, 1]
    "cached path should continue decoding unfinished rows"
  LeanTest.assertEqual row0Uncached #[0, 2, 2]
    "uncached path should keep finished rows at EOS while other rows continue"
  LeanTest.assertEqual row1Uncached #[3, 1, 1]
    "uncached path should continue decoding unfinished rows"

  LeanTest.assertEqual row0Cached row0Uncached
    "cached and uncached row 0 outputs should match in batched EOS handling"
  LeanTest.assertEqual row1Cached row1Uncached
    "cached and uncached row 1 outputs should match in batched EOS handling"

@[test]
def testQwen35MoeInitAndForward : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyMoeCfg
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[5, 6, 7]) #[1, 3]) _)
  let logits := model.forward tinyMoeCfg ids
  LeanTest.assertEqual logits.runtimeShape #[1, 3, tinyMoeCfg.vocab_size]
    "moe forward should return [batch, seq, vocab]"

@[test]
def testQwen35BFloat16ExpertsFloat32Routing : IO Unit := do
  let cfg : Config := { tinyMoeCfg with
    hidden_size := 2
    num_experts := 2
    num_experts_per_tok := 2
    moe_intermediate_size := 1
    expertsValid := by decide, moeWidthPos := by decide
  }
  -- Both experts compute SiLU(1). Float32 routing weights sum to one,
  -- so weighting must preserve that value rather than sum unweighted experts.
  let experts : Qwen35MoeExperts cfg .BFloat16 := {
    gate_up_proj := (Tensor.full #[2, 2, 2] 0.5).toBFloat16
    down_proj := (Tensor.ones #[2, 2, 1]).toBFloat16
  }
  let hidden := (Tensor.ones #[1, 2]).toBFloat16
  let weights := (Tensor.fromFloatArray #[0.25, 0.75]).reshape #[1, 2]
  let indices ← IO.ofExcept (Indices.ofTensor? ((Tensor.fromInt64Array #[0, 1]).reshape #[1, 2]) _)
  let actual := experts.forward2d cfg hidden weights indices
  LeanTest.assertEqual actual.actualSpec.dtype .BFloat16
  for value in (actual.toFloatArray) do
    LeanTest.assertTrue (approxEq value 0.73046875 0.005)
      s!"Float32 routing weights must scale BF16 expert outputs: got {value}"

@[test]
def testQwen35BFloat16IntegerPaddingMask : IO Unit := do
  let net ← Qwen35GatedDeltaNet.init tinyDenseCfg (dtype := .BFloat16)
  let hidden := (Tensor.ones #[2, 2, tinyDenseCfg.hidden_size]).toBFloat16
  let mask := (Tensor.fromInt64Array #[1, 0, 0, 1]).reshape #[2, 2]
  let expanded := Tensor.broadcastTo (mask.reshape #[2, 2, 1]) #[2, 2, tinyDenseCfg.hidden_size]
  let masked := Tensor.mul hidden expanded
  let (expected, _) := net.forward tinyDenseCfg masked
  let (actual, _) := net.forward tinyDenseCfg hidden (some mask)
  LeanTest.assertEqual actual.actualSpec.dtype .BFloat16
  let expectedValues := expected.toFloatArray
  let actualValues := actual.toFloatArray
  LeanTest.assertEqual actualValues.size expectedValues.size
  for i in [:actualValues.size] do
    LeanTest.assertTrue (approxEq actualValues[i]! expectedValues[i]! 1e-6)
      "integer padding masks must use native promotion without widening BF16 activations"

@[test]
def testQwen35ConfigLoad : IO Unit := do
  let path := "/tmp/qwen35_config_test.json"
  let json :=
    "{\"vocab_size\":128,\"hidden_size\":48,\"intermediate_size\":96," ++
    "\"num_hidden_layers\":4,\"num_attention_heads\":6,\"num_key_value_heads\":2," ++
    "\"head_dim\":8,\"linear_num_key_heads\":3,\"linear_num_value_heads\":6," ++
    "\"linear_key_head_dim\":4,\"linear_value_head_dim\":4," ++
    "\"attn_output_gate\":true,\"mamba_ssm_dtype\":\"float32\"," ++
        "\"moe_intermediate_size\":12,\"shared_expert_intermediate_size\":24," ++
    "\"num_experts\":8,\"num_experts_per_tok\":2," ++
    "\"layer_types\":[\"linear_attention\",\"full_attention\",\"linear_attention\",\"full_attention\"]," ++
    "\"rope_parameters\":{\"rope_theta\":500000.0,\"partial_rotary_factor\":0.5," ++
    "\"mrope_interleaved\":true,\"mrope_section\":[2,2,2]}," ++
    "\"mtp_num_hidden_layers\":1,\"mtp_use_dedicated_embeddings\":false}"
  IO.FS.writeFile path json

  let cfg ← Config.loadFromFile path
  LeanTest.assertEqual cfg.vocab_size 128 "vocab_size should load"
  LeanTest.assertEqual cfg.hidden_size 48 "hidden_size should load"
  LeanTest.assertEqual cfg.num_experts 8 "num_experts should load"
  LeanTest.assertEqual cfg.layer_types.size 4 "layer_types should parse"
  LeanTest.assertEqual cfg.rope_theta 500000.0 "rope theta should load from rope_parameters"

@[test]
def testQwen35ConfigLoadNestedTextConfig : IO Unit := do
  let path := "/tmp/qwen35_config_test_nested.json"
  let json :=
    "{\"tie_word_embeddings\":true,\"text_config\":{" ++
    "\"vocab_size\":152000,\"hidden_size\":64,\"intermediate_size\":128," ++
    "\"num_hidden_layers\":6,\"num_attention_heads\":8,\"num_key_value_heads\":2," ++
    "\"head_dim\":8,\"linear_num_key_heads\":4,\"linear_num_value_heads\":8," ++
    "\"linear_key_head_dim\":4,\"linear_value_head_dim\":4," ++
    "\"moe_intermediate_size\":16,\"shared_expert_intermediate_size\":32," ++
    "\"num_experts\":16,\"num_experts_per_tok\":4," ++
    "\"attn_output_gate\":true," ++
    "\"eos_token_id\":151645," ++
    "\"rope_parameters\":{\"rope_theta\":10000000.0,\"partial_rotary_factor\":0.5," ++
    "\"mrope_interleaved\":true,\"mrope_section\":[11,11,10]}," ++
    "\"mtp_num_hidden_layers\":1,\"mtp_use_dedicated_embeddings\":false}}"
  IO.FS.writeFile path json

  let cfg ← Config.loadFromFile path
  LeanTest.assertEqual cfg.vocab_size 152000 "nested text_config vocab_size should load"
  LeanTest.assertEqual cfg.hidden_size 64 "nested text_config hidden_size should load"
  LeanTest.assertEqual cfg.tie_word_embeddings true "tie_word_embeddings should load from top level"
  LeanTest.assertEqual cfg.num_experts 16 "nested text_config num_experts should load"
  LeanTest.assertEqual cfg.eos_token_id (some 151645) "nested text_config eos token should load"

/-- The cached path on a prompt of three, a block of three and one step: the
linear layers carry their convolution window and delta-rule state between
blocks, the full layer its keys and values. -/
@[test] def testQwen35BlocksAfterPrefixMatchForward : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyDenseCfg
  let ids ← IO.ofExcept (Indices.ofTensor? ((Tensor.fromInt64Array #[5, 9, 1, 33, 7, 12, 40]).reshape #[1, 7]) _)
  let expected := model.forward tinyDenseCfg ids
  let (cos, sin) := Tensor.rotaryFreqs 7 (Config.rotaryHalfDim tinyDenseCfg) tinyDenseCfg.rope_theta
  let block {len : Nat} (n : Nat) (caches : HybridCache (device := .CPU) tinyDenseCfg 1 7 len) (fits : len + n ≤ 7) :
      IO (HybridCache (device := .CPU) tinyDenseCfg 1 7 (len + n)) := do
    let part := ids.slice 1 len n (_bounds := by simp; omega)
    let (hidden, next) := Qwen35Model.forwardCached tinyDenseCfg model.model (model.embedTokens part) cos sin caches fits
    let logits := Tensor.linear3d hidden model.lmHead
    let want : Tensor { shape := #[1, n, tinyDenseCfg.vocab_size], dtype := .Float32, device := .CPU } :=
      expected.slice 1 len n (_bounds := by simp; omega)
    let a := logits.toFloatArray
    let b := want.toFloatArray
    for i in [:a.size] do
      LeanTest.assertTrue ((a[i]! - b[i]!).abs <= 1e-4) s!"logit {i} after {len} positions: {a[i]!} vs {b[i]!}"
    pure next
  let caches ← Qwen35Model.allocCacheIO (dtype := .Float32) tinyDenseCfg 1 7 .CPU (by decide)
  let caches ← block 3 caches (by decide)
  let caches ← block 3 caches (by decide)
  let _ ← block 1 caches (by decide)

private def tinyIds (vals : Array Nat) (batch seq : Nat) : IO (Indices #[batch, seq] tinyDenseCfg.vocab_size .CPU) := do
  let ids ← IO.ofExcept (Indices.ofArray? vals tinyDenseCfg.vocab_size)
  let ⟨h⟩ ← if h : vals.size = batch * seq then pure (PLift.up h) else
    throw <| IO.userError s!"{vals.size} ids for a [{batch}, {seq}] batch"
  pure (ids.reshape #[batch, seq] (by simp [h]))

private def assertNear {σ τ : StaticSpec} (actual : Tensor σ) (expected : Tensor τ) (what : String) : IO Unit := do
  let a := actual.toFloatArray
  let b := expected.toFloatArray
  LeanTest.assertEqual a.size b.size what
  for i in [:a.size] do
    LeanTest.assertTrue ((a[i]! - b[i]!).abs <= 1e-4) s!"{what}: element {i}: {a[i]!} vs {b[i]!}"

private def idsOf {batch seq : Nat} (ids : Indices #[batch, seq] tinyDenseCfg.vocab_size .CPU) : Array UInt64 :=
  Tensor.toUInt64Array (ids.toTensor.reshape #[batch * seq])

/-- Each row of a batch padded on the left gives what it gives alone: the
logits of forced tokens and the greedy continuation. -/
@[test] def testQwen35PaddedBatchMatchesRows : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyDenseCfg
  let long : Array Nat := #[5, 9, 1, 13, 7]
  let short : Array Nat := #[12, 4, 3]
  let forced : Array Nat := #[8, 2, 11]
  let batchIds ← tinyIds (long ++ #[0, 0] ++ short) 2 5
  let pad : Vector (Fin 5) 2 := #v[0, 2]
  let batched ← model.forcedLogits tinyDenseCfg batchIds (← tinyIds (forced ++ forced) 2 3) pad
  let alone0 ← model.forcedLogits tinyDenseCfg (← tinyIds long 1 5) (← tinyIds forced 1 3)
  let alone1 ← model.forcedLogits tinyDenseCfg (← tinyIds short 1 3) (← tinyIds forced 1 3)
  assertNear (batched.slice 0 0 1) alone0 "long row's forced logits"
  assertNear (batched.slice 0 1 1) alone1 "short row's forced logits"
  let ⟨n, generated⟩ ← model.generate tinyDenseCfg batchIds 4 .greedy #[] pad
  let ⟨n0, generated0⟩ ← model.generate tinyDenseCfg (← tinyIds long 1 5) 4 .greedy #[]
  let ⟨n1, generated1⟩ ← model.generate tinyDenseCfg (← tinyIds short 1 3) 4 .greedy #[]
  let rows := idsOf generated
  LeanTest.assertEqual (rows.extract 5 n) ((idsOf generated0).extract 5 n0) "long row's continuation"
  LeanTest.assertEqual (rows.extract (n + 5) (2 * n)) ((idsOf generated1).extract 3 n1) "short row's continuation"

@[test] def testQwen35BFloat16HybridCache : IO Unit := do
  let model ← Qwen35ForCausalLM.init tinyDenseCfg false (dtype := .BFloat16)
  let ids ← IO.ofExcept (Indices.ofTensor? ((Tensor.fromInt64Array #[1, 2, 3, 4]).reshape #[1, 4]) _)
  let embeds := model.embedTokens ids
  let (cos, sin) := Tensor.rotaryFreqs 8 (Config.rotaryHalfDim tinyDenseCfg) tinyDenseCfg.rope_theta
  let caches ← Qwen35Model.allocCacheIO (dtype := .BFloat16) tinyDenseCfg 1 8 .CPU (by decide)
  let (hidden, caches) := Qwen35Model.forwardCached tinyDenseCfg model.model embeds cos sin caches (by decide)
  LeanTest.assertEqual hidden.actualSpec.dtype DType.BFloat16
  LeanTest.assertTrue ((hidden.toFloatArray).all Float.isFinite)
  caches.foldlM (init := ()) fun _ i state => do
    match tinyDenseCfg.isFullAttentionLayer i, state with
    | false, .ofFalse linear => LeanTest.assertEqual linear.recurrent.actualSpec.dtype DType.Float32
    | true, .ofTrue _ => pure ()
  let ⟨_, cached⟩ ← model.generate tinyDenseCfg ids 3 .greedy #[]
  let ⟨_, uncached⟩ ← model.generateUncached tinyDenseCfg ids 3 .greedy #[]
  LeanTest.assertEqual (cached.toTensor.toUInt64Array) (uncached.toTensor.toUInt64Array)

private def qwen35CheckpointEntries (cfg : Config) (optionalWeights : Bool) : Array (String × Shape) := Id.run do
  let mut entries := #[ ("model.embed_tokens.weight", #[cfg.vocab_size.val, cfg.hidden_size]),
    ("model.norm.weight", #[cfg.hidden_size]) ]
  if optionalWeights then
    entries := entries.push ("lm_head.weight", #[cfg.vocab_size.val, cfg.hidden_size])
  for i in [:cfg.num_hidden_layers] do
    let p := s!"model.layers.{i}."
    let mut localEntries := #[ ("input_layernorm.weight", #[cfg.hidden_size]),
      ("post_attention_layernorm.weight", #[cfg.hidden_size]) ]
    match cfg.layer_types.getD i .linearAttention with
    | .fullAttention =>
      localEntries := localEntries ++ #[
        ("self_attn.q_proj.weight", #[cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size]),
        ("self_attn.k_proj.weight", #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size]),
        ("self_attn.v_proj.weight", #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size]),
        ("self_attn.o_proj.weight", #[cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim]),
        ("self_attn.q_norm.weight", #[cfg.head_dim]), ("self_attn.k_norm.weight", #[cfg.head_dim]) ]
    | .linearAttention =>
      localEntries := localEntries ++ #[
        ("linear_attn.in_proj_qkv.weight", #[Config.linearConvDim cfg, cfg.hidden_size]),
        ("linear_attn.in_proj_z.weight", #[Config.linearValueDim cfg, cfg.hidden_size]),
        ("linear_attn.in_proj_b.weight", #[cfg.linear_num_value_heads, cfg.hidden_size]),
        ("linear_attn.in_proj_a.weight", #[cfg.linear_num_value_heads, cfg.hidden_size]),
        ("linear_attn.conv1d.weight", #[Config.linearConvDim cfg, 1, cfg.linear_conv_kernel_dim]),
        ("linear_attn.dt_bias", #[cfg.linear_num_value_heads]),
        ("linear_attn.A_log", #[cfg.linear_num_value_heads]),
        ("linear_attn.norm.weight", #[cfg.linear_value_head_dim]),
        ("linear_attn.out_proj.weight", #[cfg.hidden_size, Config.linearValueDim cfg]) ]
      if optionalWeights then
        localEntries := localEntries.push ("linear_attn.conv1d.bias", #[Config.linearConvDim cfg])
    if Config.isMoE cfg then
      localEntries := localEntries ++ #[
        ("mlp.gate.weight", #[cfg.num_experts, cfg.hidden_size]),
        ("mlp.experts.gate_up_proj", #[cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size]),
        ("mlp.experts.down_proj", #[cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size]),
        ("mlp.shared_expert.gate_proj.weight", #[cfg.shared_expert_intermediate_size, cfg.hidden_size]),
        ("mlp.shared_expert.up_proj.weight", #[cfg.shared_expert_intermediate_size, cfg.hidden_size]),
        ("mlp.shared_expert.down_proj.weight", #[cfg.hidden_size, cfg.shared_expert_intermediate_size]),
        ("mlp.shared_expert_gate.weight", #[1, cfg.hidden_size]) ]
    else
      localEntries := localEntries ++ #[
        ("mlp.gate_proj.weight", #[cfg.intermediate_size, cfg.hidden_size]),
        ("mlp.up_proj.weight", #[cfg.intermediate_size, cfg.hidden_size]),
        ("mlp.down_proj.weight", #[cfg.hidden_size, cfg.intermediate_size]) ]
    entries := entries ++ localEntries.map fun (name, shape) => (p ++ name, shape)
  return entries

private def writeQwen35Fixture (dir : System.FilePath) (cfg : Config)
    (bf16 sharded optionalWeights : Bool)
    (dtypeOverride : Option (String × Bool) := none)
    (badShapeName : Option String := none)
    (extraEntries : Array (String × Shape) := #[]) : IO Unit := do
  let mut header : List (String × Lean.Json) := []
  let mut index : List (String × Lean.Json) := []
  let mut bytes := ByteArray.empty
  for (name, shape) in qwen35CheckpointEntries cfg optionalWeights ++ extraEntries do
    let shape := if badShapeName == some name then #[1] else shape
    let storedBF16 := match dtypeOverride with
      | some (overrideName, selected) => if name == overrideName then selected else bf16
      | none => bf16
    let start := bytes.size
    for _ in [:shape.foldl (fun n d => n * d) 1] do
      -- Exactly representable 1/8 in both storage dtypes.
      bytes := bytes ++ (if storedBF16 then ByteArray.mk #[0, 62] else ByteArray.mk #[0, 0, 0, 62])
    header := header ++ [(name, Lean.Json.mkObj [
      ("dtype", Lean.toJson (if storedBF16 then "BF16" else "F32")),
      ("shape", Lean.toJson shape),
      ("data_offsets", Lean.toJson #[start, bytes.size])])]
    index := index ++ [(name, Lean.toJson "model-00001-of-00001.safetensors")]
  let json := (Lean.Json.mkObj header).compress.toUTF8
  let mut length := ByteArray.empty
  for i in [:8] do
    length := length.push ((json.size >>> (i * 8)).toUInt8)
  IO.FS.writeBinFile (dir / "model-00001-of-00001.safetensors") (length ++ json ++ bytes)
  if sharded then
    IO.FS.writeFile (dir / "model.safetensors.index.json")
      (Lean.Json.mkObj [("weight_map", Lean.Json.mkObj index)]).compress

@[test] def testQwen35TypedCheckpointLoading : IO Unit := do
  for cfg in #[tinyDenseCfg, tinyMoeCfg] do
    for bf16 in #[false, true] do
      for sharded in #[false, true] do
        for optionalWeights in #[false, true] do
          IO.FS.withTempDir fun dir => do
            writeQwen35Fixture dir cfg bf16 sharded optionalWeights
            let model ← Qwen35ForCausalLM.load (if sharded then dir.toString else (dir / "model-00001-of-00001.safetensors").toString) cfg
            let selectedDType := model.1
            let model := TensorStruct.detach model.2
            let support ← selectedDType.val.acquireConstantSupport .CPU
            let _ := support.down
            let dtype := if bf16 then DType.BFloat16 else .Float32
            LeanTest.assertEqual selectedDType.val dtype
            LeanTest.assertEqual model.model.embed_tokens.actualSpec.dtype dtype
            LeanTest.assertEqual model.lmHead.actualSpec.dtype dtype
            LeanTest.assertEqual model.tieWordEmbeddings (!optionalWeights)
            model.model.layers.foldlM (fun _ i layer =>
              match cfg.isFullAttentionLayer i, layer.mixer with
              | false, .linear linear => LeanTest.assertEqual linear.conv1d_bias.actualSpec.dtype dtype
              | true, .full _ => pure ()) ()
            let ids ← IO.ofExcept (Indices.ofTensor? ((Tensor.fromInt64Array #[1, 2, 3]).reshape #[1, 3]) _)
            let logits := model.forward cfg ids
            LeanTest.assertEqual logits.actualSpec.dtype dtype
            LeanTest.assertTrue ((logits.toFloatArray).all Float.isFinite)
            let ⟨length, tokens⟩ ← model.generate cfg ids 2 .greedy #[]
            LeanTest.assertEqual length 5
            LeanTest.assertEqual tokens.toTensor.actualSpec.dtype DType.Int64


@[test] def testQwen35LoaderRetainsIndependentNormDType : IO Unit := do
  for sharded in #[false, true] do
    IO.FS.withTempDir fun dir => do
      writeQwen35Fixture dir tinyDenseCfg true sharded true
        (some ("model.norm.weight", false))
      let ⟨dtype, model⟩ ← Qwen35ForCausalLM.load (if sharded then dir.toString else (dir / "model-00001-of-00001.safetensors").toString) tinyDenseCfg
      let support ← dtype.val.acquireConstantSupport .CPU
      let _ := support.down
      LeanTest.assertEqual dtype.val DType.BFloat16
      LeanTest.assertEqual model.model.norm.weight.1 DType.Float32
      LeanTest.assertEqual (model.model.norm.weight.2.toFloatArray)
        (Array.replicate tinyDenseCfg.hidden_size 0.125)
      let ids ← IO.ofExcept (Indices.ofTensor? ((Tensor.fromInt64Array #[1, 2]).reshape #[1, 2]) _)
      let logits := model.forward tinyDenseCfg ids
      LeanTest.assertEqual logits.actualSpec.dtype DType.BFloat16
      LeanTest.assertTrue ((logits.toFloatArray).all Float.isFinite)

/-- A projection stored in another dtype is converted to the model dtype. -/
@[test] def testQwen35LoaderConvertsMixedProjectionDType : IO Unit := do
  for sharded in #[false, true] do
    IO.FS.withTempDir fun dir => do
      writeQwen35Fixture dir tinyDenseCfg true sharded true
        (some ("model.layers.1.self_attn.q_proj.weight", false))
      let ⟨selected, _⟩ ← Qwen35ForCausalLM.load (if sharded then dir.toString else (dir / "model-00001-of-00001.safetensors").toString) tinyDenseCfg
      LeanTest.assertEqual selected.val .BFloat16

@[test] def testQwen35LoaderRejectsMalformedOptionalWeights : IO Unit := do
  for sharded in #[false, true] do
    for name in #["lm_head.weight", "model.layers.0.linear_attn.conv1d.bias",
        "model.layers.1.self_attn.q_proj.weight_scale_inv"] do
      IO.FS.withTempDir fun dir => do
        let isScale := name.endsWith "weight_scale_inv"
        writeQwen35Fixture dir tinyDenseCfg true sharded true none
          (if isScale then none else some name)
          (if isScale then #[(name, #[1])] else #[])
        Tests.assertThrows (do
          discard <| Qwen35ForCausalLM.load (if sharded then dir.toString else (dir / "model-00001-of-00001.safetensors").toString) tinyDenseCfg)
          (some "shape")
