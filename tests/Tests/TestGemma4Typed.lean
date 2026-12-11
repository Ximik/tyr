import Tests.Assertions
import Tyr.Model.Gemma4.Multimodal
import Tyr.Model.Gemma4.Media
import Tyr.Model.Gemma4.Weights
import Tyr.Model.Gemma4.ConfigIO
import Tyr.Model.Gemma4.VLWeights
import Tyr.Lib.Checkpoint.Snapshot
import LeanTest

open Tyr Tyr.Gemma4

namespace Tests.Gemma4Typed

private def cfg : Config := {
  vocab_size := 16, hidden_size := 8, intermediate_size := 12
  num_hidden_layers := 4, num_attention_heads := 2, num_key_value_heads := 1
  half_head_dim := 2, global_half_head_dim := .distinct 4, num_global_key_value_heads := .distinct 1
  sliding_window := 3, half_full_rotary_dim := 4
  num_kv_shared_layers := 2
  layer_types := #[.fullAttention, .slidingAttention, .slidingAttention, .fullAttention]
  hidden_size_per_layer_input := 2, vocab_size_per_layer_input := 16
}

private def weight (s : Shape) (offset : Float := 0.0) (dtype : DType := .Float32) : Tensor { shape := s, dtype, device := .CPU } :=
  let n := Shape.numel s
  let vals := Array.ofFn (n := n) fun i => Float.sin (i.val.toFloat * 0.71 + offset) * 0.2
  ((Tensor.fromFloatArray vals).reshape s).castDType dtype

private def norm (n : Nat) (dtype : DType := .Float32) : Gemma4RMSNorm (device := .CPU) n :=
  { weight := ⟨dtype, (Tensor.ones #[n]).castDType dtype⟩ }

private def textModel (c : Config) (dtype : DType := .Float32) (dense : Config.isMoE c = false := by decide) :
    Gemma4ForCausalLM (device := .CPU) c dtype := Id.run do
  let layer (i : Fin c.num_hidden_layers) : Gemma4Layer c dtype i :=
    let full := c.isFull i
    { self_attn := {
        q_proj := weight #[c.num_attention_heads * c.kindHeadDim full, c.hidden_size] 0.1 dtype
        k_proj := weight #[c.kindKVHeads full * c.kindHeadDim full, c.hidden_size] 0.3 dtype
        v_proj := Id.run <| When.build (c.kindHasValueProj full)
          (pure (weight #[c.kindKVHeads full * c.kindHeadDim full, c.hidden_size] 0.5 dtype))
        o_proj := weight #[c.hidden_size, c.num_attention_heads * c.kindHeadDim full] 0.7 dtype
        q_norm := norm (c.kindHeadDim full) dtype, k_norm := norm (c.kindHeadDim full) dtype }
      mlp := {
        gate_proj := weight #[c.layerIntermediateSize i, c.hidden_size] 0.2 dtype
        up_proj := weight #[c.layerIntermediateSize i, c.hidden_size] 0.4 dtype
        down_proj := weight #[c.hidden_size, c.layerIntermediateSize i] 0.6 dtype }
      input_layernorm := norm c.hidden_size dtype, post_attention_layernorm := norm c.hidden_size dtype
      pre_feedforward_layernorm := norm c.hidden_size dtype, post_feedforward_layernorm := norm c.hidden_size dtype
      layer_scalar := (Tensor.ones #[1]).castDType dtype
      moe := by rw [dense]; exact .ofFalse ()
      per_layer_input := some {
        per_layer_input_gate := weight #[c.hidden_size_per_layer_input, c.hidden_size] 0.8 dtype
        per_layer_projection := weight #[c.hidden_size, c.hidden_size_per_layer_input] 0.9 dtype
        post_per_layer_input_norm := norm c.hidden_size dtype } }
  let layers : DVector (Gemma4Layer c dtype) := DVector.ofFn layer
  return {
    model := {
      embed_tokens := weight #[c.vocab_size.val, c.hidden_size] 1.0 dtype
      embed_tokens_per_layer := some (weight #[c.vocab_size_per_layer_input, c.num_hidden_layers * c.hidden_size_per_layer_input] 1.2 dtype)
      per_layer_model_projection := some (weight #[c.num_hidden_layers * c.hidden_size_per_layer_input, c.hidden_size] 1.4 dtype)
      per_layer_projection_norm := some (norm c.hidden_size_per_layer_input dtype)
      layers, norm := norm c.hidden_size dtype }
    lmHead := weight #[c.vocab_size.val, c.hidden_size] 1.6 dtype }

private def ids : Indices #[1, 7] cfg.vocab_size .CPU :=
  (Indices.ofFn fun i => (#v[2, 4, 7, 3, 9, 5, 11] : Vector (Fin 16) 7).get i).reshape #[1, 7]

private def close {σ τ : StaticSpec} (x : Tensor σ) (y : Tensor τ) (tol : Float := 1e-4) : IO Unit := do
  LeanTest.assertEqual x.runtimeShape y.runtimeShape
  let a := x.toFloatArray
  let b := y.toFloatArray
  for i in [:a.size] do
    LeanTest.assertTrue (a[i]!.isFinite && b[i]!.isFinite && (a[i]! - b[i]!).abs <= tol)
      s!"tensor mismatch at {i}: {a[i]!} vs {b[i]!}, tolerance {tol}"

@[test] def testGemma4AvgPoolWindowLargerThanImage : IO Unit := do
  let x : Tensor ⟨#[1, 2, 3, 5], .Float32, .CPU⟩ := Tensor.ones #[1, 2, 3, 5]
  LeanTest.assertEqual (avgPool2d x 4).runtimeShape #[1, 2, 0, 1]
  let empty : Tensor ⟨#[0, 2, 4, 4], .Float32, .CPU⟩ := Tensor.ones #[0, 2, 4, 4]
  LeanTest.assertEqual (avgPool2d empty 2).runtimeShape #[0, 2, 2, 2]

@[test] def testGemma4SharedCacheAndPerLayerInputs : IO Unit := do
  let m := textModel cfg
  LeanTest.assertEqual (cfg.sharedSource ⟨2, by decide⟩ (by decide)).val.val 1
  LeanTest.assertEqual (cfg.sharedSource ⟨3, by decide⟩ (by decide)).val.val 0
  let expected := m.model.forward cfg ids
  let perLayer := m.model.computePerLayerInputs cfg ids (m.embedTokens cfg ids)
  LeanTest.assertTrue perLayer.isSome
  let (sc, ss) := Tensor.rotaryFreqs 7 cfg.half_head_dim cfg.sliding_rope_theta
  let (fc, fs) := Tensor.rotaryFreqs 7 (Config.fullHalfHeadDim cfg) cfg.full_rope_theta
  let block {len : Nat} (n : Nat) (caches : Gemma4Cache (device := .CPU) cfg 1 7 len) (fits : len + n ≤ 7) :
      IO (Gemma4Cache (device := .CPU) cfg 1 7 (len + n)) := do
    let part := ids.slice 1 len n (_bounds := by simp; omega)
    let (out, next) := m.model.forwardCached cfg (m.embedTokens cfg part)
      (m.model.computePerLayerInputs cfg part (m.embedTokens cfg part)) caches fits sc ss fc fs
    close out (expected.slice 1 len n (_bounds := by simp; omega))
    pure next
  -- The sliding window is 3: the second block and the steps after it wrap the ring.
  let caches ← Gemma4Model.allocCacheIO (dtype := .Float32) cfg 1 7 .CPU (by decide)
  let caches ← block 3 caches (by decide)
  let caches ← block 2 caches (by decide)
  let caches ← block 1 caches (by decide)
  let _ ← block 1 caches (by decide)

private def tinyIds (vals : Array Nat) (batch seq : Nat) : IO (Indices #[batch, seq] cfg.vocab_size .CPU) := do
  let ids ← IO.ofExcept (Indices.ofArray? vals cfg.vocab_size)
  let ⟨h⟩ ← if h : vals.size = batch * seq then pure (PLift.up h) else
    throw <| IO.userError s!"{vals.size} ids for a [{batch}, {seq}] batch"
  pure (ids.reshape #[batch, seq] (by simp [h]))

private def assertNear {σ τ : StaticSpec} (actual : Tensor σ) (expected : Tensor τ) (what : String) : IO Unit := do
  let a := actual.toFloatArray
  let b := expected.toFloatArray
  LeanTest.assertEqual a.size b.size what
  for i in [:a.size] do
    LeanTest.assertTrue ((a[i]! - b[i]!).abs <= 1e-4) s!"{what}: element {i}: {a[i]!} vs {b[i]!}"

private def idsOf {batch seq : Nat} (ids : Indices #[batch, seq] cfg.vocab_size .CPU) : Array UInt64 :=
  Tensor.toUInt64Array (ids.toTensor.reshape #[batch * seq])

/-- Each row of a batch padded on the left gives what it gives alone: the
logits of forced tokens and the greedy continuation. -/
@[test] def testGemma4PaddedBatchMatchesRows : IO Unit := do
  let model := textModel cfg
  let long : Array Nat := #[5, 9, 1, 13, 7]
  let short : Array Nat := #[12, 4, 3]
  let forced : Array Nat := #[8, 2, 11]
  let batchIds ← tinyIds (long ++ #[0, 0] ++ short) 2 5
  let pad : Vector (Fin 5) 2 := #v[0, 2]
  let batched ← model.forcedLogits cfg batchIds (← tinyIds (forced ++ forced) 2 3) pad
  let alone0 ← model.forcedLogits cfg (← tinyIds long 1 5) (← tinyIds forced 1 3)
  let alone1 ← model.forcedLogits cfg (← tinyIds short 1 3) (← tinyIds forced 1 3)
  assertNear (batched.slice 0 0 1) alone0 "long row's forced logits"
  assertNear (batched.slice 0 1 1) alone1 "short row's forced logits"
  let ⟨n, generated⟩ ← model.generate cfg batchIds 4 .greedy #[] pad
  let ⟨n0, generated0⟩ ← model.generate cfg (← tinyIds long 1 5) 4 .greedy #[]
  let ⟨n1, generated1⟩ ← model.generate cfg (← tinyIds short 1 3) 4 .greedy #[]
  let rows := idsOf generated
  LeanTest.assertEqual (rows.extract 5 n) ((idsOf generated0).extract 5 n0) "long row's continuation"
  LeanTest.assertEqual (rows.extract (n + 5) (2 * n)) ((idsOf generated1).extract 3 n1) "short row's continuation"

@[test] def testGemma4GenerationDTypesAndStreaming : IO Unit := do
  for bf16 in #[false, true] do
    let selected : RealFloatingDType := if bf16 then ⟨.BFloat16, rfl⟩ else ⟨.Float32, rfl⟩
    let dtype := selected.val
    let support ← dtype.acquireConstantSupport .CPU
    let _ := support.down
    let m := textModel cfg dtype
    let prediction := m.forward cfg ids
    LeanTest.assertEqual prediction.actualSpec.dtype (if bf16 then .BFloat16 else .Float32)
    for v in (prediction.toFloatArray) do LeanTest.assertTrue v.isFinite
    let plain ← m.generate cfg ids 3 .greedy #[]
    let steps ← IO.mkRef (#[] : Array UInt64)
    let streamed ← m.generateStream cfg ids (fun _ tok => do
      LeanTest.assertEqual tok.toTensor.actualSpec.dtype .Int64
      steps.modify (· ++ (tok.toTensor.toUInt64Array))) 3 .greedy #[]
    LeanTest.assertEqual plain.1 10
    LeanTest.assertEqual (plain.2.toTensor.toUInt64Array) (streamed.2.toTensor.toUInt64Array)
    LeanTest.assertEqual (← steps.get).size 3

@[test] def testGemma4EmptyPromptAndEmptyForward : IO Unit := do
  let m := textModel cfg
  let empty : Tensor { shape := #[1, 0], dtype := .Int64, device := .CPU } := Tensor.reshape (Tensor.fromInt64Array #[]) #[1, 0]
  let rejected ←
    try
      let _ ← m.generate cfg (← IO.ofExcept (Indices.ofTensor? empty _)) 1 .greedy #[]
      pure false
    catch e => pure ((toString e).contains "non-empty prompt")
  LeanTest.assertTrue rejected "cached generate should reject an empty prompt before sizing its cache"
  -- Shared-KV layers have no source K/V to share in an empty sequence.
  LeanTest.assertEqual (m.forward cfg (← IO.ofExcept (Indices.ofTensor? empty _))).runtimeShape #[1, 0, cfg.vocab_size]
  let embeds := m.embedTokens cfg (← IO.ofExcept (Indices.ofTensor? empty _))
  let perLayer := m.model.computePerLayerInputs cfg (← IO.ofExcept (Indices.ofTensor? empty _)) embeds
  let noMask : Tensor { shape := #[1, 0, 0], dtype := .Int64, device := .CPU } := Tensor.fullInt #[1, 0, 0] 0
  LeanTest.assertEqual
    (m.forwardEmbedsWithPerLayerInputsBidirectionalVision cfg embeds perLayer noMask noMask).runtimeShape
    #[1, 0, cfg.vocab_size]

@[noinline, nospecialize]
private def roundTrip {α : Type} [TensorStruct α] (params : α) (dir : String) : IO α := do
  Checkpoint.saveParams params dir
  Checkpoint.loadParams params dir

@[test] def testGemma4IndexedCheckpoint : IO Unit := IO.FS.withTempDir fun dir => do
  let m := textModel cfg
  let restored ← roundTrip m dir.toString
  close (m.forward cfg ids) (restored.forward cfg ids) 0.0

@[test] def testGemma4BFloat16Router : IO Unit := do
  let c : Config := { cfg with num_experts := 3, top_k_experts := 2, topKValid := (by decide), moeValid := (by decide) }
  let router : Gemma4TextRouter c := {
    proj := weight #[3, 8] 0.3
    scale := weight #[8] 0.5
    per_expert_scale := Tensor.ones #[3] }
  let x := (weight #[2, 8] 0.7).toBFloat16
  let (probs, weights, _) := router.forward c x
  LeanTest.assertEqual probs.actualSpec.dtype .Float32
  LeanTest.assertEqual weights.actualSpec.dtype .Float32
  for v in (weights.toFloatArray) do LeanTest.assertTrue v.isFinite
  let rows := probs.toFloatArray
  for row in [:2] do
    let total := rows[row * 3]! + rows[row * 3 + 1]! + rows[row * 3 + 2]!
    LeanTest.assertTrue ((total - 1.0).abs < 1e-6)

@[test] def testGemma4RoutedExpertsReference : IO Unit := do
  let x := weight #[2, 4] 0.4
  let gate := weight #[3, 12, 4] 0.6
  let down := weight #[3, 4, 6] 0.8
  let indices ← IO.ofExcept (Indices.ofTensor? ((Tensor.fromInt64Array #[2, 0, 1, 2]).reshape #[2, 2]) 3)
  let weights := (Tensor.fromFloatArray #[0.7, 0.3, 0.2, 0.8]).reshape #[2, 2]
  let actual := (Experts.GatedExperts.ofFused gate down).forward .geluTanh x indices weights
  let mut expected := Tensor.zeros #[2, 4]
  let expertIds := indices.toTensor.toUInt64Array
  let scales := weights.toFloatArray
  for ht : token in [:2] do
    let row := x.slice 0 token 1 (_bounds := by have := ht.upper; simp at this ⊢; omega)
    let mut sum := Tensor.zeros #[1, 4]
    for slot in [:2] do
      let e := expertIds[token * 2 + slot]!.toNat
      let ⟨he⟩ ← if h : e < 3 then pure (PLift.up h) else throw (IO.userError s!"expert id {e} out of range")
      let gu := (gate.slice 0 e 1 (_bounds := by simp; omega)).reshape #[12, 4]
      let g := Tensor.linear row (gu.slice 0 0 6)
      let u := Tensor.linear row (gu.slice 0 6 6)
      let dw := (down.slice 0 e 1 (_bounds := by simp; omega)).reshape #[4, 6]
      sum := Tensor.add sum (Tensor.mulScalar
        (Tensor.linear (Tensor.mul (Tensor.geluTanh g) u) dw) scales[token * 2 + slot]!)
    expected := Tensor.sliceScatter expected 0 token sum
      (_bound := by have := ht.upper; simp at this ⊢; omega)
  close actual expected 1e-6

private def vlCfg : VLConfig := {
  text_config := { cfg with use_bidirectional_attention := "vision", bidirectionalSupported := (by decide) }
  vision_config := {
    hidden_size := 8, intermediate_size := 12, num_hidden_layers := 1
    num_attention_heads := 2, num_key_value_heads := 2, quarter_head_dim := 1
    patch_size := 2, pooling_kernel_size := 2, position_embedding_size := 8 }
  image_processor := { patch_size := 2, pooling_kernel_size := 2, max_soft_tokens := 4 }
  boi_token_id := 12, image_token_id := 15, eoi_token_id := 13, video_token_id := 14, audio_token_id := 11 }

private def visionLinear (outDim inDim : Nat) (phase : Float) (dtype : DType := .Float32) :
    Gemma4VisionLinear (device := .CPU) outDim inDim dtype :=
  { weight := weight #[outDim, inDim] phase dtype }

private def multimodalModel (dtype : DType := .Float32) : Gemma4ForConditionalGeneration (device := .CPU) vlCfg dtype dtype dtype := {
  language_model := textModel vlCfg.text_config dtype
  embed_vision := { embedding_projection := weight #[8, 8] 0.4 dtype }
  vision_tower := {
    patch_embedder := {
      input_proj := visionLinear 8 12 0.2 dtype
      position_embedding_table := weight #[2, 8, 8] 0.3 }
    blocks := #v[{
      input_layernorm := norm 8 dtype, post_attention_layernorm := norm 8 dtype
      pre_feedforward_layernorm := norm 8 dtype, post_feedforward_layernorm := norm 8 dtype
      self_attn := {
        q_proj := visionLinear 8 8 0.5 dtype, k_proj := visionLinear 8 8 0.6 dtype
        v_proj := visionLinear 8 8 0.7 dtype, o_proj := visionLinear 8 8 0.8 dtype
        q_norm := norm 4 dtype, k_norm := norm 4 dtype }
      mlp := {
        gate_proj := visionLinear 12 8 0.9 dtype, up_proj := visionLinear 12 8 1.0 dtype
        down_proj := visionLinear 8 12 1.1 dtype } }]
    std_bias := some (weight #[8] 1.2)
    std_scale := some (Tensor.ones #[8]) } }

@[test] def testGemma4VisionClippingAndFeatureBatching : IO Unit := do
  let clipped : Gemma4VisionLinear 2 2 := {
    weight := (Tensor.eye 2)
    input_min := some (-1.0), input_max := some 1.0
    output_min := some (-0.5), output_max := some 0.5 }
  let input := (Tensor.fromFloatArray #[-2.0, 3.0]).reshape #[1, 2]
  LeanTest.assertEqual ((clipped.forward2d input).toFloatArray) #[-0.5, 0.5]
  let a := weight #[4, 4, 12] 0.1
  let b := weight #[2, 4, 12] 0.2
  let some ⟨n, features⟩ ← (multimodalModel).getImageFeaturesMany vlCfg #[⟨4, ⟨4, a⟩⟩, ⟨2, ⟨4, b⟩⟩]
    | throw <| IO.userError "missing image features"
  LeanTest.assertEqual n 6
  let ⟨total, repeated⟩ := Gemma4ForConditionalGeneration.repeatFeaturesForBatch (batch := 3) vlCfg features
  LeanTest.assertEqual total 18
  LeanTest.assertEqual repeated.runtimeShape #[18, 8]
  let values := features.toFloatArray
  LeanTest.assertEqual (repeated.toFloatArray) (values ++ values ++ values)
  LeanTest.assertTrue (values.all Float.isFinite)

@[test] def testGemma4MultimodalDTypesAndPlaceholderChecks : IO Unit := do
  for bf16 in #[false, true] do
    let selected : RealFloatingDType := if bf16 then ⟨.BFloat16, rfl⟩ else ⟨.Float32, rfl⟩
    let dtype := selected.val
    let m := multimodalModel dtype
    let features := m.getImageFeatures vlCfg (weight #[4, 4, 12] 0.1)
    LeanTest.assertEqual features.actualSpec.dtype (if bf16 then .BFloat16 else .Float32)
    let prompt ← IO.ofExcept (Indices.ofTensor? ((Tensor.fromInt64Array #[2, 15, 15, 15, 15, 3, 4]).reshape #[1, 7]) _)
    let out ← m.forwardWithImageFeatures vlCfg prompt features
    LeanTest.assertEqual out.runtimeShape #[1, 7, 16]
    for value in (out.toFloatArray) do LeanTest.assertTrue value.isFinite
    let wrong := features.slice 0 0 3
    Tests.assertThrows (m.forwardWithImageFeatures vlCfg prompt wrong) (some "do not match 3 feature rows")
    let generated ← m.generate vlCfg prompt 2 .greedy #[] (some ⟨4, features⟩)
    LeanTest.assertEqual generated.1 9
    LeanTest.assertEqual generated.2.toTensor.actualSpec.dtype .Int64

@[test] def testGemma4MediaIndexedPatchGrid : IO Unit := IO.FS.withTempDir fun dir => do
  let path := dir / "pixels.png"
  let bytes := ByteArray.mk #[137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0, 253, 212, 154, 115, 0, 0, 0, 16, 73, 68, 65, 84, 120, 156, 99, 112, 104, 56, 0, 68, 12, 16, 10, 0, 40, 14, 6, 1, 67, 58, 99, 218, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130]
  IO.FS.writeBinFile path bytes
  if System.Platform.isOSX then
    let ⟨rows, ⟨cols, grid⟩⟩ ← Media.loadImagePatchGrid vlCfg path.toString
    LeanTest.assertTrue (rows > 0 && cols > 0 && rows % 2 == 0 && cols % 2 == 0)
    LeanTest.assertEqual grid.runtimeShape #[rows, cols, 12]
    LeanTest.assertEqual grid.actualSpec.dtype .Float32
    LeanTest.assertTrue ((grid.toFloatArray).all Float.isFinite)
  else
    Tests.assertThrows (Media.loadImagePatchGrid vlCfg path.toString) (some "requires macOS")


@[test] def testGemma4VisionResidualIsFloat32 : IO Unit := do
  let vision := (multimodalModel .BFloat16).vision_tower
  let features := vision.forward vlCfg (weight #[4, 4, 12] 0.1) (by decide)
  LeanTest.assertEqual features.actualSpec.dtype .Float32
  LeanTest.assertEqual vision.patch_embedder.input_proj.weight.actualSpec.dtype .BFloat16
  LeanTest.assertTrue ((features.toFloatArray).all Float.isFinite)

private def writeTensorEntries (directory : System.FilePath)
    (entries : Array (String × Shape × Bool)) (sharded : Bool) : IO Unit := do
  let mut header : List (String × Lean.Json) := []
  let mut index : List (String × Lean.Json) := []
  let mut bytes := ByteArray.empty
  for (name, shape, bf16) in entries do
    let start := bytes.size
    for _ in [:shape.foldl (fun n d => n * d) 1] do
      bytes := bytes ++ (if bf16 then ByteArray.mk #[0, 62] else ByteArray.mk #[0, 0, 0, 62])
    header := header ++ [(name, Lean.Json.mkObj [
      ("dtype", Lean.toJson (if bf16 then "BF16" else "F32")),
      ("shape", Lean.toJson shape),
      ("data_offsets", Lean.toJson #[start, bytes.size])])]
    index := index ++ [(name, Lean.toJson "model-00001-of-00001.safetensors")]
  let json := (Lean.Json.mkObj header).compress.toUTF8
  let mut length := ByteArray.empty
  for i in [:8] do
    length := length.push ((json.size >>> (i * 8)).toUInt8)
  IO.FS.writeBinFile (directory / "model-00001-of-00001.safetensors") (length ++ json ++ bytes)
  if sharded then
    IO.FS.writeFile (directory / "model.safetensors.index.json")
      (Lean.Json.mkObj [("weight_map", Lean.Json.mkObj index)]).compress

private def writeDTypeFixture (directory : System.FilePath) (c : Config)
    (mixedHead sharded : Bool) (badHeadShape : Bool := false) : IO Unit := do
  let headShape := if badHeadShape then #[1] else #[c.vocab_size.val, c.hidden_size]
  writeTensorEntries directory #[
    ("model.language_model.embed_tokens.weight", #[c.vocab_size.val, c.hidden_size], true),
    ("model.language_model.norm.weight", #[c.hidden_size], false),
    ("lm_head.weight", headShape, !mixedHead)] sharded

@[test] def testGemma4LoaderChecksRoleDTypes : IO Unit := do
  let c : Config := { cfg with
    num_hidden_layers := 0
    hidden_size_per_layer_input := 0
    layer_types := #[]
    num_kv_shared_layers := 0
    layerTypesValid := by decide
    kvSharing := by decide
    perLayerVocab := by decide }
  for sharded in #[false, true] do
    IO.FS.withTempDir fun directory => do
      writeDTypeFixture directory c false sharded
      let ⟨selected, model⟩ ← Gemma4ForCausalLM.load (if sharded then directory.toString else (directory / "model-00001-of-00001.safetensors").toString) c
      let support ← selected.val.acquireConstantSupport .CPU
      let _ := support.down
      LeanTest.assertEqual selected.val .BFloat16
      LeanTest.assertEqual model.model.norm.weight.1 .Float32
      LeanTest.assertEqual (model.model.norm.weight.2.toFloatArray)
        (Array.replicate c.hidden_size 0.125)
      let prediction := model.forward c ids
      LeanTest.assertEqual prediction.actualSpec.dtype .BFloat16
      LeanTest.assertTrue ((prediction.toFloatArray).all Float.isFinite)
    IO.FS.withTempDir fun directory => do
      writeDTypeFixture directory c true sharded
      Tests.assertThrows (do
        discard <| Gemma4ForCausalLM.load (if sharded then directory.toString else (directory / "model-00001-of-00001.safetensors").toString) c)
        (some "expected dtype")

@[test] def testGemma4LoaderRejectsMalformedOptionalHead : IO Unit := do
  let c := { cfg with
    num_hidden_layers := 0
    hidden_size_per_layer_input := 0
    tie_word_embeddings := true
    layer_types := #[]
    num_kv_shared_layers := 0
    layerTypesValid := by decide
    kvSharing := by decide
    perLayerVocab := by decide }
  for sharded in #[false, true] do
    IO.FS.withTempDir fun directory => do
      writeDTypeFixture directory c false sharded true
      Tests.assertThrows (do
        discard <| Gemma4ForCausalLM.load (if sharded then directory.toString else (directory / "model-00001-of-00001.safetensors").toString) c)
        (some "shape")

@[test] def testGemma4VisionRejectsMalformedOptionalParameters : IO Unit := do
  let c := { vlCfg with
    text_config := { vlCfg.text_config with
      num_hidden_layers := 0
      hidden_size_per_layer_input := 0
      tie_word_embeddings := true
      layer_types := #[]
      num_kv_shared_layers := 0
      layerTypesValid := by decide
      kvSharing := by decide
      perLayerVocab := by decide }
    vision_config := { vlCfg.vision_config with num_hidden_layers := 0 } }
  let required := #[
    ("model.vision_tower.patch_embedder.input_proj.weight",
      #[c.vision_config.hidden_size, VisionConfig.patchDim c.vision_config], false),
    ("model.vision_tower.patch_embedder.position_embedding_table",
      #[2, c.vision_config.position_embedding_size, c.vision_config.hidden_size], false),
    ("model.embed_vision.embedding_projection.weight",
      #[c.text_config.hidden_size, c.vision_config.hidden_size], false),
    ("model.language_model.embed_tokens.weight",
      #[c.text_config.vocab_size, c.text_config.hidden_size], false),
    ("model.language_model.norm.weight", #[c.text_config.hidden_size], false)]
  let optionalNames := #["model.vision_tower.std_bias", "model.vision_tower.std_scale"] ++
    #["input_min", "input_max", "output_min", "output_max"].map
      (fun suffix => s!"model.vision_tower.patch_embedder.input_proj.{suffix}")
  for sharded in #[false, true] do
    -- Truly absent optional entries still load successfully.
    IO.FS.withTempDir fun directory => do
      writeTensorEntries directory required sharded
      discard <| Gemma4ForConditionalGeneration.load (if sharded then directory.toString else (directory / "model-00001-of-00001.safetensors").toString) c
    for name in optionalNames do
      IO.FS.withTempDir fun directory => do
        writeTensorEntries directory (required.push (name, #[1], false)) sharded
        Tests.assertThrows (do
          discard <| Gemma4ForConditionalGeneration.load (if sharded then directory.toString else (directory / "model-00001-of-00001.safetensors").toString) c)
          (some "shape")


private def gemma4Config (fields : String) : Lean.Json :=
  match Lean.Json.parse ("{\"text_config\":{\"num_attention_heads\":8,\"num_key_value_heads\":1," ++ fields ++ "}}") with
  | .ok j => j
  | .error e => panic! e

/-- `null` means unset, as in the reference: full layers keep the sliding K/V head
count, and a disabled MoE block has no sizes. -/
@[test]
def testGemma4ConfigNullFieldsAreUnset : IO Unit := do
  let cfg ← IO.ofExcept <| Config.parseJson (gemma4Config
    ("\"attention_k_eq_v\":false,\"num_global_key_value_heads\":null,\"enable_moe_block\":false," ++
     "\"num_experts\":null,\"top_k_experts\":null"))
  LeanTest.assertTrue (cfg.num_global_key_value_heads == .same) "null global K/V heads keep the sliding count"
  LeanTest.assertEqual cfg.num_experts 0
  LeanTest.assertEqual cfg.top_k_experts 0
  let moe ← IO.ofExcept <| Config.parseJson (gemma4Config
    "\"attention_k_eq_v\":true,\"num_global_key_value_heads\":2")
  LeanTest.assertTrue (moe.num_global_key_value_heads == .distinct ⟨2, by decide⟩) "a count with attention_k_eq_v"

@[test]
def testGemma4ConfigRejectsWhatTheReferenceIgnores : IO Unit := do
  let rejected (fields : String) : Bool := (Config.parseJson (gemma4Config fields)).toOption.isNone
  LeanTest.assertTrue (rejected "\"attention_k_eq_v\":false,\"num_global_key_value_heads\":2")
    "a global count the reference ignores without attention_k_eq_v"
  LeanTest.assertTrue (rejected "\"attention_k_eq_v\":true,\"num_global_key_value_heads\":0") "zero heads"
  LeanTest.assertTrue (rejected "\"enable_moe_block\":true,\"num_experts\":null,\"top_k_experts\":null")
    "an enabled MoE block without sizes"

end Tests.Gemma4Typed
