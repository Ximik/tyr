import Tests.Assertions
import Tyr.Model.Qwen35.Media
import Tyr.Model.Qwen35.Multimodal
import Tyr.Model.Qwen35.VLConfigIO
import LeanTest

open Tyr

private def randnDynamic (shape : Shape) : IO (Tensor { shape := shape, device := .CPU, dtype := .Float32 }) := do
  return (← Tensor.randn shape)
open Tyr.Inference
open Tyr.Qwen35

private def tinyTextCfg : Config := {
  vocab_size := 64
  hidden_size := 16
  intermediate_size := 32
  num_hidden_layers := 2
  num_attention_heads := 4
  num_key_value_heads := 2
  head_dim := 4
  rope_theta := 10000.0
  half_rotary_dim := 2
  rms_norm_eps := 1e-6
  linear_conv_kernel_dim := 4
  linear_key_head_dim := 4
  linear_value_head_dim := 4
  linear_num_key_heads := 2
  linear_num_value_heads := 4
  layer_types := #[.fullAttention, .linearAttention]
  moe_intermediate_size := 8
  shared_expert_intermediate_size := 8
  num_experts_per_tok := 2
  num_experts := 0
  tie_word_embeddings := false
  eos_token_id := some 2
}

private def tinyVisionCfg : VisionConfig := {
  depth := 2
  hidden_size := 16
  intermediate_size := 32
  num_heads := 4
  half_head_dim := 2
  in_channels := 3
  patch_size := 2
  spatial_merge_size := 1
  temporal_patch_size := 1
  out_hidden_size := 16
  num_position_embeddings := 16
  position_grid_side := 4
}

private def tinyVLCfg : VLConfig := {
  text_config := tinyTextCfg
  vision_config := tinyVisionCfg
  image_token_id := 50
  video_token_id := 51
  vision_start_token_id := 52
  vision_end_token_id := 53
  tie_word_embeddings := false
  image_processor := { min_pixels := 4, max_pixels := 64 }
}

@[test]
def testQwen35MultimodalConfigLoad : IO Unit := do
  let path := "/tmp/qwen35_vl_config_test.json"
  let json :=
    "{\"image_token_id\":250001,\"video_token_id\":250002,\"vision_start_token_id\":250003," ++
    "\"vision_end_token_id\":250004,\"text_config\":{" ++
    "\"vocab_size\":251000,\"hidden_size\":48,\"intermediate_size\":96,\"num_hidden_layers\":4," ++
    "\"num_attention_heads\":6,\"num_key_value_heads\":2,\"head_dim\":8," ++
    "\"attn_output_gate\":true," ++
    "\"rope_parameters\":{\"rope_theta\":500000.0,\"partial_rotary_factor\":0.5," ++
    "\"mrope_interleaved\":true,\"mrope_section\":[2,2,2]}}," ++
    "\"vision_config\":{" ++
    "\"depth\":3,\"hidden_size\":32,\"intermediate_size\":48,\"num_heads\":4," ++
    "\"in_channels\":3,\"patch_size\":2,\"temporal_patch_size\":1,\"spatial_merge_size\":1," ++
    "\"out_hidden_size\":48,\"num_position_embeddings\":64}}"
  IO.FS.writeFile path json

  let cfg ← VLConfig.loadFromFile path
  LeanTest.assertEqual cfg.image_token_id 250001 "image token id should load"
  LeanTest.assertEqual cfg.video_token_id 250002 "video token id should load"
  LeanTest.assertEqual cfg.text_config.hidden_size 48 "text hidden size should load"
  LeanTest.assertEqual cfg.vision_config.depth 3 "vision depth should load"
  LeanTest.assertEqual cfg.vision_config.out_hidden_size 48 "vision out_hidden_size should load"

@[test]
def testQwen35MultimodalForwardWithImagePatches : IO Unit := do
  let model ← Qwen35ForConditionalGeneration.init tinyVLCfg

  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[2, 50, 50, 50, 50, 3]) #[1, 6]) _)
  let patches ← randnDynamic #[4, VisionConfig.patchDim tinyVLCfg.vision_config]
  let logits ← model.forwardWithImagePatches tinyVLCfg ids patches #[(2, 2)]

  LeanTest.assertEqual logits.runtimeShape #[1, 6, tinyVLCfg.text_config.vocab_size]
    "multimodal forward should return [batch, seq, vocab]"

@[test]
def testQwen35MultimodalPlaceholderCountMismatch : IO Unit := do
  let model ← Qwen35ForConditionalGeneration.init tinyVLCfg

  -- only 3 image placeholders in ids but 4 visual tokens from patches
  let ids ← IO.ofExcept (Indices.ofTensor? (Tensor.reshape (Tensor.fromInt64Array #[2, 50, 50, 50, 4, 3]) #[1, 6]) _)
  let patches ← randnDynamic #[4, VisionConfig.patchDim tinyVLCfg.vision_config]

  let didThrow ←
    try
      let _ ← model.forwardWithImagePatches tinyVLCfg ids patches #[(2, 2)]
      pure false
    catch _ =>
      pure true

  LeanTest.assertTrue didThrow
    "forward should fail when placeholder token count and visual feature count differ"

@[test]
def testQwen35MultimodalGenerateStreamBatched : IO Unit := do
  let model ← Qwen35ForConditionalGeneration.init tinyVLCfg
  let ids ← IO.ofExcept (Indices.ofTensor? ( Tensor.reshape (Tensor.fromInt64Array #[2, 5, 6, 7, 2, 8, 9, 10]) #[2, 4]) _)

  let callbacksRef ← IO.mkRef (0 : Nat)
  let onStep : StreamCallback 2 _ := fun _ nextTok => do
    let flat : Tensor { shape := #[2], dtype := .Int64, device := .CPU } := nextTok.toTensor
    let vals := Tensor.toUInt64Array flat
    if vals.size == 2 then
      callbacksRef.modify (fun n => n + 1)

  let ⟨outSeq, outIds⟩ ←
    model.generateStream
      tinyVLCfg
      ids
      onStep
      3
      .greedy
      #[]
      none
      none

  LeanTest.assertEqual outSeq 7
    "batched streaming generation should append maxNewTokens"
  LeanTest.assertEqual outIds.toTensor.runtimeShape #[2, outSeq]
    "batched streaming output should have shape [batch, seq]"

  let nCallbacks ← callbacksRef.get
  LeanTest.assertEqual nCallbacks 3
    "stream callback should run once per decoding step"

@[test]
def testQwen35MultimodalGenerateStreamWithImageAndVideoFeatures : IO Unit := do
  let model ← Qwen35ForConditionalGeneration.init tinyVLCfg
  let ids : Tensor { shape := #[1, 8], dtype := .Int64, device := .CPU } :=
    Tensor.reshape (Tensor.fromInt64Array #[2, 50, 50, 51, 51, 51, 9, 10]) #[1, 8]

  let imageFeat : Tensor { shape := #[2, tinyVLCfg.vision_config.out_hidden_size], device := .CPU, dtype := .Float32 } ←
    randnDynamic #[2, tinyVLCfg.vision_config.out_hidden_size]
  let videoFeat : Tensor { shape := #[3, tinyVLCfg.vision_config.out_hidden_size], device := .CPU, dtype := .Float32 } ←
    randnDynamic #[3, tinyVLCfg.vision_config.out_hidden_size]

  let callbacksRef ← IO.mkRef (0 : Nat)
  let onStep : StreamCallback 1 _ := fun _ nextTok => do
    let flat : Tensor { shape := #[1], dtype := .Int64, device := .CPU } := nextTok.toTensor
    let vals := Tensor.toUInt64Array flat
    if vals.size == 1 then
      callbacksRef.modify (fun n => n + 1)

  let ⟨seqStream, outStream⟩ ←
    model.generateStream
      tinyVLCfg
      (← IO.ofExcept (Indices.ofTensor? ids _))
      onStep
      3
      .greedy
      #[]
      (some ⟨#[(1, 2)], 2, imageFeat⟩)
      (some ⟨#[(1, 3)], 3, videoFeat⟩)

  let ⟨seqPlain, outPlain⟩ ←
    model.generate
      tinyVLCfg
      (← IO.ofExcept (Indices.ofTensor? ids _))
      3
      .greedy
      #[]
      (some ⟨#[(1, 2)], 2, imageFeat⟩)
      (some ⟨#[(1, 3)], 3, videoFeat⟩)

  LeanTest.assertEqual seqStream seqPlain
    "multimodal streaming and non-streaming generation should have equal output length"

  let streamFlat : Tensor { shape := #[seqStream], dtype := .Int64, device := .CPU } := Tensor.reshape (id outStream.toTensor) #[seqStream]
  let plainFlat : Tensor { shape := #[seqPlain], dtype := .Int64, device := .CPU } := Tensor.reshape (id outPlain.toTensor) #[seqPlain]
  let streamIds := Tensor.toUInt64Array streamFlat
  let plainIds := Tensor.toUInt64Array plainFlat
  LeanTest.assertEqual streamIds plainIds
    "multimodal streaming and non-streaming generation should produce identical token ids"

  let nCallbacks ← callbacksRef.get
  LeanTest.assertEqual nCallbacks 3
    "stream callback should run once per generated step with multimodal features"

/-- Frame sampling and the video resize as transformers' `Qwen3VLVideoProcessor`
    gives them: the expected values are its outputs. -/
@[test] def testQwen35VideoSamplingAndResize : IO Unit := do
  let proc : VideoProcessorConfig := {}
  LeanTest.assertEqual (Media.sampleFrameIndices proc 90 30.0) #[0, 18, 36, 53, 71, 89]
  -- One second at 30 fps wants 2 frames; `min_frames` raises that to 4.
  LeanTest.assertEqual (Media.sampleFrameIndices proc 30 30.0) #[0, 10, 19, 29]
  LeanTest.assertEqual (Media.sampleFrameIndices proc 3 30.0) #[0, 1, 2]
  LeanTest.assertEqual (Media.smartResizeVideoUnits 6 240 320 2 32 4096 (786432 * 6)).toOption (some (8, 10))
  LeanTest.assertTrue (Media.smartResizeVideoUnits 1 240 320 2 32 4096 786432 |>.toOption |>.isNone)

@[test] def testQwen35MediaTypedPatchBoundary : IO Unit := IO.FS.withTempDir fun dir => do
  let path := dir / "pixels.png"
  let bytes := ByteArray.mk #[137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 0, 2, 0, 0, 0, 2, 8, 2, 0, 0, 0, 253, 212, 154, 115, 0, 0, 0, 16, 73, 68, 65, 84, 120, 156, 99, 112, 104, 56, 0, 68, 12, 16, 10, 0, 40, 14, 6, 1, 67, 58, 99, 218, 0, 0, 0, 0, 73, 69, 78, 68, 174, 66, 96, 130]
  IO.FS.writeBinFile path bytes
  let patches ← Media.loadImagePatches tinyVLCfg path
  LeanTest.assertEqual (patches.temporal, patches.rows, patches.cols) (1, 1, 1)
  LeanTest.assertEqual patches.pixels.runtimeShape #[1, 12]
  LeanTest.assertEqual patches.pixels.actualSpec.dtype DType.Float32
  -- Normalized by mean 0.5 and std 0.5: every value lies in [-1, 1].
  LeanTest.assertTrue ((patches.pixels.toFloatArray).all fun v => -1 ≤ v && v ≤ 1)
  Tests.assertThrows (Media.loadVideoPatches tinyVLCfg (dir / "missing.mov").toString)
