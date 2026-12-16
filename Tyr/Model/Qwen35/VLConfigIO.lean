/-
  Tyr/Model/Qwen35/VLConfigIO.lean

  HuggingFace `config.json` loader for Qwen3.5 multimodal checkpoints.
-/
import Tyr.Model.Qwen35.ConfigIO
import Tyr.Model.Qwen35.VLConfig
import Tyr.Lib.Tokenizer.ConfigJson
open Tyr.Tokenizer

namespace Tyr.Qwen35

open Lean ConfigJson

private def parseVisionConfig (j : Json) (d : VisionConfig := {}) : Except String VisionConfig := do
  requireOneOf j "hidden_act" ["gelu_pytorch_tanh"]
  let hidden_size ← fieldD? j "hidden_size" d.hidden_size
  let num_heads ← fieldD? j "num_heads" d.num_heads
  let ⟨hHeads⟩ ← if h : num_heads.val ∣ hidden_size then pure (PLift.up h) else
    throw s!"Invalid Qwen3.5 vision config: num_heads ({num_heads.val}) must divide hidden_size ({hidden_size})"
  let ⟨hEven⟩ ← if h : 2 ∣ hidden_size / num_heads.val then pure (PLift.up h) else
    throw s!"Invalid Qwen3.5 vision config: head dim {hidden_size / num_heads.val} must be even for rotary embeddings"
  unless (hidden_size / num_heads.val) % 4 == 0 do
    throw s!"Invalid Qwen3.5 vision config: head dim {hidden_size / num_heads.val} must split into height and width rotary halves"
  let rope ← objectField? j "rope_parameters"
  let ropeType : String ← match rope with
    | some params => fieldD? params "rope_type" "axial"
    | none => pure "axial"
  unless ropeType == "axial" do
    throw s!"unsupported vision 'rope_type' = \"{ropeType}\"; this model implements axial RoPE"
  let ropeTheta : Float ← match rope with
    | some params => fieldD? params "rope_theta" d.rope_theta
    | none => pure d.rope_theta
  unless 0 < ropeTheta do
    throw s!"Invalid Qwen3.5 vision config: rope_theta={ropeTheta} must be positive"
  let numPositions ← fieldD? j "num_position_embeddings" d.num_position_embeddings
  let side := numPositions.toFloat.sqrt.round.toUInt64.toNat
  let ⟨hSquare⟩ ← if h : side * side = numPositions ∧ 0 < side then pure (PLift.up h) else
    throw s!"Invalid Qwen3.5 vision config: num_position_embeddings={numPositions} must be a positive square"
  let spatial_merge_size ← fieldD? j "spatial_merge_size" d.spatial_merge_size
  pure {
    depth := ← fieldD? j "depth" d.depth
    hidden_size
    intermediate_size := ← fieldD? j "intermediate_size" d.intermediate_size
    num_heads
    in_channels := ← fieldD? j "in_channels" d.in_channels
    patch_size := ← fieldD? j "patch_size" d.patch_size
    spatial_merge_size
    temporal_patch_size := ← fieldD? j "temporal_patch_size" d.temporal_patch_size
    out_hidden_size := ← fieldD? j "out_hidden_size" d.out_hidden_size
    num_position_embeddings := numPositions
    position_grid_side := side
    rope_theta := ropeTheta
    half_head_dim := hidden_size / num_heads.val / 2
    headsSplit := by rw [Nat.mul_div_cancel' hEven, Nat.mul_div_cancel' hHeads]
    positionGridSquare := hSquare.1
  }

private def vector3? (j : Json) (key : String) (d : Vector Float 3) : Except String (Vector Float 3) := do
  let values ← fieldD? j key d.toArray
  if h : values.size = 3 then pure ⟨values, h⟩ else
    throw s!"'{key}' must have 3 entries, one per RGB channel, got {values.size}"

/-- The processor of `preprocessor_config.json`, whose patch, temporal patch and
    merge sizes must be the vision tower's. Pixel bounds come from `size`
    (`shortest_edge`, `longest_edge`); top-level `min_pixels` and `max_pixels`
    override them, as in transformers. -/
private def parseImageProcessorConfig (j : Json) (vision : VisionConfig) (d : ImageProcessorConfig := {}) :
    Except String ImageProcessorConfig := do
  for (key, value) in [("do_resize", true), ("do_rescale", true), ("do_normalize", true), ("do_convert_rgb", true)] do
    unless (← fieldD? j key value) == value do
      throw s!"unsupported Qwen3.5 image processor: '{key}' must be {value}"
  for (key, value) in [("patch_size", vision.patch_size.val), ("temporal_patch_size", vision.temporal_patch_size.val),
      ("merge_size", vision.spatial_merge_size.val)] do
    let given ← fieldD? j key value
    unless given == value do
      throw s!"Invalid Qwen3.5 image processor: {key}={given} differs from the vision config's {value}"
  let size ← objectField? j "size"
  let fromSize (key : String) (fallback : Nat) : Except String Nat :=
    match size with
    | some s => fieldD? s key fallback
    | none => pure fallback
  pure {
    min_pixels := ← fieldD? j "min_pixels" (← fromSize "shortest_edge" d.min_pixels)
    max_pixels := ← fieldD? j "max_pixels" (← fromSize "longest_edge" d.max_pixels)
    image_mean := ← vector3? j "image_mean" d.image_mean
    image_std := ← vector3? j "image_std" d.image_std
    rescale_factor := ← fieldD? j "rescale_factor" d.rescale_factor
  }

/-- The processor of `video_preprocessor_config.json`, under the same checks as
    the image processor's. -/
private def parseVideoProcessorConfig (j : Json) (vision : VisionConfig) (d : VideoProcessorConfig := {}) :
    Except String VideoProcessorConfig := do
  for (key, value) in [("do_resize", true), ("do_rescale", true), ("do_normalize", true), ("do_convert_rgb", true),
      ("do_sample_frames", true)] do
    unless (← fieldD? j key value) == value do
      throw s!"unsupported Qwen3.5 video processor: '{key}' must be {value}"
  for (key, value) in [("patch_size", vision.patch_size.val), ("temporal_patch_size", vision.temporal_patch_size.val),
      ("merge_size", vision.spatial_merge_size.val)] do
    let given ← fieldD? j key value
    unless given == value do
      throw s!"Invalid Qwen3.5 video processor: {key}={given} differs from the vision config's {value}"
  let size ← objectField? j "size"
  let fromSize (key : String) (fallback : Nat) : Except String Nat :=
    match size with
    | some s => fieldD? s key fallback
    | none => pure fallback
  let fps ← fieldD? j "fps" d.fps
  unless 0 < fps do throw s!"Invalid Qwen3.5 video processor: fps={fps} must be positive"
  pure {
    min_pixels := ← fromSize "shortest_edge" d.min_pixels
    max_pixels := ← fromSize "longest_edge" d.max_pixels
    image_mean := ← vector3? j "image_mean" d.image_mean
    image_std := ← vector3? j "image_std" d.image_std
    rescale_factor := ← fieldD? j "rescale_factor" d.rescale_factor
    fps
    min_frames := ← fieldD? j "min_frames" d.min_frames
    max_frames := ← fieldD? j "max_frames" d.max_frames
    max_video_tokens := ← fieldD? j "max_video_tokens" d.max_video_tokens
  }

private def parseVLConfig (root : Json) (processor? : Option Json := none) (video? : Option Json := none)
    (d : VLConfig := {}) : Except String VLConfig := do
  let textCfg ← Config.parseJson root d.text_config
  let visionCfg ← match ← objectField? root "vision_config" with
    | some v => parseVisionConfig v d.vision_config
    | none => pure d.vision_config
  let ⟨hMatch⟩ ← if h : visionCfg.out_hidden_size = textCfg.hidden_size then pure (PLift.up h) else
    throw s!"Invalid Qwen3.5 config: vision out_hidden_size ({visionCfg.out_hidden_size}) must match text hidden_size ({textCfg.hidden_size})"
  let image_token_id ← tokenIdFieldD? root "image_token_id" d.image_token_id
  let video_token_id ← tokenIdFieldD? root "video_token_id" d.video_token_id
  let vision_start_token_id ← tokenIdFieldD? root "vision_start_token_id" d.vision_start_token_id
  let vision_end_token_id ← tokenIdFieldD? root "vision_end_token_id" d.vision_end_token_id
  let image_processor ← match processor? with
    | some j => parseImageProcessorConfig j visionCfg d.image_processor
    | none => pure d.image_processor
  let video_processor ← match video? with
    | some j => parseVideoProcessorConfig j visionCfg d.video_processor
    | none => pure d.video_processor
  let vocab := textCfg.vocab_size
  let ⟨hIds⟩ ← if h : image_token_id.toNat < vocab ∧ video_token_id.toNat < vocab ∧
      vision_start_token_id.toNat < vocab ∧ vision_end_token_id.toNat < vocab then pure (PLift.up h) else
    throw s!"Invalid Qwen3.5 config: image, video and vision boundary token ids must be below vocab_size={vocab}"
  pure {
    text_config := textCfg
    vision_config := visionCfg
    image_processor
    video_processor
    image_token_id, video_token_id, vision_start_token_id, vision_end_token_id
    tie_word_embeddings := textCfg.tie_word_embeddings
    visionMatchesText := hMatch
    tokenIdsInVocab := hIds
  }

namespace VLConfig

/-- Load Qwen3.5 multimodal config from HuggingFace-style `config.json`, with the
    image and video processors of `processorPath` and `videoProcessorPath` when given. -/
def loadFromFile (path : System.FilePath) (defaults : VLConfig := {})
    (processorPath videoProcessorPath : Option System.FilePath := none) : IO VLConfig := do
  let processor ← processorPath.mapM parseFile
  let video ← videoProcessorPath.mapM parseFile
  IO.ofExcept (parseVLConfig (← parseFile path) processor video defaults)

/-- Load Qwen3.5 multimodal config from a model directory containing `config.json`
    and, if present, `preprocessor_config.json` and `video_preprocessor_config.json`. -/
def loadFromPretrainedDir (modelDir : System.FilePath) (defaults : VLConfig := {}) : IO VLConfig := do
  let ifExists (name : String) : IO (Option System.FilePath) := do
    let path := modelDir / name
    pure (if ← path.pathExists then some path else none)
  loadFromFile (modelDir / "config.json") defaults
    (← ifExists "preprocessor_config.json") (← ifExists "video_preprocessor_config.json")

end VLConfig

end Tyr.Qwen35
