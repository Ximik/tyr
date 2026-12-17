/-
  Examples/Parity/Qwen35VL.lean

  Parity probe for `tests/suites/parity/tests/qwen35_vl.py`. Request as in
  `Examples.Parity.LM`, plus `"inputs"` holding the processor's `image_grid_thw`
  and `video_grid_thw`, either of them absent, and `"tensors"`: a safetensors
  path holding its `pixel_values` and `pixel_values_videos`
  (`[patches, patch_dim]`) for the grids given. Result as in
  `Examples.Parity.LM`.
-/
import Examples.Parity.LM
import Tyr.Model.Qwen35.VLConfigIO
import Tyr.Model.Qwen35.VLWeights
import Tyr.Lib.Checkpoint.Plan

namespace Examples.Parity.Qwen35VL

open Lean Tyr Tyr.Qwen35

structure ProcessorInputs where
  image_grid_thw : Option (Array (Array Nat)) := none
  video_grid_thw : Option (Array (Array Nat)) := none
  deriving FromJson

structure Media where
  inputs : ProcessorInputs
  tensors : String
  deriving FromJson

set_option synthInstance.maxSize 1024 in
def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : LM.Request ← IO.ofExcept (fromJson? json)
  let media : Media ← IO.ofExcept (fromJson? json)
  let dtype ← request.realDType
  let weights := args.weights.toString
  let cfg ← VLConfig.loadFromPretrainedDir weights
  let inputs ← LM.Inputs.parse json device cfg.text_config.vocab_size
  let model ← part device "load" do
    let ⟨_, _, model⟩ ← Qwen35ForConditionalGeneration.load weights cfg device
    pure (TensorStruct.castTo (Qwen35ForConditionalGeneration (device := device) cfg dtype.val dtype.val) model)
  let src ← SafeTensors.Source.open media.tensors
  let pixels (name : String) := do
    let some spec := src.stored? name | throw <| IO.userError s!"{media.tensors} has no '{name}'"
    let some patches := spec.shape[0]? | throw <| IO.userError s!"'{name}' has shape {spec.shape}"
    let loaded ← src.loadAs name ⟨#[patches, VisionConfig.patchDim cfg.vision_config], .Float32⟩ device
    pure (Sigma.mk patches (loaded.castDType dtype.val))
  let grid3 (grid : Array Nat) : IO (Nat × Nat × Nat) := match grid with
    | #[t, h, w] => pure (t, h, w)
    | _ => throw <| IO.userError s!"grid {grid} is not (t, h, w)"
  let encode := do
    let images ← media.inputs.image_grid_thw.mapM fun grids => do
      let grids ← grids.mapM fun grid => do
        match ← grid3 grid with
        | (1, h, w) => pure (h, w)
        | _ => throw <| IO.userError s!"image grid {grid} is not one frame"
      let ⟨_, values⟩ ← pixels "pixel_values"
      model.getImageFeatures cfg values grids
    let videos ← media.inputs.video_grid_thw.mapM fun grids => do
      let ⟨_, values⟩ ← pixels "pixel_values_videos"
      model.getVideoFeatures cfg values (← grids.mapM grid3)
    pure (images, videos)
  let (images, videos) ← part device "vision" encode
  let ⟨_, generated⟩ ← part device "generate"
    (model.generate cfg inputs.prompts inputs.request.max_new_tokens .greedy #[] images videos)
  let logits ← part device "forced" (model.forcedLogitsByStep cfg inputs.prompts inputs.forced images videos)
  -- The media are encoded again: the reference's `generate` encodes them too.
  speedPart args device do
    let (images, videos) ← encode
    model.generate cfg inputs.prompts inputs.request.max_new_tokens .greedy #[] images videos
  LM.output inputs.seq generated logits

end Examples.Parity.Qwen35VL

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.Qwen35VL.probe
