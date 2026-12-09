/-  
  Tyr/Model/Qwen35/Media.lean

  Apple-only media preprocessing helpers for Qwen3.5-VL:
  - image/video file -> patchified tensor `[nPatches, patchDim]`
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.FFI.Qwen35
import Tyr.Model.Qwen35.VLConfig

namespace Tyr.Qwen35.Media

open Tyr
open Tyr.Qwen35

private def parsePatchified {patchDim : Nat} (dyn : RawTensor) : IO (Sigma (fun n => Tensor { device := .CPU, shape := #[n, patchDim], dtype := .Float32 })) := do
  let #[nPatches, gotPatchDim] := RawTensor.runtimeShape dyn
    | throw <| IO.userError s!"Expected patchified tensor rank 2, got shape={RawTensor.runtimeShape dyn}"
  if gotPatchDim != patchDim then
    throw <| IO.userError
      s!"Patch dim mismatch: expected {patchDim}, got {gotPatchDim}"
  let tensor := Tensor.ofRaw! (σ := ⟨#[nPatches, patchDim], .Float32, .CPU⟩) dyn
  pure ⟨nPatches, tensor⟩

/-- Load and patchify one image file for `cfg` (Apple-only path). -/
def loadImagePatches (cfg : VLConfig) (path : System.FilePath)
    : IO (Sigma (fun n => Tensor { device := .CPU, shape := #[n, VisionConfig.patchDim cfg.vision_config], dtype := .Float32 })) := do
  let dyn ← RawTensor.loadImagePatchified
    path.toString
    cfg.vision_config.in_channels
    cfg.vision_config.patch_size
    cfg.vision_config.temporal_patch_size
  parsePatchified (patchDim := VisionConfig.patchDim cfg.vision_config) dyn

/-- Load and patchify one video file for `cfg` (Apple-only path). -/
def loadVideoPatches
    (cfg : VLConfig)
    (path : System.FilePath)
    (maxFrames : Nat := 64)
    (frameStride : Nat := 1)
    : IO (Sigma (fun n => Tensor { device := .CPU, shape := #[n, VisionConfig.patchDim cfg.vision_config], dtype := .Float32 })) := do
  let dyn ← RawTensor.loadVideoPatchified
    path.toString
    cfg.vision_config.in_channels
    cfg.vision_config.patch_size
    cfg.vision_config.temporal_patch_size
    maxFrames
    frameStride
  parsePatchified (patchDim := VisionConfig.patchDim cfg.vision_config) dyn

end Tyr.Qwen35.Media
