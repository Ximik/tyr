/-
  Tyr/Model/Gemma4/Media.lean

  Image files as Gemma 4 vision patch grids `[patchRows, patchCols, patchDim]`,
  prepared as transformers' `Gemma4ImageProcessor` prepares them.
-/
import Tyr.Core.Typed.Neural
import Tyr.IO.Media
import Tyr.Model.Gemma4.VLConfig

namespace Tyr.Gemma4.Media

open Tyr
open Tyr.Gemma4

/-- The size, in units of `pooling_kernel_size * patch_size` pixels, an image of
    `height × width` is resized to: the largest whose area fits `softTokens`
    pooled patches, keeping the aspect ratio. -/
def targetUnits (height width side softTokens : Nat) : Except String (Nat × Nat) := do
  let targetArea := (softTokens * side * side).toFloat
  let factor := Float.sqrt (targetArea / (height.toFloat * width.toFloat))
  let units (extent : Nat) := (factor * extent.toFloat / side.toFloat).floor.toUInt64.toNat
  let (rows, cols) :=
    match units height, units width with
    | 0, 0 => (0, 0)
    | 0, _ => (1, min (width / height) softTokens)
    | _, 0 => (min (height / width) softTokens, 1)
    | rows, cols => (rows, cols)
  if rows = 0 || cols = 0 then throw s!"a {height}x{width} image resizes to an empty one"
  if rows * cols > softTokens then throw s!"a {height}x{width} image does not fit {softTokens} soft tokens"
  pure (rows, cols)

/-- The patch grid of `image`: resized bicubically (antialiased, as PIL) to the
    size `targetUnits` gives unless it has that size already, rescaled and, if
    the processor says so, normalized, and cut into `patch_size` squares, each
    listing row, then column, then channel. -/
def patchGrid (cfg : VLConfig) (image : Tyr.Media.Image) :
    Except String (Sigma fun rows => Sigma fun cols =>
      Tensor ⟨#[rows, cols, VisionConfig.patchDim cfg.vision_config], .Float32, .CPU⟩) := do
  let proc := cfg.image_processor
  let p := cfg.vision_config.patch_size.val
  let k := cfg.vision_config.pooling_kernel_size.val
  let softTokens := cfg.imageSoftTokenCount
  if softTokens = 0 then throw "the image soft token budget is 0"
  unless proc.do_resize && proc.do_rescale do
    throw "unsupported Gemma 4 image processor: do_resize and do_rescale must be true"
  let (unitRows, unitCols) ← targetUnits image.height image.width (k * p) softTokens
  let rows := unitRows * k
  let cols := unitCols * k
  let channelsFirst := (image.pixels.permute #[2, 0, 1]).reshape #[1, 3, image.height, image.width]
  let resized : Tensor ⟨#[1, 3, rows * p, cols * p], .UInt8, .CPU⟩ :=
    if rows * p = image.height && cols * p = image.width then
      Tensor.ofRaw! channelsFirst.raw
    else
      Tensor.ofRaw! (RawTensor.interpolate channelsFirst.raw #[rows * p, cols * p] .antialiasedBicubic false)
  let pixels := (resized.castDType .Float32).reshape #[1, 3, rows * p * (cols * p)]
  let scaled ←
    if proc.do_normalize then
      -- transformers folds the rescale into Float32 mean and std and normalizes once.
      let scale := 1.0 / proc.rescale_factor
      let channel (key : String) (values : Array Float) : Except String (Tensor ⟨#[3], .Float32, .CPU⟩) :=
        if h : values.size = 3 then
          pure ((Tensor.fromFloatArrayShaped values #[3] (by simp [h])).mulScalar scale)
        else throw s!"{key} must have 3 entries, one per RGB channel, got {values.size}"
      pure (Tensor.normalizeChannels pixels (← channel "image_mean" proc.image_mean)
        (← channel "image_std" proc.image_std))
    else
      pure (pixels.mulScalar proc.rescale_factor)
  let grid := ((scaled.reshape #[3, rows, p, cols, p]).permute #[1, 3, 2, 4, 0]).reshape
    #[rows, cols, VisionConfig.patchDim cfg.vision_config]
  pure ⟨rows, cols, grid⟩

/-- The patch grid of the image at `path`, sized for the configured image token budget. -/
def loadImagePatchGrid (cfg : VLConfig) (path : System.FilePath) :
    IO (Sigma fun rows => Sigma fun cols =>
      Tensor ⟨#[rows, cols, VisionConfig.patchDim cfg.vision_config], .Float32, .CPU⟩) := do
  let image ← Tyr.Media.readImage path
  IO.ofExcept (patchGrid cfg image |>.mapError fun e => IO.userError s!"{path}: {e}")

end Tyr.Gemma4.Media
