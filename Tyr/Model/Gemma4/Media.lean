/-
  Tyr/Model/Gemma4/Media.lean

  Image files as Gemma 4 vision patch grids `[patchRows, patchCols, patchDim]`.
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

/-- The patch grid of `image`: resized bilinearly to the size `targetUnits`
    gives, scaled by `rescale_factor`, and cut into `patch_size` squares, each
    listing channel, then row, then column. -/
def patchGrid (cfg : VLConfig) (image : Tyr.Media.Image) :
    Except String (Sigma fun rows => Sigma fun cols =>
      Tensor ⟨#[rows, cols, VisionConfig.patchDim cfg.vision_config], .Float32, .CPU⟩) := do
  let p := cfg.vision_config.patch_size.val
  let k := cfg.vision_config.pooling_kernel_size.val
  let softTokens := cfg.imageSoftTokenCount
  if softTokens = 0 then throw "the image soft token budget is 0"
  let (unitRows, unitCols) ← targetUnits image.height image.width (k * p) softTokens
  let rows := unitRows * k
  let cols := unitCols * k
  let channelsFirst := ((image.pixels.castDType .Float32).permute #[2, 0, 1]).reshape
    #[1, 3, image.height, image.width]
  let resized : Tensor ⟨#[1, 3, rows * p, cols * p], .Float32, .CPU⟩ :=
    Tensor.ofRaw! (RawTensor.interpolate channelsFirst.raw #[rows * p, cols * p] .bilinear false)
  let scaled := resized.mulScalar cfg.image_processor.rescale_factor
  let grid := ((scaled.reshape #[3, rows, p, cols, p]).permute #[1, 3, 0, 2, 4]).reshape
    #[rows, cols, VisionConfig.patchDim cfg.vision_config]
  pure ⟨rows, cols, grid⟩

/-- The patch grid of the image at `path`, sized for the configured image token budget. -/
def loadImagePatchGrid (cfg : VLConfig) (path : System.FilePath) :
    IO (Sigma fun rows => Sigma fun cols =>
      Tensor ⟨#[rows, cols, VisionConfig.patchDim cfg.vision_config], .Float32, .CPU⟩) := do
  let image ← Tyr.Media.readImage path
  IO.ofExcept (patchGrid cfg image |>.mapError fun e => IO.userError s!"{path}: {e}")

end Tyr.Gemma4.Media
