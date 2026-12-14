/-
  Tyr/Model/Qwen35/Media.lean

  Image and video files as Qwen3.5-VL vision patches, prepared as transformers'
  `Qwen2VLImageProcessor` prepares them.
-/
import Tyr.Core.Typed.Indices
import Tyr.Core.Typed.Neural
import Tyr.IO.Media
import Tyr.Model.Qwen35.VLConfig

namespace Tyr.Qwen35.Media

open Tyr

/-- Vision patches with their grid: `temporal` groups of `rows × cols` patches,
    each group's patches in `merge × merge` block order. -/
structure Patches (cfg : VisionConfig) where
  temporal : Nat
  rows : Nat
  cols : Nat
  pixels : Tensor ⟨#[temporal * rows * cols, VisionConfig.patchDim cfg], .Float32, .CPU⟩

/-- `a / b` rounded to the nearest whole number, ties to even, as Python's `round`. -/
private def roundHalfEven (a b : Nat) : Nat :=
  let q := a / b
  let r := a % b
  if 2 * r > b || (2 * r == b && q % 2 == 1) then q + 1 else q

/-- transformers' `smart_resize`, in units of `factor` pixels: the size an
    `height × width` image is resized to, each side a multiple of `factor`, its
    area within `[minPixels, maxPixels]`, its aspect ratio kept as closely as possible. -/
def smartResizeUnits (height width factor minPixels maxPixels : Nat) : Except String (Nat × Nat) := do
  if max height width > 200 * min height width then
    throw s!"a {height}x{width} image has an aspect ratio above 200"
  let rows := roundHalfEven height factor
  let cols := roundHalfEven width factor
  let (rows, cols) :=
    if rows * factor * (cols * factor) > maxPixels then
      let beta := Float.sqrt (height.toFloat * width.toFloat / maxPixels.toFloat)
      let units (extent : Nat) := max 1 (extent.toFloat / beta / factor.toFloat).floor.toUInt64.toNat
      (units height, units width)
    else if rows * factor * (cols * factor) < minPixels then
      let beta := Float.sqrt (minPixels.toFloat / (height.toFloat * width.toFloat))
      let units (extent : Nat) := (extent.toFloat * beta / factor.toFloat).ceil.toUInt64.toNat
      (units height, units width)
    else (rows, cols)
  if rows = 0 ∨ cols = 0 then throw s!"a {height}x{width} image resizes to an empty one"
  pure (rows, cols)

/-- The patches of `frames`: every frame resized bicubically (antialiased, as
    PIL) by `smartResizeUnits` with `factor = patch_size * merge`, normalized by
    the processor's mean and standard deviation, the frames taken in groups of
    `temporal_patch_size` with the last frame repeated to fill the last group; a
    patch lists channel, then frame, then row, then column. -/
def patchify (cfg : VLConfig) (frames : Tyr.Media.Frames) : Except String (Patches cfg.vision_config) :=
  let vision := cfg.vision_config
  let proc := cfg.image_processor
  let p := vision.patch_size
  let tp := vision.temporal_patch_size
  let m := vision.spatial_merge_size.val
  let ⟨t, h, w, pixels, ht, _, _⟩ := frames
  if hc : vision.in_channels = 3 then do
    if tp = 0 then throw "temporal_patch_size must be positive"
    if p = 0 then throw "patch_size must be positive"
    let (unitRows, unitCols) ← smartResizeUnits h w (p * m) proc.min_pixels proc.max_pixels
    let height := unitRows * m * p
    let width := unitCols * m * p
    let channelsFirst := pixels.permute #[0, 3, 1, 2]
    let resized : Tensor ⟨#[t, 3, height, width], .UInt8, .CPU⟩ :=
      Tensor.ofRaw! (RawTensor.interpolate channelsFirst.raw #[height, width] .antialiasedBicubic false)
    -- transformers folds the rescale into Float32 mean and std and normalizes once.
    let scale := 1.0 / proc.rescale_factor
    let channel (values : Vector Float 3) : Tensor ⟨#[3], .Float32, .CPU⟩ :=
      (Tensor.fromFloatArrayShaped values.toArray #[3] (by simp)).mulScalar scale
    let normalized := Tensor.normalizeChannels
      ((resized.castDType .Float32).reshape #[t, 3, height * width]) (channel proc.image_mean) (channel proc.image_std)
    let flat := normalized.reshape #[t, 3 * height * width]
    let groups := (t + tp - 1) / tp
    let order := Indices.ofFn (k := groups * tp) (n := t) fun i => ⟨min i.val (t - 1), by omega⟩
    let blocks := (Tensor.indexSelectRows flat order).reshape
      #[groups, tp, 3, unitRows, m, p, unitCols, m, p]
    let patches := (blocks.permute #[0, 3, 6, 4, 7, 2, 1, 5, 8]).reshape
      #[groups * (unitRows * m) * (unitCols * m), VisionConfig.patchDim vision]
      (by simp +zetaDelta [hc, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm])
    pure ⟨groups, unitRows * m, unitCols * m, patches⟩
  else throw s!"RGB media needs in_channels = 3, got {vision.in_channels}"

/-- The patches of the image at `path`, as one frame. -/
def loadImagePatches (cfg : VLConfig) (path : System.FilePath) : IO (Patches cfg.vision_config) := do
  let image ← Tyr.Media.readImage path
  IO.ofExcept (patchify cfg image.toFrames |>.mapError fun e => IO.userError s!"{path}: {e}")

/-- The patches of every `frameStride`-th frame of the video at `path`, at most
    `maxFrames` frames. -/
def loadVideoPatches (cfg : VLConfig) (path : System.FilePath) (maxFrames : Option PosNat := some 64)
    (frameStride : PosNat := 1) : IO (Patches cfg.vision_config) := do
  let frames ← Tyr.Media.readVideo path frameStride maxFrames
  IO.ofExcept (patchify cfg frames |>.mapError fun e => IO.userError s!"{path}: {e}")

end Tyr.Qwen35.Media
