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

/-- The patches of `frames` resized to `unitRows × unitCols` units of
    `patch_size * merge` pixels: every frame resized bicubically (antialiased, as
    PIL), normalized by `mean` and `std` after `rescale`, the frames taken in
    groups of `temporal_patch_size` with the last frame repeated to fill the last
    group; a patch lists channel, then frame, then row, then column. -/
private def patchesOf (vision : VisionConfig) (mean std : Vector Float 3) (rescale : Float)
    (frames : Tyr.Media.Frames) (unitRows unitCols : Nat) : Except String (Patches vision) :=
  let p := vision.patch_size
  let tp := vision.temporal_patch_size
  let m := vision.spatial_merge_size.val
  let ⟨t, _, _, pixels, ht, _, _⟩ := frames
  if hc : vision.in_channels = 3 then do
    if tp = 0 then throw "temporal_patch_size must be positive"
    let height := unitRows * m * p
    let width := unitCols * m * p
    let channelsFirst := pixels.permute #[0, 3, 1, 2]
    let resized : Tensor ⟨#[t, 3, height, width], .UInt8, .CPU⟩ :=
      Tensor.ofRaw! (RawTensor.interpolate channelsFirst.raw #[height, width] .antialiasedBicubic false)
    -- transformers folds the rescale into Float32 mean and std and normalizes once.
    let channel (values : Vector Float 3) : Tensor ⟨#[3], .Float32, .CPU⟩ :=
      (Tensor.fromFloatArrayShaped values.toArray #[3] (by simp)).mulScalar (1.0 / rescale)
    let normalized := Tensor.normalizeChannels
      ((resized.castDType .Float32).reshape #[t, 3, height * width]) (channel mean) (channel std)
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

/-- The patches of `frames` sized by `smartResizeUnits` with
    `factor = patch_size * merge` and the image processor's pixel bounds. -/
def patchify (cfg : VLConfig) (frames : Tyr.Media.Frames) : Except String (Patches cfg.vision_config) := do
  let vision := cfg.vision_config
  let proc := cfg.image_processor
  let factor := vision.patch_size * vision.spatial_merge_size.val
  if factor = 0 then throw "patch_size must be positive"
  let (unitRows, unitCols) ← smartResizeUnits frames.height frames.width factor proc.min_pixels proc.max_pixels
  patchesOf vision proc.image_mean proc.image_std proc.rescale_factor frames unitRows unitCols

/-- The patches of the image at `path`, as one frame. -/
def loadImagePatches (cfg : VLConfig) (path : System.FilePath) : IO (Patches cfg.vision_config) := do
  let image ← Tyr.Media.readImage path
  IO.ofExcept (patchify cfg image.toFrames |>.mapError fun e => IO.userError s!"{path}: {e}")

/-- `x ≥ 0` rounded to the nearest whole number, ties to even, as NumPy's `round`. -/
private def roundHalfEvenFloat (x : Float) : Nat :=
  let whole := x.floor
  let n := whole.toUInt64.toNat
  let fraction := x - whole
  if fraction > 0.5 || (fraction == 0.5 && n % 2 == 1) then n + 1 else n

/-- The frames transformers' `Qwen3VLVideoProcessor.sample_frames` takes from a
    video of `total` frames at `videoFps`: `proc.fps` per second, within
    `[min_frames, max_frames]` and at most `total`, spread evenly from the first
    frame to the last (`numpy.linspace`, rounded). -/
def sampleFrameIndices (proc : VideoProcessorConfig) (total : Nat) (videoFps : Float) : Array Nat :=
  let wanted := (total.toFloat / videoFps * proc.fps).floor.toUInt64.toNat
  let count := min (min (max wanted proc.min_frames.val) proc.max_frames.val) total
  if count ≤ 1 then Array.replicate count 0
  else
    let last := total - 1
    let step := last.toFloat / (count - 1).toFloat
    Array.ofFn (n := count) fun i =>
      if i.val + 1 = count then last else roundHalfEvenFloat (i.val.toFloat * step)

/-- transformers' video `smart_resize`, in units of `factor` pixels: as
    `smartResizeUnits`, with the pixel bounds over all `frames` frames, the
    frame count rounded to a multiple of `temporalFactor`, and a frame smaller
    than `factor` scaled up to it first. -/
def smartResizeVideoUnits (frames height width temporalFactor factor minPixels maxPixels : Nat) :
    Except String (Nat × Nat) := do
  if frames < temporalFactor then
    throw s!"{frames} frames are fewer than the temporal patch size {temporalFactor}"
  let (height, width) :=
    if height < factor || width < factor then
      let scale := max (factor.toFloat / height.toFloat) (factor.toFloat / width.toFloat)
      ((height.toFloat * scale).floor.toUInt64.toNat, (width.toFloat * scale).floor.toUInt64.toNat)
    else (height, width)
  if max height width > 200 * min height width then
    throw s!"a {height}x{width} frame has an aspect ratio above 200"
  let rows := roundHalfEven height factor
  let cols := roundHalfEven width factor
  let clipFrames := roundHalfEven frames temporalFactor * temporalFactor
  let clipPixels := clipFrames * (rows * factor) * (cols * factor)
  let (rows, cols) :=
    if clipPixels > maxPixels then
      let beta := Float.sqrt (frames.toFloat * height.toFloat * width.toFloat / maxPixels.toFloat)
      let units (extent : Nat) := max 1 (extent.toFloat / beta / factor.toFloat).floor.toUInt64.toNat
      (units height, units width)
    else if clipPixels < minPixels then
      let beta := Float.sqrt (minPixels.toFloat / (frames.toFloat * height.toFloat * width.toFloat))
      let units (extent : Nat) := (extent.toFloat * beta / factor.toFloat).ceil.toUInt64.toNat
      (units height, units width)
    else (rows, cols)
  if rows = 0 ∨ cols = 0 then throw s!"a {height}x{width} frame resizes to an empty one"
  pure (rows, cols)

/-- Vision patches of a video with the time of each temporal group: the mean of
    the times of its first and last frame, in seconds. -/
structure VideoPatches (cfg : VisionConfig) extends Patches cfg where
  timestamps : Array Float

/-- The patches of the video at `path`, prepared as transformers'
    `Qwen3VLVideoProcessor` prepares them with `cap_pixels_per_frame`: frames
    sampled by `sampleFrameIndices`, each frame's pixels capped at
    `max_video_tokens` patches or its even share of `max_pixels`, but at least
    1.05 times its even share of `min_pixels`. -/
def loadVideoPatches (cfg : VLConfig) (path : System.FilePath) : IO (VideoPatches cfg.vision_config) := do
  let vision := cfg.vision_config
  let proc := cfg.video_processor
  let fail (e : String) := IO.userError s!"{path}: {e}"
  let info ← Tyr.Media.readVideoInfo path
  -- transformers assumes 24 frames per second when the rate is unknown.
  let videoFps := if info.frameRate > 0 then info.frameRate else 24.0
  let indices := sampleFrameIndices proc info.frameCount videoFps
  let ⟨hIndices⟩ ← if h : 0 < indices.size then pure (PLift.up h) else throw (fail "the video has no frames")
  let frames ← Tyr.Media.readVideoFrames path indices hIndices
  let factor := vision.patch_size * vision.spatial_merge_size.val
  let tp := vision.temporal_patch_size
  if factor = 0 ∨ tp = 0 then throw (fail "patch_size and temporal_patch_size must be positive")
  let perFrame :=
    max (min (proc.max_video_tokens.val * factor * factor) (proc.max_pixels / frames.count))
      (proc.min_pixels.toFloat * 1.05).floor.toUInt64.toNat
  let (unitRows, unitCols) ← IO.ofExcept <|
    (smartResizeVideoUnits frames.count frames.height frames.width tp factor proc.min_pixels
      (perFrame * frames.count)).mapError fail
  let patches ← IO.ofExcept <|
    (patchesOf vision proc.image_mean proc.image_std proc.rescale_factor frames unitRows unitCols).mapError fail
  -- Each temporal group repeats the last frame past the end, as its patches do.
  let n := indices.size
  let time (k : Nat) : Float := (indices[min k (n - 1)]'(by omega)).toFloat / videoFps
  let timestamps := Array.ofFn (n := (n + tp - 1) / tp) fun g =>
    (time (g.val * tp) + time (g.val * tp + tp - 1)) / 2
  pure { patches with timestamps }

end Tyr.Qwen35.Media
