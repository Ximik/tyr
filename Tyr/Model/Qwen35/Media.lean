/-
  Tyr/Model/Qwen35/Media.lean

  Image and video files as Qwen3.5-VL vision patches `[nPatches, patchDim]`.
-/
import Tyr.Core.Typed.Indices
import Tyr.Core.Typed.Neural
import Tyr.IO.Media
import Tyr.Model.Qwen35.VLConfig

namespace Tyr.Qwen35.Media

open Tyr

/-- The patches of `frames`, Float32 in `[0, 1]`: every frame is cropped at its
    centre to whole `patch_size` squares, the frames are taken in groups of
    `temporal_patch_size` with the last frame repeated to fill the last group,
    and a patch lists channel, then frame, then row, then column. -/
def patchify (cfg : VisionConfig) (frames : Tyr.Media.Frames) :
    Except String (Sigma fun n => Tensor ⟨#[n, VisionConfig.patchDim cfg], .Float32, .CPU⟩) :=
  let p := cfg.patch_size
  let tp := cfg.temporal_patch_size
  let ⟨t, h, w, pixels, ht, _, _⟩ := frames
  if hc : cfg.in_channels = 3 then do
    if tp = 0 then throw "temporal_patch_size must be positive"
    let rows := h / p
    let cols := w / p
    if rows = 0 ∨ cols = 0 then throw s!"a {h}x{w} frame is smaller than one {p}x{p} patch"
    have hrows : rows * p ≤ h := Nat.div_mul_le_self h p
    have hcols : cols * p ≤ w := Nat.div_mul_le_self w p
    let top := (h - rows * p) / 2
    let left := (w - cols * p) / 2
    let cropped := (pixels.slice 1 top (rows * p) (by simp) (by simp; omega)).slice 2 left (cols * p)
      (by simp) (by simp; omega)
    let flat := cropped.reshape #[t, rows * p * (cols * p) * 3]
    let groups := (t + tp - 1) / tp
    let order := Indices.ofFn (k := groups * tp) (n := t) fun i => ⟨min i.val (t - 1), by omega⟩
    let blocks := (Tensor.indexSelectRows flat order).reshape #[groups, tp, rows, p, cols, p, 3]
    let patches := (blocks.permute #[0, 2, 4, 6, 1, 3, 5]).reshape
      #[groups * rows * cols, VisionConfig.patchDim cfg]
      (by simp +zetaDelta [hc, Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm])
    pure ⟨groups * rows * cols, (patches.castDType .Float32).divScalar 255⟩
  else throw s!"RGB media needs in_channels = 3, got {cfg.in_channels}"

/-- The patches of the image at `path`, as one frame. -/
def loadImagePatches (cfg : VLConfig) (path : System.FilePath) :
    IO (Sigma fun n => Tensor ⟨#[n, VisionConfig.patchDim cfg.vision_config], .Float32, .CPU⟩) := do
  let image ← Tyr.Media.readImage path
  IO.ofExcept (patchify cfg.vision_config image.toFrames |>.mapError fun e => IO.userError s!"{path}: {e}")

/-- The patches of every `frameStride`-th frame of the video at `path`, at most
    `maxFrames` frames. -/
def loadVideoPatches (cfg : VLConfig) (path : System.FilePath) (maxFrames : Option PosNat := some 64)
    (frameStride : PosNat := 1) :
    IO (Sigma fun n => Tensor ⟨#[n, VisionConfig.patchDim cfg.vision_config], .Float32, .CPU⟩) := do
  let frames ← Tyr.Media.readVideo path frameStride maxFrames
  IO.ofExcept (patchify cfg.vision_config frames |>.mapError fun e => IO.userError s!"{path}: {e}")

end Tyr.Qwen35.Media
