import Tyr.Core.FFI.Basic
import Tyr.Core.Typed.Ops
import Tyr.Core.FFI.Basic.PosNat
import Tyr.Core.FFI.Media

/-! Images and video frames read from files as RGB pixels, one byte per channel. -/

namespace Tyr.Media

/-- An image's pixels `[height, width, 3]`, RGB. -/
structure Image where
  height : Nat
  width : Nat
  pixels : Tensor ⟨#[height, width, 3], .UInt8, .CPU⟩
  height_pos : 0 < height
  width_pos : 0 < width

/-- Frames of one size `[count, height, width, 3]`, RGB. -/
structure Frames where
  count : Nat
  height : Nat
  width : Nat
  pixels : Tensor ⟨#[count, height, width, 3], .UInt8, .CPU⟩
  count_pos : 0 < count
  height_pos : 0 < height
  width_pos : 0 < width

/-- An image as a video of one frame. -/
def Image.toFrames (image : Image) : Frames where
  count := 1
  height := image.height
  width := image.width
  pixels := image.pixels.reshape #[1, image.height, image.width, 3]
  count_pos := Nat.one_pos
  height_pos := image.height_pos
  width_pos := image.width_pos

/-- The first image of the file at `path`. Formats: PNG and JPEG. -/
def readImage (path : System.FilePath) : IO Image := do
  let raw ← RawTensor.readImage path.toString
  match raw.runtimeShape with
  | #[height, width, 3] =>
    if h : 0 < height ∧ 0 < width then
      pure ⟨height, width, Tensor.ofRaw! raw, h.1, h.2⟩
    else nativeInvariantFailure s!"{decl_name%}: empty image {raw.runtimeShape}"
  | shape => nativeInvariantFailure s!"{decl_name%}: result of shape {shape}, expected [height, width, 3]"

/-- The frames a native video read returned; a result of another shape is a binding bug. -/
private def framesOfNative (raw : RawTensor) (operation : Lean.Name) : IO Frames :=
  match raw.runtimeShape with
  | #[count, height, width, 3] =>
    if h : 0 < count ∧ 0 < height ∧ 0 < width then
      pure ⟨count, height, width, Tensor.ofRaw! raw operation, h.1, h.2.1, h.2.2⟩
    else nativeInvariantFailure s!"{operation}: empty frames {raw.runtimeShape}"
  | shape =>
    nativeInvariantFailure s!"{operation}: result of shape {shape}, expected [count, height, width, 3]"

/-- Every `frameStride`-th frame of the video at `path`, from the first, at most
    `maxFrames` of them. Containers: MP4/MOV, Matroska/WebM; codecs: H.264,
    HEVC, VP9. -/
def readVideo (path : System.FilePath) (frameStride : PosNat := 1) (maxFrames : Option PosNat := none) :
    IO Frames := do
  framesOfNative (← RawTensor.readVideo path.toString frameStride.val (maxFrames.map (·.val))) decl_name%

/-- The frames of the video at `path` numbered by `indices`, counted from 0 in
    decoding order; the numbers must not decrease, and one given twice gives its
    frame twice. -/
def readVideoFrames (path : System.FilePath) (indices : Array Nat) (_nonempty : 0 < indices.size) :
    IO Frames := do
  framesOfNative (← RawTensor.readVideoFrames path.toString indices) decl_name%

/-- The size, frame rate and frame count of the video at `path`, without
    decoding it. -/
def readVideoInfo (path : System.FilePath) : IO VideoInfo :=
  RawTensor.readVideoInfo path.toString

end Tyr.Media
