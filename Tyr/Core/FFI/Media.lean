import Tyr.Core.FFI.RawTensor

namespace Tyr

/-- What a video file's container says about its video stream. -/
structure VideoInfo where
  width : Nat
  height : Nat
  /-- Frames per second; `0` when the file gives no rate. -/
  frameRate : Float
  /-- The frame count the container records, if it records one. -/
  frameCount : Option Nat
  deriving Repr

namespace RawTensor

/-- The first image of a file as RGB24 pixels `[height, width, 3]`, `UInt8`, on the CPU. -/
@[extern "lean_tyr_media_read_image"]
opaque readImage (path : @& String) : IO RawTensor

/-- Every `frameStride`-th frame of a file's video stream, at most `maxFrames`
    of them, as RGB24 pixels `[frames, height, width, 3]`, `UInt8`, on the CPU;
    at least one frame. -/
@[extern "lean_tyr_media_read_video"]
opaque readVideo (path : @& String) (frameStride : @& Nat) (maxFrames : @& Option Nat) : IO RawTensor

@[extern "lean_tyr_media_read_video_info"]
opaque readVideoInfo (path : @& String) : IO VideoInfo

end RawTensor

end Tyr
