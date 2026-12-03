import Tyr.Core.FFI.RawTensor

namespace Tyr.RawTensor

@[extern "lean_torch_media_load_image_patch_grid_gemma4"]
opaque gemma4LoadImage (path : @& String) (patchSize poolingKernelSize maxSoftTokens : @& Nat)
    (rescaleFactor : Float) : IO RawTensor

end Tyr.RawTensor
