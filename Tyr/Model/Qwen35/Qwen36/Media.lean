/-
  Tyr/Model/Qwen35/Qwen36/Media.lean

  Multimodal media helpers for Qwen3.6. The public Qwen3.6-35B-A3B checkpoint
  uses the same vision patchification path as Tyr's shared Qwen3.5 VL
  implementation, so this module exposes a Qwen3.6-local namespace over the
  shared helpers.
-/
import Tyr.Model.Qwen35.Media
import Tyr.Model.Qwen35.Qwen36.Config

namespace Tyr.Qwen35.Qwen36.Media

open Tyr

def loadImagePatches (cfg : VLConfig) (path : System.FilePath) : IO (Qwen35.Media.Patches cfg.vision_config) :=
  Qwen35.Media.loadImagePatches cfg path

def loadVideoPatches
    (cfg : VLConfig)
    (path : System.FilePath)
    (maxFrames : Option PosNat := some 64)
    (frameStride : PosNat := 1)
    : IO (Qwen35.Media.Patches cfg.vision_config) :=
  Qwen35.Media.loadVideoPatches cfg path maxFrames frameStride

end Tyr.Qwen35.Qwen36.Media
