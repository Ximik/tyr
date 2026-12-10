/-
  Tyr/Model/Qwen3ASR/Pretrained.lean

  Load Qwen3-ASR checkpoints from a model directory.
-/
import Tyr.Model.Qwen3ASR.ConfigIO
import Tyr.Lib.Audio.LogMelConfig
import Tyr.Model.Qwen3ASR.Weights

namespace Tyr.Qwen3ASR

namespace Qwen3ASRForConditionalGeneration

/-- Load the Qwen3-ASR checkpoint in `modelDir`. -/
def loadFromPretrained
    (modelDir : System.FilePath)
    (device : Device)
    (defaults : Qwen3ASRConfig := {})
    : IO (Σ cfg, Σ device : Device, Σ dtype : RealFloatingDType, Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype.val) cfg) := do
  let cfg ← Qwen3ASRConfig.loadFromPretrainedDir modelDir defaults
  let m ← Qwen3ASRForConditionalGeneration.loadSharded modelDir cfg device
  pure ⟨cfg, device, m⟩

end Qwen3ASRForConditionalGeneration

end Tyr.Qwen3ASR
