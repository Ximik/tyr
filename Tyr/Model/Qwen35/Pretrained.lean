/-
  Tyr/Model/Qwen35/Pretrained.lean

  Load Qwen3.5 checkpoints from a model directory.
-/
import Tyr.Model.Qwen35.ConfigIO
import Tyr.Model.Qwen35.Weights
import Tyr.Model.Qwen35.VLConfigIO
import Tyr.Model.Qwen35.VLWeights

namespace Tyr.Qwen35

namespace Qwen35ForCausalLM

/-- Load the text Qwen3.5 checkpoint in `modelDir`. -/
def loadFromPretrained
    (modelDir : System.FilePath)
    (defaults : Config := Config.qwen35_9B)
    (device : Device := Device.CPU)
    : IO (Sigma (fun cfg => Σ dtype : RealFloatingDType, Qwen35ForCausalLM (device := device) cfg dtype.val)) := do
  let cfg ← Config.loadFromPretrainedDir modelDir defaults
  pure ⟨cfg, ← Qwen35ForCausalLM.load modelDir cfg device⟩

end Qwen35ForCausalLM

namespace Qwen35ForConditionalGeneration

/-- Load the multimodal Qwen3.5 checkpoint in `modelDir`. -/
def loadFromPretrained
    (modelDir : System.FilePath)
    (defaults : VLConfig := {})
    (device : Device := Device.CPU)
    : IO (Sigma (fun cfg => Σ dtype : RealFloatingDType, Σ visionDType : RealFloatingDType, Qwen35ForConditionalGeneration (device := device) cfg dtype.val visionDType.val)) := do
  let cfg ← VLConfig.loadFromPretrainedDir modelDir defaults
  pure ⟨cfg, ← Qwen35ForConditionalGeneration.load modelDir cfg device⟩

end Qwen35ForConditionalGeneration

end Tyr.Qwen35
