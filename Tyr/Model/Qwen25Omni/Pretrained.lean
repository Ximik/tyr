/-
  Tyr/Model/Qwen25Omni/Pretrained.lean

  Load Qwen2.5-Omni checkpoints from a model directory.
-/
import Tyr.Model.Qwen25Omni.ConfigIO
import Tyr.Model.Qwen25Omni.Weights

namespace Tyr.Qwen25Omni

namespace Qwen25OmniForCausalLM

/-- Load the Qwen2.5-Omni thinker text checkpoint in `modelDir`. -/
def loadFromPretrained
    (modelDir : System.FilePath)
    (defaults : Config := Config.qwen25omni_3B)
    (device : Device := .CPU) : IO (Sigma (fun cfg => Qwen25OmniForCausalLM (device := device) cfg)) := do
  let cfg ← Config.loadFromPretrainedDir modelDir defaults
  pure ⟨cfg, ← Qwen25OmniForCausalLM.load (device := device) modelDir cfg⟩

end Qwen25OmniForCausalLM

end Tyr.Qwen25Omni
