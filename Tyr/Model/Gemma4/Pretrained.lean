/-
  Tyr/Model/Gemma4/Pretrained.lean

  Load Gemma 4 checkpoints from a model directory.
-/
import Tyr.Model.Gemma4.ConfigIO
import Tyr.Model.Gemma4.Weights

namespace Tyr.Gemma4

namespace Gemma4ForCausalLM

/-- Load the text Gemma 4 checkpoint in `modelDir`. -/
def loadFromPretrained
    (modelDir : System.FilePath)
    (defaults : Config := Config.gemma4_E4B)
    (device : Device := .CPU)
    : IO (Sigma (fun cfg => Σ dtype : RealFloatingDType, Gemma4ForCausalLM (device := device) cfg dtype.val)) := do
  let cfg ← Config.loadFromPretrainedDir modelDir defaults
  pure ⟨cfg, ← Gemma4ForCausalLM.load (device := device) modelDir cfg⟩

end Gemma4ForCausalLM

end Tyr.Gemma4
