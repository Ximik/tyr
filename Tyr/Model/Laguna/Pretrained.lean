/-
  Tyr/Model/Laguna/Pretrained.lean

  Load a poolside Laguna checkpoint from a model directory.
-/
import Tyr.Model.Laguna.ConfigIO
import Tyr.Model.Laguna.Weights

namespace Tyr.Laguna

namespace LagunaForCausalLM

/-- Load the Laguna checkpoint in `modelDir`. Returns the config, the
validated real floating compute dtype and the model. -/
def loadFromPretrained
    (modelDir : System.FilePath)
    (defaults : Config := Config.laguna_s_2_1)
    (device : Device := Device.CPU)
    : IO (Σ cfg : Config, Σ dtype : RealFloatingDType, LagunaForCausalLM (device := device) cfg dtype.val) := do
  let cfg ← Config.loadFromPretrainedDir modelDir defaults
  pure ⟨cfg, ← LagunaForCausalLM.load modelDir cfg device⟩

end LagunaForCausalLM

end Tyr.Laguna
