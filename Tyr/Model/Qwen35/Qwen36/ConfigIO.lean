/-
  Tyr/Model/Qwen35/Qwen36/ConfigIO.lean

  Hugging Face `config.json` loaders for Qwen3.6 checkpoints.
  The wire format matches Tyr's shared Qwen3.5-MoE loaders; this module just
  supplies Qwen3.6-appropriate defaults and namespace.
-/
import Tyr.Model.Qwen35.VLConfigIO
import Tyr.Model.Qwen35.Qwen36.Config

namespace Tyr.Qwen35.Qwen36

namespace Config

def loadFromFile (path : System.FilePath) (defaults : Config := Config.qwen36_35B_A3B) : IO Config :=
  Qwen35.Config.loadFromFile path defaults

def loadFromPretrainedDir (modelDir : System.FilePath) (defaults : Config := Config.qwen36_35B_A3B) : IO Config :=
  Qwen35.Config.loadFromPretrainedDir modelDir defaults

end Config

namespace VLConfig

def loadFromFile (path : System.FilePath) (defaults : VLConfig := VLConfig.qwen36_35B_A3B) : IO VLConfig :=
  Qwen35.VLConfig.loadFromFile path defaults

def loadFromPretrainedDir (modelDir : System.FilePath) (defaults : VLConfig := VLConfig.qwen36_35B_A3B) : IO VLConfig :=
  Qwen35.VLConfig.loadFromPretrainedDir modelDir defaults

end VLConfig

end Tyr.Qwen35.Qwen36
