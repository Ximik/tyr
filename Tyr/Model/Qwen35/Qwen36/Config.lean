/-
  Tyr/Model/Qwen35/Qwen36/Config.lean

  Qwen3.6 aliases/helpers layered on top of the shared Qwen3.5-MoE
  implementation used by Tyr.
-/
import Tyr.Model.Qwen35.VLConfig

namespace Tyr.Qwen35.Qwen36

abbrev LayerType := Qwen35.LayerType
abbrev Config := Qwen35.Config
abbrev VisionConfig := Qwen35.VisionConfig
abbrev VLConfig := Qwen35.VLConfig

namespace Config

/-- Default Qwen3.6-35B-A3B text config from the public HF checkpoint. -/
def qwen36_35B_A3B : Config := Qwen35.Config.qwen36_35B_A3B

def linearKeyDim (cfg : Config) : Nat :=
  Qwen35.Config.linearKeyDim cfg

def linearValueDim (cfg : Config) : Nat :=
  Qwen35.Config.linearValueDim cfg

@[simp] def linearConvDim (cfg : Config) : Nat :=
  Qwen35.Config.linearConvDim cfg

def linearKVRepeat (cfg : Config) : Nat :=
  Qwen35.Config.linearKVRepeat cfg

def isMoE (cfg : Config) : Bool :=
  Qwen35.Config.isMoE cfg

def rotaryDim (cfg : Config) : Nat :=
  Qwen35.Config.rotaryDim cfg

def rotaryHalfDim (cfg : Config) : Nat :=
  Qwen35.Config.rotaryHalfDim cfg

end Config

namespace VisionConfig

/-- Default Qwen3.6-35B-A3B vision config from the public HF checkpoint. -/
def qwen36_35B_A3B : VisionConfig := Qwen35.VisionConfig.qwen36_35B_A3B

def patchDim (cfg : VisionConfig) : Nat := Qwen35.VisionConfig.patchDim cfg

@[simp] def mergeUnit (cfg : VisionConfig) : Nat := Qwen35.VisionConfig.mergeUnit cfg

def headDim (cfg : VisionConfig) : Nat := Qwen35.VisionConfig.headDim cfg

def mergedTokenCount (cfg : VisionConfig) (nPatches : Nat) : Nat :=
  Qwen35.VisionConfig.mergedTokenCount cfg nPatches

end VisionConfig

namespace VLConfig

/-- Default Qwen3.6-35B-A3B multimodal config from the public HF checkpoint. -/
def qwen36_35B_A3B : VLConfig := Qwen35.VLConfig.qwen36_35B_A3B

end VLConfig

end Tyr.Qwen35.Qwen36
