/-
  Tyr/Model/Qwen3/Config.lean

  Config aliases/helpers for the standalone Qwen3 causal-LM model.
  This lives alongside (not inside) Flux-oriented Qwen usage.
-/
import Tyr.Model.Qwen.Config

namespace Tyr.Qwen3

/-- Qwen3 causal-LM config (shared core schema with `Tyr.Qwen`). -/
abbrev Config := Qwen.QwenConfig

namespace Config

/-- Default Qwen3-4B config. -/
def qwen3_4B : Config := Qwen.QwenConfig.qwen3_4B

end Config

end Tyr.Qwen3
