/-
  Tyr/Model/Qwen35/Qwen36/Pretrained.lean

  Qwen3.6 convenience surface over the shared Qwen3.5-MoE implementation used
  by Tyr. The underlying architecture is the same family; this module exposes
  Qwen3.6-specific defaults, repo-id helpers, and user-facing names.
-/
import Tyr.IO.Hub
import Tyr.Model.Qwen35.Pretrained
import Tyr.Model.Qwen35.Qwen36.ConfigIO

namespace Tyr.Qwen35.Qwen36

variable {device : Device}

namespace Pretrained

open Tyr.Hub

abbrev DownloadOptions := Hub.DownloadOptions

def qwen36CollectionRepoIds : Array String := #[
  "Qwen/Qwen3.6-35B-A3B"
]

def isQwen36CollectionRepoId (repoId : String) : Bool :=
  qwen36CollectionRepoIds.contains repoId

export Tyr.Qwen35.Pretrained (
  tokenizerFiles
)

export Tyr.Hub (
  shardFilesFromIndexFile
  findCachedSnapshot?
  resolvePretrainedDir
)

end Pretrained

abbrev Qwen36ForCausalLM (cfg : Config) (dtype : DType := .Float32) := Tyr.Qwen35.Qwen35ForCausalLM (device := device) cfg dtype
abbrev Qwen36ForConditionalGeneration (cfg : VLConfig) (dtype : DType := .Float32)
    (visionDType : DType := .Float32) :=
  Tyr.Qwen35.Qwen35ForConditionalGeneration (device := device) cfg dtype visionDType

namespace Qwen36ForCausalLM

export Tyr.Qwen35.Qwen35ForCausalLM (
  init
  embedTokens
  forwardEmbeds
  forward
  generateFromEmbeds
  generateFromEmbedsStream
  generate
  generateStream
  generateUncached
  generateGreedy
)

export Tyr.Qwen35.Qwen35ForCausalLM (loadFromPretrained)

end Qwen36ForCausalLM

namespace Qwen36ForConditionalGeneration

export Tyr.Qwen35.Qwen35ForConditionalGeneration (
  init
  getImageFeatures
  getVideoFeatures
  forwardText
  forwardWithFeatures
  forwardWithImagePatches
  generate
  generateStream
  forcedLogits
  forcedLogitsByStep
  loadFromPretrained
)

end Qwen36ForConditionalGeneration

end Tyr.Qwen35.Qwen36
