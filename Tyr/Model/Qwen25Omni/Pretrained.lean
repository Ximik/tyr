/-
  Tyr/Model/Qwen25Omni/Pretrained.lean

  Resolve/load Qwen2.5-Omni thinker text checkpoints from either:
  - local model directory, or
  - HuggingFace repo id (download to local cache on demand).
-/
import Tyr.IO.Hub
import Tyr.Model.Qwen25Omni.ConfigIO
import Tyr.Model.Qwen25Omni.Weights

namespace Tyr.Qwen25Omni.Pretrained

variable {device : Device}
open Tyr.Hub

/-- Qwen2.5-Omni model ids (HF collection `Qwen/qwen25-omni`). -/
def qwen25OmniCollectionRepoIds : Array String := #[
  "Qwen/Qwen2.5-Omni-3B",
  "Qwen/Qwen2.5-Omni-7B",
  "Qwen/Qwen2.5-Omni-7B-GPTQ-Int4",
  "Qwen/Qwen2.5-Omni-7B-AWQ"
]

def isQwen25OmniCollectionRepoId (repoId : String) : Bool :=
  qwen25OmniCollectionRepoIds.contains repoId

/-- Qwen2.5-Omni tokenizer files to download. -/
def tokenizerFiles : Array String := #[
  "tokenizer.json",
  "tokenizer_config.json",
  "vocab.json",
  "merges.txt"
]

export Tyr.Hub (resolvePretrainedDir findCachedSnapshot? shardFilesFromIndexFile)

end Tyr.Qwen25Omni.Pretrained

namespace Tyr.Qwen25Omni

namespace Qwen25OmniForCausalLM

/-- Load Qwen2.5-Omni thinker text checkpoint from local dir or HF repo id. -/
def loadFromPretrained
    (source : String)
    (defaults : Config := Config.qwen25omni_3B)
    (revision : String := "main")
    (cacheDir : String := Hub.defaultCacheDir)
    (device : Device := .CPU) : IO (Sigma (fun cfg => Qwen25OmniForCausalLM (device := device) cfg)) := do
  Hub.loadModelFromPretrained
    source
    revision
    cacheDir
    Pretrained.tokenizerFiles
    (fun modelDir cfg => Config.loadFromPretrainedDir modelDir cfg)
    defaults
    (fun path cfg => Qwen25OmniForCausalLM.load (device := device) path cfg)

end Qwen25OmniForCausalLM

end Tyr.Qwen25Omni
