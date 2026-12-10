import Tyr.IO.SafeTensors.Schema
import Tyr.IO.SafeTensors.Execute
import Tyr.Model.Qwen35
import LeanTest

open Tyr
open Tyr.Qwen35

@[test]
def testSafeTensorsLoadShardedHfSingleShardPattern : IO Unit := do
  let dir := "/tmp/qwen35_hf_single_shard_pattern"
  IO.FS.createDirAll dir
  let shardPath := s!"{dir}/model.safetensors-00001-of-00001.safetensors"
  let input : Tensor { shape := #[2, 2], dtype := .Int64, device := .CPU } := (Tensor.fromInt64Array #[1, 2, 3, 4]).reshape #[2, 2]
  Tensor.saveSafeTensor input shardPath "model.language_model.embed_tokens.weight"
  IO.FS.writeFile s!"{dir}/model.safetensors.index.json"
    "{\"weight_map\":{\"model.language_model.embed_tokens.weight\":\"model.safetensors-00001-of-00001.safetensors\"}}"
  let loaded : Tensor { shape := #[2, 2], dtype := .Int64, device := .CPU } ←
    (← SafeTensors.Source.open dir).loadAs "model.language_model.embed_tokens.weight" ⟨#[2, 2], .Int64⟩
  let vals := loaded.toUInt64Array
  LeanTest.assertEqual vals #[1, 2, 3, 4]
    "sharded loader should follow the index to HuggingFace-style single-shard filenames"
