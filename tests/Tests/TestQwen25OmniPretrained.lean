import Tyr.Model.Qwen25Omni
import LeanTest

open Tyr.Qwen25Omni

@[test]
def testQwen25OmniHubShardFilesFromIndex : IO Unit := do
  let dir := "/tmp/qwen25omni_hub_index_test"
  IO.FS.createDirAll dir
  let indexPath := s!"{dir}/model.safetensors.index.json"
  let json :=
    "{\"metadata\":{},\"weight_map\":{" ++
    "\"thinker.model.embed_tokens.weight\":\"model-00001-of-00002.safetensors\"," ++
    "\"thinker.model.layers.0.self_attn.q_proj.weight\":\"model-00002-of-00002.safetensors\"," ++
    "\"thinker.model.layers.0.self_attn.k_proj.weight\":\"model-00001-of-00002.safetensors\"}}"
  IO.FS.writeFile indexPath json

  let shards ← Pretrained.shardFilesFromIndexFile indexPath
  LeanTest.assertEqual shards.size 2 "index parser should return unique shard names"
  LeanTest.assertTrue (shards.contains "model-00001-of-00002.safetensors")
    "first shard should be present"
  LeanTest.assertTrue (shards.contains "model-00002-of-00002.safetensors")
    "second shard should be present"

@[test]
def testQwen25OmniHubResolveLocalPretrainedDir : IO Unit := do
  let localDir := "/tmp/qwen25omni_hub_local_dir"
  IO.FS.createDirAll localDir
  IO.FS.writeFile s!"{localDir}/config.json" "{}"
  IO.FS.writeFile s!"{localDir}/model.safetensors" ""

  let resolved ← Pretrained.resolvePretrainedDir localDir
  LeanTest.assertEqual resolved localDir "existing local model directory should resolve without network"

@[test]
def testQwen25OmniCollectionListCoverage : IO Unit := do
  LeanTest.assertTrue (Pretrained.isQwen25OmniCollectionRepoId "Qwen/Qwen2.5-Omni-3B")
    "collection list should include 3B"
  LeanTest.assertTrue (Pretrained.isQwen25OmniCollectionRepoId "Qwen/Qwen2.5-Omni-7B")
    "collection list should include 7B"

