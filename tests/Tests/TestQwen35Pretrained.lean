import Tyr.IO.SafeTensors.Schema
import Tyr.IO.SafeTensors.Source
import Tyr.Model.Qwen35
import LeanTest

open Tyr
open Tyr.Qwen35

@[test]
def testQwen35HubShardFilesFromIndex : IO Unit := do
  let dir := "/tmp/qwen35_hub_index_test"
  IO.FS.createDirAll dir
  let indexPath := s!"{dir}/model.safetensors.index.json"
  let json :=
    "{\"metadata\":{},\"weight_map\":{" ++
    "\"model.embed_tokens.weight\":\"model-00001-of-00002.safetensors\"," ++
    "\"model.layers.0.self_attn.q_proj.weight\":\"model-00002-of-00002.safetensors\"," ++
    "\"model.layers.0.self_attn.k_proj.weight\":\"model-00001-of-00002.safetensors\"}}"
  IO.FS.writeFile indexPath json

  let shards ← Pretrained.shardFilesFromIndexFile indexPath
  LeanTest.assertEqual shards.size 2 "index parser should return unique shard names"
  LeanTest.assertTrue (shards.contains "model-00001-of-00002.safetensors")
    "first shard should be present"
  LeanTest.assertTrue (shards.contains "model-00002-of-00002.safetensors")
    "second shard should be present"

@[test]
def testQwen35HubResolveLocalPretrainedDir : IO Unit := do
  let localDir := "/tmp/qwen35_hub_local_dir"
  IO.FS.createDirAll localDir
  IO.FS.writeFile s!"{localDir}/config.json" "{}"
  IO.FS.writeFile s!"{localDir}/model.safetensors" ""

  let resolved ← Pretrained.resolvePretrainedDir localDir
  LeanTest.assertEqual resolved localDir "existing local model directory should resolve without network"

@[test]
def testQwen35CollectionListCoverage : IO Unit := do
  LeanTest.assertTrue (Pretrained.isQwen35CollectionRepoId "Qwen/Qwen3.5-0.8B")
    "collection list should include 0.8B instruct variant"
  LeanTest.assertTrue (Pretrained.isQwen35CollectionRepoId "Qwen/Qwen3.5-0.8B-Base")
    "collection list should include 0.8B base variant"
  LeanTest.assertTrue (Pretrained.isQwen35CollectionRepoId "Qwen/Qwen3.5-397B-A17B")
    "collection list should include 397B"
  LeanTest.assertTrue (Pretrained.isQwen35CollectionRepoId "Qwen/Qwen3.5-35B-A3B-Base")
    "collection list should include 35B base variant"
  LeanTest.assertTrue (Pretrained.isQwen35CollectionRepoId "Qwen/Qwen3.5-27B-FP8")
    "collection list should include 27B FP8 variant"
  LeanTest.assertTrue (Pretrained.isQwen35CollectionRepoId "Qwen/Qwen3.6-35B-A3B")
    "shared Qwen3.5 resolver should include the supported Qwen3.6-35B-A3B checkpoint"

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
