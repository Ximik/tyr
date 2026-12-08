# LLM infrastructure and model families

## Purpose and when to use

`Tyr/Model/` provides shape-indexed Lean 4 implementations of the Qwen LLM lineage and Gemma 4, and the shared decoding/sampling infrastructure they use. Every model is a plain structure parameterized by a config *value*, with tensor fields whose compile-time shapes are computed from that config, so a mismatched checkpoint shape fails at elaboration rather than at runtime. Use this component to load a HuggingFace SafeTensors checkpoint and run KV-cached autoregressive generation, or as reference architectures when building your own models. Generative and multimodal models (Flux, VAE, TTS, ASR, Whisper) live in the same directory but are covered by the [generative](generative.md) and [audio/speech](audio-speech.md) guides.

## Architecture and main abstractions

### Family layout

| Family | Namespace | Umbrella import | Config | Causal-LM type |
|---|---|---|---|---|
| Qwen base blocks + Flux text encoder | `Tyr.Qwen` | `Tyr.Model.Qwen` | `qwen.QwenConfig` | `qwen.Qwen3Model (device := device) cfg` (no LM head) |
| Qwen3 | `Tyr.Qwen3` | `Tyr.Model.Qwen3` | `qwen3.Config` | `qwen3.Qwen3ForCausalLM cfg` |
| Qwen3.5 (dense + MoE, hybrid attention) | `Tyr.Qwen35` | `Tyr.Model.Qwen35` | `qwen35.Config` | `qwen35.Qwen35ForCausalLM cfg` |
| Qwen3.6 | `Tyr.Qwen35.Qwen36` | `Tyr.Model.Qwen35.Qwen36` | `qwen36.Config` | `qwen36.Qwen36ForCausalLM` |
| Qwen2.5-Omni (thinker text) | `Tyr.Qwen25Omni` | `Tyr.Model.Qwen25Omni` | `qwen25omni.Config` | `qwen25omni.Qwen25OmniForCausalLM` |
| Gemma 4 | `Tyr.Gemma4` | `Tyr.Model.Gemma4` | `gemma4.Config` | `gemma4.Gemma4ForCausalLM cfg` |

The reuse structure matters more than the table suggests:

- `Tyr.Qwen` (`Tyr/Model/Qwen/`) is the base layer: config, GQA attention with KV cache, SwiGLU MLP, pre-norm layer, and the `Qwen3Model` backbone. Its header still says "for Flux text encoding"; it is also the substrate for Qwen3 and Qwen2.5-Omni.
- `Tyr.Qwen3` wraps `qwen.Qwen3Model` with an LM head and KV-cached greedy generation. `Tyr.Qwen25Omni` is just 3B/7B config defaults plus HF name-prefix-aware (`thinker.`/`language_model.`) weight loading over `qwen3.Qwen3ForCausalLM` (`abbrev` at `Tyr/Model/Qwen25Omni/Weights.lean`).
- `Tyr.Qwen35` is an independent, much larger implementation (own config, norms, MoE, hybrid linear/full attention) but reuses `GroupedQueryAttention.KVCache` (aliased at `Tyr/Model/Qwen35/Model.lean`). `Tyr.Qwen35.Qwen36` has no `Model.lean` at all — it is `abbrev`s/`export`s over `qwen35` with Qwen3.6-specific defaults (`Tyr/Model/Qwen35/Qwen36/Pretrained.lean`).
- `Tyr.Gemma4` mirrors the qwen35 file layout (Config/Model/Weights/ConfigIO/Pretrained/VL*/Multimodal/Media).

### The per-family idiom

Each pretrained-capable family splits into the same files:

- `Config.lean` — a config structure whose fields mirror HF `config.json` names (`hidden_size`, `num_key_value_heads`, …), plus presets (`Config.qwen35_9B`, `Config.gemma4_E4B`, …).
- `ConfigIO.lean` — hand-rolled JSON parsing on `Lean.Data.Json`: `Config.loadFromFile`, `Config.loadFromPretrainedDir`. Qwen3 additionally validates invariants (head divisibility, nonzero dims) and throws `IO.userError` on violation (`Tyr/Model/Qwen3/ConfigIO.lean`).
- `Model.lean` — the model structure, forwards, and generation loops.
- `Weights.lean` — SafeTensors loading: `load path`, where `path` is a model directory (sharded via its index, or its `model.safetensors`) or a single `.safetensors` file. Loaded tensors are frozen via `reqGradFalse`; FP8 checkpoints are dequantized on load.
- `Pretrained.lean` — `loadFromPretrained` built on `Tyr.IO.Hub.loadModelFromPretrained`, plus the explicit list of covered HF repo ids.

The model itself is a structure over a config value (Qwen3 shown, `Tyr/Model/Qwen3/Model.lean`):

```lean
variable {device : Device}

structure Qwen3ForCausalLM (cfg : Config) where
  model : qwen.Qwen3Model (device := device) cfg
  lmHead : Tensor { shape := #[cfg.vocab_size, cfg.hidden_size], dtype := .Float32, device := device }
  tieWordEmbeddings : Bool := true
  deriving TensorStruct
```

The model shares one concrete `device` parameter across its fields and inputs. Because `cfg` is a value parameter, one implementation serves every checkpoint size — the preset just picks the shapes. `deriving TensorStruct` makes the whole model traversable for checkpointing and optimizers (see [TensorStruct](../core/tensorstruct.md)). Every family also follows the same decode convention: generation returns `IO (Sigma (fun outSeq => Tensor { shape := #[batch, outSeq], dtype := .Int64, device := device }))` because the output length is runtime-determined (EOS early stop), and batched per-row EOS masking happens on-device via `tokenInSet` / `applyFinishedEos`.

### Shared generation infrastructure

`Tyr/Lib/Inference/Generation.lean` (namespace `Tyr.Model`) is the common sampling surface:

```lean
variable {device : Device}

inductive SamplingStrategy where
  | greedy
  | multinomial (temperature : Float := 1.0) (topK : TopK := none) (topP : Float := 1.0)

/-- Callback invoked on every generated token during streaming decode. -/
abbrev StreamCallback (batch : UInt64) := UInt64 → Tensor { shape := #[batch], dtype := .Int64, device := device } → IO Unit

def sampleFromLogits (logits : Tensor { shape := #[batch, vocab], dtype := .Float32, device := device })
    (strategy : SamplingStrategy) : IO (Tensor { shape := #[batch], dtype := .Int64, device := device })
def tokenInSet (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    (values : Array UInt64) : Tensor { shape := #[n], dtype := .Bool, device := device }
def applyFinishedEos (tokens : Tensor { shape := #[n], dtype := .Int64, device := device }) (finished : Tensor { shape := #[n], dtype := .Bool, device := device })
    (eosToken : UInt64) : Tensor { shape := #[n], dtype := .Int64, device := device }
```

`sampleNextToken logits temperature topK hVocab` returns one token per row as
`Indices #[batch, 1] vocab`: the argmax at temperature 0, otherwise one draw
from the softmax of the logits (the `topK` largest when given) divided by the
temperature.

`sampleFromLogits` semantics (`Generation.lean`): greedy is `Tensor.argmax`; multinomial throws unless `temperature > 0`, scales logits by `1/temperature` (skipped at exactly 1.0), applies a top-K filter when `topK` is `some k` (`TopK := Option PosNat`), then a top-P filter unless `topP >= 1.0`, then softmax + `Tensor.multinomial`. Qwen3.5 and Gemma 4 decode through this; Qwen3 (and therefore Qwen2.5-Omni) has its own private greedy loops and supports **greedy decoding only** — no temperature/top-k/top-p.

### KV caches

The shared incremental cache is `Tyr.KVCache` (`Tyr/Lib/KVCache.lean`):

```lean
structure KVCache (batch heads headDim cap len : Nat) (dtype : DType := .Float32) where
  kStore : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype }
  vStore : Tensor { device := device, shape := #[batch, heads, cap, headDim], dtype := dtype }
  cap_pos : 0 < cap
```

`len` positions have been written; buffers hold `cap` slots. `KVCache.allocIO`
gives each cache its own storage (`init` is pure, and Lean may share the zeros
of equal pure values). A block of `n` positions extends a cache in one call:

- `attend` (full attention, requires `len + n ≤ cap`): query `i` sees the
  positions up to `len + i`; the block is written at `[len, len + n)`.
- `attendWindow` (sliding attention): the cache is a ring of `cap` slots, slot
  `p % cap` holding position `p`, and query `q` sees `(q - cap, q]`. Slot order
  after the ring wraps does not matter, since keys carry their RoPE.
- `attendWith`/`attendWindowWith` return the attention as a function of the
  queries, for layers that reuse another layer's keys and values (Gemma 4).
- `attendMaskedWith`/`attendWindowMaskedWith`: a first block with an explicit mask.

A write reuses the buffers in place when the cache value is the only reference;
otherwise it copies, and an earlier value keeps its contents.

Rows of different lengths are padded on the left: `KVCache.Padding batch` gives
each row's padded positions, and the attend operations take it to mask those
keys. A query at a padded position attends only itself. Positions stay the
padded indices, also for RoPE, whose scores depend only on the difference of
positions, which padding a row does not change. The models' `generate*` and
`forcedLogits` take `pad : Option (Vector (Fin seq) batch)`.

Model caches are `IndexedList`s over layers, the entry type chosen by the
layer's kind: Laguna's `LagunaCache` (`Laguna/Model.lean`, sliding layers a ring
of `min cap sliding_window` slots) and Gemma 4's `Gemma4Cache`
(`Gemma4/Model.lean`, sliding rings of `sliding_window` slots, one entry per
layer that computes its own keys and values). Qwen3.5's `HybridCache`
(`Qwen35/Model.lean`) adds per-layer depthwise-conv states
`[batch, convDim, kernel]` and recurrent states `[batch, vHeads, kDim, vDim]`
for the gated-delta linear-attention layers.

Full Laguna attention uses implicit causal GQA. The portable SDPA fallback
processes bounded query chunks and avoids materialized K/V head repeats;
sliding attention also slices the keys reachable by each chunk. Native fused
backends remain available without changing process-global backend preferences.
The bounds concern inference temporaries: training autograd can retain
intermediates across all chunks. Rectangular cache decode uses non-causal SDPA,
since every retained key is attendable after its absolute-position RoPE.

### Qwen base layer (`Tyr.Qwen`)

`Tyr/Model/Qwen/` contains the shared transformer: `QwenConfig` (defaults are Qwen3-4B; the Flux text encoder's comes from its `text_encoder/config.json`), `GroupedQueryAttention` (GQA with optional per-head Q/K RMSNorm), `QwenMLP` (SwiGLU), `QwenLayer`, and `Qwen3Model cfg` (embedding + `Array QwenLayer` + final `RMSNorm`). `QwenFluxEmbedder` extracts hidden states from selected layers (default `#[8, 17, 26]`) and concatenates them into Flux text embeddings; `loadQwenFluxEmbedder` loads it from a checkpoint file or a directory of shards.

`forwardEmbeds` instead accepts Float32 embeddings shaped
`#[batch, seq, cfg.hidden_size]`; both forwards accept an optional Bool mask.

### Qwen3.5 / Qwen3.6 (`Tyr.Qwen35`, `Tyr.Qwen35.Qwen36`)

`Qwen35Config` (`Tyr/Model/Qwen35/Config.lean`) covers dense and MoE checkpoints (`num_experts == 0` means dense — see presets below) and the hybrid layer schedule:

```lean
inductive LayerType where
  | linearAttention
  | fullAttention
```

Presets: `Config.qwen35_0_8B`, `Config.qwen35_9B`, `Config.qwen35_35B_A3B`, `Config.qwen36_35B_A3B`. Derived dimensions (`rotaryDim`, `linearKeyDim`, `linearConvDim`, `numHeadsPerKVGroup`, `isMoE`) are functions of the config; `Config.normalize` fills in `layer_types` from `full_attention_interval` when absent.

`Qwen35ForCausalLM` (`Qwen35/Model.lean`) assembles: `Qwen35RMSNorm` (zero-centered `(1 + w)` convention; `fromCheckpointWeight` absorbs the HF offset), `Qwen35RMSNormGated`, `Qwen35MLP`, a MoE block (`Qwen35TopKRouter` + `Qwen35MoeExperts` + `Qwen35SparseMoeBlock`, routed experts through `Experts.GatedExperts`), `Qwen35Attention` (fused Q-gate projection, per-head Q/K norm, partial RoPE), and `Qwen35GatedDeltaNet` (linear attention: fused QKV projection + depthwise causal conv1d + gated delta rule through the C++ externs below). The multimodal wrapper `Qwen35ForConditionalGeneration (cfg : VLConfig)` (`Qwen35/Multimodal.lean`) pairs a `Qwen35VisionModel` tower with the text model and scatters image/video features into token embeddings; image/video patch loaders in `Tyr.Qwen35.Media` are Apple-only. `Tyr.Qwen35.Qwen36` re-exports all of this with Qwen3.6 defaults and its own repo list.

### Gemma 4 (`Tyr.Gemma4`)

`Gemma4Config` (`Tyr/Model/Gemma4/Config.lean`) uses a sliding/full attention schedule (`LayerType.slidingAttention | .fullAttention`), separate RoPE thetas and head dims for the two kinds, KV-shared layers, per-layer input projections, optional MoE, and final logit softcapping (`final_logit_softcapping`, default 30.0, applied via the model softcap helper). Presets: `Config.gemma4_E2B`, `gemma4_E4B`, `gemma4_26B_A4B`, `gemma4_31B`. Embeddings are scaled by `sqrt(hidden_size)` (`Gemma4/Model.lean`). The generate family is `generate` / `generateStream` / `generateFromEmbeds(Stream)` (+ per-layer-input variants) — there is no `generateUncached` reference loop. `Gemma4ForConditionalGeneration` (`Gemma4/Multimodal.lean`) adds the vision tower. Note there are currently no Gemma 4 tests in `tests/Tests/`.

### FFI-backed kernels

Native kernels behind the layer forwards:

- `Tensor.chunkGatedDeltaRule` / `Tensor.recurrentGatedDeltaRule` — gated delta rule, `Tyr/Core/Typed/GatedDelta.lean` → `cc/src/tyr_gated_delta.cpp`.
- `Tensor.gatedExperts` — routed gated experts of Gemma 4, Qwen3.5/3.6 and dense Laguna banks: grouped GEMMs over the pairs sorted by expert, `Tyr/Core/Typed/Experts.lean` → `cc/include/tyr_experts.h`.

### Model utils (`Tyr.Model`)

`Tyr/Lib/Module/Init.lean` holds `initWeight` (Kaiming-like `randn * sqrt(2 / fanIn)`, trainable) and `initBias`; `Tyr/Lib/Quantization/FP8.lean` holds FP8 blockwise dequantization `dequantizeFP8` / `dequantizeFP8Experts` (128×128 blocks, HF `weight_scale_inv` convention).

## Key APIs

### Generation (`Tyr/Lib/Inference/Generation.lean`, `Tyr.Model`)

| Symbol | Signature / meaning |
|---|---|
| `SamplingStrategy` | `.greedy` or `.multinomial (temperature := 1.0) (topK := none) (topP := 1.0)`; `topK = none` / `topP >= 1` disable those filters |
| `StreamCallback batch` | `UInt64 → Tensor { shape := #[batch], dtype := .Int64, device := device } → IO Unit`, invoked per decode step |
| `sampleFromLogits` | `Tensor { shape := #[batch, vocab], dtype := .Float32, device := device } → SamplingStrategy → IO (Tensor { shape := #[batch], dtype := .Int64, device := device })` |
| `sampleNextToken` | `(logits : Tensor { shape := #[batch, vocab], dtype := .Float32, device := device }) (temperature : Float) (topK : TopK) (hVocab : 0 < vocab) : IO (Indices #[batch, 1] vocab device)` |
| `tokenInSet` | `Tensor { shape := #[n], dtype := .Int64, device := device } → Array UInt64 → Tensor { shape := #[n], dtype := .Bool, device := device }` boolean membership mask |
| `applyFinishedEos` | `Tensor { shape := #[n], dtype := .Int64, device := device } → Tensor { shape := #[n], dtype := .Bool, device := device } → UInt64 → Tensor { shape := #[n], dtype := .Int64, device := device }` overwrite finished rows with EOS |

### Model utils (`Tyr/Lib/Module/Init.lean`, `Tyr/Lib/Quantization/FP8.lean`, `Tyr.Model`)

| Symbol | Signature |
|---|---|
| `initWeight` | `(shape : Shape) → (fanIn : UInt64) → (dtype : DType := .Float32) → (device : Device := .CPU) → IO (Tensor { shape := shape, dtype := dtype, device := device })` |
| `initBias` | `(shape : Shape) → (dtype : DType := .Float32) → (device : Device := .CPU) → IO (Tensor { shape := shape, dtype := dtype, device := device })` |
| `dequantizeFP8` | `Tensor ⟨#[out, in], weightDType, device⟩ → Tensor ⟨#[out/128, in/128], scaleDType, device⟩ → Tensor ⟨#[out, in], .Float32, device⟩` |
| `dequantizeFP8Experts` | `Tensor ⟨#[e, out, in], weightDType, device⟩ → Tensor ⟨#[e, out/128, in/128], scaleDType, device⟩ → Tensor ⟨#[e, out, in], .Float32, device⟩` |

The dequantization helpers retain independent input indices `weightDType` and
`scaleDType`. Both inputs are explicitly converted to Float32 for blockwise
dequantization; they need not share their stored dtype.

### Qwen3 (`Tyr.Qwen3`)

| Symbol | Signature |
|---|---|
| `Config` | `abbrev Config := qwen.QwenConfig`; preset `Config.qwen3_4B` |
| `Config.loadFromFile` / `Config.loadFromPretrainedDir` | `(pathOrDir : String) (defaults := Config.qwen3_4B) : IO Config`, with invariant validation |
| `Qwen3ForCausalLM.init` | `(cfg : Config) (tieWordEmbeddings := true) (device : Device := .CPU) : IO (Qwen3ForCausalLM (device := device) cfg)` |
| `forward` | `(m) (inputIds : Tensor { shape := #[batch, seq], dtype := .Int64, device := device }) (attnMask := none) : Tensor { shape := #[batch, seq, cfg.vocab_size], dtype := .Float32, device := device }` |
| `generateGreedy` | `(m) (inputIds) (maxNewTokens := 512) (eosTokenIds := #[]) : IO (Sigma (fun outSeq => Tensor { shape := #[batch, outSeq], dtype := .Int64, device := device }))`, KV-cached |
| `generateGreedyUncached` | same signature; full re-forward per step, used as the parity reference |
| `Qwen3ForCausalLM.load` | `(path : String) (cfg := Config.qwen3_4B) (log := {}) (device : Device := .CPU) : IO (Qwen3ForCausalLM (device := device) cfg)`; ties embeddings when `lm_head.weight` is absent |

`forwardEmbeds` instead accepts Float32 embeddings shaped
`#[batch, seq, cfg.hidden_size]`; both forwards accept an optional Bool mask.

### Qwen3.5 / Qwen3.6 (`Tyr.Qwen35`, `Tyr.Qwen35.Qwen36`)

```lean
variable {device : Device}

-- all in namespace Qwen35ForCausalLM; called as `model.generate cfg …`
def generate (cfg : Config) (m : Qwen35ForCausalLM (device := device) cfg) (inputIds : Tensor { shape := #[batch, seq], dtype := .Int64, device := device })
    (maxNewTokens : UInt64 := 256) (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt64 := #[]) : IO (Sigma (fun outSeq => Tensor { shape := #[batch, outSeq], dtype := .Int64, device := device }))
def generateStream      -- same, plus `(onStep : StreamCallback batch)` after `inputIds`
def generateFromEmbeds  -- same as `generate`, plus precomputed `inputsEmbeds`
def generateUncached    -- same as `generate`; full re-forward reference
def generateGreedy      -- same as `generate` minus the strategy argument

def Qwen35ForCausalLM.load (path : String) (cfg : Config := Config.qwen35_9B)
    (device : Device := Device.CPU) (log : Handlers := {}) : IO (Qwen35ForCausalLM (device := device) cfg)
def Qwen35ForCausalLM.loadFromPretrained
    (source : String) (defaults : Config := Config.qwen35_9B)
    (revision : String := "main") (cacheDir : String := Hub.defaultCacheDir)
    (device : Device := Device.CPU) : IO (Sigma (fun cfg => Qwen35ForCausalLM (device := device) cfg))
```

`loadFromPretrained` accepts a local directory or an HF repo id, downloads via `Tyr.IO.Hub`, parses `config.json` over the defaults, loads the weights from the model directory, and returns the config alongside the model as a `Sigma` (the config is only known at runtime). The covered repo ids are listed in `qwen35.hub.qwen35CollectionRepoIds` (`Qwen35/Pretrained.lean`). Qwen3.6 exposes the identical surface as `qwen36.Qwen36ForCausalLM` with `Config.qwen36_35B_A3B` defaults. The multimodal twins `Qwen35ForConditionalGeneration` / `Qwen36ForConditionalGeneration` have the same shape plus `getImageFeatures` / `getVideoFeatures`.

### Gemma 4 (`Tyr.Gemma4`)

Same pattern: `Gemma4ForCausalLM.generate` / `generateStream` / `generateFromEmbeds` with `(maxNewTokens := 256) (strategy := .greedy) (eosTokenIds := #[])`; `load (path) (cfg := Config.gemma4_E4B) (log := {}) (device := .CPU)`; `loadFromPretrained (source) (defaults := Config.gemma4_E4B) (revision) (cacheDir) (device := .CPU)`. Both loaders return models indexed by the requested device; `loadFromPretrained` also packages the runtime configuration existentially. Covered repos: `gemma4.hub.gemma4CollectionRepoIds`.

## Usage examples

### Pretrained Qwen3.5 text generation

Reconstructed example (from `Examples/Qwen35/RunHF.lean`, built as `lake exe Qwen35RunHF`):

```lean
import Tyr.IO.Hub
import Tyr.Model.Qwen35
import Tyr.Model.Qwen35.Tokenizer
import Examples.ModelRunner

open Tyr Tyr.Inference Tyr.Qwen35

def main : IO Unit := do
  -- Local dir or HF repo id; downloads tokenizer files on demand.
  let modelDir ← Hub.resolvePretrainedDir "Qwen/Qwen3.5-0.8B"
    { revision := "main", cacheDir := Hub.defaultCacheDir, includeTokenizer := true }
  let cfg ← Config.loadFromPretrainedDir modelDir Config.qwen35_9B
  let model ← Qwen35ForCausalLM.load modelDir cfg Device.CPU

  let tok ← Tyr.Qwen35.Tokenizer.loadTokenizer modelDir
  let encode (prompt : String) : IO (Array UInt64) :=
    pure ((Tyr.Qwen35.Tokenizer.encodeText tok (Tyr.Qwen35.Tokenizer.chatTemplate prompt)).map (·.toUInt64))
  -- Pads to a batch; shapes are existentially packed because seq is runtime data.
  let ⟨batch, ⟨seq, (inputIds, _promptLens)⟩⟩ ←
    Examples.ModelRunner.buildBatchInputWithEncoder (← Examples.ModelRunner.requirePadToken tok.padToken) #["What is Lean?"] encode

  let eos : Array UInt64 := match cfg.eos_token_id with | some id => #[id] | none => #[]
  let ⟨_outSeq, out⟩ ← model.generate cfg inputIds 32 .greedy eos
  -- streaming variant: model.generateStream cfg inputIds onStep 32 (.multinomial 0.7 40 0.9) eos
  IO.println s!"output shape: {out.runtimeShape}"
```

### Random-weight Qwen3: forward and cached/uncached parity

Reconstructed example (from `tests/Tests/TestQwen3Model.lean`):

```lean
import Tyr
import Tyr.Model.Qwen3

open Tyr Tyr.Qwen3

private def tinyCfg : Config := {
  vocab_size := 64, hidden_size := 32, intermediate_size := 64
  num_hidden_layers := 2, num_attention_heads := 4, num_key_value_heads := 2
  head_dim := 8, rope_theta := 10000.0, rms_norm_eps := 1e-6
  max_position_embeddings := 128
}

def main : IO Unit := do
  let model ← Qwen3ForCausalLM.init tinyCfg
  let ids := Tensor.reshape (Tensor.fromInt64Array #[3, 2, 1]) #[1, 3]
  let logits := model.forward ids                 -- Tensor { shape := #[1, 3, 64], dtype := .Float32, device := .CPU }
  let ⟨outSeq, _out⟩ ← model.generateGreedy ids 4 #[]
  IO.println s!"logits: {logits.runtimeShape}, generated {outSeq} tokens total"
```

This tiny-config pattern is how the test suites exercise the models without checkpoints; `tests/Tests/TestQwen35Model.lean` does the same for dense and MoE Qwen3.5 configs, including cached-vs-uncached parity.

### Flux text encoding with the Qwen embedder

From `Examples/Flux/FluxDemo.lean`:

```lean
let qwenCfg ← qwen3.Config.loadFromPretrainedDir qwenDir
let qwen ← loadQwenFluxEmbedder qwenDir qwenCfg maxSeqLen #[8, 17, 26]
-- tokens : Tensor { shape := #[1, maxSeqLen], dtype := .Int64, device := .CPU }; attnMask has the same shape
let txtEmb := qwen.encodeMasked qwenCfg maxSeqLen tokens attnMask
-- txtEmb : Tensor { shape := #[1, maxSeqLen, qwen.outputLayers.size.toUInt64 * qwenCfg.hidden_size], dtype := .Float32, device := .CPU }
```

## Caveats

- `config.json` keys that do not change inference, such as `attention_dropout`, `mtp_*` and `use_cache`, are not read.
- Qwen3 / Qwen2.5-Omni generation is greedy-only; `SamplingStrategy.multinomial` is honored by Qwen3.5/Qwen3.6 and Gemma 4 only.
- `Tyr.Qwen35.Media` / `Tyr.Gemma4` media loaders are Apple-only; there is no runtime capability check.

## Related guides

- [Getting started](../getting-started.md) — build, FFI setup, first model run
- [Tensors](../core/tensors.md) — `Tensor σ`, shapes, and the ops used in forwards
- [TensorStruct](../core/tensorstruct.md) — the parameter-tree class behind `deriving TensorStruct`
- [Modules](../modules.md) — `Linear`/`RMSNorm` and the `Module` classes these models build on
- [Serialization](../serialization.md) — SafeTensors loading and `Tyr.IO.Hub` downloads
- [Data and tokenizers](../data.md) — the `Tyr.Qwen35.Tokenizer` / `Tyr.Gemma4.Tokenizer` codecs
- [Generative models](generative.md) — Flux, which consumes `QwenFluxEmbedder`
- [Audio and speech models](audio-speech.md) — Qwen3-ASR/TTS, built on the same Qwen base
- [Examples and testing](../examples-and-testing.md) — the `*RunHF` executables and model test suites

Exhaustive symbol-level documentation for everything in this chapter is generated by doc-gen4 (see `docbuild/`); this guide covers the concepts and the main entry points only.
