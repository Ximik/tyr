# Data pipeline

## Purpose & when to use

This chapter covers everything between raw bytes on disk and token/mask tensors
ready for training or inference: a pure-Lean BPE tokenizer stack (training,
encode/decode, binary persistence), Hugging Face-compatible tokenizer codecs for
the Qwen and Gemma families, binary shard loaders for pretraining corpora with
distributed rank-aware iteration, parquet dataset access over an Arrow FFI,
chat conversations and tasks with loss masking for SFT, and LR scheduling math for multi-stage training. Reach for these
modules when you need to feed a model; training loops and model code live
elsewhere. The design is heavily modeled on Karpathy's nanochat.

## Architecture & main abstractions

### Namespaces and imports

The data layer lives under these namespaces:

- `Tyr.Tokenizer` — the BPE stack in `Tyr/Lib/Tokenizer/`.
  Umbrella import: `import Tyr.Lib.Tokenizer`.
- `Tyr.Data.Loader` (`Tyr/Lib/Data/Loader.lean`) and `Tyr.Data.Task`,
  `Tyr.Data.TaskClass` (`Tyr/Lib/Data/{Task,TaskClass}.lean`). Umbrella
  `import Tyr.Lib.Data` imports `Task`, `TaskClass`, `Tyr.IO.Download` and
  `Tyr.IO.HuggingFace`.
- `Tyr.Text.*` (`Tyr/Lib/Text/`) — Unicode NFC, UTF-8, Base64, and `Decimal`
  (correctly rounded Float conversion and the shortest Float text).
- `Tyr.Inference` and `Tyr.SileroVAD` — the streaming-ASR text utilities below.

Token tensors use `Tensor { shape := shape, dtype := .Int64, device := .CPU }`; training masks use `Tensor { shape := shape, dtype := .Float32, device := .CPU }` (see [core/tensors.md](core/tensors.md)).

### BPE tokenizer stack

The core type is `Tyr.Tokenizer.BPETokenizer` (`Tyr/Lib/Tokenizer/Types.lean`),
a byte-pair tokenizer in tiktoken's form: a rank for each mergeable byte string,
special tokens numbered after them, and the digit-run limit `maxDigits` of the
`WordSplit` pre-tokenizer, and the rank of each single byte, so that encoding
never meets a byte without a token. `BPETokenizer.ofRanks? ranks specials
maxDigits` builds one from ranks and rejects ranks that leave a byte out;
`BPETokenizer.ofMerges merges specials maxDigits` builds one from trained
merges.

`encode` (`Tyr/Lib/Tokenizer/Encode.lean`) is tiktoken's ordinary encoding:
pieces from `WordSplit`, each merged pairwise by lowest rank; text that spells
a special token is encoded as ordinary text. `decode?` / `decodeBytes?`
(`Tyr/Lib/Tokenizer/Decode.lean`) map ids back, invalid UTF-8 becoming U+FFFD.

Training (`Tyr/Lib/Tokenizer/Training.lean`) follows rustbpe: `PieceCounts.add`
counts the pieces of each text, `trainMerges counts numMerges` picks merges by
most occurrences (smallest pair on a tie), and `mergeableRanks` turns them into
ranks. `saveTiktoken` / `loadTiktoken` (`Tyr/Lib/Tokenizer/IO.lean`) persist
the mergeable ranks as a `.tiktoken` file; special tokens and the split are not
stored. `TokenBytes` (`Tyr/Lib/Tokenizer/TokenBytes.lean`) holds each token's
byte count for bits-per-byte evaluation, with `BpbSums` accumulating it.

### Hugging Face tokenizer codecs

Separate structures load HF tokenizers without round-tripping through
`BPETokenizer`; they share `MergeTable`, the merges read from
`model.merges` with their ranks, and its merge loop `MergeTable.apply`:

- `Tyr.Tokenizer.ByteLevelBPETokenizer` (`Tyr/Model/Qwen/Tokenizer.lean`) — byte-level
  BPE loaded from `tokenizer.json` or `vocab.json` + `merges.txt`
  (`loadTokenizer`, `Qwen3.lean`), plus chat templates and TTS text
  wrappers.
- `Tyr.Qwen35.Tokenizer` / `Tyr.Qwen35.Qwen36.Tokenizer` — `abbrev` aliases of the Qwen3
  codec with family-specific chat templates (`chatTemplateThinking`,
  `userPrefix`, `assistantGenerationSuffix`; `Tyr/Model/Qwen35/Tokenizer.lean`,
  `Qwen36.lean`).
- `Tyr.Gemma4.Tokenizer.GemmaTokenizer` (`Tyr/Model/Gemma4/Tokenizer.lean`) —
  SentencePiece-style BPE with `▁` whitespace marker and `<0x..>` byte
  fallback, loaded from `tokenizer.json` (`loadTokenizer`, `Gemma4.lean`).

### Binary shard loading

`Tyr.Data.Loader` (`Tyr/Lib/Data/Loader.lean`) streams fixed-shape windows out of
uint16 `.bin` shards in the fineweb/modded-nanogpt format (256 int32 header
words, magic `20240520`, version 1; `splitFinewebPayload`,
`DataLoader.lean`). The chain:

1. `resolveShardPaths spec kind` (`DataLoader.lean`) accepts a file,
   directory, or path prefix and returns sorted `.bin` paths (preferring
   `fineweb_train_*` / `fineweb_val_*`).
2. `DataShard.loadFromFile` (`DataLoader.lean`) reads a shard via the torch
   FFI, strips the header, slices the per-rank token range
   `[rank·⌊n/world⌋, ...)`, and builds a `BOSFinder`.
3. `DataShard.load` retains the actual partition length and returns
   `Σ n, DataShard n`, just like `loadFromFile`; it neither truncates large
   partitions nor tiles small ones.
4. `BOSFinder` packs document fragments in a deterministic order. A seeded
   shuffle changes document order while preserving token order inside each
   document, including the partition fragment before its first BOS. Sequences
   may span documents; BOS tokens remain in the stream, and attention masking
   across document boundaries remains the model's responsibility.
5. `DistributedDataGenerator` preserves incomplete file tails across batches.
   After every file has been consumed it advances the epoch and reshuffles;
   a fixed-shape batch can span that epoch boundary. Rank and world size
   are auto-detected via `Tyr.Lib.Distributed` in `DistributedDataGenerator.init`.

`Config.seed` controls document order (`shuffle := false` selects source
order). `numWorkers` and `bufferSize` are retained only for source compatibility:
this loader performs synchronous reads and has no worker pool or prefetch queue.
It loads one complete file before selecting the rank partition; it is not yet a
bounded-memory reader for arbitrarily large files. `BatchIterator` used directly
is a finite single-shard iterator and returns `none` for an incomplete final
batch; use the distributed generator to preserve tails across files.
Batch dimensions are arguments of each `next…` call, not iterator state, so a
batch's shape follows from the call. They and GPT's additional target token are
checked before fixed-width arithmetic, and invalid sizes report errors through `IO`.

`DistributedDataGenerator.cursor` records the file index, logical token
position, epoch, seed, BOS policy, rank/world size, paths and partition length.
`restoreCursor` reconstructs document order and rejects incompatible metadata;
the underlying shard contents must remain unchanged.

For parquet corpora, `DocumentStream` reads the `text` column in batches of
documents, rank `rank` of `world` taking every `world`-th row group, and can
resume after a `DocumentPosition`; `BestFit.rows` packs its tokenized documents
into BOS-aligned rows by best fit and returns the position to resume after.

Batch shapes remain indexed even when their dimensions come from runtime state.
`BatchIterator.next` returns an optional Int64 tensor with shape
`#[iter.batchSize, iter.seqLen]`. Updating the iterator's configuration changes
the dependent result type on the next call; no shape erasure is needed.

`SequentialBatchIterator (n b s : UInt64)` also carries dimensions in its type
and returns optional pairs of `Tensor { shape := #[b, s], dtype := .Int64, device := .CPU }`, shifted by one token.
It lives in `Examples.GPT.GPTDataLoader`, alongside `BatchIterator.nextGPT`
and the distributed GPT batching and scheduling helpers. These GPT helpers
retain both the input and target dimensions and their Int64 dtype.

### Parquet

`Tyr.Data.Parquet` (`Tyr/Core/FFI/Parquet.lean`) binds Apache Arrow
through `@[extern]` declarations implemented in `cc/src/tyr_parquet.cpp`: `getParquetMetadata`,
`readRowGroup`, `readParquetAsJson`, `readRowGroupAsJson`.

Datasets are fetched through a lock (see [Serialization](serialization.md), Locks and Fetching):

- `Tyr.Parquet.listFiles dir` lists the parquet files of a directory, sorted by name.
- `Tyr.Data.HubDataset.fetch root entry subset split` fetches and verifies the dataset an entry pins and returns the parquet files of one split.
- `Tyr.Data.HubDataset.prepared dir` returns the files a `manifest.json` in `dir` names, unverified.
- `Tyr.Data.HubDataset.rows files` reads their rows as `Lean.Json`.

### Tasks, conversations, and mixtures

`Tyr.Data.Task` (`Tyr/Lib/Data/Task.lean`) models chat data. A
`Conversation` is an optional system message, user/assistant `Exchange`s and
an optional last user message, so roles alternate by construction; an
assistant `Reply` is text or `Part`s (text, python tool call, tool output).
`render` gives token ids and a training mask: BOS, user messages between
their markers (a system message joined to the first), assistant replies
between theirs; only the assistant's tokens, tool calls included, and its end
marker are trained; the result is cut to `maxTokens` (2048 by default).
`renderForCompletion` renders a conversation without its last reply and adds
the assistant start marker. `packRow` fills a row with rendered conversations
by best fit and pads the rest, untrained.

`Tyr.Data.TaskClass` (`Tyr/Lib/Data/TaskClass.lean`) has `Dataset α`, `size`
examples read by `Fin size`, with `slice`, a seeded `shuffle`, `mixture`
(every example of every dataset, shuffled once) and `sequence`.

### Streaming text utilities

These serve streaming ASR, not training:

- `updateWithSignals` (`Tyr/Lib/Inference/StreamingConsensus.lean`) stabilizes
  streaming hypotheses into an append-only stable prefix plus a mutable tail,
  combining prefix agreement with the previous hypothesis, k-window history
  consensus, freeze and VAD-boundary signals.
- `SileroProvider` (`Tyr/Model/SileroVAD/VADProvider.lean`) wraps the Silero VAD
  model (`Tyr.Model.SileroVAD`), consuming 16 kHz audio in 512-sample chunks
  and emitting the `VADSignal`s (`speechActive`, `boundary`) that feed
  `updateWithSignals`.

## Key APIs

### Tokenizer core — `namespace Tyr.Tokenizer`

| API | Signature | Location |
| --- | --- | --- |
| `BPETokenizer.ofRanks?` | `(ranks : Array (ByteArray × UInt32)) (specials : Array String) (maxDigits : PosNat) : Except String BPETokenizer` | `Tyr/Lib/Tokenizer/Types.lean` |
| `BPETokenizer.ofMerges` | `(merges : Merges) (specials : Array String) (maxDigits : PosNat) : BPETokenizer` | `Tyr/Lib/Tokenizer/Types.lean` |
| `encode` | `(tok : BPETokenizer) (text : String) : Array UInt32` | `Tyr/Lib/Tokenizer/Encode.lean` |
| `decode?` / `decodeBytes?` | `(tok : BPETokenizer) (ids : Array UInt32) : Except String String` / `ByteArray` | `Tyr/Lib/Tokenizer/Decode.lean` |
| `PieceCounts.add` / `trainMerges` | piece counting, rustbpe merges | `Tyr/Lib/Tokenizer/Training.lean` |
| `mergeableRanks` | ranks of the merges | `Tyr/Lib/Tokenizer/Types.lean` |
| `saveTiktoken` / `loadTiktoken` | `(tok) (path) : IO Unit` / `(path) (specials) (maxDigits) : IO BPETokenizer` | `Tyr/Lib/Tokenizer/IO.lean` |
| `TokenBytes.ofTokenizer` / `BpbSums.add` / `.bpb` | per-token byte counts and bits-per-byte sums | `Tyr/Lib/Tokenizer/TokenBytes.lean` |

### HF codecs — `Tyr.Qwen.Tokenizer` / `qwen35` / `qwen36` / `gemma4`

| API | Signature | Location |
| --- | --- | --- |
| `Tyr.Tokenizer.ByteLevelBPETokenizer.load` | `(dir : String) : IO ByteLevelBPETokenizer` | `Tyr/Lib/Tokenizer/ByteLevelBPE.lean` |
| `Tyr.Tokenizer.ByteLevelBPETokenizer.encodeText` / `decodeText` | `(tok) (text : String) : Array UInt32` / `(tok) (ids) : String` | `Tyr/Lib/Tokenizer/ByteLevelBPE.lean` |
| `qwen3.chatTemplate` | `(prompt : String) : String` | `Tyr/Model/Qwen/Tokenizer.lean` |
| `qwen3.encodePrompt?` | `(tok) (prompt) (maxLen : Nat := 512) : Except String (Array UInt32 × Array UInt32)` (tokens + attention mask; fails when padding is needed and the tokenizer has no pad token) | `Tyr/Model/Qwen/Tokenizer.lean` |
| `qwen3.ttsAssistantText` | `String → String` | `Qwen3.lean` |
| `qwen35.chatTemplateThinking`, `userPrefix`, `assistantGenerationSuffix` | `String → String` / `String` | `Tyr/Model/Qwen35/Tokenizer.lean` |
| `gemma4.loadTokenizer` | `(dir : String) : IO GemmaTokenizer` | `Tyr/Model/Gemma4/Tokenizer.lean` |
| `gemma4.encodeText` / `decodeText` / `chatTemplate` / `chatTemplateThinking` | as Qwen3 | `Gemma4.lean` |

`qwen35` re-exports the qwen3 codec as `abbrev`s (`loadTokenizer`,
`encodeText`, ...); `qwen36` re-exports `qwen35`.

### Shard loading — `namespace Tyr.Data.Loader`

| API | Signature | Location |
| --- | --- | --- |
| `Config` | `{ dataPath, valPath, seqLen, bosToken, seed, shuffle }`; synchronous compatibility fields `numWorkers`, `bufferSize` | `Tyr/Lib/Data/Loader.lean` |
| `resolveShardPaths` | `(pathSpec : String) (kind : ShardKind) : IO (Array String)` | `Tyr/Lib/Data/Loader.lean` |
| `DataShard.loadFromFile` | `(path) (shardIdx numShards bosToken : UInt64) : IO (Σ n, DataShard n)` | `Tyr/Lib/Data/Loader.lean` |
| `DataShard.load` | Returns `IO (Σ n, DataShard n)` with the real partition length | `Tyr/Lib/Data/Loader.lean` |
| `DocumentStream.new` / `.next`, `BestFit.rows` | parquet documents per rank, resumable at a `DocumentPosition`; BOS-aligned best-fit rows | `Tyr/Lib/Data/Loader.lean` |
| `DistributedDataGenerator.cursor` / `.restoreCursor` | Versioned `StreamCursor` capture and validated restore | `Tyr/Lib/Data/Loader.lean` |
| `BatchIterator.new` / `.next` | `(shard) : BatchIterator` / `(iter) (batchSize seqLen : Nat) : IO (Option (Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := .CPU }) × BatchIterator)` | `Tyr/Lib/Data/Loader.lean` |
| `DistributedDataGenerator.init` | `(config : Config) : IO DistributedDataGenerator` | `Tyr/Lib/Data/Loader.lean` |
| `DistributedDataGenerator.nextBatch` | `(gen) (batchSize seqLen : Nat) : IO (Option (Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := .CPU }) × DistributedDataGenerator)` | `Tyr/Lib/Data/Loader.lean` |
| `BatchIterator.nextGPT` | `(iter) (batchSize seqLen : Nat) : IO (Option (Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := .CPU } × Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := .CPU }) × BatchIterator)` (input/target shift) | `Examples/GPT/GPTDataLoader.lean` |
| `DistributedDataGenerator.nextBatchGPT` | `(gen) (batchSize seqLen : Nat)`; GPT input/target batch | `Examples/GPT/GPTDataLoader.lean` |
| `SequentialLoader.fromFile` / `SequentialBatchIterator.new` / `.next` | fixed-dim Shakespeare-style loading, `Tensor { shape := #[b, s], dtype := .Int64, device := .CPU }` batches | `Examples/GPT/GPTDataLoader.lean` |

### Parquet and hub datasets — `Tyr.Parquet`, `Tyr.Data.HubDataset`

| API | Signature | Location |
| --- | --- | --- |
| `getParquetMetadata`, `readRowGroup`, `readParquetAsJson`, `readRowGroupAsJson` | `@[extern]` opaque IO functions | `Tyr/Core/FFI/Parquet.lean` |
| `Parquet.listFiles` | `(dir : System.FilePath) : IO (Array System.FilePath)` | `Tyr/IO/Parquet.lean` |
| `HubDataset.fetch` | `(root : System.FilePath) (entry : Fetch.Entry) (subset split : String) (token? := none) : IO (Array System.FilePath)` | `Tyr/Lib/Data/HubDataset.lean` |
| `HubDataset.prepared` | `(dir : System.FilePath) : IO (Array System.FilePath)` | `HubDataset.lean` |
| `HubDataset.rows` | `(files : Array System.FilePath) : IO (Array Lean.Json)` | `HubDataset.lean` |

### Tasks — `Tyr.Data.Task`, `Tyr.Data.TaskClass`

| API | Signature | Location |
| --- | --- | --- |
| `Conversation.single` / `.ofMessages?` | one exchange / `{"role", "content"}` messages, checked | `Tyr/Lib/Data/Task.lean` |
| `ChatTokens` | special-token ids for rendering | `Task.lean` |
| `render` | `(tok : ChatTokens) (encode : String → Array UInt32) (c : Conversation) (maxTokens := 2048) : Rendered` | `Task.lean` |
| `renderForCompletion` | `(tok) (encode) (c) (h : c.next = none) : Array UInt32` | `Task.lean` |
| `packRow` | `(capacity size : Nat) (pad : UInt32) (fetch : IO Rendered) (buffer : Array Rendered) : IO (PaddedRow × Array Rendered × Nat)` | `Task.lean` |
| `Dataset.slice` / `.shuffle` / `mixture` / `sequence` | views over `Dataset α` | `Tyr/Lib/Data/TaskClass.lean` |

### Streaming text — `Tyr.Inference`, `Tyr.SileroVAD`

| API | Signature | Location |
| --- | --- | --- |
| `updateWithSignals` | `(st : ConsensusState) (ids : Array UInt32) (speechActive := true) (boundary := false) (decode : Array UInt32 → String) : ConsensusState × TextDelta` | `Tyr/Lib/Inference/StreamingConsensus.lean` |
| `update` | signal-free wrapper | `StreamingConsensus.lean` |
| `initSileroProvider` | `(weightsPath : String) (threshold := 0.5) (minSilenceDurationMs := 100) (speechPadMs := 30) : IO SileroProvider` | `Tyr/Model/SileroVAD/VADProvider.lean` |
| `stepSileroProvider` | `(p) (pcm16k : Array Float) : IO (SileroProvider × VADSignal)` | `VADProvider.lean` |

## Usage examples

Train, persist, and use a BPE tokenizer — reconstructed example (from
`Examples/NanoChat/Tokenizer.lean`):

```lean
import Tyr.Lib.Tokenizer
open Tyr.Tokenizer

-- texts : Array String, specials : Array String, maxDigits : Tyr.PosNat
let counts := texts.foldl (fun c t => c.add t maxDigits) {}
let merges := trainMerges counts 32000
let tok := BPETokenizer.ofMerges merges specials maxDigits
saveTiktoken tok "tokenizer.tiktoken"

let tok ← loadTiktoken "tokenizer.tiktoken" specials maxDigits
let ids := encode tok "hello world"
let text ← IO.ofExcept (decode? tok ids)
```

Pretraining batches from fineweb shards — reconstructed example (from
`tests/Tests/TestDataLoader.lean`):

```lean
import Tyr.Lib.Data.Loader
open Tyr Tyr.Data.Loader

def nextTokenCount (gen : DistributedDataGenerator) : IO Nat := do
  let (batch?, _) ← gen.nextBatch 8 1024
  match batch? with
  | none => pure 0
  | some batch =>
    let indexed : Tensor { shape := #[8, 1024], dtype := .Int64, device := .CPU } := batch
    pure (← indexed.toUInt64Array).size
```

Create a generator with `DistributedDataGenerator.init cfg`.
With `import Examples.GPT.GPTDataLoader`, `gen.nextBatchGPT batchSize seqLen`
returns indexed input/target pairs separated by one token.


Fixed-dim Shakespeare batches — reconstructed example (from
`tests/Tests/TestDataLoader.lean`, definitions in
`Examples/GPT/GPTDataLoader.lean`):

```lean
import Examples.GPT.GPTDataLoader
open Tyr.Data.Loader

let ⟨n, loader⟩ ← SequentialLoader.fromFile "data/shakespeare_char/train.bin"
let iter : SequentialBatchIterator n 4 32 := SequentialBatchIterator.new loader 4 32
let (pair?, iter') := iter.next    -- pair? : Option (Tensor { shape := #[4, 32], dtype := .Int64, device := .CPU } × Tensor { shape := #[4, 32], dtype := .Int64, device := .CPU })
```

HF tokenizer for inference — reconstructed example (from
`Examples/Qwen35/RunHF.lean`):

```lean
import Tyr.Lib.Tokenizer

let tok ← Tyr.Qwen35.Tokenizer.loadTokenizer modelDir
let text := Tyr.Qwen35.Tokenizer.chatTemplate prompt    -- or chatTemplateThinking
let ids := (Tyr.Qwen35.Tokenizer.encodeText tok text).map (·.toUInt64)
let out := Tyr.Qwen35.Tokenizer.decodeText tok generatedIds
```

## Related guides

- [getting-started.md](getting-started.md) — install and first model
- [core/tensors.md](core/tensors.md) — indexed `Tensor` specifications used throughout
- [core/typed.md](core/typed.md) — dependent typing patterns behind fixed-dim batches
- [serialization.md](serialization.md) — checkpoints and weights (tokenizer save/load is separate, above)
- [distributed.md](distributed.md) — rank/world-size detection used by the loaders
- [models/llms.md](models/llms.md) — models consuming the Qwen/Gemma codecs
- [audio.md](audio.md) — ASR stack behind the streaming text utilities
- [examples-and-testing.md](examples-and-testing.md) — NanoChat/GPT examples and data tests

For exhaustive symbol-level documentation of these definitions, see the API reference generated by doc-gen4 (built from `docbuild/`).
