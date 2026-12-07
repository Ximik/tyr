import Tyr.Core.Torch
import Tyr.Core.Typed
import Tyr.Core.Typed.Neural
import Tyr.Lib.Distributed
import Lean.Data.Json.FromToJson
import Tyr.Core.FFI.Parquet

/-!
# Tyr.Lib.Data.Loader

`Tyr.Lib.Data.Loader` implements Tyr's low-level token/shard loading pipeline.
It handles shard discovery, BOS-aware batching, and distributed rank-aware iteration
for language-model style training corpora.

## Major Components

- Loader configuration (`Config`) and shard-kind routing.
- Path resolution helpers for file, directory, and prefix-based shard specs.
- BOS-aware batch extraction (`BOSFinder`) for document boundary handling.
- Iteration and sharding utilities for distributed training setups.
- Documents from parquet files, split and resumed per rank (`DocumentStream`),
  packed into BOS-aligned rows by best fit (`BestFit`).

## Scope

This module focuses on data movement and batch construction mechanics.
Higher-level training/evaluation orchestration belongs in pipeline/task modules.
-/

namespace Tyr.Data.Loader

open Tyr

variable {device : Device}

/-! ## Configuration -/

structure Config where
  dataPath : String := "data"
  valPath : Option String := none
  seqLen : Nat := 2048
  bosToken : UInt64 := 50256
  /-- Compatibility field only: this loader performs synchronous reads. -/
  numWorkers : Nat := 0
  /-- Compatibility field only: this loader does not prefetch shards. -/
  bufferSize : Nat := 0
  seed : UInt64 := 42
  /-- Shuffle documents within each rank-local file partition each epoch. -/
  shuffle : Bool := true
  deriving Repr

/-- Validate the batch token count before it reaches native code.
    `extra` is used for the additional GPT target token in each row. -/
def batchTokenCount (batchSize seqLen : Nat) (extra : Nat := 0) :
    IO { count : Nat // count = batchSize * (seqLen + extra) } := do
  if batchSize == 0 || seqLen == 0 then
    throw <| IO.userError "Batch size and sequence length must be positive"
  let count := batchSize * (seqLen + extra)
  if count > 9223372036854775807 then
    throw <| IO.userError "Batch token count exceeds the native signed 64-bit range"
  return ⟨count, rfl⟩

/-! ## Path Resolution -/

inductive ShardKind where
  | train
  | val

private def shardPrefix : ShardKind → String
  | .train => "fineweb_train_"
  | .val => "fineweb_val_"

private def sortPaths (paths : Array String) : Array String :=
  paths.qsort (· < ·)

private def listShardFilesInDir (dir : System.FilePath) (kind : ShardKind)
    : IO (Array String) := do
  let entries ← dir.readDir
  let mut preferred : Array String := #[]
  let mut anyBin : Array String := #[]
  for e in entries do
    if e.fileName.endsWith ".bin" then
      let path := e.path.toString
      anyBin := anyBin.push path
      if e.fileName.startsWith (shardPrefix kind) then
        preferred := preferred.push path
  let chosen := if preferred.isEmpty then anyBin else preferred
  return sortPaths chosen

/--
Resolve a shard path specification into concrete `.bin` files.

Supports:
1. Exact file path.
2. Directory path (prefers `fineweb_train_*.bin` / `fineweb_val_*.bin`).
3. Prefix path whose parent exists (e.g. `data/fineweb_val` -> `data/fineweb_val_*.bin`).
-/
def resolveShardPaths (pathSpec : String) (kind : ShardKind) : IO (Array String) := do
  let p : System.FilePath := ⟨pathSpec⟩
  if ← p.pathExists then
    if ← p.isDir then
      let files ← listShardFilesInDir p kind
      if files.isEmpty then
        throw <| IO.userError s!"No .bin files found under directory: {pathSpec}"
      return files
    else
      return #[pathSpec]

  let cwd : System.FilePath := ⟨"."⟩
  let parent := p.parent.getD cwd
  let stem := p.fileName.getD pathSpec
  if (← parent.pathExists) && (← parent.isDir) then
    let entries ← parent.readDir
    let mut prefixed : Array String := #[]
    for e in entries do
      if e.fileName.startsWith stem && e.fileName.endsWith ".bin" then
        prefixed := prefixed.push e.path.toString
    let files := sortPaths prefixed
    if !files.isEmpty then
      return files

  throw <| IO.userError s!"Could not resolve shard path: {pathSpec}"

/-! ## BOS Finder -/

/-- A source document placed in a reordered stream of `n` tokens. -/
structure OrderedDoc (n : Nat) where
  start : Nat
  length : Nat
  inSource : start + length ≤ n
  /-- Exclusive end of the document in the reordered stream. -/
  streamEnd : Nat
  deriving Repr

/-- Document boundaries over a stream of `n` tokens. -/
structure BOSFinder (n : Nat) where
  private mk ::
  bosToken : UInt64
  bosPositions : Array (Fin n)
  currentPos : Fin (n + 1)
  /-- Documents in stream order; empty means source order. -/
  orderedDocs : Array (OrderedDoc n) := #[]
  deriving Repr

def BOSFinder.init {n : Nat} (tokens : Tensor { shape := #[n], dtype := .Int64, device := device }) (bosToken : UInt64)
    : IO (BOSFinder n) := do
  let ⟨_, positionsTensor⟩ ← Tensor.findTokenPositions tokens bosToken.toInt64
  let positions ← IO.ofExcept (positionsTensor.toFinArray? n)
  -- Preserve a prefix before the first BOS as a document fragment. Rank
  -- partitions may begin inside a document; no tokens are discarded.
  let positions :=
    if positions[0]?.map (·.val) == some 0 then positions
    else if h : 0 < n then #[⟨0, h⟩] ++ positions else positions
  return {
    bosToken := bosToken
    bosPositions := positions
    currentPos := 0
  }

/-- Consume up to `count` real tokens in document order. Documents are packed
    across batch boundaries, never padded or repeated inside a shard.
    The result holds exactly `min count (remaining)` Int64 tokens. -/
def BOSFinder.take {n : Nat} (finder : BOSFinder n) (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    (count : Nat)
    : IO (Tensor { shape := #[min count (n - finder.currentPos.val)], dtype := .Int64, device := device } × BOSFinder n) := do
  have hPos := finder.currentPos.isLt
  let count := min count (n - finder.currentPos.val)
  if h : count = 0 then
    return (tokens.slice 0 0 0 |>.reshape #[count] (by simp [h]), finder)
  let endPos : Fin (n + 1) := ⟨finder.currentPos.val + count, by omega⟩
  if finder.orderedDocs.isEmpty then
    return (tokens.slice 0 finder.currentPos.val count,
      { finder with currentPos := endPos })
  -- Binary search avoids rescanning every earlier document for each batch.
  let mut lo := 0
  -- The stream start of document `lo`.
  let mut loStart := 0
  let mut hi := finder.orderedDocs.size
  while h : lo < hi ∧ hi ≤ finder.orderedDocs.size do
    let mid := (lo + hi) / 2
    if finder.orderedDocs[mid].streamEnd <= finder.currentPos.val then
      lo := mid + 1
      loStart := finder.orderedDocs[mid].streamEnd
    else hi := mid
  let mut doc := lo
  let mut docStart := loStart
  let mut pos := finder.currentPos.val
  let mut chunks : Array (Sigma fun shape => Tensor { shape := shape, dtype := .Int64, device := device }) := #[]
  while pos < endPos.val do
    let some { start, length := docLen, .. } := finder.orderedDocs[doc]? | break
    let offset := min (pos - docStart) docLen
    let len := min (endPos.val - pos) (docLen - offset)
    chunks := chunks.push (Tensor.packShape (tokens.slice 0 (start + offset) len))
    pos := pos + len
    docStart := docStart + docLen
    doc := doc + 1
  -- Concatenating the document slices yields exactly `count` tokens.
  let chunk ← match Tensor.catMany? chunks 0 #[count] with
    | .ok tensor => pure tensor
    | .error message => throw <| IO.userError s!"BOS document batch: {message}"
  return (chunk, { finder with currentPos := endPos })

def BOSFinder.getBatch {n : Nat} (finder : BOSFinder n) (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    (batchSize seqLen : Nat)
    : IO (Option (Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := device }) × BOSFinder n) := do
  let ⟨requiredLen, hRequired⟩ ← batchTokenCount batchSize seqLen
  if hFits : requiredLen ≤ n - finder.currentPos.val then
    let (batch, finder) ← finder.take tokens requiredLen
    return (some (batch.reshape #[batchSize, seqLen] (by rw [Nat.min_eq_left hFits, hRequired]; simp)), finder)
  else
    return (none, finder)

def BOSFinder.reset {n : Nat} (finder : BOSFinder n) : BOSFinder n :=
  { finder with currentPos := 0 }

/-! ## Randomization Utilities -/

private def lcgNext (state : UInt64) : UInt64 :=
  state * 6364136223846793005 + 1442695040888963407

private def fisherYatesShuffle {α : Type} {k : Nat} (arr : Vector α k) (seed : UInt64) : Vector α k := Id.run do
  let mut result := arr
  let mut state := seed
  for h : i in [:(k - 1)] do
    state := lcgNext state
    have hi : i < k - 1 := h.upper
    have hj := Nat.mod_lt state.toNat (show k - i > 0 by omega)
    result := result.swap i (i + state.toNat % (k - i)) (by omega) (by omega)
  return result

def BOSFinder.shuffle {n : Nat} (finder : BOSFinder n) (seed : UInt64) : BOSFinder n :=
  Id.run do
    let order := fisherYatesShuffle (Vector.ofFn (n := finder.bosPositions.size) id) seed
    let mut docs : Array (OrderedDoc n) := #[]
    let mut total := 0
    for idx in order do
      let start := finder.bosPositions[idx]
      let stop : Fin (n + 1) := match finder.bosPositions[idx.val + 1]? with
        | some next => next.castSucc
        | none => Fin.last n
      let docLen := stop.val - start.val
      total := total + docLen
      docs := docs.push { start := start.val, length := docLen, streamEnd := total,
                          inSource := by have := start.isLt; have := stop.isLt; omega }
    return { finder with currentPos := 0, orderedDocs := docs }

/-! ## Data Shard -/

def defaultShardSize : Nat := 1000000

structure DataShard (n : Nat := defaultShardSize) where
  tokens : Tensor { shape := #[n], dtype := .Int64, device := .CPU }
  bosFinder : BOSFinder n
  shardIdx : Nat
  numShards : Nat
  deriving Repr

/-- fineweb/modded-nanogpt binary format: 256 int32 header words. -/
def finewebHeaderI32Words : Nat := 256

/-- Header size in uint16 words (= 1024 bytes = 512 uint16 entries). -/
def finewebHeaderU16Words : Nat := finewebHeaderI32Words * 2

/-- Magic/version used by modded-nanogpt fineweb shards. -/
def finewebMagic : UInt64 := 20240520
def finewebVersion : UInt64 := 1

/-- Decode one little-endian u32 value from two u16 words. -/
private def decodeLEU32FromU16Words (lo hi : UInt64) : UInt64 :=
  (lo &&& (0xFFFF : UInt64)) ||| ((hi &&& (0xFFFF : UInt64)) <<< 16)

structure FinewebHeader where
  magic : UInt64
  version : UInt64
  tokenCount : Nat
  deriving Repr

/-- Parse the leading modded-nanogpt header values (magic, version, tokenCount). -/
def parseFinewebHeader? {n : Nat} (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    : IO (Option FinewebHeader) := do
  let ⟨h6⟩ ← if h : 6 ≤ n then pure (PLift.up h) else return none

  let hdr6 : Tensor { shape := #[6], dtype := .Int64, device := device } := tokens.slice 0 0 6
  let vals := hdr6.toUInt64Array
  let ⟨hVals⟩ ← if h : 6 ≤ vals.size then pure (PLift.up h) else return none

  let magic := decodeLEU32FromU16Words vals[0] vals[1]
  let version := decodeLEU32FromU16Words vals[2] vals[3]
  let tokenCount := (decodeLEU32FromU16Words vals[4] vals[5]).toNat
  return some { magic, version, tokenCount }

/-- Split a tensor loaded from .bin into payload tokens, parsing fineweb header when present. -/
def splitFinewebPayload {n : Nat} (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    : IO (Σ m, Tensor { shape := #[m], dtype := .Int64, device := device }) := do
  let ⟨hHeader⟩ ← if h : finewebHeaderU16Words ≤ n then pure (PLift.up h) else return ⟨n, tokens⟩

  let some header ← parseFinewebHeader? tokens
    | return ⟨n, tokens⟩

  if header.magic != finewebMagic then
    return ⟨n, tokens⟩

  if header.version != finewebVersion then
    throw <| IO.userError s!"Unsupported fineweb shard version {header.version} in header (expected {finewebVersion})"

  let payloadWords := n - finewebHeaderU16Words
  -- In practice some shard sets keep a nominal/global tokenCount in the header
  -- while each file stores only a local payload. Treat tokenCount as advisory
  -- and clamp to available payload to avoid noisy false-positive warnings.
  let payloadCount :=
    if header.tokenCount == 0 then
      payloadWords
    else
      min header.tokenCount payloadWords

  let payload := tokens.slice 0 finewebHeaderU16Words payloadCount
    (_bounds := by simp only [payloadCount, payloadWords]; split <;> simp <;> omega)
  return ⟨payloadCount, payload⟩

def DataShard.loadFromFile (path : String) (shardIdx numShards : Nat)
    (bosToken : UInt64) : IO (Σ n, DataShard n) := do
  let ⟨hIdx⟩ ← if h : shardIdx < numShards then pure (PLift.up h) else
    throw <| IO.userError "Invalid data-loader rank/world size"
  let rawTokensCount ← Data.binFileTokenCount path
  let allTokens ← Tensor.loadU16Bin rawTokensCount path
  let ⟨totalTokens, allTokens⟩ ← splitFinewebPayload allTokens
  let tokensPerShard := totalTokens / numShards
  let startToken := tokensPerShard * shardIdx
  let endToken := if shardIdx == numShards - 1 then totalTokens else startToken + tokensPerShard
  let shardSize := endToken - startToken
  have hFit : startToken + shardSize ≤ totalTokens := by
    have hNext : totalTokens / numShards * (shardIdx + 1) ≤ totalTokens :=
      Nat.le_trans (Nat.mul_le_mul_left _ hIdx) (Nat.div_mul_le_self totalTokens numShards)
    rw [Nat.mul_succ] at hNext
    simp only [shardSize, endToken, startToken, tokensPerShard]
    generalize totalTokens / numShards * shardIdx = s at *
    generalize totalTokens / numShards = q at *
    split <;> omega
  let shardTokens := allTokens.slice 0 startToken shardSize
  let bosFinder ← BOSFinder.init shardTokens bosToken
  return ⟨shardSize, { tokens := shardTokens, bosFinder, shardIdx, numShards }⟩

def DataShard.load (path : String) (shardIdx numShards : Nat)
    (bosToken : UInt64) : IO (Σ n, DataShard n) := do
  let fileExists ← System.FilePath.pathExists path
  if fileExists then
    DataShard.loadFromFile path shardIdx numShards bosToken
  else
    throw <| IO.userError s!"Data shard not found: {path}"

/-! ## Batch Iterator -/

structure BatchIterator where
  numTokens : Nat
  shard : DataShard numTokens
  batchCount : Nat
  epoch : Nat
  shuffleSeed : Option UInt64 := none
  deriving Repr

def BatchIterator.new {n : Nat} (shard : DataShard n)
    (shuffleSeed : Option UInt64 := none) (epoch : Nat := 0) : BatchIterator :=
  let finder := match shuffleSeed with
    | none => shard.bosFinder.reset
    | some seed => shard.bosFinder.shuffle (lcgNext (seed + epoch.toUInt64))
  { numTokens := n, shard := { shard with bosFinder := finder },
    batchCount := 0, epoch, shuffleSeed }

def BatchIterator.next (iter : BatchIterator) (batchSize seqLen : Nat)
    : IO (Option (Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := .CPU }) × BatchIterator) := do
  let (maybeBatch, newBosFinder) ← iter.shard.bosFinder.getBatch
    iter.shard.tokens batchSize seqLen
  match maybeBatch with
  | none =>
    let newIter := BatchIterator.new { iter.shard with bosFinder := newBosFinder }
      iter.shuffleSeed (iter.epoch + 1)
    return (none, newIter)
  | some batch =>
    let newShard := { iter.shard with bosFinder := newBosFinder }
    let newIter := { iter with shard := newShard, batchCount := iter.batchCount + 1 }
    return (some batch, newIter)

/-! ## Distributed Data Generator -/

structure DistributedDataGenerator where
  private mk ::
  iterator : BatchIterator
  config : Config
  globalStep : Nat
  rank : Nat
  worldSize : Nat
  trainPaths : Array String
  trainPaths_size_pos : 0 < trainPaths.size
  trainPathIdx : Nat
  deriving Repr

/-- Stream identity and logical offset needed to reproduce document order. -/
structure StreamCursor where
  version : UInt64 := 1
  seed : UInt64
  shuffle : Bool
  bosToken : UInt64
  rank : Nat
  worldSize : Nat
  trainPaths : Array String
  trainPathIdx : Nat
  shardLength : Nat
  position : Nat
  epoch : Nat
  globalStep : Nat
  batchCount : Nat
  deriving Repr, Lean.ToJson, Lean.FromJson

private def streamSeed (config : Config) (rank : Nat) (pathIdx : Nat) : Option UInt64 :=
  if config.shuffle then some (lcgNext (config.seed + rank.toUInt64) + pathIdx.toUInt64) else none

/-- Explicit rank entry point, also usable without initializing a process group. -/
def DistributedDataGenerator.initForRank (config : Config) (rank worldSize : Nat)
    : IO DistributedDataGenerator := do
  let trainPaths ← resolveShardPaths config.dataPath .train
  let ⟨trainPaths_size_pos⟩ ← if h : 0 < trainPaths.size then pure (PLift.up h) else
    throw <| IO.userError s!"Could not resolve shard path: {config.dataPath}"
  let trainPathIdx := 0
  let ⟨_, shard⟩ ← DataShard.load trainPaths[trainPathIdx] rank worldSize config.bosToken
  let iterator := BatchIterator.new shard (streamSeed config rank trainPathIdx)
  return { iterator, config, globalStep := 0, rank, worldSize, trainPaths, trainPaths_size_pos,
           trainPathIdx }

/-- Initialize a synchronous loader using the active distributed rank. -/
def DistributedDataGenerator.init (config : Config) : IO DistributedDataGenerator := do
  let isDistributed ← Distributed.isInitialized
  let (rank, worldSize) ← if isDistributed then Distributed.getRankAndWorldSize else pure (0, 1)
  initForRank config rank worldSize

def DistributedDataGenerator.cursor (gen : DistributedDataGenerator) : StreamCursor := {
  seed := gen.config.seed, shuffle := gen.config.shuffle, bosToken := gen.config.bosToken
  rank := gen.rank, worldSize := gen.worldSize, trainPaths := gen.trainPaths
  trainPathIdx := gen.trainPathIdx, shardLength := gen.iterator.numTokens
  position := gen.iterator.shard.bosFinder.currentPos.val, epoch := gen.iterator.epoch
  globalStep := gen.globalStep, batchCount := gen.iterator.batchCount }

/-- Restore only an identical stream configuration. The ordered document
    mapping is reconstructed from seed, epoch, rank and file index. -/
def DistributedDataGenerator.restoreCursor (gen : DistributedDataGenerator) (cursor : StreamCursor)
    : IO DistributedDataGenerator := do
  if cursor.version != 1 || cursor.seed != gen.config.seed || cursor.shuffle != gen.config.shuffle ||
      cursor.bosToken != gen.config.bosToken || cursor.rank != gen.rank ||
      cursor.worldSize != gen.worldSize || cursor.trainPaths != gen.trainPaths then
    throw <| IO.userError "Data cursor stream mismatch (version, seed, rank, world size, BOS policy or files)"
  let ⟨hIdx⟩ ← if h : cursor.trainPathIdx < gen.trainPaths.size then pure (PLift.up h) else
    throw <| IO.userError "Data cursor shard index out of bounds"
  let ⟨n, shard⟩ ← DataShard.load gen.trainPaths[cursor.trainPathIdx] gen.rank gen.worldSize gen.config.bosToken
  let ⟨hPosition⟩ ← if h : n = cursor.shardLength ∧ cursor.position ≤ n then pure (PLift.up h) else
    throw <| IO.userError "Data cursor shard length or position mismatch"
  let iterator := BatchIterator.new shard
    (streamSeed gen.config gen.rank cursor.trainPathIdx) cursor.epoch
  let finder := { iterator.shard.bosFinder with currentPos := ⟨cursor.position, show cursor.position < n + 1 by omega⟩ }
  let iterator := { iterator with
    shard := { iterator.shard with bosFinder := finder }
    batchCount := cursor.batchCount }
  return { gen with iterator, trainPathIdx := cursor.trainPathIdx, globalStep := cursor.globalStep }

/-- Read a continuous training stream, preserving incomplete document/file
    tails across batches. Crossing the final file starts a new seeded epoch;
    it does not pad individual files to an artificial working-shard size.
    The result holds exactly `count` Int64 tokens. -/
def DistributedDataGenerator.nextTokens (gen : DistributedDataGenerator) (count : Nat)
    : IO (Tensor { shape := #[count], dtype := .Int64, device := .CPU } × DistributedDataGenerator) := do
  if count == 0 then throw <| IO.userError "Batch token count must be positive"
  let mut gen := gen
  let mut remaining := count
  let mut chunks : Array (Sigma fun shape => Tensor { shape := shape, dtype := .Int64, device := .CPU }) := #[]
  let mut emptyFiles := 0
  while remaining > 0 do
    let iter := gen.iterator
    let available := iter.numTokens - iter.shard.bosFinder.currentPos
    let len := min remaining available
    if len > 0 then
      let (chunk, finder) ← iter.shard.bosFinder.take iter.shard.tokens len
      chunks := chunks.push (Tensor.packShape chunk)
      gen := { gen with iterator := { iter with shard := { iter.shard with bosFinder := finder } } }
      remaining := remaining - len
      emptyFiles := 0
    if remaining == 0 then break
    if available == 0 then emptyFiles := emptyFiles + 1
    if emptyFiles > gen.trainPaths.size then
      throw <| IO.userError "Training corpus has no tokens for this rank"
    let nextIdx := (gen.trainPathIdx + 1) % gen.trainPaths.size
    let nextPath := gen.trainPaths[nextIdx]'(Nat.mod_lt _ gen.trainPaths_size_pos)
    let epoch := gen.iterator.epoch + (if nextIdx == 0 then 1 else 0)
    let ⟨_, shard⟩ ← DataShard.load nextPath gen.rank gen.worldSize gen.config.bosToken
    let iterator := BatchIterator.new shard
      (streamSeed gen.config gen.rank nextIdx) epoch
    gen := { gen with iterator, trainPathIdx := nextIdx }
  gen := { gen with
    globalStep := gen.globalStep + 1
    iterator := { gen.iterator with batchCount := gen.iterator.batchCount + 1 } }
  -- The chunks consumed exactly `count` tokens in total.
  let tokens ← match Tensor.catMany? chunks 0 #[count] with
    | .ok tensor => pure tensor
    | .error message => throw <| IO.userError s!"Training stream batch: {message}"
  return (tokens, gen)

def DistributedDataGenerator.nextBatch (gen : DistributedDataGenerator) (batchSize seqLen : Nat)
    : IO (Option (Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := .CPU }) ×
          DistributedDataGenerator) := do
  let ⟨count, hCount⟩ ← batchTokenCount batchSize seqLen
  let (tokens, gen') ← gen.nextTokens count
  return (some (tokens.reshape #[batchSize, seqLen] (by simp [hCount])), gen')

/-! ## Parquet documents

The `text` column of a list of parquet files, in batches of `chunk` documents.
Rank `rank` of `world` reads row groups `rank, rank + world, …` of each file in
turn, then starts again with the next epoch (the first is 1). A stream can
resume after a position: it continues with that rank's first row group after
the position's row group, in the same file. -/

/-- Where a batch of documents came from. -/
structure DocumentPosition where
  file : Nat
  rowGroup : Nat
  epoch : Nat
  deriving Repr, BEq, Lean.ToJson, Lean.FromJson

structure DocumentStream where
  files : Array String
  rank : Nat
  world : PosNat
  chunk : PosNat
  private file : Nat
  /-- The next row group to read in `file`; `none` before the file is opened. -/
  private rowGroup : Option Nat
  private epoch : Nat
  private firstPass : Bool
  private resumeAfter : Option DocumentPosition
  private pending : Array (Array String × DocumentPosition)

/-- A stream over `files` from the start, or after `resumeAfter`. -/
def DocumentStream.new (files : Array String) (rank : Nat) (world chunk : PosNat)
    (resumeAfter : Option DocumentPosition := none) : DocumentStream :=
  { files, rank, world, chunk
    file := resumeAfter.map (·.file) |>.getD 0
    rowGroup := none
    epoch := resumeAfter.map (·.epoch) |>.getD 1
    firstPass := true
    resumeAfter
    pending := #[] }

/-- The next batch of documents read from `s.file` on, after `emptyPasses`
    passes over all files found none. -/
private partial def DocumentStream.read (s : DocumentStream) (emptyPasses : Nat) :
    IO (Array String × DocumentPosition × DocumentStream) := do
  let mut s := s
  let mut emptyPasses := emptyPasses
  if s.file ≥ s.files.size then
    if emptyPasses > 0 then
      throw <| IO.userError s!"rank {s.rank} of {s.world.val} has no row group with documents"
    emptyPasses := emptyPasses + 1
    s := { s with file := 0, rowGroup := none, firstPass := false, epoch := s.epoch + 1 }
  let some path := s.files[s.file]? | throw <| IO.userError "no parquet files"
  let numRowGroups := (← Data.Parquet.getParquetMetadata path).numRowGroups
  let start ← match s.rowGroup, s.resumeAfter with
    | some r, _ => pure r
    | none, some r =>
      if s.firstPass && r.file == s.file then
        s := { s with resumeAfter := none }
        pure ((r.rowGroup / s.world.val + 1) * s.world.val + s.rank)
      else pure s.rank
    | none, none => pure s.rank
  if start ≥ numRowGroups then
    return ← DocumentStream.read { s with file := s.file + 1, rowGroup := none } emptyPasses
  let docs := (← Data.Parquet.readRowGroup path start "text").documents
  let pos : DocumentPosition := { file := s.file, rowGroup := start, epoch := s.epoch }
  let chunks := (Array.range ((docs.size + s.chunk.val - 1) / s.chunk.val)).map fun k =>
    (docs.extract (k * s.chunk.val) ((k + 1) * s.chunk.val), pos)
  s := { s with rowGroup := some (start + s.world.val), pending := chunks }
  if h : 0 < s.pending.size then
    let (docs, pos) := s.pending[0]
    return (docs, pos, { s with pending := s.pending.extract 1 s.pending.size })
  DocumentStream.read s emptyPasses

/-- The next batch of documents. Throws if no file has a row group for this rank. -/
def DocumentStream.next (s : DocumentStream) :
    IO (Array String × DocumentPosition × DocumentStream) := do
  if h : 0 < s.pending.size then
    let (docs, pos) := s.pending[0]
    return (docs, pos, { s with pending := s.pending.extract 1 s.pending.size })
  s.read 0

/-! ## Best-fit rows

Rows of `T + 1` tokens built from tokenized documents, each starting with
BOS: a buffer is kept at `bufferSize` documents or more; each row takes the
longest buffered document that still fits (the first on a tie) until none
fits, then the first shortest document, cut to fill the row. -/

structure BestFit where
  stream : DocumentStream
  encode : String → Array UInt32
  bos : UInt32
  bufferSize : PosNat
  private buffer : Array (Array UInt32) := #[]
  /-- The position of the last batch of documents read. -/
  position : DocumentPosition := { file := 0, rowGroup := 0, epoch := 1 }

private partial def BestFit.refill (b : BestFit) :
    IO { b : BestFit // b.bufferSize.val ≤ b.buffer.size } := do
  if h : b.bufferSize.val ≤ b.buffer.size then return ⟨b, h⟩
  let (docs, pos, stream) ← b.stream.next
  BestFit.refill { b with stream, position := pos,
                          buffer := b.buffer ++ docs.map fun d => #[b.bos] ++ b.encode d }

/-- One row of `capacity` tokens. -/
def BestFit.row (b : BestFit) (capacity : Nat) : IO (Array UInt32 × BestFit) := do
  let mut b := b
  let mut row : Array UInt32 := Array.mkEmpty capacity
  while row.size < capacity do
    let ⟨cur, hFull⟩ ← b.refill
    have hNonempty : 0 < cur.buffer.size := Nat.lt_of_lt_of_le cur.bufferSize.property hFull
    let remaining := capacity - row.size
    let mut best : Option (Fin cur.buffer.size) := none
    let mut bestLen := 0
    let mut shortest : Fin cur.buffer.size := ⟨0, hNonempty⟩
    for h : i in [:cur.buffer.size] do
      let len := cur.buffer[i].size
      if len ≤ remaining && len > bestLen then
        best := some ⟨i, h.upper⟩
        bestLen := len
      if len < cur.buffer[shortest].size then shortest := ⟨i, h.upper⟩
    let i := best.getD shortest
    row := row ++ cur.buffer[i].extract 0 remaining
    b := { cur with buffer := cur.buffer.eraseIdx i }
  pure (row, b)

/-- `rows` rows of `capacity` tokens and the position to resume after. -/
def BestFit.rows (b : BestFit) (rows capacity : Nat) :
    IO (Array (Array UInt32) × DocumentPosition × BestFit) := do
  let mut b := b
  let mut out := #[]
  for _ in [:rows] do
    let (row, b') ← b.row capacity
    out := out.push row
    b := b'
  pure (out, b.position, b)

end Tyr.Data.Loader
