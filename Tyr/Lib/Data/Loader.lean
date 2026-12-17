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

private def sortPaths (paths : Array System.FilePath) : Array System.FilePath :=
  paths.qsort (·.toString < ·.toString)

private def listShardFilesInDir (dir : System.FilePath) (kind : ShardKind)
    : IO (Array System.FilePath) := do
  let entries ← dir.readDir
  let mut preferred : Array System.FilePath := #[]
  let mut anyBin : Array System.FilePath := #[]
  for e in entries do
    if e.fileName.endsWith ".bin" then
      let path := e.path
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
def resolveShardPaths (pathSpec : System.FilePath) (kind : ShardKind) : IO (Array System.FilePath) := do
  let p := pathSpec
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
  let stem := p.fileName.getD pathSpec.toString
  if (← parent.pathExists) && (← parent.isDir) then
    let entries ← parent.readDir
    let mut prefixed : Array System.FilePath := #[]
    for e in entries do
      if e.fileName.startsWith stem && e.fileName.endsWith ".bin" then
        prefixed := prefixed.push e.path
    let files := sortPaths prefixed
    if !files.isEmpty then
      return files

  throw <| IO.userError s!"Could not resolve shard path: {pathSpec}"

/-! ## BOS Finder -/

private def lcgNext (state : UInt64) : UInt64 :=
  state * 6364136223846793005 + 1442695040888963407

/-- A source document in a stream of `n` tokens. -/
structure Document (n : Nat) where
  start : Nat
  length : Nat
  inSource : start + length ≤ n
  deriving Repr

/-- The number of tokens in `docs` from index `d` on. -/
def Document.lengthFrom {n : Nat} (docs : Array (Document n)) (d : Nat) : Nat :=
  ((docs.toList.drop d).map (·.length)).sum

private theorem Document.lengthFrom_of_lt {n : Nat} (docs : Array (Document n)) {d : Nat}
    (h : d < docs.size) : lengthFrom docs d = docs[d].length + lengthFrom docs (d + 1) := by
  unfold lengthFrom
  rw [List.drop_eq_getElem_cons (by simpa using h)]
  simp

private theorem Document.lengthFrom_of_ge {n : Nat} (docs : Array (Document n)) {d : Nat}
    (h : docs.size ≤ d) : lengthFrom docs d = 0 := by
  unfold lengthFrom
  rw [List.drop_eq_nil_of_le (by simpa using h)]
  rfl

/-- Document boundaries over a stream of `n` tokens. The documents cover the
stream; the stream presents them in `stream` order, and `cursor` is a
document that starts at stream position `cursorStart`, at or before
`currentPos`. -/
structure BOSFinder (n : Nat) where
  private mk ::
  bosToken : UInt64
  /-- The documents in source order. -/
  documents : Array (Document n)
  covers : Document.lengthFrom documents 0 = n
  /-- The documents in stream order. -/
  stream : Array (Document n)
  streamCovers : Document.lengthFrom stream 0 = n
  currentPos : Fin (n + 1)
  cursor : Nat
  cursorStart : Nat
  cursorAt : cursorStart + Document.lengthFrom stream cursor = n
  cursorBefore : cursorStart ≤ currentPos.val
  deriving Repr

/-- Documents start at each BOS position; tokens before the first BOS form a
document too. -/
def BOSFinder.init {n : Nat} (tokens : Tensor { shape := #[n], dtype := .Int64, device := device }) (bosToken : UInt64)
    : IO (BOSFinder n) := do
  let ⟨_, positionsTensor⟩ := Tensor.findTokenPositions tokens bosToken.toInt64
  let positions ← IO.ofExcept (positionsTensor.toFinArray? n)
  -- Rank partitions may begin inside a document; no tokens are discarded.
  let positions :=
    if positions[0]?.map (·.val) == some 0 then positions
    else if h : 0 < n then #[⟨0, h⟩] ++ positions else positions
  let documents : Array (Document n) := positions.mapFinIdx fun i start _ =>
    let stop : Fin (n + 1) := match positions[i + 1]? with
      | some next => next.castSucc
      | none => Fin.last n
    { start := start.val, length := stop.val - start.val,
      inSource := by have := start.isLt; have := stop.isLt; omega }
  if h : Document.lengthFrom documents 0 = n then
    return { bosToken, documents, covers := h, stream := documents, streamCovers := h,
             currentPos := 0, cursor := 0, cursorStart := 0, cursorAt := by simp [h],
             cursorBefore := Nat.zero_le _ }
  else
    -- `findTokenPositions` returns the positions in ascending order.
    invariantFailure! s!"{decl_name%}: BOS positions are out of order"

/-- The tokens at stream positions `[pos, pos + need)` after those at source
positions `[runStart, runStart + runLen)`, walking the documents from `d`,
which starts at stream position `base`; the document where the walk stopped
and its stream position. Documents adjacent in the source are read as one
slice. -/
private def BOSFinder.gather {n : Nat} (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    (stream : Array (Document n)) (d base pos need runStart runLen : Nat)
    (hbase : base + Document.lengthFrom stream d = n) (before : base ≤ pos) (fits : pos + need ≤ n)
    (hrun : runStart + runLen ≤ n) :
    Tensor { shape := #[runLen + need], dtype := .Int64, device := device } ×
      { c : Nat × Nat // c.2 + Document.lengthFrom stream c.1 = n ∧ c.2 ≤ pos + need } :=
  if hneed : need = 0 then
    let run : Tensor { shape := #[runLen], dtype := .Int64, device := device } := tokens.slice 0 runStart runLen
    ((show runLen = runLen + need by omega) ▸ run, ⟨(d, base), hbase, by omega⟩)
  else if hd : d < stream.size then
    let doc := stream[d]
    have hlen : Document.lengthFrom stream d = doc.length + Document.lengthFrom stream (d + 1) :=
      Document.lengthFrom_of_lt stream hd
    let offset := pos - base
    have hoffset : offset = pos - base := rfl
    if hskip : doc.length ≤ offset then
      gather tokens stream (d + 1) (base + doc.length) pos need runStart runLen (by omega) (by omega) fits hrun
    else
      let taken := min need (doc.length - offset)
      have htakenDef : taken = min need (doc.length - offset) := rfl
      have hdoc := doc.inSource
      let source := doc.start + offset
      have hsource : source = doc.start + offset := rfl
      -- The rest of the walk after the run `[start, start + len)`, which ends with this document's tokens.
      let rest (start len : Nat) (h : start + len ≤ n) :
          Tensor { shape := #[len + (need - taken)], dtype := .Int64, device := device } ×
            { c : Nat × Nat // c.2 + Document.lengthFrom stream c.1 = n ∧ c.2 ≤ pos + need } :=
        if htaken : taken = need then
          let run : Tensor { shape := #[len], dtype := .Int64, device := device } := tokens.slice 0 start len
          ((show len = len + (need - taken) by omega) ▸ run, ⟨(d, base), hbase, by omega⟩)
        else
          let (out, c) := gather tokens stream (d + 1) (base + doc.length) (pos + taken) (need - taken) start len
            (by omega) (by omega) (by omega) h
          (out, ⟨c.val, c.property.1, by have := c.property.2; omega⟩)
      if hempty : runLen = 0 then
        let (out, c) := rest source taken (by omega)
        ((show taken + (need - taken) = runLen + need by omega) ▸ out, c)
      else if hadjacent : source = runStart + runLen then
        let (out, c) := rest runStart (runLen + taken) (by omega)
        ((show runLen + taken + (need - taken) = runLen + need by omega) ▸ out, c)
      else
        let (out, c) := rest source taken (by omega)
        let run : Tensor { shape := #[runLen], dtype := .Int64, device := device } := tokens.slice 0 runStart runLen
        let joined : Tensor { shape := #[runLen + (taken + (need - taken))], dtype := .Int64, device := device } :=
          Tensor.cat run out 0
        ((show runLen + (taken + (need - taken)) = runLen + need by omega) ▸ joined, c)
  else by
    have := Document.lengthFrom_of_ge stream (Nat.le_of_not_lt hd)
    exact absurd fits (by omega)
termination_by stream.size - d

/-- Consume up to `count` tokens in stream order. Documents are packed
    across batch boundaries, never padded or repeated inside a shard. -/
def BOSFinder.take {n : Nat} (finder : BOSFinder n) (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    (count : Nat)
    : Tensor { shape := #[min count (n - finder.currentPos.val)], dtype := .Int64, device := device } × BOSFinder n :=
  have hPos := finder.currentPos.isLt
  let need := min count (n - finder.currentPos.val)
  let (out, ⟨(cursor, cursorStart), cursorAt, cursorBefore⟩) := BOSFinder.gather tokens finder.stream
    finder.cursor finder.cursorStart finder.currentPos.val need 0 0 finder.cursorAt finder.cursorBefore
    (by omega) (Nat.zero_le _)
  have hshape : 0 + min count (n - finder.currentPos.val) = min count (n - finder.currentPos.val) := Nat.zero_add _
  (hshape ▸ out,
    { finder with currentPos := ⟨finder.currentPos.val + need, by omega⟩, cursor, cursorStart,
                  cursorAt := cursorAt, cursorBefore := cursorBefore })

def BOSFinder.getBatch {n : Nat} (finder : BOSFinder n) (tokens : Tensor { shape := #[n], dtype := .Int64, device := device })
    (batchSize seqLen : Nat)
    : IO (Option (Tensor { shape := #[batchSize, seqLen], dtype := .Int64, device := device }) × BOSFinder n) := do
  let ⟨requiredLen, hRequired⟩ ← batchTokenCount batchSize seqLen
  if hFits : requiredLen ≤ n - finder.currentPos.val then
    let (batch, finder) := finder.take tokens requiredLen
    return (some (batch.reshape #[batchSize, seqLen] (by rw [Nat.min_eq_left hFits, hRequired]; simp)), finder)
  else
    return (none, finder)

/-- The same stream from position `pos`. -/
def BOSFinder.seek {n : Nat} (finder : BOSFinder n) (pos : Fin (n + 1)) : BOSFinder n :=
  { finder with currentPos := pos, cursor := 0, cursorStart := 0,
                cursorAt := by simp [finder.streamCovers], cursorBefore := Nat.zero_le _ }

def BOSFinder.reset {n : Nat} (finder : BOSFinder n) : BOSFinder n :=
  finder.seek 0

private def fisherYatesShuffle {α : Type} {k : Nat} (v : Vector α k) (state : UInt64) (i : Nat) :
    { w : Vector α k // w.Perm v } :=
  if h : i + 1 < k then
    let state := lcgNext state
    let j := i + state.toNat % (k - i)
    have hj : j < k := by have := Nat.mod_lt state.toNat (show k - i > 0 by omega); omega
    let w := fisherYatesShuffle (v.swap i j (by omega) hj) state (i + 1)
    ⟨w.val, w.property.trans (Vector.swap_perm _ _)⟩
  else ⟨v, Vector.Perm.refl v⟩
termination_by k - i
decreasing_by omega

/-- The source documents in an order drawn from `seed`, from the stream start. -/
def BOSFinder.shuffle {n : Nat} (finder : BOSFinder n) (seed : UInt64) : BOSFinder n :=
  let ⟨order, hperm⟩ := fisherYatesShuffle finder.documents.toVector seed 0
  have samePieces : Document.lengthFrom order.toArray 0 = Document.lengthFrom finder.documents 0 := by
    unfold Document.lengthFrom
    simp only [List.drop_zero]
    simpa using ((hperm.toArray.toList).map (·.length)).sum_nat
  have streamCovers : Document.lengthFrom order.toArray 0 = n := samePieces.trans finder.covers
  { finder with stream := order.toArray, streamCovers, currentPos := 0, cursor := 0,
                cursorStart := 0, cursorAt := by simp [streamCovers], cursorBefore := Nat.zero_le _ }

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

def DataShard.loadFromFile (path : System.FilePath) (shardIdx numShards : Nat)
    (bosToken : UInt64) : IO (Σ n, DataShard n) := do
  let ⟨hIdx⟩ ← if h : shardIdx < numShards then pure (PLift.up h) else
    throw <| IO.userError "Invalid data-loader rank/world size"
  let rawTokensCount ← Data.binFileTokenCount path.toString
  let allTokens ← Tensor.loadU16Bin rawTokensCount path.toString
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

def DataShard.load (path : System.FilePath) (shardIdx numShards : Nat)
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
  trainPaths : Array System.FilePath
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
  trainPaths : Array System.FilePath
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
  let finder := iterator.shard.bosFinder.seek ⟨cursor.position, show cursor.position < n + 1 by omega⟩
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
      let (chunk, finder) := iter.shard.bosFinder.take iter.shard.tokens len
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
  files : Array System.FilePath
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
def DocumentStream.new (files : Array System.FilePath) (rank : Nat) (world chunk : PosNat)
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
  let numRowGroups := (← Tyr.Parquet.getParquetMetadata path).numRowGroups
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
  let docs := (← Tyr.Parquet.readRowGroup path start "text").documents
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
