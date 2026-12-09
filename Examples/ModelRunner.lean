/-
  Examples/ModelRunner.lean

  Shared CLI parsing, batching, decoding, and streaming utilities for
  model RunHF examples.
-/
import Tyr.Core.Typed.Indices
import Tyr.Core.Torch
import Tyr.IO.Fetch
import Tyr.Lib.Inference.Generation
import Tyr.Core.TensorStruct

open Tyr

variable {device : Device}
open Tyr.Inference

namespace Examples.ModelRunner

/-! ## CLI parsing -/

def parseNatArg (name : String) (v : String) : IO Nat := do
  match v.toNat? with
  | some n => pure n
  | none => throw <| IO.userError s!"Invalid {name}: {v}"

/-! ## Model directory -/

/-- The flags that name a model directory: `--model-dir`, a directory used as
it is, or `--weights`, a key of the lock fetched and verified first into
`--weights-dir`, by default `output/cache/weights/<key>`. -/
structure WeightsArgs where
  modelDir : Option System.FilePath := none
  key : Option String := none
  weightsDir : Option System.FilePath := none
  lock : String := "weights.lock.json"
  deriving Repr

/-- One weights flag at the head of `xs`, and the rest. -/
def WeightsArgs.parse? : List String → WeightsArgs → Option (List String × WeightsArgs)
  | "--model-dir" :: v :: rest, w => some (rest, { w with modelDir := some v })
  | "--weights" :: v :: rest, w => some (rest, { w with key := some v })
  | "--lock" :: v :: rest, w => some (rest, { w with lock := v })
  | "--weights-dir" :: v :: rest, w => some (rest, { w with weightsDir := some v })
  | _, _ => none

/-- The location the flags name: `--model-dir`, or `--weights` with an optional `--weights-dir`. -/
def WeightsArgs.location (w : WeightsArgs) : IO Fetch.Location :=
  match w.modelDir, w.key, w.weightsDir with
  | some dir, none, none => pure (.dir dir)
  | none, some key, dir => pure (.locked w.lock key (dir.getD s!"output/cache/weights/{key}"))
  | none, none, some _ => throw <| IO.userError "--weights-dir needs --weights <lock key>"
  | some _, _, _ => throw <| IO.userError "give either --model-dir or --weights, not both"
  | none, none, none => throw <| IO.userError "missing --model-dir <dir> or --weights <lock key>"

/-- The model directory the flags name, fetching a locked entry first, with
the token in `HF_TOKEN` if it is set. -/
def WeightsArgs.resolve (w : WeightsArgs) : IO System.FilePath := do
  (← w.location).resolve (← HuggingFace.envToken)

/-- Help lines for the weights flags. -/
def WeightsArgs.help : Array String := #[
  "  --model-dir <dir>            Local model directory, used as it is",
  "  --weights <key>              Entry of the lock, fetched and verified",
  "  --lock <file>                Lock file (default: weights.lock.json)",
  "  --weights-dir <dir>          Where --weights is fetched (default: output/cache/weights/<key>)"]

/-! ## Device display -/

def deviceToString (device : Device) : String :=
  match device.kind with
  | DeviceKind.MPS => "MPS"
  | DeviceKind.CPU => "CPU"
  | DeviceKind.CUDA n => s!"CUDA:{n}"

/-! ## Prompt loading -/

def loadPrompts (promptFile : Option System.FilePath) (defaultPrompt : String) : IO (Array String) := do
  match promptFile with
  | some path =>
    let contents ← IO.FS.readFile path
    let lines := contents.splitOn "\n"
    let prompts := lines.foldl
      (init := #[])
      (fun acc line =>
        let s := line.trimAscii.toString
        if s.isEmpty then acc else acc.push s)
    if prompts.isEmpty then
      throw <| IO.userError s!"No prompts found in {path}"
    pure prompts
  | none =>
    pure #[defaultPrompt]

/-! ## Tensor batching -/

def requirePadToken (padToken : Option UInt32) : IO UInt64 :=
  match padToken with
  | some id => pure id.toUInt64
  | none => throw <| IO.userError "the tokenizer has no pad token"

def buildBatchInputWithEncoder
    (vocab : Nat)
    (padToken : UInt64)
    (prompts : Array String)
    (encode : String → IO (Array UInt64))
    : IO (Sigma (fun batch => Sigma (fun seq => Indices #[batch, seq] vocab .CPU × Array Nat))) := do
  let mut encoded : Array (Array UInt64) := #[]
  for prompt in prompts do
    encoded := encoded.push (← encode prompt)
  let batch := encoded.size
  if batch == 0 then
    throw <| IO.userError "buildBatchInputWithEncoder requires at least one prompt"

  let maxLenNat := encoded.foldl (fun m ids => Nat.max m ids.size) 0
  if maxLenNat == 0 then
    throw <| IO.userError "Prompt tokenization produced empty input."
  let seq := maxLenNat

  let mut flat : Array Nat := #[]
  let mut promptLens : Array Nat := #[]
  for ids in encoded do
    promptLens := promptLens.push ids.size
    let mut row : Array Nat := ids.map (·.toNat)
    while row.size < maxLenNat do
      row := row.push padToken.toNat
    flat := flat ++ row

  let ids ← IO.ofExcept (Indices.ofArray? flat vocab)
  let ⟨hSize⟩ ← if h : flat.size = batch * seq then pure (PLift.up h) else
    throw <| IO.userError s!"{flat.size} prompt tokens where {batch * seq} are expected"
  pure ⟨batch, ⟨seq, (ids.reshape #[batch, seq] (by simp [hSize]), promptLens)⟩⟩

def buildBatchInput
    (vocab : Nat)
    (padToken : UInt64)
    (prompts : Array String)
    (encode : String → Array UInt64)
    : IO (Sigma (fun batch => Sigma (fun seq => Indices #[batch, seq] vocab .CPU × Array Nat))) := do
  buildBatchInputWithEncoder vocab padToken prompts (fun s => pure (encode s))

/-! ## Generation output formatting -/

def generatedIdsFromBatch
    (promptLens : Array Nat)
    {batch outSeq vocab : Nat}
    (ids : Indices #[batch, outSeq] vocab device)
    : IO (Array (Array UInt64)) := do
  let flat := (ids.toFinArray).map (·.val.toUInt64)
  let mut out : Array (Array UInt64) := #[]
  for i in [:batch] do
    let vals := flat.extract (i * outSeq) ((i + 1) * outSeq)
    let promptLen := promptLens.getD i 0
    let gen :=
      if vals.size <= promptLen then
        #[]
      else
        vals.extract promptLen vals.size
    out := out.push gen
  pure out

def printDecodedBatch
    (chunkStart : Nat)
    (decoded : Array String)
    (singleOnly : Bool := false)
    : IO Unit := do
  if singleOnly && decoded.size == 1 && chunkStart == 0 then
    IO.println "GEN_BEGIN"
    IO.println decoded[0]!
    IO.println "GEN_END"
  else
    for i in [:decoded.size] do
      let idx := chunkStart + i
      IO.println s!"GEN[{idx}]_BEGIN"
      IO.println decoded[i]!
      IO.println s!"GEN[{idx}]_END"

def printGeneratedIds
    (chunkStart : Nat)
    (generatedIds : Array (Array UInt64))
    (singleOnly : Bool := false)
    : IO Unit := do
  if singleOnly && generatedIds.size == 1 && chunkStart == 0 then
    IO.println s!"GEN_IDS={generatedIds[0]!}"
  else
    for i in [:generatedIds.size] do
      let idx := chunkStart + i
      IO.println s!"GEN_IDS[{idx}]={generatedIds[i]!}"

def decodeGeneratedBatch
    (promptLens : Array Nat)
    {batch outSeq vocab : Nat}
    (ids : Indices #[batch, outSeq] vocab device)
    (decodeText : Array UInt32 → String)
    : IO (Array String) := do
  let generatedIds ← generatedIdsFromBatch promptLens ids
  pure <| generatedIds.map (fun xs => decodeText (xs.map (fun x => x.toUInt32)))

/-! ## Streaming callback -/

def makeStreamCallback
    (decodeOne : UInt32 → String)
    {batch vocab : Nat}
    (chunkStart : Nat)
    : StreamCallback (device := device) batch vocab := fun _step nextTok => do
  let vals := (nextTok.toFinArray).map (·.val.toUInt64)
  if batch == 1 then
    match vals[0]? with
    | some v => IO.print (decodeOne v.toUInt32)
    | none => pure ()
  else
    for i in [:vals.size] do
      let idx := chunkStart + i
      IO.println s!"STREAM[{idx}] {decodeOne vals[i]!.toUInt32}"

/-! ## Runner orchestration -/

def runGenerationBatches {vocab : Nat}
    (prompts : Array String)
    (batchSize : Nat)
    (_maxNewTokens : Nat)
    (stream : Bool)
    (debugIds : Bool)
    (singleOnly : Bool)
    (buildBatch : Array String → IO (Sigma (fun b => Sigma (fun s => Indices #[b, s] vocab device × Array Nat))))
    (runGenerate : (b : Nat) → {s : Nat} → Indices #[b, s] vocab device → IO (Sigma (fun os => Indices #[b, os] vocab device)))
    (runGenerateStream : (b : Nat) → {s : Nat} → Indices #[b, s] vocab device → StreamCallback (device := device) b vocab → IO (Sigma (fun os => Indices #[b, os] vocab device)))
    (decodeBatch : Array Nat → {b os : Nat} → Indices #[b, os] vocab device → IO (Array String))
    (makeStreamCallback : {b : Nat} → Nat → StreamCallback (device := device) b vocab)
    : IO Unit := do
  let chunkSize := Nat.max 1 batchSize
  let mut start : Nat := 0
  while start < prompts.size do
    let stop := Nat.min prompts.size (start + chunkSize)
    let chunk := prompts.extract start stop
    let ⟨batch, ⟨_seq, (inputIds, promptLens)⟩⟩ ← buildBatch chunk
    let ⟨_outSeq, outIds⟩ ←
      if stream then
        runGenerateStream batch inputIds (makeStreamCallback start)
      else
        runGenerate batch inputIds
    if stream && chunk.size == 1 then
      IO.println ""
    if !stream then
      let decoded ← decodeBatch promptLens outIds
      if debugIds then
        let generatedIds ← generatedIdsFromBatch promptLens outIds
        printGeneratedIds start generatedIds (singleOnly := singleOnly)
      printDecodedBatch start decoded (singleOnly := singleOnly)
    start := stop

/-- Greedy generation without streaming support (for models that only expose generateGreedy). -/
def runGreedyBatches {vocab : Nat}
    (prompts : Array String)
    (batchSize : Nat)
    (_maxNewTokens : Nat)
    (singleOnly : Bool)
    (buildBatch : Array String → IO (Sigma (fun b => Sigma (fun s => Indices #[b, s] vocab device × Array Nat))))
    (runGenerate : (b : Nat) → {s : Nat} → Indices #[b, s] vocab device → IO (Sigma (fun os => Indices #[b, os] vocab device)))
    (decodeBatch : Array Nat → {b os : Nat} → Indices #[b, os] vocab device → IO (Array String))
    : IO Unit := do
  let chunkSize := Nat.max 1 batchSize
  let mut start : Nat := 0
  while start < prompts.size do
    let stop := Nat.min prompts.size (start + chunkSize)
    let chunk := prompts.extract start stop
    let ⟨_batch, ⟨_seq, (inputIds, promptLens)⟩⟩ ← buildBatch chunk
    let ⟨_outSeq, outIds⟩ ← runGenerate _batch inputIds
    let decoded ← decodeBatch promptLens outIds
    printDecodedBatch start decoded (singleOnly := singleOnly)
    start := stop

end Examples.ModelRunner
