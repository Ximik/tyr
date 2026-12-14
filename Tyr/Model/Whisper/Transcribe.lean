/-
  Tyr/Model/Whisper/Transcribe.lean

  Offline Whisper transcription pipeline in Tyr.
  Includes a Whisper-CLI-style decoding path:
  - beam-first decode at temperature 0
  - temperature fallback with best-of sampling
  - no-speech gating and decode-failure heuristics
  - rolling prompt-context carry between chunks
-/
import Tyr.Model.Whisper.ConfigIO
import Tyr.Model.Whisper.Model
import Tyr.Model.Whisper.Weights
import Tyr.Lib.Audio.LogMel
import Tyr.Lib.Audio.Waveform
import Tyr.Lib.Audio.LogMelConfig
import Tyr.Lib.Tokenizer.ByteLevelBPE
import Tyr.Core.Util
import Tyr.Core.Typed.Indices

namespace Tyr.Whisper

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]

structure WhisperTranscription where
  language : String
  text : String
  tokenIds : Array UInt32 := #[]
  deriving Repr

structure WhisperBundle where
  cfg : WhisperConfig
  device : Device
  dtype : RealFloatingDType
  model : WhisperForConditionalGeneration (device := device) (dtype := dtype.val) cfg
  tok : Tyr.Tokenizer.ByteLevelBPETokenizer
  preprocessor : Audio.LogMelConfig
  /-- The preprocessor produces as many mel bins as the encoder consumes; checked on load. -/
  melBinsMatch : preprocessor.featureSize = cfg.numMelBins

structure WhisperDecodeOptions where
  beamSize : PosNat := 1
  bestOf : PosNat := 1
  temperature : Float := 0.0
  temperatureInc : Float := 0.2
  maxTemperature : Float := 1.0
  topK : TopK := none
  topP : Float := 1.0
  logprobThreshold : Float := -1.0
  noSpeechThreshold : Float := 0.6
  compressionRatioThreshold : Float := 2.4
  conditionOnPreviousText : Bool := true
  /-- Carried context limit; `none` uses half the model's target positions. -/
  maxContextTokens : Option Nat := none
  /-- Generated tokens per chunk; `none`: up to the model's target positions. -/
  maxNewTokens : Option PosNat := some 128
  chunkOverlapSeconds : Float := 2.0
  resetContextOnFallback : Bool := true
  noFallback : Bool := true
  deriving Repr

private structure DecodeState where
  allIds : Array UInt32
  generated : Array UInt32 := #[]
  sumLogprob : Float := 0.0
  tokenCount : Nat := 0
  /-- Probability of the no-speech token at the first decode step; `none` before that step and without such a token. -/
  noSpeechProb? : Option Float := none

private structure BeamState (cfg : WhisperConfig) (dtype : DType := .Float32) where
  allIds : Array UInt32
  generated : Array UInt32 := #[]
  sumLogprob : Float := 0.0
  tokenCount : Nat := 0
  /-- Probability of the no-speech token at the first decode step; `none` before that step and without such a token. -/
  noSpeechProb? : Option Float := none
  finished : Bool := false
  nextPos : Nat := 0
  caches : WhisperForConditionalGeneration.SelfKVCaches (device := device) (dtype := dtype) cfg 1 cfg.maxTargetPositions nextPos
  lastLogits? : Option (Tensor { dtype := dtype, device := device, shape := #[1, cfg.vocabSize] }) := none
  /-- Decode steps this beam may still take; `fits` keeps every one inside the cache. -/
  budget : Nat := 0
  fits : nextPos + budget ≤ cfg.maxTargetPositions := by omega

private structure WhisperDecodeCandidate where
  generated : Array UInt32 := #[]
  text : String := ""
  avgLogprob : Float := -100.0
  noSpeechProb? : Option Float := none
  compressionRatio : Float := 0.0
  repetitionLoop : Bool := false
  temperature : Float := 0.0

private structure DecodeTokenRules where
  forbidden : Array UInt32 := #[]
  beginSuppress : Array UInt32 := #[]
  timestampBeginId : Option UInt32 := none
  maxInitialTimestampTokens : Nat := 0

private structure AudioChunk where
  start : Nat
  stop : Nat
  wav : Array Float

private def normalizeLanguageCode (language : String) : String :=
  let l := language.trimAscii.toString.toLower
  if l.isEmpty then
    "en"
  else if l == "english" then
    "en"
  else if l == "chinese" then
    "zh"
  else if l == "japanese" then
    "ja"
  else if l == "korean" then
    "ko"
  else
    l

private def languageTokenString (language : String) : String :=
  let code := normalizeLanguageCode language
  if code.startsWith "<|" && code.endsWith "|>" then
    code
  else
    s!"<|{code}|>"

private def tokenIdByText? (tok : Tyr.Tokenizer.ByteLevelBPETokenizer) (text : String) : Option UInt32 :=
  tok.specialTokens.get? text <|> tok.tokenToId.get? text

/-- The id the tokenizer gives `text`, if it has one; an id outside the model
vocabulary is an error. -/
private def vocabTokenId? (tok : Tyr.Tokenizer.ByteLevelBPETokenizer) (cfg : WhisperConfig) (text : String) :
    IO (Option (Fin cfg.vocabSize)) :=
  match tokenIdByText? tok text with
  | none => pure none
  | some id =>
    if h : id.toNat < cfg.vocabSize then pure (some ⟨id.toNat, h⟩) else
      throw <| IO.userError s!"Whisper tokenizer has {text} at id {id}, outside the model vocabulary of {cfg.vocabSize}"

private def isTimestampSpecialToken (text : String) : Bool :=
  text.startsWith "<|" && text.endsWith "|>" && text.contains '.'

private def buildDecodeTokenRules
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (cfg : WhisperConfig)
    (noTimestamps : Bool)
    (timestampBeginId : Option UInt32)
    : DecodeTokenRules :=
  Id.run do
    let mut forbidden : Array UInt32 := #[]
    for (id, text) in tok.idToSpecial.toList do
      let isEos := id == cfg.eosTokenId
      let isTimestamp := isTimestampSpecialToken text
      let allowSpecial :=
        isEos || (!noTimestamps && isTimestamp)
      if !allowSpecial then
        forbidden := forbidden.pushUnique id
    for id in cfg.suppressTokens do
      forbidden := forbidden.pushUnique id
    let mut beginSuppress : Array UInt32 := #[]
    for id in cfg.beginSuppressTokens do
      beginSuppress := beginSuppress.pushUnique id
    let maxInitialTimestampTokens :=
      -- whisper.cpp default: max_initial_ts = 1.0s, 0.02s timestamp precision => 50 bins.
      if noTimestamps then 0 else 50
    {
      forbidden := forbidden
      beginSuppress := beginSuppress
      timestampBeginId := timestampBeginId
      maxInitialTimestampTokens := maxInitialTimestampTokens
    }

private def buildPromptIds
    (cfg : WhisperConfig)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (language : String)
    (noTimestamps : Bool := true)
    : Array UInt32 :=
  Id.run do
    let startId :=
      (tokenIdByText? tok "<|startoftranscript|>").getD cfg.decoderStartTokenId
    let mut out : Array UInt32 := #[startId]
    -- English-only checkpoints (`*.en`, vocabularies below 51865, as openai/whisper
    -- tells them apart) were trained without language and task tokens, though
    -- their tokenizers define them.
    if cfg.vocabSize.val ≥ 51865 then
      let langTok := languageTokenString language
      if let some langId := tokenIdByText? tok langTok then
        out := out.push langId
      if let some transcribeId := tokenIdByText? tok "<|transcribe|>" then
        out := out.push transcribeId
    if noTimestamps then
      if let some noTsId := tokenIdByText? tok "<|notimestamps|>" then
        out := out.push noTsId
    out

private def decodeGeneratedText
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (ids : Array UInt32)
    : String :=
  let filtered := ids.filter (fun id => !tok.idToSpecial.contains id)
  (Tyr.Tokenizer.ByteLevelBPETokenizer.decodeText tok filtered).trimAscii.toString

private def takeLast (xs : Array α) (n : Nat) : Array α :=
  if n == 0 then
    #[]
  else if xs.size <= n then
    xs
  else
    xs.extract (xs.size - n) xs.size

private def mergeChunkTexts (parts : Array String) : String :=
  Id.run do
    let mut out := ""
    for p in parts do
      let t := p.trimAscii.toString
      if !t.isEmpty then
        if out.isEmpty then
          out := t
        else
          out := out ++ " " ++ t
    out

private def trimDanglingTailAfterPeriod (text : String) : String :=
  let t := text.trimAscii.toString
  let parts := t.splitOn "."
  match parts.reverse with
  | [] => t
  | suffixRaw :: restRev =>
      let suffix := suffixRaw.trimAscii.toString
      if suffix.isEmpty then
        t
      else
        let suffixWords :=
          (suffix.splitOn " ").foldl
            (fun acc w =>
              let ww := w.trimAscii.toString
              if ww.isEmpty then acc else acc + 1)
            0
        let isLongText := t.length > 200
        if isLongText && suffixWords <= 8 then
          let body := (String.intercalate "." restRev.reverse).trimAscii.toString
          if body.isEmpty then
            t
          else
            body ++ "."
        else
          t

private def splitWaveformFixed
    (wav : Array Float)
    (chunkSamples : Nat)
    : Array (Array Float) :=
  if chunkSamples == 0 || wav.size <= chunkSamples then
    #[wav]
  else
    Id.run do
      let mut out : Array (Array Float) := #[]
      let mut start : Nat := 0
      while start < wav.size do
        let stop := Nat.min wav.size (start + chunkSamples)
        out := out.push (wav.extract start stop)
        start := stop
      out

private def splitWaveformWithOverlap
    (wav : Array Float)
    (chunkSamples : Nat)
    (overlapSamples : Nat)
    : Array AudioChunk :=
  if chunkSamples == 0 || wav.size <= chunkSamples then
    #[{ start := 0, stop := wav.size, wav := wav }]
  else
    Id.run do
      let maxOverlap := if chunkSamples <= 1 then 0 else chunkSamples - 1
      let overlap := Nat.min overlapSamples maxOverlap
      let stepRaw := chunkSamples - overlap
      let step := Nat.max 1 stepRaw
      let mut out : Array AudioChunk := #[]
      let mut start : Nat := 0
      while start < wav.size do
        let stop := Nat.min wav.size (start + chunkSamples)
        out := out.push { start := start, stop := stop, wav := wav.extract start stop }
        if stop == wav.size then
          start := wav.size
        else
          start := start + step
      out

private def isTimestampTokenId
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (id : UInt32)
    : Bool :=
  match tok.idToSpecial.get? id with
  | some text => isTimestampSpecialToken text
  | none => false

private def timestampAdvanceSamples
    (generated : Array UInt32)
    (timestampBeginId : Option UInt32)
    (samplesPerTimestamp : Nat)
    (chunkSize : Nat)
    : Nat :=
  match timestampBeginId with
  | none => 0
  | some tsBegin =>
      Id.run do
        let mut maxDelta : Nat := 0
        let tsBeginNat := tsBegin.toNat
        for id in generated do
          let idNat := id.toNat
          if idNat >= tsBeginNat then
            let delta := idNat - tsBeginNat
            if delta > maxDelta then
              maxDelta := delta
        if maxDelta == 0 then
          0
        else
          Nat.min chunkSize (maxDelta * samplesPerTimestamp)

private def whisperMaxChunkSeconds
    (cfg : WhisperConfig)
    (pre : Audio.LogMelConfig)
    : Float :=
  let sr := pre.samplingRate.val
  let hop := pre.hopLength
  let maxFrames := cfg.maxSourcePositions * 2
  (maxFrames * hop).toFloat / sr.toFloat

/-- The decoding temperature and the fallback temperatures after it, in order. -/
private def decodeTemperatures (opts : WhisperDecodeOptions) : Float × List Float :=
  let t0 := if opts.temperature < 0.0 then 0.0 else opts.temperature
  if opts.noFallback || opts.temperatureInc <= 0.0 then
    (t0, [])
  else
    Id.run do
      let maxT := if opts.maxTemperature < t0 then t0 else opts.maxTemperature
      let mut out : Array Float := #[]
      let mut t := t0
      let mut guard : Nat := 0
      while t + opts.temperatureInc <= maxT + (1e-6 : Float) && guard < 64 do
        t := t + opts.temperatureInc
        out := out.push t
        guard := guard + 1
      (t0, out.toList)

private def approxCompressionRatio (ids : Array UInt32) : Float :=
  if ids.isEmpty then
    0.0
  else
    let uniq := ids.toList.eraseDups.length
    if uniq == 0 then
      0.0
    else
      ids.size.toFloat / uniq.toFloat

private def hasTailRepeatPattern (ids : Array UInt32) (patternLen repeats : Nat) : Bool :=
  if patternLen == 0 || repeats <= 1 then
    false
  else
    let need := patternLen * repeats
    if ids.size < need then
      false
    else
      let tail := ids.extract (ids.size - need) ids.size
      let refPat := tail.extract 0 patternLen
      Id.run do
        let mut ok := true
        for r in [:repeats] do
          if ok then
            let seg := tail.extract (r * patternLen) ((r + 1) * patternLen)
            if seg != refPat then
              ok := false
        ok

private def hasRepeatedSingleTail (ids : Array UInt32) (runLen : Nat) : Bool :=
  if h : runLen ≤ 1 ∨ ids.size < runLen then
    false
  else
    let first := ids[ids.size - runLen]'(by omega)
    (ids.extract (ids.size - runLen) ids.size).all (· == first)

private def hasRepetitionLoop (ids : Array UInt32) : Bool :=
  hasRepeatedSingleTail ids 8 ||
  hasTailRepeatPattern ids 2 4 ||
  hasTailRepeatPattern ids 3 3

private def composePromptIds
    (basePrompt : Array UInt32)
    (rollingContext : Array UInt32)
    (promptMaxLen : Nat)
    (contextLimit : Nat)
    (conditionOnPreviousText : Bool)
    (prevTokenId : Option UInt32)
    : Array UInt32 :=
  if promptMaxLen <= basePrompt.size then
    basePrompt.extract 0 promptMaxLen
  else if !conditionOnPreviousText || rollingContext.isEmpty || contextLimit == 0 then
    basePrompt
  else
    let room := promptMaxLen - basePrompt.size
    let usePrev := prevTokenId.isSome && room > 0
    let ctxRoom := if usePrev then room - 1 else room
    let ctxBudget := Nat.min contextLimit ctxRoom
    let ctx := takeLast rollingContext ctxBudget
    let prev := if usePrev then prevTokenId.toArray else #[]
    prev ++ ctx ++ basePrompt

private theorem takeLast_size_le (xs : Array α) (n : Nat) : (takeLast xs n).size ≤ n := by
  unfold takeLast
  split
  · simp_all
  · split
    · omega
    · simp; omega

private theorem composePromptIds_size_le (basePrompt rollingContext : Array UInt32)
    (promptMaxLen contextLimit : Nat) (conditionOnPreviousText : Bool) (prevTokenId : Option UInt32) :
    (composePromptIds basePrompt rollingContext promptMaxLen contextLimit
      conditionOnPreviousText prevTokenId).size ≤ promptMaxLen := by
  unfold composePromptIds
  split
  · simp; omega
  · split
    · omega
    · generalize hb : promptMaxLen - basePrompt.size = room
      have hctx := fun n => takeLast_size_le rollingContext n
      cases prevTokenId <;> simp only [Array.size_append] <;> split <;> rename_i hu <;>
        simp_all [Option.toArray] <;> grind

private def tokenOverlapLength
    (leftIds : Array UInt32)
    (rightIds : Array UInt32)
    (maxSearch : Nat := 256)
    : Nat :=
  if leftIds.isEmpty || rightIds.isEmpty then
    0
  else
    let maxCand := Nat.min maxSearch (Nat.min leftIds.size rightIds.size)
    Id.run do
      let mut k := maxCand
      let mut best : Nat := 0
      while k > 0 && best == 0 do
        let left := leftIds.extract (leftIds.size - k) leftIds.size
        let right := rightIds.extract 0 k
        if left == right then
          best := k
        else
          k := k - 1
      best

private def appendWithTokenStitch
    (acc : Array UInt32)
    (next : Array UInt32)
    : Array UInt32 :=
  if acc.isEmpty then
    next
  else if next.isEmpty then
    acc
  else
    let overlap := tokenOverlapLength acc next
    acc ++ next.extract overlap next.size

private def candidateNeedsFallback (opts : WhisperDecodeOptions) (cand : WhisperDecodeCandidate) : Bool :=
  let badCompression :=
    opts.compressionRatioThreshold > 0.0 &&
      cand.compressionRatio > opts.compressionRatioThreshold
  let badLogprob :=
    cand.avgLogprob < opts.logprobThreshold &&
      cand.noSpeechProb?.all (· < opts.noSpeechThreshold)
  let likelyDecodeFailure := cand.generated.isEmpty && cand.noSpeechProb?.all (· < opts.noSpeechThreshold)
  cand.repetitionLoop || badCompression || badLogprob || likelyDecodeFailure

private def isNoSpeechChunk (opts : WhisperDecodeOptions) (cand : WhisperDecodeCandidate) : Bool :=
  cand.noSpeechProb?.any (· > opts.noSpeechThreshold) &&
    cand.avgLogprob < opts.logprobThreshold

private def buildSingleTokenOnDevice {cfg : WhisperConfig}
    (id : UInt32)
    (device : Device)
    : IO (Indices #[1, 1] cfg.vocabSize device) := do
  let ids ← IO.ofExcept (Indices.ofArray? #[id.toNat] cfg.vocabSize)
  pure ((ids.reshape #[1, 1]).to device)

private def isForbiddenToken (rules : DecodeTokenRules) (id : UInt32) : Bool :=
  rules.forbidden.contains id

private def applyInitialTimestampCap
    {cfg : WhisperConfig}
    (rules : DecodeTokenRules)
    : DecodeTokenRules :=
  match rules.timestampBeginId with
  | none => rules
  | some ts =>
      if rules.maxInitialTimestampTokens == 0 then
        rules
      else
        let start := ts.toNat + rules.maxInitialTimestampTokens + 1
        if start >= cfg.vocabSize then
          rules
        else
          Id.run do
            let mut forb := rules.forbidden
            for i in [start:cfg.vocabSize] do
              forb := forb.pushUnique i.toUInt32
            { rules with forbidden := forb }

private def applyTimestampPairMask
    {cfg : WhisperConfig}
    (rules : DecodeTokenRules)
    (generated : Array UInt32)
    (eosTokenId : UInt32)
    : DecodeTokenRules :=
  match rules.timestampBeginId with
  | none => rules
  | some tsBegin =>
      if hEmpty : generated.size = 0 then
        rules
      else
        let last := generated[generated.size - 1]'(by omega)
        if last.toUInt64 < tsBegin.toUInt64 then
          rules
        else
          let penultimateWasTimestamp :=
            if hShort : generated.size < 2 then
              true
            else
              generated[generated.size - 2].toUInt64 >= tsBegin.toUInt64
          Id.run do
            let mut forb := rules.forbidden
            if penultimateWasTimestamp then
              -- Two consecutive timestamps are not allowed; force next token to text (or EOT).
              for i in [tsBegin.toNat:cfg.vocabSize] do
                forb := forb.pushUnique i.toUInt32
            else
              -- After text->timestamp, next must be timestamp (or EOT).
              for i in [:tsBegin.toNat] do
                let tok := i.toUInt32
                if tok != eosTokenId then
                  forb := forb.pushUnique tok
            { rules with forbidden := forb }

private def logProbsFromLogitsArray (logits : Array Float) : Array Float :=
  match logits.max? with
  | none => logits
  | some maxLogit =>
    let sumExp := logits.foldl (fun acc x => acc + Float.exp (x - maxLogit)) 0.0
    let logDen :=
      if sumExp <= 0.0 then
        maxLogit
      else
        maxLogit + Float.log sumExp
    logits.map (fun x => x - logDen)

/-- The log-probability of each token of a row of logits. -/
private def logProbsFromLogits {vocab : Nat}
    (logits : Tensor { dtype := dtype, device := device, shape := #[1, vocab] }) : Vector Float vocab :=
  let vals : Vector Float vocab := (Tensor.toFloatVector logits).cast (by simp)
  ⟨logProbsFromLogitsArray vals.toArray, by unfold logProbsFromLogitsArray; split <;> simp⟩

/-- The `k` most probable tokens with their log-probabilities, the most probable first. -/
private def topKLogProbPairs {n : Nat} (logProbs : Vector Float n) (k : Nat) : Array (Fin n × Float) :=
  let pairs := (Array.finRange n).map fun i => (i, logProbs[i])
  (pairs.qsort (fun a b => a.2 > b.2)).extract 0 k

private def tokenLogProbFromLogits {vocab : Nat}
    (logits : Tensor { dtype := dtype, device := device, shape := #[1, vocab] })
    (tokenId : Fin vocab)
    : IO Float :=
  pure (logProbsFromLogits logits)[tokenId]

private def tokenProbFromLogits {vocab : Nat}
    (logits : Tensor { dtype := dtype, device := device, shape := #[1, vocab] })
    (tokenId : Fin vocab)
    : IO Float :=
  pure (Float.exp (logProbsFromLogits logits)[tokenId])

private def filteredSamplingLogits {vocab : Nat}
    (logits : Tensor { dtype := dtype, device := device, shape := #[1, vocab] })
    (temperature : Float)
    (topK : TopK)
    (topP : Float)
    : Tensor { dtype := dtype, device := device, shape := #[1, vocab] } :=
  let scaled :=
    if temperature == 1.0 then
      logits
    else
      Tensor.mulScalar logits (1.0 / temperature)
  let filtered :=
    match topK with
    | none => scaled
    | some k => Tensor.topKFilter scaled (Nat.min k.val vocab)
  let topP' :=
    if topP <= 0.0 then
      (1e-6 : Float)
    else if topP > 1.0 then
      1.0
    else
      topP
  if topP' >= 1.0 then
    filtered
  else
    Tensor.topPFilter filtered topP'

private def argmaxTokenFromLogits {vocab : Nat}
    (logits : Tensor { dtype := dtype, device := device, shape := #[1, vocab] })
    (hVocab : 0 < vocab)
    (rules : DecodeTokenRules := {})
    : IO (Fin vocab) := do
  let kNat := Nat.max 1 (Nat.min 64 vocab)
  for p in topKLogProbPairs (logProbsFromLogits logits) kNat do
    if !(isForbiddenToken rules p.1.val.toUInt32) then
      return p.1
  let best : Indices #[1] vocab device :=
    (Tensor.argmax logits 1 (_nonempty := by simpa using hVocab)).reshape #[1]
  pure best.toFinVector[0]

private def sampleTokenFromLogits {vocab : Nat}
    (logits : Tensor { dtype := dtype, device := device, shape := #[1, vocab] })
    (hVocab : 0 < vocab)
    (rules : DecodeTokenRules := {})
    : IO (Fin vocab) := do
  let probsVals := (logProbsFromLogits logits).toArray.map Float.exp
  let probs : Tensor { device := device, shape := #[1, vocab], dtype := .Float32 } := (← IO.ofExcept (Tensor.fromFloatArrayAs? probsVals #[1, vocab])).to device
  let mut tries : Nat := 0
  while tries < 8 do
    let sampled ← Tensor.multinomial probs 1 false
    let drawn : Indices #[1] vocab device := sampled.reshape #[1]
    let id := drawn.toFinVector[0]
    if !isForbiddenToken rules id.val.toUInt32 then
      return id
    tries := tries + 1
  argmaxTokenFromLogits logits hVocab rules

private def prefillPromptCaches
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (crossCaches : WhisperForConditionalGeneration.CrossCaches (device := device) (dtype := dtype) cfg 1 encSeq)
    (promptIds : Array UInt32) (hPrompt : promptIds.size ≤ cfg.maxTargetPositions)
    : IO (Tensor { dtype := dtype, device := device, shape := #[1, cfg.vocabSize] } × WhisperForConditionalGeneration.SelfKVCaches (device := device) (dtype := dtype) cfg 1 cfg.maxTargetPositions promptIds.size) := do
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let ⟨hNonempty⟩ ← if h : 0 < promptIds.size then pure (PLift.up h) else
    throw <| IO.userError "Whisper cached decode prompt is empty"
  let ids ← IO.ofExcept (Indices.ofArray? (promptIds.map (·.toNat)) cfg.vocabSize)
  let ids : Indices #[1, promptIds.size] cfg.vocabSize device := ((ids.reshape #[1, promptIds.size] (by simp)).to device)
  let caches0 ← WhisperForConditionalGeneration.allocSelfKVCachesIO (cfg := cfg) (dtype := dtype) 1
    cfg.maxTargetPositions device cfg.maxTargetPositions.property
  let (logits, caches) := model.decodeWithCache (encSeq := encSeq) ids crossCaches caches0 (by omega) (Nat.le_refl _)
  pure (logits, Nat.zero_add promptIds.size ▸ caches)

private partial def decodeLoopCached
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (crossCaches : WhisperForConditionalGeneration.CrossCaches (device := device) (dtype := dtype) cfg 1 encSeq)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (eosTokenId : UInt32)
    (temperature : Float)
    (topK : TopK)
    (topP : Float)
    (sample : Bool)
    (remaining : Nat)
    (state : DecodeState)
    (nextPos : Nat)
    (caches : WhisperForConditionalGeneration.SelfKVCaches (device := device) (dtype := dtype) cfg 1 cfg.maxTargetPositions nextPos)
    (lastLogits : Tensor { dtype := dtype, device := device, shape := #[1, cfg.vocabSize] })
    (hfit : nextPos + remaining ≤ cfg.maxTargetPositions)
    : IO DecodeState := do
  if hr : remaining = 0 then
    pure state
  else
    let noSpeechProb? ←
      match state.noSpeechProb?, noSpeechTokenId with
      | none, some tid => some <$> tokenProbFromLogits lastLogits tid
      | measured, _ => pure measured
    let distLogits :=
      if sample then
        filteredSamplingLogits lastLogits temperature topK topP
      else
        lastLogits
    let stepRules :=
      if state.tokenCount == 0 then
        let forb := (rules.forbidden ++ rules.beginSuppress).push eosTokenId
        applyInitialTimestampCap (cfg := cfg) { rules with forbidden := forb, beginSuppress := #[] }
      else
        rules
    let stepRules := applyTimestampPairMask (cfg := cfg) stepRules state.generated eosTokenId
    let next ←
      if sample then
        sampleTokenFromLogits distLogits cfg.vocabSize.property stepRules
      else
        argmaxTokenFromLogits lastLogits cfg.vocabSize.property stepRules
    let tokLogprob ← tokenLogProbFromLogits distLogits next
    let nextId := next.val.toUInt32
    let generated' :=
      if nextId == eosTokenId then state.generated else state.generated.push nextId
    let tokenCount' :=
      if nextId == eosTokenId then state.tokenCount else state.tokenCount + 1
    let sumLogprob' :=
      if nextId == eosTokenId then state.sumLogprob else state.sumLogprob + tokLogprob
    let state' : DecodeState := {
      allIds := state.allIds.push nextId
      generated := generated'
      sumLogprob := sumLogprob'
      tokenCount := tokenCount'
      noSpeechProb? := noSpeechProb?
    }
    if nextId == eosTokenId then
      pure state'
    else
      let tokenIds ← buildSingleTokenOnDevice (cfg := cfg) nextId device
      let (nextLogits, caches') :=
        model.decodeWithCache (encSeq := encSeq) tokenIds crossCaches caches (by omega) (Nat.le_refl _)
      decodeLoopCached
        (encSeq := encSeq)
        model
        crossCaches
        noSpeechTokenId
        rules
        eosTokenId
        temperature
        topK
        topP
        sample
        (remaining - 1)
        state'
        (nextPos + 1)
        caches'
        nextLogits
        (by omega)

private def beamRankScore {cfg : WhisperConfig} (beam : BeamState (device := device) (dtype := dtype) cfg) : Float :=
  if beam.tokenCount == 0 then
    -100.0
  else
    beam.sumLogprob / beam.tokenCount.toFloat

private def chooseBetterBeam {cfg : WhisperConfig} (a b : BeamState (device := device) (dtype := dtype) cfg) : BeamState (device := device) (dtype := dtype) cfg :=
  if beamRankScore b > beamRankScore a then b else a

private def expandBeamCached
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (crossCaches : WhisperForConditionalGeneration.CrossCaches (device := device) (dtype := dtype) cfg 1 encSeq)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (eosTokenId : UInt32)
    (beamWidth : Nat)
    (beam : BeamState (device := device) (dtype := dtype) cfg)
    : IO (Array (BeamState (device := device) (dtype := dtype) cfg)) := do
  if beam.finished then
    pure #[beam]
  else if hb : beam.budget = 0 then
    pure #[{ beam with finished := true }]
  else
    match beam.lastLogits? with
    | none => pure #[{ beam with finished := true }]
    | some last =>
      let noSpeechProb? ←
        match beam.noSpeechProb?, noSpeechTokenId with
        | none, some tid => some <$> tokenProbFromLogits last tid
        | measured, _ => pure measured
      let kNat := Nat.min beamWidth cfg.vocabSize
      let topPairs := topKLogProbPairs (logProbsFromLogits last) kNat
      let stepRules :=
        if beam.tokenCount == 0 then
          let forb := (rules.forbidden ++ rules.beginSuppress).push eosTokenId
          applyInitialTimestampCap (cfg := cfg) { rules with forbidden := forb, beginSuppress := #[] }
        else
          rules
      let stepRules := applyTimestampPairMask (cfg := cfg) stepRules beam.generated eosTokenId
      let mut out : Array (BeamState (device := device) (dtype := dtype) cfg) := #[]
      for p in topPairs do
        let nextId := p.1.val.toUInt32
        if isForbiddenToken stepRules nextId then
          continue
        let lp := p.2
        let generated' :=
          if nextId == eosTokenId then beam.generated else beam.generated.push nextId
        let tokenCount' :=
          if nextId == eosTokenId then beam.tokenCount else beam.tokenCount + 1
        let sumLogprob' :=
          if nextId == eosTokenId then beam.sumLogprob else beam.sumLogprob + lp
        if nextId == eosTokenId then
          out := out.push {
            allIds := beam.allIds.push nextId
            generated := generated'
            sumLogprob := sumLogprob'
            tokenCount := tokenCount'
            noSpeechProb? := noSpeechProb?
            finished := true
            caches := beam.caches
            lastLogits? := none
            nextPos := beam.nextPos
            budget := beam.budget
            fits := beam.fits
          }
        else
          let tokenIds ← buildSingleTokenOnDevice (cfg := cfg) nextId device
          let (nextLogits, caches') :=
            model.decodeWithCache (encSeq := encSeq) tokenIds crossCaches beam.caches
              (by have := beam.fits; omega) (Nat.le_refl _)
          out := out.push {
            allIds := beam.allIds.push nextId
            generated := generated'
            sumLogprob := sumLogprob'
            tokenCount := tokenCount'
            noSpeechProb? := noSpeechProb?
            finished := false
            caches := caches'
            lastLogits? := some nextLogits
            nextPos := beam.nextPos + 1
            budget := beam.budget - 1
            fits := by have := beam.fits; omega
          }
      pure out

private partial def beamDecodeLoopCached
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (crossCaches : WhisperForConditionalGeneration.CrossCaches (device := device) (dtype := dtype) cfg 1 encSeq)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (eosTokenId : UInt32)
    (beamWidth : Nat)
    (remaining : Nat)
    (beams : Array (BeamState (device := device) (dtype := dtype) cfg))
    : IO (Array (BeamState (device := device) (dtype := dtype) cfg)) := do
  if remaining == 0 then
    pure beams
  else
    let mut allFinished := true
    for beam in beams do
      if !beam.finished then
        allFinished := false
    if allFinished then
      pure beams
    else
      let mut expanded : Array (BeamState (device := device) (dtype := dtype) cfg) := #[]
      for beam in beams do
        if beam.finished then
          expanded := expanded.push beam
        else
          expanded := expanded ++
            (← expandBeamCached
              (encSeq := encSeq)
              model
              crossCaches
              noSpeechTokenId
              rules
              eosTokenId
              beamWidth
              beam)
      if expanded.isEmpty then
        pure beams
      else
        let sorted := expanded.qsort (fun a b => beamRankScore a > beamRankScore b)
        let keep := Nat.min sorted.size beamWidth
        beamDecodeLoopCached
          (encSeq := encSeq)
          model
          crossCaches
          noSpeechTokenId
          rules
          eosTokenId
          beamWidth
          (remaining - 1)
          (sorted.extract 0 keep)

private def decodeBeamCached
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (_encoderHidden : Tensor { dtype := dtype, device := device, shape := #[1, encSeq, cfg.dModel] })
    (crossCaches : WhisperForConditionalGeneration.CrossCaches (device := device) (dtype := dtype) cfg 1 encSeq)
    (promptIds : Array UInt32)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (eosTokenId : UInt32)
    (beamWidth : Nat)
    (remaining : Nat)
    (hfit : promptIds.size + remaining ≤ cfg.maxTargetPositions)
    : IO DecodeState := do
  let (firstLogits, caches0) ←
    prefillPromptCaches (encSeq := encSeq) model crossCaches promptIds (by omega)
  let initBeam : BeamState (device := device) (dtype := dtype) cfg := {
    allIds := promptIds
    caches := caches0
    lastLogits? := some firstLogits
    nextPos := promptIds.size
    budget := remaining
    fits := hfit
  }
  let beams ←
    beamDecodeLoopCached
      (encSeq := encSeq)
      model
      crossCaches
      noSpeechTokenId
      rules
      eosTokenId
      beamWidth
      remaining
      #[initBeam]
  match beams[0]? with
  | none => pure { allIds := promptIds }
  | some first =>
    let best := beams.foldl chooseBetterBeam first
    pure {
      allIds := best.allIds
      generated := best.generated
      sumLogprob := best.sumLogprob
      tokenCount := best.tokenCount
      noSpeechProb? := best.noSpeechProb?
    }

private def toDecodeCandidate
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (st : DecodeState)
    (temperature : Float)
    : WhisperDecodeCandidate :=
  let avg :=
    if st.tokenCount == 0 then
      -100.0
    else
      st.sumLogprob / st.tokenCount.toFloat
  let text := decodeGeneratedText tok st.generated
  let ratio := approxCompressionRatio st.generated
  let repetition := hasRepetitionLoop st.generated
  {
    generated := st.generated
    text := text
    avgLogprob := avg
    noSpeechProb? := st.noSpeechProb?
    compressionRatio := ratio
    repetitionLoop := repetition
    temperature := temperature
  }

private def chooseBetterCandidate (a b : WhisperDecodeCandidate) : WhisperDecodeCandidate :=
  if b.avgLogprob > a.avgLogprob then b else a

private def decodeAtTemperature
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (encoderHidden : Tensor { dtype := dtype, device := device, shape := #[1, encSeq, cfg.dModel] })
    (crossCaches : WhisperForConditionalGeneration.CrossCaches (device := device) (dtype := dtype) cfg 1 encSeq)
    (promptIds : Array UInt32) (hPrompt : promptIds.size ≤ cfg.maxTargetPositions)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (eosTokenId : UInt32)
    (maxNewTokens : Nat)
    (opts : WhisperDecodeOptions)
    (temperature : Float)
    : IO WhisperDecodeCandidate := do
  -- Clamping here, before any step, keeps the decode loops free of capacity checks.
  let budget := min maxNewTokens (cfg.maxTargetPositions - promptIds.size)
  have hfit : promptIds.size + budget ≤ cfg.maxTargetPositions := by omega
  let (firstLogits, caches0) ←
    prefillPromptCaches (encSeq := encSeq) model crossCaches promptIds hPrompt
  if temperature <= 0.0 then
    let st ←
      if opts.beamSize.val > 1 then
        decodeBeamCached
          model
          encoderHidden
          crossCaches
          promptIds
          noSpeechTokenId
          rules
          eosTokenId
          opts.beamSize
          budget
          hfit
      else
        decodeLoopCached
          (encSeq := encSeq)
          model
          crossCaches
          noSpeechTokenId
          rules
          eosTokenId
          0.0
          opts.topK
          opts.topP
          false
          budget
          { allIds := promptIds }
          promptIds.size
          caches0
          firstLogits
          hfit
    pure (toDecodeCandidate tok st temperature)
  else
    let runs := opts.bestOf.val
    let mut best? : Option WhisperDecodeCandidate := none
    for _ in [:runs] do
      let st ←
        decodeLoopCached
          (encSeq := encSeq)
          model
          crossCaches
          noSpeechTokenId
          rules
          eosTokenId
          temperature
          opts.topK
          opts.topP
          true
          budget
          { allIds := promptIds }
          promptIds.size
          caches0
          firstLogits
          hfit
      let cand := toDecodeCandidate tok st temperature
      best? :=
        match best? with
        | none => some cand
        | some cur => some (chooseBetterCandidate cur cand)
    match best? with
    | some best => pure best
    | none => throw <| IO.userError "Whisper sampling needs bestOf > 0"

private def decodeWithFallbackLoop
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (encoderHidden : Tensor { dtype := dtype, device := device, shape := #[1, encSeq, cfg.dModel] })
    (crossCaches : WhisperForConditionalGeneration.CrossCaches (device := device) (dtype := dtype) cfg 1 encSeq)
    (promptIds : Array UInt32) (hPrompt : promptIds.size ≤ cfg.maxTargetPositions)
    (promptIdsFallback : Array UInt32) (hFallback : promptIdsFallback.size ≤ cfg.maxTargetPositions)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (eosTokenId : UInt32)
    (maxNewTokens : Nat)
    (opts : WhisperDecodeOptions)
    (t : Float)
    (later : List Float)
    (usedFallback : Bool)
    : IO (WhisperDecodeCandidate × Bool) := do
  let ⟨prompt, hPromptUsed⟩ : { p : Array UInt32 // p.size ≤ cfg.maxTargetPositions } :=
    if usedFallback && opts.resetContextOnFallback then ⟨promptIdsFallback, hFallback⟩ else ⟨promptIds, hPrompt⟩
  let cand ←
    decodeAtTemperature
      model
      tok
      encoderHidden
      crossCaches
      prompt hPromptUsed
      noSpeechTokenId
      rules
      eosTokenId
      maxNewTokens
      opts
      t
  match later with
  | [] => pure (cand, usedFallback)
  | next :: later =>
    if candidateNeedsFallback opts cand then
      decodeWithFallbackLoop
        model
        tok
        encoderHidden
        crossCaches
        promptIds hPrompt
        promptIdsFallback hFallback
        noSpeechTokenId
        rules
        eosTokenId
        maxNewTokens
        opts
        next
        later
        true
    else
      pure (cand, usedFallback)

private def decodeWithFallback
    {cfg : WhisperConfig}
    {encSeq : Nat}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (encoderHidden : Tensor { dtype := dtype, device := device, shape := #[1, encSeq, cfg.dModel] })
    (promptIds : Array UInt32) (hPrompt : promptIds.size ≤ cfg.maxTargetPositions)
    (promptIdsFallback : Array UInt32) (hFallback : promptIdsFallback.size ≤ cfg.maxTargetPositions)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (eosTokenId : UInt32)
    (maxNewTokens : Nat)
    (opts : WhisperDecodeOptions)
    : IO (WhisperDecodeCandidate × Bool) := do
  let crossCaches := model.precomputeCrossCaches encoderHidden
  let (temperature, later) := decodeTemperatures opts
  decodeWithFallbackLoop
    model
    tok
    encoderHidden
    crossCaches
    promptIds hPrompt
    promptIdsFallback hFallback
    noSpeechTokenId
    rules
    eosTokenId
    maxNewTokens
    opts
    temperature
    later
    false

private def maybeAppendTailRescue
    {cfg : WhisperConfig}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (pre : Audio.LogMelConfig)
    (hMel : pre.featureSize = cfg.numMelBins)
    (wav16k : Array Float)
    (basePrompt : Array UInt32) (hBase : basePrompt.size ≤ cfg.maxTargetPositions)
    (noSpeechTokenId : Option (Fin cfg.vocabSize))
    (rules : DecodeTokenRules)
    (decodeOpts : WhisperDecodeOptions)
    (chunkSeconds : Float)
    (requestedMaxNew : Nat)
    (maxTarget : Nat)
    (currentText : String)
    : IO String := do
  if wav16k.isEmpty then
    pure currentText
  else
    let targetSamples := (chunkSeconds * pre.samplingRate.val.toFloat).round.toUInt64.toNat
    let tailSpan := Nat.max 1 (Nat.min wav16k.size targetSamples)
    let tail := wav16k.extract (wav16k.size - tailSpan) wav16k.size
    let pack ←
      Audio.logMelFeaturesDynamic
        pre
        tail
        (minSeconds := chunkSeconds)
        (maxSeconds := some chunkSeconds)
        (device := model.model.decoderTokenEmbedding.device)
    match pack with
    | ⟨frames, out⟩ =>
      let inputFeatures : Tensor { dtype := .Float32, device := device, shape := #[1, cfg.numMelBins, frames] } :=
        (Tensor.reshape out.inputFeatures #[1, cfg.numMelBins, frames] (by simp [hMel]))
      let encoderHidden : Tensor { dtype := dtype, device := device, shape := #[1, WhisperConfig.conv2OutputSeq frames, cfg.dModel] } ←
        model.encode (frames := frames) inputFeatures out.framesPos
      let maxNewCapPrompt :=
        if maxTarget <= basePrompt.size + 1 then
          1
        else
          maxTarget - basePrompt.size - 1
      let maxNewNat := Nat.min requestedMaxNew maxNewCapPrompt
      let rescueOpts : WhisperDecodeOptions := {
        decodeOpts with
          beamSize := ⟨max 5 decodeOpts.beamSize.val, by omega⟩
          bestOf := ⟨max 5 decodeOpts.bestOf.val, by omega⟩
          noFallback := false
          conditionOnPreviousText := false
          maxContextTokens := none
      }
      let (cand, _) ←
        decodeWithFallback
          model
          tok
          encoderHidden
          basePrompt hBase
          basePrompt hBase
          noSpeechTokenId
          rules
          cfg.eosTokenId
          maxNewNat
          rescueOpts
      let tailText := cand.text.trimAscii.toString
      if tailText.isEmpty then
        pure currentText
      else if cand.avgLogprob < (-2.5) then
        pure currentText
      else
        let cur := currentText.trimAscii.toString
        let curLower := cur.toLower
        let tailLower := tailText.toLower
        if curLower.contains tailLower then
          pure cur
        else
          pure ((cur ++ " " ++ tailText).trimAscii.toString)

def loadFromPretrainedDir (modelDir : System.FilePath) (device : Device) : IO WhisperBundle := do
  let cfg ← WhisperConfig.loadFromPretrainedDir modelDir {}
  let tok ← Tyr.Tokenizer.ByteLevelBPETokenizer.load modelDir
  let preprocessor ←
    Audio.LogMelConfig.loadFromPretrainedDir modelDir (requiredSamplingRate := some 16000) {
      featureSize := cfg.numMelBins
      hopLength := 160
      chunkLength := 30
      nFft := 400
      returnAttentionMask := true
      doNormalize := false
      dither := 0.0
    }
  let ⟨melBinsMatch⟩ ← if h : preprocessor.featureSize = cfg.numMelBins then pure (PLift.up h) else
    throw <| IO.userError
      s!"Whisper preprocessor feature_size {preprocessor.featureSize} does not match num_mel_bins {cfg.numMelBins}"
  let ⟨dtype, model⟩ ← WhisperForConditionalGeneration.loadSharded modelDir cfg device
  pure { cfg, device, dtype, model, tok, preprocessor, melBinsMatch }

private def transcribeWavCore
    {cfg : WhisperConfig}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (pre : Audio.LogMelConfig)
    (hMel : pre.featureSize = cfg.numMelBins)
    (wav16k : Array Float)
    (language : String)
    (noTimestamps : Bool)
    (decodeOpts : WhisperDecodeOptions)
    : IO WhisperTranscription := do
  let frontendDevice := model.model.decoderTokenEmbedding.device
  let basePrompt := buildPromptIds cfg tok language noTimestamps
  let timestampBeginId ← if noTimestamps then pure none else
    (·.map (·.val.toUInt32)) <$> vocabTokenId? tok cfg "<|0.00|>"
  let rules := buildDecodeTokenRules tok cfg noTimestamps timestampBeginId
  let maxTarget := cfg.maxTargetPositions.val
  let ⟨hBaseFits⟩ ← if h : basePrompt.size + 1 < cfg.maxTargetPositions then pure (PLift.up h) else
    throw <| IO.userError
      s!"Whisper max_target_positions={cfg.maxTargetPositions} is too small for base prompt size={basePrompt.size}"
  have hBase : basePrompt.size ≤ cfg.maxTargetPositions := by omega
  let requestedMaxNew := (decodeOpts.maxNewTokens.map (·.val)).getD maxTarget
  let modelContextLimit := maxTarget / 2
  let contextLimit :=
    match decodeOpts.maxContextTokens with
    | none => modelContextLimit
    | some limit => Nat.min limit modelContextLimit
  let promptExtraBudget := if decodeOpts.conditionOnPreviousText then contextLimit + 1 else 0
  let promptMaxLen := Nat.min maxTarget (basePrompt.size + promptExtraBudget)
  let noSpeechTokenId ← vocabTokenId? tok cfg "<|nospeech|>"
  let prevTokenId := tokenIdByText? tok "<|startofprev|>"
  let cfgCapSec := whisperMaxChunkSeconds cfg pre
  let preChunkSec :=
    if pre.chunkLength == 0 then
      cfgCapSec
    else
      pre.chunkLength.toFloat
  let chunkSeconds :=
    if preChunkSec <= 0.0 then
      cfgCapSec
    else
      if preChunkSec <= cfgCapSec then preChunkSec else cfgCapSec
  let sr := pre.samplingRate.val
  let chunkSamplesRaw := (chunkSeconds * sr.toFloat).round.toUInt64.toNat
  let chunkSamples := if chunkSamplesRaw == 0 then wav16k.size else chunkSamplesRaw
  let overlapSec :=
    if decodeOpts.chunkOverlapSeconds <= 0.0 then
      0.0
    else
      decodeOpts.chunkOverlapSeconds
  let overlapSamplesRaw := (overlapSec * sr.toFloat).round.toUInt64.toNat
  let overlapSamples :=
    if chunkSamples <= 1 then
      0
    else
      Nat.min overlapSamplesRaw (chunkSamples - 1)
  let defaultAdvance := Nat.max 1 (chunkSamples - overlapSamples)
  let samplesPerTimestamp := Nat.max 1 ((0.02 * sr.toFloat).round.toUInt64.toNat)

  let mut rollingContext : Array UInt32 := #[]
  let mut texts : Array String := #[]
  let mut allTokenIds : Array UInt32 := #[]
  let mut seek : Nat := 0
  let maxSeekSteps :=
    if noTimestamps then
      (wav16k.size / defaultAdvance) + 2
    else
      (wav16k.size / (Nat.max 1 (sr * 5))) + 4
  let mut seekStep : Nat := 0
  while seek < wav16k.size && seekStep < maxSeekSteps do
    seekStep := seekStep + 1
    let stop := Nat.min wav16k.size (seek + chunkSamples)
    let chunk := wav16k.extract seek stop
    let tailNewSamples :=
      if chunk.size > overlapSamples then
        chunk.size - overlapSamples
      else
        0
    let skipShortTail :=
      noTimestamps &&
      seek > 0 &&
      stop == wav16k.size &&
      -- Previous overlapped chunk already covered almost everything; decoding <=1s of novel tail
      -- often adds hallucinated suffixes.
      tailNewSamples <= sr
    if skipShortTail then
      seek := wav16k.size
    else
      if seek > 0 && stop == wav16k.size && chunk.size < (chunkSamples / 2) then
        -- Very short tail chunks tend to hallucinate with carried text context.
        rollingContext := #[]

      -- Whisper was trained on windows padded with silence to the full chunk
      -- (30 s); a window cut to the audio's length shifts its output, and a short
      -- phrase then ends in its last words repeated up to the token limit.
      let pack ←
        Audio.logMelFeaturesDynamic
          pre
          chunk
          (minSeconds := chunkSeconds)
          (maxSeconds := some chunkSeconds)
          (device := frontendDevice)
      match pack with
      | ⟨frames, out⟩ =>
        let inputFeatures : Tensor { dtype := .Float32, device := device, shape := #[1, cfg.numMelBins, frames] } :=
          (Tensor.reshape out.inputFeatures #[1, cfg.numMelBins, frames] (by simp [hMel]))
        let encoderHidden : Tensor { dtype := dtype, device := device, shape := #[1, WhisperConfig.conv2OutputSeq frames, cfg.dModel] } ←
          model.encode (frames := frames) inputFeatures out.framesPos
        let promptIds :=
          composePromptIds
            basePrompt
            rollingContext
            promptMaxLen
            contextLimit
            decodeOpts.conditionOnPreviousText
            prevTokenId
        have hPrompt : promptIds.size ≤ cfg.maxTargetPositions :=
          Nat.le_trans (composePromptIds_size_le ..) (Nat.min_le_left _ _)
        let promptIdsFallback :=
          if decodeOpts.resetContextOnFallback then basePrompt else promptIds
        have hFallback : promptIdsFallback.size ≤ cfg.maxTargetPositions := by
          show (if decodeOpts.resetContextOnFallback then basePrompt else promptIds).size ≤ _
          split <;> assumption
        let maxNewCapPrompt :=
          if maxTarget <= promptIds.size + 1 then
            1
          else
            maxTarget - promptIds.size - 1
        let maxNewNatChunk := Nat.min requestedMaxNew maxNewCapPrompt
        let (cand, usedFallback) ←
          decodeWithFallback
            model
            tok
            encoderHidden
            promptIds hPrompt
            promptIdsFallback hFallback
            noSpeechTokenId
            rules
            cfg.eosTokenId
            maxNewNatChunk
            decodeOpts
        let silent := isNoSpeechChunk decodeOpts cand
        if !silent then
          let text := cand.text.trimAscii.toString
          if !text.isEmpty then
            texts := texts.push text
          allTokenIds := appendWithTokenStitch allTokenIds cand.generated
        if decodeOpts.conditionOnPreviousText then
          if silent then
            pure ()
          else if decodeOpts.resetContextOnFallback && (usedFallback || cand.temperature > 0.5) then
            rollingContext := #[]
          else
            rollingContext := takeLast (rollingContext ++ cand.generated) contextLimit
        let mut advance := Nat.min chunk.size defaultAdvance
        if !noTimestamps then
          -- Keep runtime bounded while preserving overlap when explicit timestamp advance is absent.
          let minTimestampAdvance := Nat.max 1 (Nat.min chunk.size (sr * 5))
          let tsAdvance :=
            timestampAdvanceSamples
              cand.generated
              timestampBeginId
              samplesPerTimestamp
              chunk.size
          if tsAdvance > 0 then
            advance := Nat.max minTimestampAdvance tsAdvance
          else
            advance := Nat.max minTimestampAdvance (Nat.min chunk.size defaultAdvance)
          if hGenerated : cand.generated.size > 1 then
            let last := cand.generated[cand.generated.size - 1]
            let prev := cand.generated[cand.generated.size - 2]
            if isTimestampTokenId tok last && !(isTimestampTokenId tok prev) then
              advance := chunk.size
        if advance == 0 then
          seek := Nat.min wav16k.size (seek + 1)
        else
          seek := Nat.min wav16k.size (seek + advance)

  let stitchedText := decodeGeneratedText tok allTokenIds
  let mergedText := mergeChunkTexts texts
  let finalTextRaw := if stitchedText.isEmpty then mergedText else stitchedText
  let finalText0 := trimDanglingTailAfterPeriod finalTextRaw
  let finalText ←
    if noTimestamps then
      maybeAppendTailRescue
        model
        tok
        pre
        hMel
        wav16k
        basePrompt hBase
        noSpeechTokenId
        rules
        decodeOpts
        chunkSeconds
        requestedMaxNew
        maxTarget
        finalText0
    else
      pure finalText0
  pure {
    language := normalizeLanguageCode language
    text := finalText
    tokenIds := allTokenIds
  }

def transcribeWaveform16k
    {cfg : WhisperConfig}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (pre : Audio.LogMelConfig)
    (hMel : pre.featureSize = cfg.numMelBins)
    (wav16k : Array Float)
    (language : String := "en")
    (noTimestamps : Bool := true)
    (decodeOpts : WhisperDecodeOptions := {})
    : IO WhisperTranscription :=
  transcribeWavCore model tok pre hMel wav16k language noTimestamps decodeOpts

def transcribeWav
    {cfg : WhisperConfig}
    (model : WhisperForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (pre : Audio.LogMelConfig)
    (hMel : pre.featureSize = cfg.numMelBins)
    (wavPath : System.FilePath)
    (language : String := "en")
    (noTimestamps : Bool := true)
    (decodeOpts : WhisperDecodeOptions := {})
    : IO WhisperTranscription := do
  let wav16k ← Audio.normalizeAudioTo16kFromWav wavPath
  transcribeWavCore model tok pre hMel wav16k language noTimestamps decodeOpts

end Tyr.Whisper
