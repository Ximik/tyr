/-  Tyr/Model/Qwen3ASR/Transcribe.lean

  Lean-native offline ASR orchestration:
  - build prompt
  - run frontend + generation
  - parse ASR output
  - optional forced-aligner timestamps
-/
import Tyr.Model.Qwen3ASR.Config
import Tyr.Model.Qwen3ASR.Model
import Tyr.Model.Qwen3ASR.Frontend
import Tyr.Lib.Audio.LogMel
import Tyr.Lib.Audio.Waveform
import Tyr.Model.Qwen3ASR.Processor
import Tyr.Model.Qwen3ASR.ForcedAligner
import Tyr.Model.Qwen3ASR.Streaming
import Tyr.Model.Qwen3ASR.Pretrained
import Tyr.Lib.Tokenizer.ByteLevelBPE

namespace Tyr.Qwen3ASR

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
/-- One offline ASR transcription result. -/
structure ASRTranscription where
  language : String
  text : String
  timeStamps : Option ForcedAlignResult := none
  deriving Repr

/-- Standalone forced-aligner wrapper:
    independent model/tokenizer checkpoint that can be attached to ASR transcription. -/
structure Qwen3ForcedAligner where
  cfg : Qwen3ASRConfig
  device : Device
  dtype : RealFloatingDType
  model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype.val) cfg
  tok : Tyr.Tokenizer.ByteLevelBPETokenizer
  preprocessor : Audio.LogMelConfig
  /-- The preprocessor produces as many mel bins as the audio encoder consumes; checked on load. -/
  melBinsMatch : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins

private def sampleRate16k : Nat := 16000
private def minAsrInputSeconds : Float := 0.5
private def maxAsrInputSeconds : Float := 1200.0
private def maxForceAlignInputSeconds : Float := 180.0

private def argminFloatArray (xs : Array Float) : Nat :=
  if h : xs.size = 0 then
    0
  else
    Id.run do
      let mut bestIdx : Nat := 0
      let mut bestVal := xs[0]'(by omega)
      for hi : i in [1:xs.size] do
        let v := xs[i]'hi.upper
        if v < bestVal then
          bestVal := v
          bestIdx := i
      bestIdx

private def slidingWindowArgminAbs (xs : Array Float) (win : Nat) : Nat :=
  if h : win = 0 ∨ xs.size ≤ win then
    0
  else
    Id.run do
      let mut cur : Float := 0.0
      for hi : i in [:win] do
        cur := cur + Float.abs (xs[i]'(by have : i < win := hi.upper; omega))
      let mut bestVal := cur
      let mut bestPos : Nat := 0
      for hp : pos in [1:xs.size - win + 1] do
        have : pos < xs.size - win + 1 := hp.upper
        have : 1 ≤ pos := hp.lower
        let dropV := Float.abs (xs[pos - 1]'(by omega))
        let addV := Float.abs (xs[pos + win - 1]'(by omega))
        cur := cur - dropV + addV
        if cur < bestVal then
          bestVal := cur
          bestPos := pos
      bestPos

private def splitAudioIntoChunks
    (wav : Array Float)
    (sr : Nat)
    (maxChunkSec : Float)
    (searchExpandSec : Float := 5.0)
    (minWindowMs : Float := 100.0)
    : Array (Array Float × Float) :=
  let wav := wav
  let srNat := if sr == 0 then sampleRate16k else sr
  if srNat == 0 then
    #[(wav, 0.0)]
  else
    let totalLen := wav.size
    let totalSec := totalLen.toFloat / srNat.toFloat
    if totalSec <= maxChunkSec then
      #[(wav, 0.0)]
    else
      Id.run do
        let maxLenRaw := (maxChunkSec * srNat.toFloat).round.toUInt64.toNat
        let maxLen := if maxLenRaw == 0 then 1 else maxLenRaw
        let expandRaw := (searchExpandSec * srNat.toFloat).round.toUInt64.toNat
        let expand := expandRaw
        let winRaw := ((minWindowMs / 1000.0) * srNat.toFloat).round.toUInt64.toNat
        let win := Nat.max 4 winRaw

        let mut chunks : Array (Array Float × Float) := #[]
        let mut start : Nat := 0
        let mut offsetSec : Float := 0.0

        while (totalLen - start) > maxLen do
          let cut := start + maxLen
          let left := if expand == 0 then cut else Nat.max start (cut - expand)
          let right := if expand == 0 then cut else Nat.min totalLen (cut + expand)
          let boundary0 :=
            if expand == 0 || right <= left || right - left <= win then
              cut
            else
              Id.run do
                let seg := wav.extract left right
                let minPos := slidingWindowArgminAbs seg win
                let wstart := minPos
                let wend := minPos + win
                let localAbs := (seg.extract wstart wend).map (fun x => Float.abs x)
                pure (left + wstart + argminFloatArray localAbs)

          let boundary1 := Nat.max boundary0 (start + 1)
          let boundary := Nat.min boundary1 totalLen
          let chunk := wav.extract start boundary
          chunks := chunks.push (chunk, offsetSec)
          offsetSec := offsetSec + (boundary - start).toFloat / srNat.toFloat
          start := boundary

        let tail := wav.extract start totalLen
        chunks := chunks.push (tail, offsetSec)

        let minLenRaw := (minAsrInputSeconds * srNat.toFloat).round.toUInt64.toNat
        if minLenRaw == 0 then
          chunks
        else
          chunks.map (fun (c, off) =>
            if c.size < minLenRaw then
              (c.rightpad minLenRaw 0.0, off)
            else
              (c, off))

private def offsetForcedAlignResult (r : ForcedAlignResult) (offsetSec : Float) : ForcedAlignResult :=
  { items := r.items.map (fun it =>
      { it with
        startTime := it.startTime + offsetSec
        endTime := it.endTime + offsetSec
      }) }

private def mergeChunkTexts (parts : Array String) : String := Id.run do
  let mut out := ""
  for p in parts do
    out := out ++ p
  out

/-- Preprocessor compatibility check for reusing computed frontend features
    between ASR decode and standalone forced-aligner timestamp pass. -/
private def isFrontendReuseCompatible
    (base : Audio.LogMelConfig)
    (align : Audio.LogMelConfig)
    : Bool :=
  base.featureSize == align.featureSize &&
  base.samplingRate == align.samplingRate &&
  base.hopLength == align.hopLength &&
  base.nFft == align.nFft &&
  base.doNormalize == align.doNormalize &&
  base.dither == align.dither

private def modelDevice {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg) : Device :=
  model.thinker.textModel.embed_tokens.device

private def validateForcedLanguage
    (supportedLanguages : Array String)
    (language : Option String)
    : IO (Option String) := do
  match language with
  | none => pure none
  | some l =>
    let s := l.trimAscii.toString
    if s.isEmpty then
      pure none
    else
      let ln ← IO.ofExcept (normalizeLanguageName s)
      IO.ofExcept (validateLanguage supportedLanguages ln)
      pure (some ln)

private def preparePromptInputIds
    {cfg : Qwen3ASRConfig}
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (prompt : String)
    (audioLen : Nat)
    : IO (Sigma (fun seq => Indices #[1, seq] cfg.thinkerConfig.textConfig.vocabSize .CPU)) := do
  let processor : Qwen3ASRProcessor := {}
  let promptIds ← IO.ofExcept <|
    processor.encodeWithExpandedAudioTokenIds tok prompt #[audioLen] cfg.thinkerConfig.audioTokenId
  let promptIds := promptIds.map (·.toNat)
  if promptIds.isEmpty then
    throw <| IO.userError "ASR prompt/input sequence is empty"
  let ids ← IO.ofExcept (Indices.ofArray? promptIds cfg.thinkerConfig.textConfig.vocabSize)
  pure ⟨promptIds.size, ids.reshape #[1, promptIds.size]⟩

private def decodeGeneratedText
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    {seq vocab : Nat}
    (outSeq : Nat)
    (outIds : Indices #[1, outSeq] vocab device)
    : IO String := do
  if hOut : outSeq ≤ seq then
    pure ""
  else
    let newSeq := outSeq - seq
    let ids := (((outIds.slice 1 seq newSeq).reshape #[newSeq]).toFinArray).map (·.val.toUInt32)
    pure (Tyr.Tokenizer.ByteLevelBPETokenizer.decodeText tok ids)

private def decodeGeneratedTextsBatch
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    {batch seq vocab : Nat}
    (outSeq : Nat)
    (outIds : Indices #[batch, outSeq] vocab device)
    : IO (Vector String batch) := do
  if hOut : outSeq ≤ seq then
    pure (Vector.replicate batch "")
  else
    let newSeq := outSeq - seq
    let idsU64 := (((outIds.slice 1 seq newSeq).reshape #[batch * newSeq]).toFinArray).map (·.val.toUInt64)
    pure <| Vector.ofFn fun b =>
      let start := b.val * newSeq
      let rowIds := (idsU64.extract start (start + newSeq)).map (fun x => x.toUInt32)
      Tyr.Tokenizer.ByteLevelBPETokenizer.decodeText tok rowIds

private def extractAudioLenFromFeatureMask {frames : Nat}
    (featureAttentionMask : Tensor { device := device, shape := #[1, frames], dtype := .Int64 })
    : IO Nat := do
  let validFramesTensor := Tensor.sumAll featureAttentionMask
  let validFrames := validFramesTensor.itemInt.toInt.toNat
  pure (AudioEncoderConfig.featExtractOutputLength validFrames)

private def alignSingleWithModel
    {alignCfg : Qwen3ASRConfig}
    (alignModel : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) alignCfg)
    (alignTok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (text : String)
    (language : String)
    {melBins frames : Nat} {frontendDevice : Device}
    (frontendOut : Audio.LogMelFeatures (device := frontendDevice) melBins frames)
    (hMel : melBins = alignCfg.thinkerConfig.audioConfig.numMelBins)
    (audioLen : Nat)
    : IO (Option ForcedAlignResult) := do
  let alignModel := TensorStruct.detach alignModel
  let (wordList, alignRaw) := Qwen3ForceAlignProcessor.encodeTimestampText text language
  let processor : Qwen3ASRProcessor := {}
  let alignIdsArr ← IO.ofExcept <|
    processor.encodeWithExpandedAudioTokenIds alignTok alignRaw #[audioLen]
      alignCfg.thinkerConfig.audioTokenId
  let seqAlign : Nat := alignIdsArr.size
  if seqAlign == 0 then
    pure none
  else
    let dev := modelDevice alignModel
    let alignIds ← IO.ofExcept (Indices.ofArray? (alignIdsArr.map (·.toNat)) alignCfg.thinkerConfig.textConfig.vocabSize)
    let inputIdsAlign := (alignIds.reshape #[1, seqAlign] (by simp [seqAlign])).to dev
    let inputFeaturesDev : Tensor { device := device, shape := #[1, melBins, frames], dtype := .Float32 } := frontendOut.inputFeatures.detach.to dev
    let featureAttentionMaskDev : Tensor { device := device, shape := #[1, frames], dtype := .Int64 } := frontendOut.featureAttentionMask.to dev
    let results ←
      do
        alignModel.alignPrepared
          inputIdsAlign
          #v[wordList]
          (inputFeatures := some (Tensor.reshape inputFeaturesDev #[1, alignCfg.thinkerConfig.audioConfig.numMelBins, frames] (by simp [hMel])))
          (featureAttentionMask := some featureAttentionMaskDev)
          (attentionMask := (none : Option (Tensor { device := device, shape := #[1, seqAlign], dtype := .Int64 })))
          (timestampTokenId := alignCfg.timestampTokenId)
          (timestampSegmentTime := alignCfg.timestampSegmentTime)
    pure (some results[0])

private def alignSingleWithForcedAligner
    (aligner : Qwen3ForcedAligner)
    (audio16k : Array Float)
    (text : String)
    (language : String)
    : IO (Option ForcedAlignResult) := do
  let preCfg : Audio.LogMelConfig := { aligner.preprocessor with returnAttentionMask := true }
  let dev := modelDevice aligner.model
  let ⟨frames, frontendOut⟩ ← Audio.logMelFeaturesDynamic
    preCfg
    audio16k
    (minSeconds := minAsrInputSeconds)
    (maxSeconds := some maxForceAlignInputSeconds)
    (device := dev)
  let audioLen ← extractAudioLenFromFeatureMask (frames := frames) frontendOut.featureAttentionMask
  alignSingleWithModel aligner.model aligner.tok text language frontendOut (congrArg Subtype.val aligner.melBinsMatch) audioLen

private def maybeAlignTimestamps
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    {melBins frames : Nat}
    (preprocessor : Audio.LogMelConfig)
    (hMel : melBins = cfg.thinkerConfig.audioConfig.numMelBins)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (text : String)
    (language : String)
    (audio16k : Array Float)
    (frontendOut : Audio.LogMelFeatures (device := device) melBins frames)
    (audioLen : Nat)
    (returnTimeStamps : Bool)
    : IO (Option ForcedAlignResult) := do
  if !returnTimeStamps then
    pure none
  else if (text.trimAscii.toString).isEmpty then
    pure none
  else
    match forcedAligner with
    | some aligner =>
        if hReuse : isFrontendReuseCompatible preprocessor aligner.preprocessor ∧
            melBins = aligner.cfg.thinkerConfig.audioConfig.numMelBins then
          alignSingleWithModel aligner.model aligner.tok text language frontendOut hReuse.2 audioLen
        else
          alignSingleWithForcedAligner aligner audio16k text language
    | none =>
      if !ThinkerConfig.isForcedAligner cfg.thinkerConfig then
        throw <| IO.userError
          "returnTimeStamps=true requires either a forced-aligner handle or a forced-aligner thinker checkpoint (model_type contains \"forced_aligner\")"
      else
        alignSingleWithModel model tok text language frontendOut hMel audioLen

private def transcribeWithFrontend
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    {melBins frames : Nat}
    (preprocessor : Audio.LogMelConfig)
    (hMel : melBins = cfg.thinkerConfig.audioConfig.numMelBins)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (audio16k : Array Float)
    (frontendOut : Audio.LogMelFeatures (device := device) melBins frames)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription := do
  let model := TensorStruct.detach model
  let forceLanguage ← validateForcedLanguage model.supportLanguages language
  let prompt := buildTextPrompt context forceLanguage
  let audioLen ← extractAudioLenFromFeatureMask frontendOut.featureAttentionMask

  let promptPack ← preparePromptInputIds (cfg := cfg) tok prompt audioLen
  let dev := modelDevice model
  let seq := promptPack.1
  let inputIds := promptPack.2.to dev
  let inputFeaturesDev : Tensor { device := device, shape := #[1, melBins, frames], dtype := .Float32 } := frontendOut.inputFeatures.detach.to dev
  let featureAttentionMaskDev : Tensor { device := device, shape := #[1, frames], dtype := .Int64 } := frontendOut.featureAttentionMask.to dev
  let generated ←
    do
      model.generateGreedy
        inputIds
        (inputFeatures := some (Tensor.reshape inputFeaturesDev #[1, cfg.thinkerConfig.audioConfig.numMelBins, frames] (by simp [hMel])))
        (featureAttentionMask := some featureAttentionMaskDev)
        (maxNewTokens := maxNewTokens)
        (eosTokenIds := eosTokenIds)

  let outSeq := generated.1
  let outIds := generated.2
  let rawDecoded ← decodeGeneratedText tok (seq := seq) outSeq outIds
  let (lang, txt) := parseAsrOutput rawDecoded forceLanguage
  let timeStamps ← maybeAlignTimestamps
    model tok preprocessor hMel forcedAligner txt lang audio16k frontendOut audioLen returnTimeStamps
  pure { language := lang, text := txt, timeStamps := timeStamps }

/-- Offline ASR for one in-memory 16k mono waveform. -/
def transcribeWaveform
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audio16k : Array Float)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription := do
  let dev := modelDevice model
  let maxChunkSec := if returnTimeStamps then maxForceAlignInputSeconds else maxAsrInputSeconds
  -- In non-timestamp mode, reduce boundary search window to lower CPU cost on long audios.
  let searchExpandSec := if returnTimeStamps then 5.0 else 1.0
  let chunks := splitAudioIntoChunks audio16k sampleRate16k maxChunkSec (searchExpandSec := searchExpandSec)

  let mut langs : Array String := #[]
  let mut texts : Array String := #[]
  let mut tsItems : Array ForcedAlignItem := #[]

  for (chunkWav, offsetSec) in chunks do
    let frontendPack ←
      Audio.logMelFeaturesDynamic
        preprocessor
        chunkWav
        (minSeconds := minAsrInputSeconds)
        (maxSeconds := some maxChunkSec)
        (device := dev)
    let _frames := frontendPack.1
    let frontendOut := frontendPack.2
    let r ← transcribeWithFrontend
      model tok preprocessor (congrArg Subtype.val hMel) forcedAligner chunkWav frontendOut context language returnTimeStamps maxNewTokens eosTokenIds
    langs := langs.push r.language
    texts := texts.push r.text
    if returnTimeStamps then
      match r.timeStamps with
      | some ts =>
        let shifted := offsetForcedAlignResult ts offsetSec
        tsItems := tsItems ++ shifted.items
      | none => pure ()

  pure {
    language := mergeLanguages langs
    text := mergeChunkTexts texts
    timeStamps :=
      if returnTimeStamps && !tsItems.isEmpty then
        some { items := tsItems }
      else
        none
  }

/-- Repeat a single value across `n` inputs, or require one value per input. -/
private def broadcastBatch {α : Type} (n : Nat) (field : String) (xs : Array α)
    (onEmpty : IO {ys : Array α // ys.size = n}) : IO {ys : Array α // ys.size = n} := do
  if hn : n = 0 then
    pure ⟨#[], by simp [hn]⟩
  else if xs.isEmpty then
    onEmpty
  else if h : xs.size = 1 then
    pure ⟨Array.replicate n (xs[0]'(by omega)), by simp⟩
  else if hs : xs.size = n then
    pure ⟨xs, hs⟩
  else
    throw <| IO.userError s!"Batch size mismatch: audio={n}, {field}={xs.size}"

/-- Inputs decoded per batch; `none` decodes all `n` at once. -/
private def effectiveBatchStep (n : Nat) (maxInferenceBatchSize : Option Nat)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k) : { step : Nat // 0 < step } :=
  match maxInferenceBatchSize, hBatch with
  | some k, hBatch => ⟨k, hBatch k rfl⟩
  | none, _ => ⟨max 1 n, by omega⟩

private theorem le_foldr_max {l : List Nat} {x : Nat} (h : x ∈ l) : x ≤ l.foldr max 0 := by
  induction l with
  | nil => cases h
  | cons y ys ih =>
    rcases List.mem_cons.mp h with rfl | h
    · exact Nat.le_max_left _ _
    · exact Nat.le_trans (ih h) (Nat.le_max_right _ _)

/-- One input of a batched transcription. -/
structure BatchItem where
  audio : Array Float
  context : String
  language : Option String

/-- A row of a batch as a lone transcription prepares it: its prompt tokens
and its audio features. -/
structure BatchRow (vocab melBins : Nat) where
  forceLanguage : Option String
  ids : Array (Fin vocab)
  nonempty : 0 < ids.size
  frames : Nat
  features : Tensor { device := device, shape := #[1, melBins, frames], dtype := .Float32 }
  featureMask : Tensor { device := device, shape := #[1, frames], dtype := .Int64 }

/-- The row of `item`, or `none` when its audio is longer than one chunk. -/
def prepareBatchRow
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (item : BatchItem)
    : IO (Option (BatchRow (device := device) cfg.thinkerConfig.textConfig.vocabSize preprocessor.featureSize)) := do
  let vocab := cfg.thinkerConfig.textConfig.vocabSize.val
  let #[(chunkWav, _)] := splitAudioIntoChunks item.audio sampleRate16k maxAsrInputSeconds (searchExpandSec := 1.0)
    | return none
  let forceLanguage ← validateForcedLanguage model.supportLanguages item.language
  let prompt := buildTextPrompt item.context forceLanguage
  let ⟨frames, frontendOut⟩ ←
    Audio.logMelFeaturesDynamic preprocessor chunkWav (minSeconds := minAsrInputSeconds)
      (maxSeconds := some maxAsrInputSeconds) (device := modelDevice model)
  let audioLen ← extractAudioLenFromFeatureMask (frames := frames) frontendOut.featureAttentionMask
  let promptIds ← IO.ofExcept <|
    ({} : Qwen3ASRProcessor).encodeWithExpandedAudioTokenIds tok prompt #[audioLen] cfg.thinkerConfig.audioTokenId
  let ids ← promptIds.mapM fun id =>
    if h : id.toNat < vocab then pure (⟨id.toNat, h⟩ : Fin vocab) else
      throw <| IO.userError s!"prompt token {id} is outside the vocabulary of {vocab}"
  let ⟨nonempty⟩ ← if h : 0 < ids.size then pure (PLift.up h) else
    throw <| IO.userError "ASR prompt/input sequence is empty"
  pure <| some {
    forceLanguage, ids, nonempty, frames
    features := Tensor.reshape frontendOut.inputFeatures #[1, preprocessor.featureSize, frames]
    featureMask := Tensor.reshape frontendOut.featureAttentionMask #[1, frames]
  }

/-- Rows as one batch: prompts padded on the left to the longest, row `b`
starting at `pad[b]` (`none` when no row is padded); features padded on the
right with zeros outside their masks. -/
structure BatchInputs (vocab melBins k : Nat) where
  seq : Nat
  frames : Nat
  inputIds : Indices #[k, seq] vocab device
  features : Tensor { device := device, shape := #[k, melBins, frames], dtype := .Float32 }
  featureMask : Tensor { device := device, shape := #[k, frames], dtype := .Int64 }
  pad : Option (Vector (Fin seq) k)

def BatchInputs.ofRows {vocab melBins k : Nat}
    (rows : Vector (BatchRow (device := device) vocab melBins) k) (hk : 0 < k) :
    BatchInputs (device := device) vocab melBins k :=
  let seq := (rows.toList.map (·.ids.size)).foldr max 0
  have hWidth (b : Fin k) : rows[b].ids.size ≤ seq := le_foldr_max (List.mem_map.mpr ⟨rows[b], by simp, rfl⟩)
  let frames := (rows.toList.map (·.frames)).foldr max 0
  have hFrames (b : Fin k) : rows[b].frames ≤ frames := le_foldr_max (List.mem_map.mpr ⟨rows[b], by simp, rfl⟩)
  have hSeq : 0 < seq := Nat.lt_of_lt_of_le rows[0].nonempty (hWidth ⟨0, hk⟩)
  let flat : Indices #[k * seq] vocab .CPU := Indices.ofFn fun e =>
    let b : Fin k := ⟨e.val / seq, Nat.div_lt_of_lt_mul (by have h := e.isLt; simp only [Nat.mul_comm k] at h; exact h)⟩
    let t := e.val % seq
    -- Positions before a row's first token are attended by none of its tokens.
    if h : t < seq - rows[b].ids.size then rows[b].ids[0]'rows[b].nonempty
    else rows[b].ids[t - (seq - rows[b].ids.size)]'(by have := Nat.mod_lt e.val hSeq; have := hWidth b; omega)
  let padded (b : Fin k) :
      Tensor { device := device, shape := #[1, melBins, frames], dtype := .Float32 } ×
      Tensor { device := device, shape := #[1, frames], dtype := .Int64 } :=
    let row := rows[b]
    have e : row.frames + (frames - row.frames) = frames := by have : row.frames ≤ frames := hFrames b; omega
    let rest := frames - row.frames
    (((Tensor.cat row.features (Tensor.zeros #[1, melBins, rest] (device := device)) 2)).reshape
        #[1, melBins, frames] (by simp [rest, e]),
     ((Tensor.cat row.featureMask (Tensor.toInt64 (Tensor.zeros #[1, rest] (device := device))) 1)).reshape
        #[1, frames] (by simp [rest, e]))
  { seq, frames
    inputIds := (flat.reshape #[k, seq] (by simp)).to device
    features := Tensor.reshape (Tensor.catVector (Vector.ofFn fun b => (padded b).1) 0 (by simp; omega)) #[k, melBins, frames] (by simp)
    featureMask := Tensor.reshape (Tensor.catVector (Vector.ofFn fun b => (padded b).2) 0 (by simp; omega)) #[k, frames] (by simp)
    pad :=
      let pad : Vector (Fin seq) k := Vector.ofFn fun b => ⟨seq - rows[b].ids.size, by have := rows[b].nonempty; omega⟩
      if pad.all (·.val == 0) then none else some pad }

/-- Transcriptions of `rows` decoded as one batch. -/
private def transcribeBatchRows
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    {k : Nat}
    (rows : Vector (BatchRow (device := device) cfg.thinkerConfig.textConfig.vocabSize preprocessor.featureSize) k)
    (hk : 0 < k)
    (maxNewTokens : Nat)
    (eosTokenIds : Array UInt32)
    : IO (Vector ASRTranscription k) := do
  let inputs := BatchInputs.ofRows rows hk
  let ⟨outSeq, outIds⟩ ←
    model.generateGreedy inputs.inputIds
      (inputFeatures := some (Tensor.reshape inputs.features #[k, cfg.thinkerConfig.audioConfig.numMelBins, inputs.frames] (by simp [hMel])))
      (featureAttentionMask := some inputs.featureMask)
      (maxNewTokens := maxNewTokens)
      (eosTokenIds := eosTokenIds)
      (pad := inputs.pad)
  let raws ← decodeGeneratedTextsBatch tok (seq := inputs.seq) outSeq outIds
  pure <| Vector.ofFn fun b =>
    let (language, text) := parseAsrOutput raws[b] rows[b].forceLanguage
    { language, text, timeStamps := none }

/-- Transcriptions of `items` decoded as one batch, or `none` when an audio is
longer than one chunk. -/
private def tryTranscribeBatch
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (items : Array BatchItem)
    (maxNewTokens : Nat)
    (eosTokenIds : Array UInt32)
    : IO (Option (Array ASRTranscription)) := do
  let model := TensorStruct.detach model
  let rows ← items.mapM (prepareBatchRow model tok preprocessor)
  let some rows := rows.mapM id | return none
  if hk : 0 < rows.size then
    pure (some (← transcribeBatchRows model tok preprocessor hMel rows.toVector hk maxNewTokens eosTokenIds).toArray)
  else
    pure (some #[])

/-- Offline ASR for a batch of in-memory 16k mono waveforms. -/
def transcribeWaveforms
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audios16k : Array (Array Float))
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) := do
  let n := audios16k.size
  let ⟨ctxs, hCtxs⟩ ← broadcastBatch n "context" contexts (pure ⟨Array.replicate n "", by simp⟩)
  let ⟨langs, hLangs⟩ ← broadcastBatch n "language" languages (pure ⟨Array.replicate n none, by simp⟩)
  let items : Array BatchItem := Array.ofFn fun (i : Fin n) =>
    { audio := audios16k[i], context := ctxs[i]'(by omega), language := langs[i]'(by omega) }
  let mut out : Array ASRTranscription := Array.mkEmpty n
  let step := (effectiveBatchStep n maxInferenceBatchSize hBatch).val
  let mut off : Nat := 0
  while off < n do
    let hi := Nat.min n (off + step)
    let usedBatch ←
      if returnTimeStamps || forcedAligner.isSome then
        pure false
      else
        match (← tryTranscribeBatch model tok preprocessor hMel (items.extract off hi) maxNewTokens eosTokenIds) with
        | some rs =>
            out := out ++ rs
            pure true
        | none =>
            pure false
    if !usedBatch then
      for h : i in [off:hi] do
        have : i < n := Nat.lt_of_lt_of_le h.upper (Nat.min_le_left _ _)
        let r ← transcribeWaveform
          model tok preprocessor hMel audios16k[i]
          (forcedAligner := forcedAligner)
          (context := ctxs[i]'(by omega))
          (language := langs[i]'(by omega))
          (returnTimeStamps := returnTimeStamps)
          (maxNewTokens := maxNewTokens)
          (eosTokenIds := eosTokenIds)
        out := out.push r
    off := hi
  pure out

/-- Offline ASR from one WAV path. WAV is normalized/resampled to 16k first. -/
def transcribeWav
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (wavPath : String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription := do
  let wav16k ← Audio.normalizeAudioTo16kFromWav wavPath
  transcribeWaveform
    model tok preprocessor hMel wav16k forcedAligner context language returnTimeStamps maxNewTokens eosTokenIds

/-- Offline ASR from one unified audio input.
    Supports path/URL/base64/in-memory waveform+sample-rate forms. -/
def transcribeAudioInput
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audio : ASRAudioInput)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription := do
  let wav16k ← normalizeAudioInputTo16k audio
  transcribeWaveform
    model tok preprocessor hMel wav16k forcedAligner context language returnTimeStamps maxNewTokens eosTokenIds

/-- Offline ASR from string source with auto-detection:
    local path / URL / base64 payload. -/
def transcribeAudioSource
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (source : String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription :=
  transcribeAudioInput
    model
    tok
    preprocessor hMel
    (ASRAudioInput.ofStringAuto source)
    forcedAligner
    context
    language
    returnTimeStamps
    maxNewTokens
    eosTokenIds

/-- Offline ASR from WAV paths. WAVs are normalized/resampled to 16k first. -/
def transcribeWavs
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (wavPaths : Array String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) := do
  let mut audios16k : Array (Array Float) := Array.mkEmpty wavPaths.size
  for p in wavPaths do
    audios16k := audios16k.push (← Audio.normalizeAudioTo16kFromWav p)
  transcribeWaveforms
    model
    tok
    preprocessor hMel
    audios16k
    forcedAligner
    contexts
    languages
    maxInferenceBatchSize
    hBatch
    returnTimeStamps
    maxNewTokens
    eosTokenIds

/-- Offline ASR from unified audio input batch.
    Inputs can mix path/URL/base64/in-memory waveform forms. -/
def transcribeAudioInputs
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audios : Array ASRAudioInput)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) := do
  let mut audios16k : Array (Array Float) := Array.mkEmpty audios.size
  for a in audios do
    audios16k := audios16k.push (← normalizeAudioInputTo16k a)
  transcribeWaveforms
    model
    tok
    preprocessor hMel
    audios16k
    forcedAligner
    contexts
    languages
    maxInferenceBatchSize
    hBatch
    returnTimeStamps
    maxNewTokens
    eosTokenIds

/-- Offline ASR from string sources with auto-detection per source string. -/
def transcribeAudioSources
    {cfg : Qwen3ASRConfig}
    (model : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (sources : Array String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) :=
  transcribeAudioInputs
    model
    tok
    preprocessor hMel
    (sources.map ASRAudioInput.ofStringAuto)
    forcedAligner
    contexts
    languages
    maxInferenceBatchSize
    hBatch
    returnTimeStamps
    maxNewTokens
    eosTokenIds

namespace Qwen3ForcedAligner

def loadFromPretrained
    (source : String)
    (device : Device)
    (revision : String := "main")
    (cacheDir : String := Hub.defaultCacheDir) : IO Qwen3ForcedAligner := do
  let modelDir ← Pretrained.resolvePretrainedDir source {
    revision := revision
    cacheDir := cacheDir
    includeTokenizer := true
    includePreprocessor := true
  }
  let cfg ← Qwen3ASRConfig.loadFromPretrainedDir modelDir
  if !ThinkerConfig.isForcedAligner cfg.thinkerConfig then
    throw <| IO.userError
      s!"Requested aligner source is not a forced-aligner checkpoint (model_type={cfg.thinkerConfig.modelType})"
  let tok ← Tyr.Tokenizer.ByteLevelBPETokenizer.load modelDir
  let preprocessor ← Audio.LogMelConfig.loadFromPretrainedDir modelDir (requiredSamplingRate := some 16000)
  let ⟨melBinsMatch⟩ ← if h : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins then
      pure (PLift.up h)
    else throw (IO.userError s!"Qwen3 forced-aligner preprocessor feature_size {preprocessor.featureSize} does not match num_mel_bins {cfg.thinkerConfig.audioConfig.numMelBins}")
  let ⟨dtype, model⟩ ← Qwen3ASRForConditionalGeneration.loadSharded modelDir cfg device
  pure { cfg, device, dtype, model, tok, preprocessor, melBinsMatch }

private def validateAlignLanguage (aligner : Qwen3ForcedAligner) (language : String) : IO String := do
  let ln ← IO.ofExcept (normalizeLanguageName language)
  IO.ofExcept (validateLanguage aligner.cfg.supportLanguages ln)
  pure ln

/-- Align one 16k mono waveform against transcript text/language. -/
def alignWaveform
    (aligner : Qwen3ForcedAligner)
    (audio16k : Array Float)
    (text : String)
    (language : String)
    : IO ForcedAlignResult := do
  let dev := modelDevice aligner.model
  let ln ← validateAlignLanguage aligner language
  let trimmed := text.trimAscii.toString
  if trimmed.isEmpty then
    pure { items := #[] }
  else
    let preCfg : Audio.LogMelConfig := { aligner.preprocessor with returnAttentionMask := true }
    let ⟨frames, frontendOut⟩ ← Audio.logMelFeaturesDynamic
      preCfg
      audio16k
      (minSeconds := minAsrInputSeconds)
      (maxSeconds := some maxForceAlignInputSeconds)
      (device := dev)
    let audioLen ← extractAudioLenFromFeatureMask (frames := frames) frontendOut.featureAttentionMask
    match (← alignSingleWithModel aligner.model aligner.tok trimmed ln frontendOut (congrArg Subtype.val aligner.melBinsMatch) audioLen) with
    | some r => pure r
    | none => pure { items := #[] }

/-- Align one unified audio input against transcript text/language. -/
def alignAudioInput
    (aligner : Qwen3ForcedAligner)
    (audio : ASRAudioInput)
    (text : String)
    (language : String)
    : IO ForcedAlignResult := do
  let wav16k ← normalizeAudioInputTo16k audio
  alignWaveform aligner wav16k text language

/-- Upstream-style align entrypoint alias on unified audio input. -/
def align
    (aligner : Qwen3ForcedAligner)
    (audio : ASRAudioInput)
    (text : String)
    (language : String)
    : IO ForcedAlignResult :=
  alignAudioInput aligner audio text language

/-- Align a batch of 16k mono waveforms with optional throughput chunking. -/
def alignWaveforms
    (aligner : Qwen3ForcedAligner)
    (audios16k : Array (Array Float))
    (texts : Array String)
    (languages : Array String)
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    : IO (Array ForcedAlignResult) := do
  let n := audios16k.size
  let ⟨ts, hTs⟩ ← broadcastBatch n "text" texts
    (throw <| IO.userError "Forced aligner requires non-empty text input")
  let ⟨ls, hLs⟩ ← broadcastBatch n "language" languages
    (throw <| IO.userError "Forced aligner requires non-empty language input")
  let step := (effectiveBatchStep n maxInferenceBatchSize hBatch).val
  let mut out : Array ForcedAlignResult := Array.mkEmpty n
  let mut off : Nat := 0
  while off < n do
    let hi := Nat.min n (off + step)
    for h : i in [off:hi] do
      have : i < n := Nat.lt_of_lt_of_le h.upper (Nat.min_le_left _ _)
      out := out.push (← alignWaveform aligner audios16k[i] (ts[i]'(by omega)) (ls[i]'(by omega)))
    off := hi
  pure out

/-- Align a batch of unified audio inputs with optional throughput chunking. -/
def alignAudioInputs
    (aligner : Qwen3ForcedAligner)
    (audios : Array ASRAudioInput)
    (texts : Array String)
    (languages : Array String)
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    : IO (Array ForcedAlignResult) := do
  let n := audios.size
  let ⟨ts, hTs⟩ ← broadcastBatch n "text" texts
    (throw <| IO.userError "Forced aligner requires non-empty text input")
  let ⟨ls, hLs⟩ ← broadcastBatch n "language" languages
    (throw <| IO.userError "Forced aligner requires non-empty language input")
  let step := (effectiveBatchStep n maxInferenceBatchSize hBatch).val
  let mut out : Array ForcedAlignResult := Array.mkEmpty n
  let mut off : Nat := 0
  while off < n do
    let hi := Nat.min n (off + step)
    for h : i in [off:hi] do
      have : i < audios.size := Nat.lt_of_lt_of_le h.upper (Nat.min_le_left _ _)
      out := out.push (← alignAudioInput aligner audios[i] (ts[i]'(by omega)) (ls[i]'(by omega)))
    off := hi
  pure out

/-- Upstream-style batch align alias on unified audio input list. -/
def alignBatch
    (aligner : Qwen3ForcedAligner)
    (audios : Array ASRAudioInput)
    (texts : Array String)
    (languages : Array String)
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    : IO (Array ForcedAlignResult) :=
  alignAudioInputs aligner audios texts languages maxInferenceBatchSize hBatch

end Qwen3ForcedAligner

namespace Qwen3ASRForConditionalGeneration

/-- Method-style offline ASR for one waveform. -/
def transcribeWaveform
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audio16k : Array Float)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription :=
  Tyr.Qwen3ASR.transcribeWaveform
    m tok preprocessor hMel audio16k forcedAligner context language returnTimeStamps maxNewTokens eosTokenIds

/-- Method-style offline ASR for multiple waveforms. -/
def transcribeWaveforms
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audios16k : Array (Array Float))
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) :=
  Tyr.Qwen3ASR.transcribeWaveforms
    m tok preprocessor hMel audios16k forcedAligner contexts languages maxInferenceBatchSize hBatch returnTimeStamps maxNewTokens eosTokenIds

/-- Method-style offline ASR from one WAV path. -/
def transcribeWav
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (wavPath : String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription :=
  Tyr.Qwen3ASR.transcribeWav
    m tok preprocessor hMel wavPath forcedAligner context language returnTimeStamps maxNewTokens eosTokenIds

/-- Method-style offline ASR from one unified audio input. -/
def transcribeAudioInput
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audio : ASRAudioInput)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription :=
  Tyr.Qwen3ASR.transcribeAudioInput
    m tok preprocessor hMel audio forcedAligner context language returnTimeStamps maxNewTokens eosTokenIds

/-- Method-style offline ASR from string source with auto-detection. -/
def transcribeAudioSource
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (source : String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (context : String := "")
    (language : Option String := none)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO ASRTranscription :=
  Tyr.Qwen3ASR.transcribeAudioSource
    m tok preprocessor hMel source forcedAligner context language returnTimeStamps maxNewTokens eosTokenIds

/-- Method-style offline ASR from WAV paths. -/
def transcribeWavs
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (wavPaths : Array String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) :=
  Tyr.Qwen3ASR.transcribeWavs
    m tok preprocessor hMel wavPaths forcedAligner contexts languages maxInferenceBatchSize hBatch returnTimeStamps maxNewTokens eosTokenIds

/-- Method-style offline ASR from unified audio inputs. -/
def transcribeAudioInputs
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (audios : Array ASRAudioInput)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) :=
  Tyr.Qwen3ASR.transcribeAudioInputs
    m tok preprocessor hMel audios forcedAligner contexts languages maxInferenceBatchSize hBatch returnTimeStamps maxNewTokens eosTokenIds

/-- Method-style offline ASR from string sources with auto-detection. -/
def transcribeAudioSources
    (m : Qwen3ASRForConditionalGeneration (device := device) (dtype := dtype) cfg)
    (tok : Tyr.Tokenizer.ByteLevelBPETokenizer)
    (preprocessor : Audio.LogMelConfig)
    (hMel : preprocessor.featureSize = cfg.thinkerConfig.audioConfig.numMelBins)
    (sources : Array String)
    (forcedAligner : Option Qwen3ForcedAligner := none)
    (contexts : Array String := #[])
    (languages : Array (Option String) := #[])
    (maxInferenceBatchSize : Option Nat := none)
    (hBatch : ∀ k ∈ maxInferenceBatchSize, 0 < k := by decide)
    (returnTimeStamps : Bool := false)
    (maxNewTokens : Nat := 512)
    (eosTokenIds : Array UInt32 := defaultEosTokenIds)
    : IO (Array ASRTranscription) :=
  Tyr.Qwen3ASR.transcribeAudioSources
    m tok preprocessor hMel sources forcedAligner contexts languages maxInferenceBatchSize hBatch returnTimeStamps maxNewTokens eosTokenIds

end Qwen3ASRForConditionalGeneration

end Tyr.Qwen3ASR
