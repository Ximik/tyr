/-
  Tyr/Model/Qwen3ASR/ForcedAligner.lean

  Lean-native forced-aligner helpers for Qwen3-ASR:
  - text tokenization/placeholder preparation
  - timestamp monotonic fixup
  - conversion from thinker logits/output IDs to structured spans
-/
import Tyr.Core.Typed
import Tyr.Model.Qwen3ASR.Config

namespace Tyr.Qwen3ASR

variable {device : Device}
structure ForcedAlignItem where
  text : String
  startTime : Float
  endTime : Float
  deriving Repr

structure ForcedAlignResult where
  items : Array ForcedAlignItem
  deriving Repr

namespace Qwen3ForceAlignProcessor

private def isKeptChar (ch : Char) : Bool :=
  ch == '\'' || ch.isAlphanum

private def cleanToken (token : String) : String :=
  String.ofList (token.toList.filter isKeptChar)

private def isCjkChar (ch : Char) : Bool :=
  let code := ch.toNat
  (0x4E00 <= code && code <= 0x9FFF) ||
  (0x3400 <= code && code <= 0x4DBF) ||
  (0x20000 <= code && code <= 0x2A6DF) ||
  (0x2A700 <= code && code <= 0x2B73F) ||
  (0x2B740 <= code && code <= 0x2B81F) ||
  (0x2B820 <= code && code <= 0x2CEAF) ||
  (0xF900 <= code && code <= 0xFAFF)

private def splitSegmentWithChinese (seg : String) : Array String :=
  Id.run do
    let mut out : Array String := #[]
    let mut buf : Array Char := #[]
    for ch in seg.toList do
      if isCjkChar ch then
        if !buf.isEmpty then
          out := out.push (String.ofList buf.toList)
          buf := #[]
        out := out.push (String.singleton ch)
      else
        buf := buf.push ch
    if !buf.isEmpty then
      out := out.push (String.ofList buf.toList)
    out

private def isJapaneseChar (ch : Char) : Bool :=
  let code := ch.toNat
  isCjkChar ch ||
  (0x3040 <= code && code <= 0x309F) ||  -- Hiragana
  (0x30A0 <= code && code <= 0x30FF) ||  -- Katakana
  (0x31F0 <= code && code <= 0x31FF) ||  -- Katakana Phonetic Extensions
  (0xFF66 <= code && code <= 0xFF9D)     -- Halfwidth Katakana

private def isKoreanChar (ch : Char) : Bool :=
  let code := ch.toNat
  (0xAC00 <= code && code <= 0xD7AF) ||  -- Hangul Syllables
  (0x1100 <= code && code <= 0x11FF) ||  -- Hangul Jamo
  (0x3130 <= code && code <= 0x318F) ||  -- Hangul Compatibility Jamo
  (0xA960 <= code && code <= 0xA97F) ||  -- Hangul Jamo Extended-A
  (0xD7B0 <= code && code <= 0xD7FF)     -- Hangul Jamo Extended-B

private def tokenizeScriptMixed (text : String) (isScriptChar : Char → Bool) : Array String :=
  Id.run do
    let mut out : Array String := #[]
    let mut buf : Array Char := #[]
    for ch in text.toList do
      if isScriptChar ch then
        if !buf.isEmpty then
          let tok := cleanToken (String.ofList buf.toList)
          if !tok.isEmpty then
            out := out.push tok
          buf := #[]
        out := out.push (String.singleton ch)
      else if isKeptChar ch then
        buf := buf.push ch
      else
        if !buf.isEmpty then
          let tok := cleanToken (String.ofList buf.toList)
          if !tok.isEmpty then
            out := out.push tok
          buf := #[]
    if !buf.isEmpty then
      let tok := cleanToken (String.ofList buf.toList)
      if !tok.isEmpty then
        out := out.push tok
    out

def tokenizeSpaceLang (text : String) : Array String :=
  Id.run do
    let mut out : Array String := #[]
    for seg in text.splitOn " " do
      let cleaned := cleanToken seg
      if !cleaned.isEmpty then
        for tok in splitSegmentWithChinese cleaned do
          if !tok.isEmpty then
            out := out.push tok
    out

/-- Encode text into forced-aligner prompt tokens.
    Uses language-specific segmentation strategy for Japanese/Korean. -/
def encodeTimestampText (text : String) (language : String) : Array String × String :=
  let lang := language.trimAscii.toString.toLower
  let wordList :=
    if lang == "japanese" then
      tokenizeScriptMixed text isJapaneseChar
    else if lang == "korean" then
      tokenizeScriptMixed text isKoreanChar
    else
      tokenizeSpaceLang text
  let inter := "<timestamp><timestamp>".intercalate wordList.toList
  let body := if inter.isEmpty then "<timestamp><timestamp>" else inter ++ "<timestamp><timestamp>"
  let inputText := "<|audio_start|><|audio_pad|><|audio_end|>" ++ body
  (wordList, inputText)

private def nextNormalIndex {n : Nat} (isNormal : Vector Bool n) (j : Nat) (hj : j ≤ n) :
    {k : Nat // k ≤ n} :=
  if h : j < n then
    if isNormal[j] then ⟨j, hj⟩ else nextNormalIndex isNormal (j + 1) h
  else
    ⟨j, hj⟩
termination_by n - j

/-- Port of reference monotonic timestamp repair (`fix_timestamp`). -/
def fixTimestamp (data : Array UInt64) : Array UInt64 :=
  if hEmpty : data.size = 0 then
    #[]
  else
    Id.run do
      let n := data.size
      let mut dp : Vector Nat n := Vector.replicate n 1
      let mut parent : Vector (Option (Fin n)) n := Vector.replicate n none

      for hi : i in [1:n] do
        have hi : i < n := hi.upper
        for hj : j in [:i] do
          have hj : j < n := Nat.lt_trans hj.upper hi
          if data[j] <= data[i] then
            let cand := dp[j] + 1
            if cand > dp[i] then
              dp := dp.set i cand
              parent := parent.set i (some ⟨j, hj⟩)

      let mut maxLen : Nat := 0
      let mut maxIdx : Fin n := ⟨0, by omega⟩
      for hi : i in [:n] do
        let v := dp[i]'hi.upper
        if v > maxLen then
          maxLen := v
          maxIdx := ⟨i, hi.upper⟩

      let mut isNormal : Vector Bool n := Vector.replicate n false
      let mut idx : Option (Fin n) := some maxIdx
      while true do
        match idx with
        | none => break
        | some k =>
          isNormal := isNormal.set k true
          idx := parent[k]

      let mut result : Vector UInt64 n := ⟨data, rfl⟩
      let mut leftVal : Option UInt64 := none
      let mut i : Nat := 0
      while hi : i < n do
        if isNormal[i] then
          leftVal := some result[i]
          i := i + 1
        else
          let ⟨j, hj⟩ := nextNormalIndex isNormal i (by omega)
          let anomalyCount := j - i
          let rightVal := if h : j < n then some result[j] else none

          if anomalyCount <= 2 then
            for hk : k in [i:j] do
              have hk : k < n := Nat.lt_of_lt_of_le hk.upper hj
              let v :=
                match leftVal, rightVal with
                | none, some r => r
                | some l, none => l
                | some l, some r =>
                  let dl := k - (i - 1)
                  let dr := j - k
                  if dl <= dr then l else r
                | none, none => result[k]
              result := result.set k v
          else
            match leftVal, rightVal with
            | some l, some r =>
              let steps := anomalyCount + 1
              for hk : k in [i:j] do
                have hk : k < n := Nat.lt_of_lt_of_le hk.upper hj
                let numer := (r - l) * (k - i + 1).toUInt64
                let v := l + (numer / steps.toUInt64)
                result := result.set k v
            | some l, none =>
              for hk : k in [i:j] do
                have hk : k < n := Nat.lt_of_lt_of_le hk.upper hj
                result := result.set k l
            | none, some r =>
              for hk : k in [i:j] do
                have hk : k < n := Nat.lt_of_lt_of_le hk.upper hj
                result := result.set k r
            | none, none =>
              pure ()
          i := j

      result.toArray

def parseTimestamp (wordList : Array String) (timestampMs : Array UInt64) : ForcedAlignResult :=
  Id.run do
    let needed := wordList.size * 2
    let fixed0 :=
      if timestampMs.size >= needed then
        fixTimestamp (timestampMs[:needed].toArray)
      else
        fixTimestamp timestampMs
    let fixed :=
      if fixed0.size >= needed then
        fixed0
      else
        Id.run do
          let mut out := fixed0
          let padVal := out.getD (out.size - 1) 0
          for _ in [:needed - out.size] do
            out := out.push padVal
          out
    let mut items : Array ForcedAlignItem := #[]
    for i in [:wordList.size] do
      let s := fixed.getD (i * 2) 0
      let e := fixed.getD (i * 2 + 1) s
      items := items.push { text := wordList.getD i "", startTime := s.toFloat / 1000.0, endTime := e.toFloat / 1000.0 }
    pure { items }

end Qwen3ForceAlignProcessor

private def extractTimestampRows {batch seq : Nat}
    (inputIds : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    (outputIds : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    (timestampTokenId : UInt32)
    (timestampSegmentTime : Float)
    : Vector (Array UInt64) batch :=
  let inFlat : Tensor { device := device, shape := #[batch * seq], dtype := .Int64 } := Tensor.reshape (Tensor.toInt64 inputIds) #[batch * seq]
  let outFlat : Tensor { device := device, shape := #[batch * seq], dtype := .Int64 } := Tensor.reshape (Tensor.toInt64 outputIds) #[batch * seq]
  let inVals : Vector UInt64 (batch * seq) := (Tensor.toUInt64Vector inFlat).cast (by simp)
  let outVals : Vector UInt64 (batch * seq) := (Tensor.toUInt64Vector outFlat).cast (by simp)
  Vector.ofFn fun b => Id.run do
    let mut ts : Array UInt64 := #[]
    for h : t in [:seq] do
      have : b.val * seq + t < batch * seq := by
        have := b.isLt; have ht : t < seq := h.upper
        calc b.val * seq + t < b.val * seq + seq := by omega
          _ = (b.val + 1) * seq := by rw [Nat.succ_mul]
          _ ≤ batch * seq := Nat.mul_le_mul_right _ (by omega)
      let k := b.val * seq + t
      if inVals[k] == timestampTokenId.toUInt64 then
        ts := ts.push (outVals[k].toFloat * timestampSegmentTime).toUInt64
    ts

def alignFromOutputIds {batch seq : Nat}
    (inputIds : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    (outputIds : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    (wordLists : Vector (Array String) batch)
    (timestampTokenId : UInt32)
    (timestampSegmentTime : Float := 1.0)
    : Vector ForcedAlignResult batch :=
  wordLists.zipWith Qwen3ForceAlignProcessor.parseTimestamp
    (extractTimestampRows inputIds outputIds timestampTokenId timestampSegmentTime)

def alignFromLogits {batch seq vocab : Nat} {dtype : DType} [DType.Ordered dtype] [DType.NonBool dtype]
    (inputIds : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    (logits : Tensor { device := device, shape := #[batch, seq, vocab], dtype := dtype })
    (hVocab : 0 < vocab)
    (wordLists : Vector (Array String) batch)
    (timestampTokenId : UInt32)
    (timestampSegmentTime : Float := 1.0)
    : Vector ForcedAlignResult batch :=
  let indices := Tensor.argmax logits 2 (_nonempty := by simpa using hVocab)
  alignFromOutputIds inputIds (indices.toTensor.reshape #[batch, seq]) wordLists timestampTokenId timestampSegmentTime

end Tyr.Qwen3ASR
