/-
  Tyr/Model/KittenTTS/Config.lean

  Configuration for a Lean4 KittenTTS port.
  This mirrors the upstream model at the level needed for inference:
  - ALBERT-style phoneme encoder
  - duration / prosody predictor
  - AdaIN decoder
  - lightweight generator configuration
 -/
import Tyr.Core.FFI.Basic

namespace Tyr.KittenTTS

structure AlbertConfig where
  numHiddenLayers : Nat := 12
  numAttentionHeads : PosNat := 12
  hiddenSize : Nat := 768
  intermediateSize : Nat := 3072
  maxPositionEmbeddings : Nat := 512
  embeddingSize : Nat := 128
  innerGroupNum : Nat := 1
  numHiddenGroups : PosNat := 1
  typeVocabSize : PosNat := 2
  layerNormEps : Float := 1e-12
  /-- Layers split evenly across the groups; checked when the config is built. -/
  hiddenGroupsValid : numHiddenGroups.val ∣ numHiddenLayers := by decide
  /-- The hidden size splits evenly across the heads; checked when the config is built. -/
  headsDivide : numAttentionHeads.val ∣ hiddenSize := by decide
  /-- Layer norms divide by `sqrt (var + eps)`; checked when the config is built. -/
  layerNormEpsPos : 0 < layerNormEps := by native_decide
  deriving Repr


namespace AlbertConfig

def headDim (cfg : AlbertConfig) : Nat :=
  cfg.hiddenSize / cfg.numAttentionHeads

@[simp] def allHeadSize (cfg : AlbertConfig) : Nat :=
  cfg.numAttentionHeads * cfg.headDim

def layersPerGroup (cfg : AlbertConfig) : Nat :=
  cfg.numHiddenLayers / cfg.numHiddenGroups

end AlbertConfig

private theorem foldl_mul_acc (l : List Nat) (acc : Nat) :
    l.foldl (· * ·) acc = acc * l.foldl (· * ·) 1 := by
  induction l generalizing acc with
  | nil => simp
  | cons x xs ih => simp only [List.foldl]; rw [ih, ih (1 * x)]; simp [Nat.mul_assoc]

private theorem foldl_mul_append (a b : List Nat) :
    (a ++ b).foldl (· * ·) 1 = a.foldl (· * ·) 1 * b.foldl (· * ·) 1 := by
  rw [List.foldl_append, foldl_mul_acc b]

private theorem foldl_mul_pos (l : List Nat) (h : ∀ x ∈ l, 0 < x) : 0 < l.foldl (· * ·) 1 := by
  induction l with
  | nil => simp
  | cons x xs ih =>
    rw [List.foldl, foldl_mul_acc]
    exact Nat.mul_pos (by simpa using h x (by simp)) (ih fun y hy => h y (by simp [hy]))

/-- An upsample stage: a transposed convolution of `kernel` that maps `L`
frames to `L * rate`, the excess `kernel - rate` split as padding. -/
structure UpsampleStageConfig where
  rate : Nat
  kernel : Nat
  /-- The rate exceeds one, the kernel is at least the rate and their difference is even. -/
  valid : 1 < rate ∧ rate ≤ kernel ∧ 2 ∣ kernel - rate := by decide
  deriving Repr

/-- A residual block: an odd kernel, so that its padded convolutions keep the
frame count, and one positive dilation per unit. -/
structure ResBlockConfig where
  kernel : Nat
  dilations : Vector Nat 3
  kernelOdd : kernel % 2 = 1 := by decide
  dilationsPos : ∀ m : Fin 3, 0 < dilations[m.val] := by decide
  deriving Repr

structure GeneratorConfig where
  resblocks : Array ResBlockConfig :=
    #[{ kernel := 3, dilations := #v[1, 3, 5] }, { kernel := 7, dilations := #v[1, 3, 5] },
      { kernel := 11, dilations := #v[1, 3, 5] }]
  stages : Array UpsampleStageConfig := #[{ rate := 10, kernel := 20 }, { rate := 6, kernel := 12 }]
  upsampleInitialChannel : Nat := 512
  genIstftNFft : PosNat := 20
  genIstftHopSize : PosNat := 5
  harmonicCount : Nat := 8
  /-- Checked when the config is built. -/
  stagesNonempty : 0 < stages.size := by decide
  /-- Checked when the config is built. -/
  resblocksNonempty : 0 < resblocks.size := by decide
  /-- Every upsample stage halves the channels and keeps at least one; checked when the config is built. -/
  channelsValid : 2 ^ stages.size ≤ upsampleInitialChannel := by decide
  /-- The iSTFT has an even FFT size, so its `nFft + 2` channels split into two `nFft / 2 + 1`
      halves; checked when the config is built. -/
  istftEven : 2 ∣ genIstftNFft.val := by decide
  /-- The iSTFT overlap-adds Hann windows of `genIstftNFft`, whose first sample is zero, so
      consecutive frames must overlap; checked when the config is built. -/
  istftOverlap : genIstftHopSize.val < genIstftNFft.val := by decide
  deriving Repr

namespace GeneratorConfig

def rate (cfg : GeneratorConfig) (i : Nat) (h : i < cfg.stages.size) : Nat :=
  cfg.stages[i].rate

def upKernel (cfg : GeneratorConfig) (i : Nat) (h : i < cfg.stages.size) : Nat :=
  cfg.stages[i].kernel

def resKernel (cfg : GeneratorConfig) (j : Nat) (h : j < cfg.resblocks.size) : Nat :=
  cfg.resblocks[j].kernel

def resDilation (cfg : GeneratorConfig) (j : Nat) (h : j < cfg.resblocks.size) (m : Fin 3) : Nat :=
  cfg.resblocks[j].dilations[m.val]

theorem resKernel_odd (cfg : GeneratorConfig) {j : Nat} (h : j < cfg.resblocks.size) :
    cfg.resKernel j h % 2 = 1 :=
  cfg.resblocks[j].kernelOdd

/-- The stage rates in order. -/
def rates (cfg : GeneratorConfig) : List Nat :=
  cfg.stages.toList.map (·.rate)

def totalUpsample (cfg : GeneratorConfig) : Nat :=
  cfg.rates.foldl (· * ·) 1

def sourceUpsample (cfg : GeneratorConfig) : Nat :=
  totalUpsample cfg * cfg.genIstftHopSize

def freqBins (cfg : GeneratorConfig) : Nat :=
  cfg.genIstftNFft / 2 + 1

@[simp] def stftFeatureChannels (cfg : GeneratorConfig) : Nat :=
  2 * freqBins cfg

instance (cfg : GeneratorConfig) : NeZero cfg.stftFeatureChannels := ⟨by simp [freqBins]⟩

def finalChannels (cfg : GeneratorConfig) : Nat :=
  cfg.upsampleInitialChannel / 2 ^ cfg.stages.size

def prefixUpsample (cfg : GeneratorConfig) (count : Nat) : Nat :=
  (cfg.rates.take count).foldl (· * ·) 1

def suffixUpsample (cfg : GeneratorConfig) (start : Nat) : Nat :=
  (cfg.rates.drop start).foldl (· * ·) 1

theorem prefix_mul_suffix (cfg : GeneratorConfig) (c : Nat) :
    cfg.prefixUpsample c * cfg.suffixUpsample c = cfg.totalUpsample := by
  unfold prefixUpsample suffixUpsample totalUpsample
  rw [← foldl_mul_append, List.take_append_drop]

private theorem rates_pos (cfg : GeneratorConfig) : ∀ x ∈ cfg.rates, 0 < x := by
  intro x hx
  obtain ⟨stage, _, rfl⟩ := List.mem_map.mp hx
  have := stage.valid.1
  omega

theorem prefix_pos (cfg : GeneratorConfig) (c : Nat) : 0 < cfg.prefixUpsample c :=
  foldl_mul_pos _ fun x hx => cfg.rates_pos x (List.mem_of_mem_take hx)

theorem suffix_pos (cfg : GeneratorConfig) (s : Nat) : 0 < cfg.suffixUpsample s :=
  foldl_mul_pos _ fun x hx => cfg.rates_pos x (List.mem_of_mem_drop hx)

theorem prefix_succ (cfg : GeneratorConfig) {i : Nat} (h : i < cfg.stages.size) :
    cfg.prefixUpsample (i + 1) = cfg.prefixUpsample i * cfg.rate i h := by
  unfold prefixUpsample rate rates
  rw [List.take_add_one, foldl_mul_append]
  simp [h]

theorem suffix_eq (cfg : GeneratorConfig) {s : Nat} (h : s < cfg.stages.size) :
    cfg.suffixUpsample s = cfg.rate s h * cfg.suffixUpsample (s + 1) := by
  unfold suffixUpsample rate rates
  rw [List.drop_eq_getElem_cons (by simpa using h), List.foldl, foldl_mul_acc]
  simp

theorem prefix_size (cfg : GeneratorConfig) :
    cfg.prefixUpsample cfg.stages.size = cfg.totalUpsample := by
  unfold prefixUpsample totalUpsample
  rw [show cfg.stages.size = cfg.rates.length by simp [rates], List.take_length]

theorem rate_gt_one (cfg : GeneratorConfig) {i : Nat} (h : i < cfg.stages.size) : 1 < cfg.rate i h :=
  cfg.stages[i].valid.1

theorem suffix_ge_two (cfg : GeneratorConfig) {s : Nat} (h : s < cfg.stages.size) :
    2 ≤ cfg.suffixUpsample s := by
  rw [cfg.suffix_eq h]
  calc 2 ≤ cfg.rate s h := cfg.rate_gt_one h
    _ ≤ _ := Nat.le_mul_of_pos_right _ (cfg.suffix_pos _)

def stageInChannels (cfg : GeneratorConfig) (idx : Nat) : Nat :=
  cfg.upsampleInitialChannel / 2 ^ idx

def stageOutChannels (cfg : GeneratorConfig) (idx : Nat) : Nat :=
  cfg.upsampleInitialChannel / 2 ^ (idx + 1)

theorem stageInChannels_pos (cfg : GeneratorConfig) {i : Nat} (hi : i ≤ cfg.stages.size) :
    0 < cfg.stageInChannels i := by
  unfold stageInChannels
  exact Nat.div_pos (Nat.le_trans (Nat.pow_le_pow_right (by decide) hi) cfg.channelsValid) (Nat.two_pow_pos _)

theorem stageOutChannels_pos (cfg : GeneratorConfig) {i : Nat} (hi : i < cfg.stages.size) :
    0 < cfg.stageOutChannels i := by
  unfold stageOutChannels
  exact Nat.div_pos (Nat.le_trans (Nat.pow_le_pow_right (by decide) hi) cfg.channelsValid) (Nat.two_pow_pos _)

instance (cfg : GeneratorConfig) : NeZero cfg.finalChannels :=
  ⟨Nat.pos_iff_ne_zero.mp (Nat.div_pos cfg.channelsValid (Nat.two_pow_pos _))⟩

theorem stageInChannels_zero (cfg : GeneratorConfig) :
    cfg.stageInChannels 0 = cfg.upsampleInitialChannel := by
  simp [stageInChannels]

theorem finalChannels_last (cfg : GeneratorConfig) {i : Nat} (h : i + 1 = cfg.stages.size) :
    cfg.finalChannels = cfg.stageOutChannels i := by
  simp [finalChannels, stageOutChannels, ← h]

def stageInFrames (cfg : GeneratorConfig) (baseFrames : Nat) (idx : Nat) : Nat :=
  baseFrames * prefixUpsample cfg idx

def stageUpsampledFrames (cfg : GeneratorConfig) (baseFrames : Nat) (idx : Nat) : Nat :=
  baseFrames * prefixUpsample cfg (idx + 1)

@[simp] def harFrames (cfg : GeneratorConfig) (baseFrames : Nat) : Nat :=
  totalUpsample cfg * baseFrames + 1

def stageOutFrames (cfg : GeneratorConfig) (baseFrames : Nat) (idx : Nat) : Nat :=
  if idx + 1 < cfg.stages.size then
    stageUpsampledFrames cfg baseFrames idx
  else
    harFrames cfg baseFrames

def waveSamples (cfg : GeneratorConfig) (baseFrames : Nat) : Nat :=
  baseFrames * sourceUpsample cfg

theorem waveSamples_pos (cfg : GeneratorConfig) {baseFrames : Nat} (hb : 0 < baseFrames) :
    0 < cfg.waveSamples baseFrames :=
  Nat.mul_pos hb (Nat.mul_pos (cfg.prefix_size ▸ cfg.prefix_pos _) cfg.genIstftHopSize.property)

def noiseStride (cfg : GeneratorConfig) (idx : Nat) : Nat :=
  if idx + 1 < cfg.stages.size then
    suffixUpsample cfg (idx + 1)
  else
    1

def noiseKernel (cfg : GeneratorConfig) (idx : Nat) : Nat :=
  if idx + 1 < cfg.stages.size then
    2 * noiseStride cfg idx
  else
    1

def noisePadding (cfg : GeneratorConfig) (idx : Nat) : Nat :=
  if idx + 1 < cfg.stages.size then
    (noiseStride cfg idx + 1) / 2
  else
    0

end GeneratorConfig

structure KittenTTSConfig where
  hiddenDim : PosNat := 512
  maxConvDim : PosNat := 512
  maxDur : PosNat := 50
  nLayer : Nat := 3
  nToken : Nat := 178
  styleDim : Nat := 128
  textEncoderKernelSize : Nat := 5
  asrResDim : PosNat := 64
  decoderOutDim : Nat := 0
  sampleRate : PosNat := 24000
  plbert : AlbertConfig := {}
  generator : GeneratorConfig := {}
  /-- The bidirectional LSTMs emit `2 * (hiddenDim / 2)` channels; checked when the config is built. -/
  hiddenDimEven : 2 ∣ hiddenDim.val := by decide
  /-- Text-encoder convolutions pad by half an odd kernel to keep the token count; checked when
      the config is built. -/
  textKernelOdd : textEncoderKernelSize % 2 = 1 := by decide
  /-- The decoder feeds the generator's first stage; checked when the config is built. -/
  decoderMatchesGenerator :
    (if decoderOutDim == 0 then generator.upsampleInitialChannel else decoderOutDim) =
      generator.upsampleInitialChannel := by decide
  deriving Repr

instance (cfg : KittenTTSConfig) : NeZero (cfg.hiddenDim.val / 2) :=
  ⟨by have := cfg.hiddenDim.property; have := cfg.hiddenDimEven; omega⟩


namespace KittenTTSConfig

def fullStyleDim (cfg : KittenTTSConfig) : Nat :=
  2 * cfg.styleDim

def decoderChannels (cfg : KittenTTSConfig) : Nat :=
  if cfg.decoderOutDim == 0 then cfg.generator.upsampleInitialChannel else cfg.decoderOutDim

instance (cfg : KittenTTSConfig) : NeZero cfg.decoderChannels := ⟨by
  have := Nat.le_trans (Nat.one_le_two_pow) cfg.generator.channelsValid
  unfold decoderChannels; split <;> simp_all <;> omega⟩

end KittenTTSConfig

end Tyr.KittenTTS
