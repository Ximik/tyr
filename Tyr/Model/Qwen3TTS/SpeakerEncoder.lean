/-
  Tyr/Model/Qwen3TTS/SpeakerEncoder.lean

  Lean4 port of the Qwen3-TTS speaker encoder (ECAPA-TDNN style):
  - TimeDelayNetBlock (Conv1d + ReLU)
  - Res2Net block
  - Squeeze-Excitation block
  - Attentive statistics pooling
  - Final 1x1 projection to speaker embedding
-/
import Tyr.Core.Typed.Neural
import Tyr.Model.Qwen3TTS.DTypes
import Tyr.Core.TensorStruct
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Model.Qwen3TTS.Config
import Tyr.Lib.Module.Init

namespace Tyr.Qwen3TTS

variable {device : Device} {dtype : RealFloatingDType}

private def initWeight (shape : Shape) (fanIn : Nat) : IO (Tensor { shape := shape, dtype := dtype.val, device := device }) :=
  Module.initWeight (device := device) shape fanIn dtype.val
private def initBias (shape : Shape) : IO (Tensor { shape := shape, dtype := dtype.val, device := device }) :=
  Module.initBias (device := device) shape dtype.val

private def c0 (cfg : SpeakerEncoderConfig) : Nat := cfg.encChannels.getD 0 512
private def c1 (cfg : SpeakerEncoderConfig) : Nat := cfg.encChannels.getD 1 512
private def c2 (cfg : SpeakerEncoderConfig) : Nat := cfg.encChannels.getD 2 512
private def c3 (cfg : SpeakerEncoderConfig) : Nat := cfg.encChannels.getD 3 512
private def c4 (cfg : SpeakerEncoderConfig) : Nat := cfg.encChannels.getD 4 1536

private def k0 (cfg : SpeakerEncoderConfig) : Nat := cfg.encKernelSizes.getD 0 5
private def k1 (cfg : SpeakerEncoderConfig) : Nat := cfg.encKernelSizes.getD 1 3
private def k2 (cfg : SpeakerEncoderConfig) : Nat := cfg.encKernelSizes.getD 2 3
private def k3 (cfg : SpeakerEncoderConfig) : Nat := cfg.encKernelSizes.getD 3 3
private def k4 (cfg : SpeakerEncoderConfig) : Nat := cfg.encKernelSizes.getD 4 1

private def d0 (cfg : SpeakerEncoderConfig) : Nat := cfg.encDilations.getD 0 1
private def d1 (cfg : SpeakerEncoderConfig) : Nat := cfg.encDilations.getD 1 2
private def d2 (cfg : SpeakerEncoderConfig) : Nat := cfg.encDilations.getD 2 3
private def d3 (cfg : SpeakerEncoderConfig) : Nat := cfg.encDilations.getD 3 4
private def d4 (cfg : SpeakerEncoderConfig) : Nat := cfg.encDilations.getD 4 1

private def mfaInChannels (cfg : SpeakerEncoderConfig) : Nat := c1 cfg + c2 cfg + c3 cfg

private instance (cfg : SpeakerEncoderConfig) : NeZero cfg.melDim := ⟨by have := cfg.channelsPos; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero cfg.encDim := ⟨by have := cfg.channelsPos; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero cfg.encAttentionChannels := ⟨by have := cfg.channelsPos; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero cfg.encSeChannels := ⟨by have := cfg.channelsPos; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero (c0 cfg) := ⟨by have := cfg.channelsPos; unfold c0; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero (c1 cfg) := ⟨by have := cfg.channelsPos; unfold c1; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero (c2 cfg) :=
  ⟨by have := cfg.channelsPos; have := cfg.residualChannels; unfold c2; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero (c3 cfg) :=
  ⟨by have := cfg.channelsPos; have := cfg.residualChannels; unfold c3; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero (mfaInChannels cfg) :=
  ⟨by have := cfg.channelsPos; unfold mfaInChannels c1; omega⟩
private instance (cfg : SpeakerEncoderConfig) : NeZero (c4 cfg) :=
  ⟨by have := cfg.channelsPos; have := cfg.mfaChannels; unfold c4; omega⟩

private def samePadding (kernelSize dilation : Nat) : Nat :=
  (dilation * (kernelSize - 1)) / 2

/-- Index read for padded position `i` (relative to the first frame) under
reflect padding; a pad longer than `frames - 1` keeps reflecting. -/
private def reflectFrame (frames : Nat) (i : Int) : Nat :=
  if frames ≤ 1 then 0 else
    let period := 2 * (frames - 1)
    let r := (i % (period : Int)).toNat
    if r < frames then r else period - r

private theorem reflectFrame_lt {frames : Nat} (hf : 1 < frames) (i : Int) :
    reflectFrame frames i < frames := by
  unfold reflectFrame
  have hP : (0 : Int) < (2 * (frames - 1) : Nat) := by omega
  have h1 := Int.emod_lt_of_pos i hP
  have h2 := Int.emod_nonneg i (Int.ne_of_gt hP)
  have h3 := Int.toNat_of_nonneg h2
  simp only [show ¬frames ≤ 1 by omega, if_false]
  split <;> omega

/-- `F.pad(x, (pad, pad), mode="reflect")` along the frame axis. -/
private def reflectPadFrames {batch channels frames : Nat}
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device }) (pad : Nat)
    (hf : 1 < frames) :
    Tensor { shape := #[batch, channels, frames + 2 * pad], dtype := dtype.val, device := device } :=
  if hp : pad = 0 then
    Tensor.reshape x #[batch, channels, frames + 2 * pad] (by simp [hp])
  else
    let column (i : Int) : Tensor { shape := #[batch, channels, 1], dtype := dtype.val, device := device } :=
      Tensor.slice x 2 (reflectFrame frames i) 1 (_bounds := by have := reflectFrame_lt hf i; simp; omega)
    let left := Tensor.catVector (Vector.ofFn (n := pad) fun ⟨j, _⟩ => column ((pad - j : Nat) : Int)) 2 (by simp; omega)
    let right := Tensor.catVector (Vector.ofFn (n := pad) fun ⟨j, _⟩ => column ((frames + j : Nat) : Int)) 2 (by simp; omega)
    Tensor.reshape (Tensor.cat (Tensor.cat left x 2) right 2) #[batch, channels, frames + 2 * pad]
      (by simp; congr 1; omega)

private def addBias3d {batch channels frames : Nat}
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device })
    (bias : Tensor { shape := #[channels], dtype := dtype.val, device := device }) : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } :=
  let b : Tensor { shape := #[1, channels, 1], dtype := dtype.val, device := device } := Tensor.reshape bias #[1, channels, 1]
  let be : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } := Tensor.broadcastTo b #[batch, channels, frames]
  Tensor.add x be

/-- TDNN block used throughout ECAPA speaker encoder: Conv1d + ReLU. -/
structure TimeDelayNetBlock (inChannels outChannels kernelSize dilation : Nat) (dtype : RealFloatingDType := float32DType) where
  weight : Tensor { shape := #[outChannels, inChannels, kernelSize], dtype := dtype.val, device := device }
  bias : Tensor { shape := #[outChannels], dtype := dtype.val, device := device }
  deriving TensorStruct, Nonempty

namespace TimeDelayNetBlock

def init (inChannels outChannels kernelSize dilation : Nat) (device : Device := .CPU) (dtype : RealFloatingDType := float32DType)
    : IO (TimeDelayNetBlock (dtype := dtype) (device := device) inChannels outChannels kernelSize dilation) := do
  let weight ← initWeight (device := device) #[outChannels, inChannels, kernelSize] inChannels
  let bias ← initBias (device := device) #[outChannels]
  pure { weight, bias }

def forward {batch frames inChannels outChannels kernelSize dilation : Nat}
    [NeZero inChannels] [NeZero outChannels]
    (m : TimeDelayNetBlock (dtype := dtype) (device := device) inChannels outChannels kernelSize dilation)
    (hSame : SameConv kernelSize dilation) (hf : 1 < frames)
    (x : Tensor { shape := #[batch, inChannels, frames], dtype := dtype.val, device := device }) : Tensor { shape := #[batch, outChannels, frames], dtype := dtype.val, device := device } :=
  have hPad : 2 * samePadding kernelSize dilation = dilation * (kernelSize - 1) := by
    obtain ⟨m, hm⟩ := hSame.2.2
    unfold samePadding
    rw [hm]
    omega
  have hlen : Shape.convLength (frames + 2 * samePadding kernelSize dilation) kernelSize 1 0 dilation
      = frames := by
    unfold Shape.convLength; omega
  let y : Tensor { shape := #[batch, outChannels, frames], dtype := dtype.val, device := device } :=
    Tensor.reshape (Tensor.conv1d (reflectPadFrames x (samePadding kernelSize dilation) hf) m.weight 1 0 dilation
        ⟨by omega, by decide, hSame.2.1, hSame.1, by omega⟩)
      #[batch, outChannels, frames] (by rw [hlen])
  Tensor.relu (addBias3d y m.bias)

end TimeDelayNetBlock

/-- SE block: channel-wise gating from global temporal summary. -/
structure SqueezeExcitationBlock (channels seChannels : Nat) (dtype : RealFloatingDType := float32DType) where
  conv1Weight : Tensor { shape := #[seChannels, channels, 1], dtype := dtype.val, device := device }
  conv1Bias : Tensor { shape := #[seChannels], dtype := dtype.val, device := device }
  conv2Weight : Tensor { shape := #[channels, seChannels, 1], dtype := dtype.val, device := device }
  conv2Bias : Tensor { shape := #[channels], dtype := dtype.val, device := device }
  deriving TensorStruct

namespace SqueezeExcitationBlock

def init (channels seChannels : Nat) (device : Device := .CPU) (dtype : RealFloatingDType := float32DType) : IO (SqueezeExcitationBlock (dtype := dtype) (device := device) channels seChannels) := do
  let conv1Weight ← initWeight (device := device) #[seChannels, channels, 1] channels
  let conv2Weight ← initWeight (device := device) #[channels, seChannels, 1] seChannels
  let conv1Bias ← initBias (device := device) #[seChannels]
  let conv2Bias ← initBias (device := device) #[channels]
  pure { conv1Weight, conv1Bias, conv2Weight, conv2Bias }

def forward {batch frames channels seChannels : Nat} [NeZero channels] [NeZero seChannels]
    (m : SqueezeExcitationBlock (dtype := dtype) (device := device) channels seChannels)
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device }) : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } :=
  let mean : Tensor { shape := #[batch, channels, 1], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.meanDim x 2 true) #[batch, channels, 1]
  let h1 : Tensor { shape := #[batch, seChannels, 1], dtype := dtype.val, device := device } :=
    Tensor.reshape (Tensor.conv1d mean m.conv1Weight 1 0 1) #[batch, seChannels, 1] (by simp [Shape.convLength])
  let h1 := Tensor.relu (addBias3d h1 m.conv1Bias)
  let h2 : Tensor { shape := #[batch, channels, 1], dtype := dtype.val, device := device } :=
    Tensor.reshape (Tensor.conv1d h1 m.conv2Weight 1 0 1) #[batch, channels, 1] (by simp [Shape.convLength])
  let gate1 := Tensor.sigmoid (addBias3d h2 m.conv2Bias)
  let gate : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } := Tensor.broadcastTo gate1 #[batch, channels, frames]
  Tensor.mul x gate

end SqueezeExcitationBlock

/-- Res2Net block split over channel groups. -/
structure Res2NetBlock (channels scale kernelSize dilation : Nat) (dtype : RealFloatingDType := float32DType) where
  blocks : Vector (TimeDelayNetBlock (dtype := dtype) (device := device) (channels / scale) (channels / scale) kernelSize dilation) (scale - 1)
  deriving TensorStruct

namespace Res2NetBlock

def init (channels scale kernelSize dilation : Nat) (device : Device := .CPU) (dtype : RealFloatingDType := float32DType)
    : IO (Res2NetBlock (dtype := dtype) (device := device) channels scale kernelSize dilation) := do
  let indices : Vector Nat (scale - 1) := Vector.range (scale - 1)
  let blocks ← indices.mapM fun _ =>
    TimeDelayNetBlock.init (dtype := dtype) (device := device) (channels / scale) (channels / scale) kernelSize dilation
  pure { blocks }

def forward {batch frames channels scale kernelSize dilation : Nat} [NeZero channels]
    (m : Res2NetBlock (dtype := dtype) (device := device) channels scale kernelSize dilation)
    (hSame : SameConv kernelSize dilation) (hf : 1 < frames) (hDiv : scale ∣ channels)
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device }) : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } :=
  if hScale : scale ≤ 1 then
    x
  else
    Id.run do
      let partChannels := channels / scale
      have : NeZero partChannels := ⟨Nat.pos_iff_ne_zero.mp
        (Nat.div_pos (Nat.le_of_dvd (Nat.pos_of_ne_zero (NeZero.ne channels)) hDiv) (by omega))⟩
      let parts : Vector (Tensor { shape := #[batch, partChannels, frames], dtype := dtype.val, device := device }) scale :=
        Vector.ofFn fun i =>
          have hFit : i.val * partChannels + partChannels ≤ channels := by
            have := Nat.le_trans (Nat.mul_le_mul_left partChannels (Nat.succ_le_of_lt i.isLt))
              (Nat.div_mul_le_self channels scale)
            simpa [partChannels, Nat.mul_succ, Nat.mul_comm] using this
          Tensor.slice x 1 (i.val * partChannels) partChannels
      let first := parts[0]'(by omega)
      -- Part `j + 1` goes through block `j`, after adding the previous block's output for `j > 0`.
      let rest : Vector (Tensor { shape := #[batch, partChannels, frames], dtype := dtype.val, device := device }) (scale - 1) :=
        (Vector.ofFnM (m := StateM _) fun ⟨j, hj⟩ => do
          let prev ← get
          let part := parts[j + 1]'(by omega)
          let input := if j == 0 then part else Tensor.add part prev
          let out := TimeDelayNetBlock.forward (m.blocks.get ⟨j, hj⟩) hSame hf input
          set out
          pure out).run' first
      let outputs : Vector (Tensor { shape := #[batch, partChannels, frames], dtype := dtype.val, device := device }) scale :=
        (#v[first] ++ rest).cast (by omega)
      Tensor.reshape (Tensor.catVector outputs 1 (by simp; omega)) #[batch, channels, frames]
        (by simp [partChannels, Nat.mul_div_cancel' hDiv])

end Res2NetBlock

/-- ECAPA building block: TDNN -> Res2Net -> TDNN -> SE (+ residual). -/
structure SqueezeExcitationRes2NetBlock
    (inChannels outChannels res2netScale seChannels kernelSize dilation : Nat) (dtype : RealFloatingDType := float32DType) where
  tdnn1 : TimeDelayNetBlock (dtype := dtype) (device := device) inChannels outChannels 1 1
  res2net : Res2NetBlock (dtype := dtype) (device := device) outChannels res2netScale kernelSize dilation
  tdnn2 : TimeDelayNetBlock (dtype := dtype) (device := device) outChannels outChannels 1 1
  seBlock : SqueezeExcitationBlock (dtype := dtype) (device := device) outChannels seChannels
  deriving TensorStruct

namespace SqueezeExcitationRes2NetBlock

def init (inChannels outChannels res2netScale seChannels kernelSize dilation : Nat) (device : Device := .CPU) (dtype : RealFloatingDType := float32DType)
    : IO (SqueezeExcitationRes2NetBlock (dtype := dtype) (device := device) inChannels outChannels res2netScale seChannels kernelSize dilation) := do
  let tdnn1 ← TimeDelayNetBlock.init (dtype := dtype) (device := device) inChannels outChannels 1 1
  let res2net ← Res2NetBlock.init (dtype := dtype) (device := device) outChannels res2netScale kernelSize dilation
  let tdnn2 ← TimeDelayNetBlock.init (dtype := dtype) (device := device) outChannels outChannels 1 1
  let seBlock ← SqueezeExcitationBlock.init (dtype := dtype) (device := device) outChannels seChannels
  pure { tdnn1, res2net, tdnn2, seBlock }

def forward {batch frames inChannels outChannels res2netScale seChannels kernelSize dilation : Nat}
    [NeZero inChannels] [NeZero outChannels] [NeZero seChannels]
    (m : SqueezeExcitationRes2NetBlock (dtype := dtype) (device := device) inChannels outChannels res2netScale seChannels kernelSize dilation)
    (hChannels : inChannels = outChannels) (hSame : SameConv kernelSize dilation) (hf : 1 < frames)
    (hDiv : res2netScale ∣ outChannels)
    (x : Tensor { shape := #[batch, inChannels, frames], dtype := dtype.val, device := device }) : Tensor { shape := #[batch, outChannels, frames], dtype := dtype.val, device := device } :=
  let residual : Tensor { shape := #[batch, outChannels, frames], dtype := dtype.val, device := device } :=
    Tensor.reshape x #[batch, outChannels, frames] (by simp [hChannels])
  let h1 := TimeDelayNetBlock.forward m.tdnn1 (by decide) hf x
  let h2 := Res2NetBlock.forward m.res2net hSame hf hDiv h1
  let h3 := TimeDelayNetBlock.forward m.tdnn2 (by decide) hf h2
  let h4 := SqueezeExcitationBlock.forward m.seBlock h3
  Tensor.add h4 residual

end SqueezeExcitationRes2NetBlock

/-- Attentive statistics pooling (mean+std with learned temporal attention). -/
structure AttentiveStatisticsPooling (channels attentionChannels : Nat) (dtype : RealFloatingDType := float32DType) where
  tdnn : TimeDelayNetBlock (dtype := dtype) (device := device) (channels * 3) attentionChannels 1 1
  convWeight : Tensor { shape := #[channels, attentionChannels, 1], dtype := dtype.val, device := device }
  convBias : Tensor { shape := #[channels], dtype := dtype.val, device := device }
  eps : Float := 1e-12
  deriving TensorStruct

namespace AttentiveStatisticsPooling

def init (channels attentionChannels : Nat) (device : Device := .CPU) (dtype : RealFloatingDType := float32DType)
    : IO (AttentiveStatisticsPooling (dtype := dtype) (device := device) channels attentionChannels) := do
  let tdnn ← TimeDelayNetBlock.init (dtype := dtype) (device := device) (channels * 3) attentionChannels 1 1
  let convWeight ← initWeight (device := device) #[channels, attentionChannels, 1] attentionChannels
  let convBias ← initBias (device := device) #[channels]
  pure { tdnn, convWeight, convBias }

def forward {batch frames channels attentionChannels : Nat} [NeZero channels] [NeZero attentionChannels]
    (m : AttentiveStatisticsPooling (dtype := dtype) (device := device) channels attentionChannels)
    (hf : 1 < frames)
    (x : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device }) : Tensor { shape := #[batch, channels * 2, 1], dtype := dtype.val, device := device } :=
  let mean : Tensor { shape := #[batch, channels], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.meanDim x 2 false) #[batch, channels]
  let mean1 : Tensor { shape := #[batch, channels, 1], dtype := dtype.val, device := device } := Tensor.reshape mean #[batch, channels, 1]
  let meanRep : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } := Tensor.broadcastTo mean1 #[batch, channels, frames]

  let diff := Tensor.sub x meanRep
  let var : Tensor { shape := #[batch, channels], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.meanDim (Tensor.mul diff diff) 2 false) #[batch, channels]
  let std : Tensor { shape := #[batch, channels], dtype := dtype.val, device := device } := Tensor.sqrt (Tensor.addScalar var m.eps)
  let std1 : Tensor { shape := #[batch, channels, 1], dtype := dtype.val, device := device } := Tensor.reshape std #[batch, channels, 1]
  let stdRep : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } := Tensor.broadcastTo std1 #[batch, channels, frames]

  let attIn12 : Tensor { shape := #[batch, channels + channels, frames], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.cat x meanRep 1) #[batch, channels + channels, frames]
  let attIn : Tensor { shape := #[batch, channels * 3, frames], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.cat attIn12 stdRep 1) #[batch, channels * 3, frames]
    (by have : channels + channels + channels = channels * 3 := by omega
        simp [this])
  let att0 := TimeDelayNetBlock.forward m.tdnn (by decide) hf attIn
  let att1 := Tensor.tanh att0
  let att2 : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } :=
    Tensor.reshape (Tensor.conv1d att1 m.convWeight 1 0 1) #[batch, channels, frames]
      (by have : Shape.convLength frames 1 1 0 1 = frames := by unfold Shape.convLength; omega
          rw [this])
  let att3 := addBias3d att2 m.convBias
  let attention : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } := Tensor.softmax att3 2

  let weightedMean : Tensor { shape := #[batch, channels], dtype := dtype.val, device := device } := by simpa using (Tensor.reshape (Tensor.sumDim (Tensor.mul attention x) 2 false) #[batch, channels])
  let weightedMean1 : Tensor { shape := #[batch, channels, 1], dtype := dtype.val, device := device } := Tensor.reshape weightedMean #[batch, channels, 1]
  let weightedMeanRep : Tensor { shape := #[batch, channels, frames], dtype := dtype.val, device := device } := Tensor.broadcastTo weightedMean1 #[batch, channels, frames]

  let centered := Tensor.sub x weightedMeanRep
  let weightedVar : Tensor { shape := #[batch, channels], dtype := dtype.val, device := device } := by simpa using (Tensor.reshape (Tensor.sumDim (Tensor.mul attention (Tensor.mul centered centered)) 2 false) #[batch, channels])
  let weightedStd : Tensor { shape := #[batch, channels], dtype := dtype.val, device := device } := Tensor.sqrt (Tensor.addScalar weightedVar m.eps)

  let pooled : Tensor { shape := #[batch, channels * 2], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.cat weightedMean weightedStd 1) #[batch, channels * 2]
    (by have : channels + channels = channels * 2 := by omega
        simp [this])
  Tensor.reshape pooled #[batch, channels * 2, 1]

end AttentiveStatisticsPooling

/-- Qwen3-TTS speaker encoder module. -/
structure SpeakerEncoder (cfg : SpeakerEncoderConfig) (dtype : RealFloatingDType := float32DType) where
  tdnn0 : TimeDelayNetBlock (dtype := dtype) (device := device) cfg.melDim (c0 cfg) (k0 cfg) (d0 cfg)
  block1 : SqueezeExcitationRes2NetBlock (dtype := dtype) (device := device)
    (c0 cfg) (c1 cfg) cfg.encRes2NetScale cfg.encSeChannels (k1 cfg) (d1 cfg)
  block2 : SqueezeExcitationRes2NetBlock (dtype := dtype) (device := device)
    (c1 cfg) (c2 cfg) cfg.encRes2NetScale cfg.encSeChannels (k2 cfg) (d2 cfg)
  block3 : SqueezeExcitationRes2NetBlock (dtype := dtype) (device := device)
    (c2 cfg) (c3 cfg) cfg.encRes2NetScale cfg.encSeChannels (k3 cfg) (d3 cfg)
  mfa : TimeDelayNetBlock (dtype := dtype) (device := device) (mfaInChannels cfg) (c4 cfg) (k4 cfg) (d4 cfg)
  asp : AttentiveStatisticsPooling (dtype := dtype) (device := device) (c4 cfg) cfg.encAttentionChannels
  fcWeight : Tensor { shape := #[cfg.encDim, (c4 cfg) * 2, 1], dtype := dtype.val, device := device }
  fcBias : Tensor { shape := #[cfg.encDim], dtype := dtype.val, device := device }
  deriving TensorStruct

namespace SpeakerEncoder

def init (cfg : SpeakerEncoderConfig) (device : Device := .CPU) (dtype : RealFloatingDType := float32DType) : IO (SpeakerEncoder (dtype := dtype) (device := device) cfg) := do
  let tdnn0 ← TimeDelayNetBlock.init (dtype := dtype) (device := device) cfg.melDim (c0 cfg) (k0 cfg) (d0 cfg)
  let block1 ← SqueezeExcitationRes2NetBlock.init (dtype := dtype) (device := device)
    (c0 cfg) (c1 cfg) cfg.encRes2NetScale cfg.encSeChannels (k1 cfg) (d1 cfg)
  let block2 ← SqueezeExcitationRes2NetBlock.init (dtype := dtype) (device := device)
    (c1 cfg) (c2 cfg) cfg.encRes2NetScale cfg.encSeChannels (k2 cfg) (d2 cfg)
  let block3 ← SqueezeExcitationRes2NetBlock.init (dtype := dtype) (device := device)
    (c2 cfg) (c3 cfg) cfg.encRes2NetScale cfg.encSeChannels (k3 cfg) (d3 cfg)
  let mfa ← TimeDelayNetBlock.init (dtype := dtype) (device := device) (mfaInChannels cfg) (c4 cfg) (k4 cfg) (d4 cfg)
  let asp ← AttentiveStatisticsPooling.init (dtype := dtype) (device := device) (c4 cfg) cfg.encAttentionChannels
  let fcWeight ← initWeight (device := device) #[cfg.encDim, (c4 cfg) * 2, 1] ((c4 cfg) * 2)
  let fcBias ← initBias (device := device) #[cfg.encDim]

  pure { tdnn0, block1, block2, block3, mfa, asp, fcWeight, fcBias }

def forward {batch frames : Nat}
    (m : SpeakerEncoder (dtype := dtype) (device := device) cfg) (hf : 1 < frames)
    (mel : Tensor { shape := #[batch, frames, cfg.melDim], dtype := dtype.val, device := device }) : Tensor { shape := #[batch, cfg.encDim], dtype := dtype.val, device := device } :=
  let x0 : Tensor { shape := #[batch, cfg.melDim, frames], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.transpose mel 1 2) #[batch, cfg.melDim, frames]
  let ⟨e0, e1, e2, e3, e4⟩ := cfg.sameConvs
  let ⟨r01, r12, r23⟩ := cfg.residualChannels
  have hDiv0 : cfg.encRes2NetScale ∣ c0 cfg := cfg.res2NetScale.2
  let x1 := TimeDelayNetBlock.forward m.tdnn0 e0 hf x0
  let x2 := SqueezeExcitationRes2NetBlock.forward m.block1 r01 e1 hf (by unfold c1; rw [← r01]; exact hDiv0) x1
  let x3 := SqueezeExcitationRes2NetBlock.forward m.block2 r12 e2 hf (by unfold c2; rw [← r12, ← r01]; exact hDiv0) x2
  let x4 := SqueezeExcitationRes2NetBlock.forward m.block3 r23 e3 hf (by unfold c3; rw [← r23, ← r12, ← r01]; exact hDiv0) x3

  let agg12 : Tensor { shape := #[batch, c1 cfg + c2 cfg, frames], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.cat x2 x3 1) #[batch, c1 cfg + c2 cfg, frames]
  let agg123 : Tensor { shape := #[batch, mfaInChannels cfg, frames], dtype := dtype.val, device := device } := Tensor.reshape (Tensor.cat agg12 x4 1) #[batch, mfaInChannels cfg, frames] (by simp [mfaInChannels])
  let mfaOut := TimeDelayNetBlock.forward m.mfa e4 hf agg123
  let pooled := AttentiveStatisticsPooling.forward m.asp hf mfaOut

  let y0 : Tensor { shape := #[batch, cfg.encDim, 1], dtype := dtype.val, device := device } :=
    Tensor.reshape (Tensor.conv1d pooled m.fcWeight 1 0 1) #[batch, cfg.encDim, 1] (by simp [Shape.convLength])
  let y1 := addBias3d y0 m.fcBias
  Tensor.reshape y1 #[batch, cfg.encDim]

end SpeakerEncoder

end Tyr.Qwen3TTS
