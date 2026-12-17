import Tyr.Core.Typed.Ops
import Tyr.Core.FFI.Neural

namespace Tyr.Tensor

/-- Return a copy of the source in the destination's placement, reusing the
destination storage only when it has no observable aliases.
Dynamic specifications do not authorize implicit dtype conversion; copying
between actual devices remains supported by the native transfer. -/
def copyInto {s : Shape} {d : DType} {dstDevice srcDevice : Device}
    (dst : Tensor ⟨s, d, dstDevice⟩) (src : Tensor ⟨s, d, srcDevice⟩) :
    Tensor ⟨s, d, dstDevice⟩ :=
  Tensor.ofRaw! (RawTensor.copyInto! dst.raw src.raw)

/-- Cast to `dtype`. A conversion the backend does not implement aborts; no value
can make a supported conversion fail. -/
def castDType {σ : StaticSpec} [DType.Numeric σ.dtype] (t : Tensor σ) (dtype : DType) [DType.Numeric dtype] :
    Tensor (σ.withDType dtype) :=
  Tensor.ofRaw! (RawTensor.castDType! t.raw dtype)

/-- `(x - mean[i]) / std[i]` at every position of channel `i` of the middle axis,
    in `x`'s dtype. -/
def normalizeChannels {n c k : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (x : Tensor ⟨#[n, c, k], d, dev⟩) (mean std : Tensor ⟨#[c], d, dev⟩) : Tensor ⟨#[n, c, k], d, dev⟩ :=
  let perChannel (t : Tensor ⟨#[c], d, dev⟩) := RawTensor.reshape! t.raw #[1, c, 1]
  Tensor.ofRaw! (RawTensor.div! (RawTensor.sub! x.raw (perChannel mean)) (perChannel std))

/-- Cast `t` to the reference's dtype, preserving its shape and placement. -/
def castLike {σ τ : StaticSpec} [DType.Numeric σ.dtype] [DType.Numeric τ.dtype] (_reference : Tensor τ) (t : Tensor σ) :
    Tensor (σ.withDType τ.dtype) :=
  castDType t τ.dtype

/-- RMS normalization over the last axis, accumulated in Float32, with the output dtype indexed. -/
def rmsNorm {σ : StaticSpec} (x : Tensor σ) (eps : Float := 1e-6)
    (_rank : 0 < σ.shape.size := by simp) : Tensor (σ.withDType .Float32) :=
  let xf := RawTensor.castDType! x.raw .Float32
  let variance := RawTensor.mean! (RawTensor.mul! xf xf)
    (some #[(σ.shape.size - 1)]) true
  (Tensor.ofRaw! (RawTensor.mul! xf (RawTensor.rsqrt! (RawTensor.addScalar! variance eps))))

/-- RMS normalization with Float32 accumulation and explicit restoration of the input dtype. -/
def rmsNormPreserving {σ : StaticSpec} [DType.RealFloating σ.dtype] {w : Shape}
    (x : Tensor σ) (weight : Tensor (σ.withShape w)) (eps : Float := 1e-6)
    (rank : 0 < σ.shape.size := by simp)
    (_weight : Shape.BroadcastToCompatible w σ.shape := by broadcast_shape) : Tensor σ :=
  -- HF checkpoints round the normalized activation before multiplying weights.
  let restored := Tensor.castLike x (rmsNorm x eps rank)
  Tensor.ofRaw! (RawTensor.mul! restored.raw weight.raw)

/-- Package a tensor's shape existentially; this does not erase its shape claim. -/
def packShape {s : Shape} {d : DType} {dev : Device} (t : Tensor ⟨s, d, dev⟩) :
    Sigma (fun shape => Tensor ⟨shape, d, dev⟩) := ⟨s, t⟩

/-- Concatenate `n` tensors of one shape along `dim`. -/
def catVector {s : Shape} {d : DType} {dev : Device} {n : Nat}
    (tensors : Vector (Tensor ⟨s, d, dev⟩) n) (dim : Nat)
    (_h : Shape.CatVectorCompatible s dim n := by cat_shape) :
    Tensor ⟨Shape.catVector s dim n, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.catMany! (tensors.toArray.map (·.raw)) dim)

/-- Concatenate tensors whose shapes are known only at runtime into a tensor of
`shape`. An empty array, an axis out of range, sizes that differ off the axis, and
a concatenation whose shape is not `shape` are returned as errors. -/
def catMany? {d : DType} {dev : Device}
    (tensors : Array (Sigma (fun shape => Tensor ⟨shape, d, dev⟩)))
    (dim : Nat) (shape : Shape) : Except String (Tensor ⟨shape, d, dev⟩) := do
  let raw ← RawTensor.catMany? (tensors.map fun t => t.2.raw) dim
  TensorSpec.checkShape shape raw.runtimeShape
  pure (Tensor.ofRaw! raw)

def arange (stop : Nat) : Tensor { shape := #[stop], dtype := .Int64, device := .CPU } :=
  Tensor.ofRaw! (RawTensor.arange! 0 stop 1)

def sin {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.sin! t.raw)

def cos {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.cos! t.raw)

def elu {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isRealFloating = true := by first | rfl | exact DType.isRealFloating_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.elu! t.raw)


def meanDim {σ : StaticSpec} [DType.Mean σ.dtype] (t : Tensor σ) (dim : Nat) (keepdim : Bool := false)
    (_axis : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range")) :
    Tensor (σ.withShape (Shape.reduce σ.shape dim keepdim)) :=
  Tensor.ofRaw! (RawTensor.mean! t.raw (some #[dim]) keepdim)

/-- Biased two-dimensional convolution; parameters are (height, width) pairs. -/
def conv2dBias {batch cin cout height width kh kw : Nat} {d : DType} {dev : Device}
    [DType.FloatingOrComplex d] [NeZero cin] [NeZero cout]
    (input : Tensor ⟨#[batch, cin, height, width], d, dev⟩)
    (weight : Tensor ⟨#[cout, cin, kh, kw], d, dev⟩)
    (bias : Tensor ⟨#[cout], d, dev⟩)
    (stride : Nat × Nat := (1, 1)) (padding : Nat × Nat := (0, 0))
    (dilation : Nat × Nat := (1, 1))
    (_height : ConvValid height kh stride.1 padding.1 dilation.1 := by conv_valid)
    (_width : ConvValid width kw stride.2 padding.2 dilation.2 := by conv_valid) :
    Tensor ⟨#[batch, cout,
      Shape.convLength height kh stride.1 padding.1 dilation.1,
      Shape.convLength width kw stride.2 padding.2 dilation.2], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.conv2dBias! input.raw weight.raw bias.raw
    #[stride.1, stride.2] #[padding.1, padding.2] #[dilation.1, dilation.2])

def splitHeads {batch seq heads dim : Nat} {d : DType} {dev : Device}
    (t : Tensor ⟨#[batch, seq, heads, dim], d, dev⟩) : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.transposeHeads! t.raw)

def joinHeads {batch heads seq dim : Nat} {d : DType} {dev : Device}
    (t : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩) : Tensor ⟨#[batch, seq, heads, dim], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.transposeHeads! t.raw)

/-- Discharges `kvHeads ∣ heads` for equal heads, literal heads, or a divisibility fact in scope. -/
macro "attention_heads" : tactic => `(tactic| first
  | exact Nat.dvd_refl _
  | exact of_decide_eq_true rfl
  | assumption)

private theorem numel_groups {batch heads kvHeads seq dim : Nat} (hkv : kvHeads ∣ heads) :
    Shape.numel #[batch, heads, seq, dim] =
      Shape.numel #[batch, kvHeads, heads / kvHeads, seq, dim] := by
  simp only [Shape.numel, List.foldl_toArray', List.foldl, Nat.one_mul]
  rw [Nat.mul_assoc batch kvHeads, Nat.mul_div_cancel' hkv]

/-- Query heads in groups of `heads / kvHeads`, one group per K/V head: head `h`
is member `h % (heads / kvHeads)` of group `h / (heads / kvHeads)`. -/
private def groupHeads {batch heads kvHeads seq dim : Nat} {d : DType} {dev : Device}
    (q : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩) (hkv : kvHeads ∣ heads) :
    Tensor ⟨#[batch, kvHeads, heads / kvHeads, seq, dim], d, dev⟩ :=
  q.reshape _ (numel_groups hkv)

private def ungroupHeads {batch heads kvHeads seq dim : Nat} {d : DType} {dev : Device}
    (out : RawTensor) (hkv : kvHeads ∣ heads) : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩ :=
  (Tensor.ofRaw! (σ := ⟨#[batch, kvHeads, heads / kvHeads, seq, dim], d, dev⟩) out).reshape _
    (numel_groups hkv).symm

/-- Zero-dropout attention. -/
def attention {batch heads seq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q k v : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (causal : Bool := true) : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.attention! q.raw k.raw v.raw causal)

/-- Attention with explicit training-mode dropout, sequenced through native IO. -/
def attentionIO {batch heads seq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q k v : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (dropout : Probability) (training : Bool) (causal : Bool := true) : IO (Tensor ⟨#[batch, heads, seq, dim], d, dev⟩) := do
  let effective := if training then dropout.val else 0.0
  let raw ← RawTensor.attentionIO!
    q.raw k.raw v.raw effective causal
  pure (Tensor.ofRaw! raw)

/-- Zero-dropout grouped-query attention. -/
def attentionGQA {batch heads kvHeads seq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, seq, dim], d, dev⟩)
    (causal : Bool := true) (hkv : kvHeads ∣ heads := by attention_heads) :
    Tensor ⟨#[batch, heads, seq, dim], d, dev⟩ :=
  ungroupHeads (RawTensor.attentionGQA! (groupHeads q hkv).raw k.raw v.raw causal) hkv

/-- Attention with explicit training-mode dropout, sequenced through native IO. -/
def attentionGQAIO {batch heads kvHeads seq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, seq, dim], d, dev⟩)
    (dropout : Probability) (training : Bool) (causal : Bool := true) (hkv : kvHeads ∣ heads := by attention_heads) :
    IO (Tensor ⟨#[batch, heads, seq, dim], d, dev⟩) := do
  let effective := if training then dropout.val else 0.0
  let raw ← RawTensor.attentionGQAIO! (groupHeads q hkv).raw k.raw v.raw effective causal
  pure (ungroupHeads raw hkv)

/-- Zero-dropout grouped-query attention with a key padding mask. -/
def attentionGQAMask {batch heads kvHeads seq dim : Nat} {d dm : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, seq, dim], d, dev⟩)
    (mask : Tensor ⟨#[batch, seq], dm, dev⟩)
    (causal : Bool := true) (hkv : kvHeads ∣ heads := by attention_heads) :
    Tensor ⟨#[batch, heads, seq, dim], d, dev⟩ :=
  ungroupHeads (RawTensor.attentionGQAMask! (groupHeads q hkv).raw k.raw v.raw mask.raw causal) hkv

/-- Attention with explicit training-mode dropout, sequenced through native IO. -/
def attentionGQAMaskIO {batch heads kvHeads seq dim : Nat} {d dm : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, seq, dim], d, dev⟩)
    (mask : Tensor ⟨#[batch, seq], dm, dev⟩)
    (dropout : Probability) (training : Bool) (causal : Bool := true) (hkv : kvHeads ∣ heads := by attention_heads) :
    IO (Tensor ⟨#[batch, heads, seq, dim], d, dev⟩) := do
  let effective := if training then dropout.val else 0.0
  let raw ← RawTensor.attentionGQAMaskIO! (groupHeads q hkv).raw k.raw v.raw mask.raw effective causal
  pure (ungroupHeads raw hkv)

/-- Masked selection returns an existential vector length, checked against the native result. -/
def maskedSelect {s : Shape} {d : DType} {dev : Device}
    (input : Tensor ⟨s, d, dev⟩) (mask : Tensor ⟨s, .Bool, dev⟩) :
    Sigma (fun n => Tensor ⟨#[n], d, dev⟩) :=
  let raw := RawTensor.maskedSelect! input.raw mask.raw
  let n : Nat := match raw.runtimeShape with
    | #[n] => n
    | shape => nativeInvariantFailure s!"{decl_name%}: result of shape {shape}, expected one axis"
  ⟨n, Tensor.ofRaw! raw⟩

/-- `input` with the elements of `source`, in order, written where `mask` holds.
How many positions `mask` selects depends on its values, so a source whose element
count differs from it is returned as an error. -/
def maskedScatter? {s sourceShape : Shape} {d : DType} {dev : Device}
    (input : Tensor ⟨s, d, dev⟩) (mask : Tensor ⟨s, .Bool, dev⟩)
    (source : Tensor ⟨sourceShape, d, dev⟩) : Except String (Tensor ⟨s, d, dev⟩) := do
  pure (Tensor.ofRaw! (← RawTensor.maskedScatter? input.raw mask.raw source.raw))

/-- Zero-dropout grouped-query attention with separate query and key/value lengths. -/
def attentionGQAQKV {batch heads kvHeads qSeq kvSeq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, qSeq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, kvSeq, dim], d, dev⟩)
    (causal : Bool := false) (hkv : kvHeads ∣ heads := by attention_heads) :
    Tensor ⟨#[batch, heads, qSeq, dim], d, dev⟩ :=
  ungroupHeads (RawTensor.attentionGQA! (groupHeads q hkv).raw k.raw v.raw causal) hkv

/-- Zero-dropout grouped-query attention with separate query and key/value
lengths in which query `i` attends key `j` exactly when `mask[b, i, j]` is nonzero. -/
def attentionGQAMaskQKV {batch heads kvHeads qSeq kvSeq dim : Nat} {d dm : DType} {dev : Device} [NeZero heads]
    [DType.RealFloating d]
    (q : Tensor ⟨#[batch, heads, qSeq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, kvSeq, dim], d, dev⟩)
    (mask : Tensor ⟨#[batch, qSeq, kvSeq], dm, dev⟩) (hkv : kvHeads ∣ heads := by attention_heads) :
    Tensor ⟨#[batch, heads, qSeq, dim], d, dev⟩ :=
  ungroupHeads (RawTensor.attentionGQAMaskQKV! (groupHeads q hkv).raw k.raw v.raw mask.raw) hkv

/-- Attention with explicit training-mode dropout, sequenced through native IO. -/
def attentionGQAQKVIO {batch heads kvHeads qSeq kvSeq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, qSeq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, kvSeq, dim], d, dev⟩)
    (dropout : Probability) (training : Bool) (causal : Bool := false) (hkv : kvHeads ∣ heads := by attention_heads) :
    IO (Tensor ⟨#[batch, heads, qSeq, dim], d, dev⟩) := do
  let effective := if training then dropout.val else 0.0
  let raw ← RawTensor.attentionGQAIO! (groupHeads q hkv).raw k.raw v.raw effective causal
  pure (ungroupHeads raw hkv)

def sliceScatter {s sourceShape : Shape} {d : DType} {dev : Device}
    (input : Tensor ⟨s, d, dev⟩) (dim start : Nat)
    (source : Tensor ⟨sourceShape, d, dev⟩)
    (_h : Shape.SliceScatterCompatible s sourceShape dim := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "incompatible slice scatter shapes"))
    (_bound : start + sourceShape.getD dim 0 ≤ s.getD dim 0 := by
      first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Tensor ⟨s, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.sliceScatter! input.raw dim start source.raw)

/-- Rotate-half RoPE: the two halves of the last axis are rotated by `cos`/`sin`. -/
def applyRotary {batch seq heads half : Nat} {d dc : DType} {dev : Device}
    (input : Tensor ⟨#[batch, seq, heads, 2 * half], d, dev⟩)
    (cos sin : Tensor ⟨#[seq, half], dc, dev⟩) : Tensor ⟨#[batch, seq, heads, 2 * half], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.applyRotary! input.raw cos.raw sin.raw)

/-- Rotary cos/sin tables `[seq, half]` for a rotated width of `2 * half`. -/
def rotaryFreqs (seq half : Nat) (base : Float := 10000.0) (device : Device := .CPU) :
    Tensor { shape := #[seq, half], dtype := .Float32, device } × Tensor { shape := #[seq, half], dtype := .Float32, device } :=
  let (cos, sin) := RawTensor.rotaryFreqs seq (2 * half) base device
  (Tensor.ofRaw! cos, Tensor.ofRaw! sin)

def hannWindow (n : Nat) : Tensor { shape := #[n], dtype := .Float32, device := .CPU } :=
  (Tensor.ofRaw! (RawTensor.hannWindow n))

/-- Frames of `stft` over `n` samples; `center` reflect-pads `nFft / 2` on each side. -/
def stftFrames (n nFft hopLength : Nat) (center : Bool) : Nat :=
  ((if center then n + 2 * (nFft / 2) else n) - nFft) / hopLength + 1

/-- Parameters `torch.stft` accepts for `n` samples: a positive hop, a positive
window no longer than the FFT, and enough samples for the reflect padding when
`center` holds, or for one frame otherwise. -/
def StftValid (n nFft hopLength winLength : Nat) (center : Bool) : Prop :=
  0 < hopLength ∧ 0 < winLength ∧ winLength ≤ nFft ∧ (if center then nFft / 2 < n else nFft ≤ n)

instance (n nFft hopLength winLength : Nat) (center : Bool) :
    Decidable (StftValid n nFft hopLength winLength center) := by
  unfold StftValid; infer_instance

/-- One-sided STFT with real and imaginary parts packed in the last axis. -/
def stft {n winLength : Nat} {dev : Device} (input : Tensor { shape := #[n], dtype := .Float32, device := dev }) (nFft hopLength : Nat)
    (window : Tensor { shape := #[winLength], dtype := .Float32, device := dev }) (center : Bool := true) (normalized : Bool := false)
    (_valid : StftValid n nFft hopLength winLength center := by
      first | exact of_decide_eq_true rfl | (simp only [StftValid] <;> omega)) :
    Tensor { shape := #[nFft / 2 + 1, stftFrames n nFft hopLength center, 2], dtype := .Float32, device := dev } :=
  Tensor.ofRaw! (RawTensor.stft! input.raw nFft hopLength winLength window.raw center normalized)

def log10 {σ : StaticSpec} (input : Tensor σ)
    (_inexact : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.log10! input.raw)


/-- The elements in row-major order, clamped to `[-1, 1]`, as a mono 16-bit PCM
WAV file. -/
def saveWav {σ : StaticSpec} (input : Tensor σ) (path : System.FilePath) (sampleRate : PosNat := 24000) : IO Unit :=
  RawTensor.saveWav input.raw path.toString sampleRate

def lt {s : Shape} {d : DType} {dev : Device} [DType.Ordered d] (a b : Tensor ⟨s, d, dev⟩) :
    Tensor ⟨s, .Bool, dev⟩ :=
  Tensor.ofRaw! (RawTensor.lt! a.raw b.raw)

def ge {s : Shape} {d : DType} {dev : Device} [DType.Ordered d] (a b : Tensor ⟨s, d, dev⟩) :
    Tensor ⟨s, .Bool, dev⟩ :=
  Tensor.ofRaw! (RawTensor.ge! a.raw b.raw)
def ltScalar {s : Shape} {d : DType} {dev : Device} [DType.Ordered d] (input : Tensor ⟨s, d, dev⟩) (value : Float) :
    Tensor ⟨s, .Bool, dev⟩ := Tensor.ofRaw! (RawTensor.ltScalar input.raw value)
def maskedFill {s : Shape} {d : DType} {dev : Device} [DType.RealFloating d]
    (input : Tensor ⟨s, d, dev⟩) (mask : Tensor ⟨s, .Bool, dev⟩) (value : Float) : Tensor ⟨s, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.maskedFill! input.raw mask.raw value)

/-- Input channels split into `groups` equal groups, and output channels divide among them. -/
def ConvGroups (cin cinPerGroup cout groups : Nat) : Prop :=
  0 < groups ∧ cin = cinPerGroup * groups ∧ groups ∣ cout

instance (cin cinPerGroup cout groups : Nat) : Decidable (ConvGroups cin cinPerGroup cout groups) := by
  unfold ConvGroups; infer_instance

/-- Discharges `ConvGroups` for literal parameters, or from facts in scope. -/
macro "conv_groups" : tactic => `(tactic| first
  | exact of_decide_eq_true rfl
  | (refine ⟨?_, ?_, ?_⟩ <;> first | omega | assumption))

/-- Grouped biased one-dimensional convolution. -/
def conv1dGroups {batch cin cout cinPerGroup length kernel : Nat} {d : DType} {dev : Device}
    [DType.FloatingOrComplex d] [NeZero cinPerGroup] [NeZero cout]
    (input : Tensor ⟨#[batch, cin, length], d, dev⟩)
    (weight : Tensor ⟨#[cout, cinPerGroup, kernel], d, dev⟩) (bias : Tensor ⟨#[cout], d, dev⟩)
    (stride : Nat := 1) (padding : Nat := 0) (dilation : Nat := 1) (groups : Nat := 1)
    (_valid : ConvValid length kernel stride padding dilation := by conv_valid)
    (_groups : ConvGroups cin cinPerGroup cout groups := by conv_groups) :
    Tensor ⟨#[batch, cout, Shape.convLength length kernel stride padding dilation], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.conv1dGroups! input.raw weight.raw bias.raw
    stride padding dilation groups)

/-- Positive stride, dilation, kernel and input length; output padding below the
stride or dilation; and padding that leaves a nonempty output. -/
def ConvTransposeValid (length kernel stride padding outputPadding dilation : Nat) : Prop :=
  0 < stride ∧ 0 < dilation ∧ 0 < kernel ∧ 0 < length ∧
  (outputPadding < stride ∨ outputPadding < dilation) ∧
  2 * padding ≤ (length - 1) * stride + dilation * (kernel - 1) + outputPadding

instance (length kernel stride padding outputPadding dilation : Nat) :
    Decidable (ConvTransposeValid length kernel stride padding outputPadding dilation) := by
  unfold ConvTransposeValid; infer_instance

/-- Biased one-dimensional transposed convolution. -/
def convTranspose1d {batch cin cout length kernel : Nat} {d : DType} {dev : Device}
    [DType.FloatingOrComplex d] [NeZero cin] [NeZero cout]
    (input : Tensor ⟨#[batch, cin, length], d, dev⟩)
    (weight : Tensor ⟨#[cin, cout, kernel], d, dev⟩) (bias : Tensor ⟨#[cout], d, dev⟩)
    (stride : Nat := 1) (padding : Nat := 0) (outputPadding : Nat := 0) (dilation : Nat := 1)
    (_valid : ConvTransposeValid length kernel stride padding outputPadding dilation := by
      exact of_decide_eq_true rfl) :
    Tensor ⟨#[batch, cout,
      Shape.convTransposeLength length kernel stride padding outputPadding dilation], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.convTranspose1d! input.raw weight.raw bias.raw
    stride padding outputPadding dilation)

/-- Zero-dropout causal attention in which each query attends the `window` latest keys up to its own position. -/
def attentionWindow {batch heads kvHeads seq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, seq, dim], d, dev⟩)
    (window : Nat) (hkv : kvHeads ∣ heads := by attention_heads) :
    Tensor ⟨#[batch, heads, seq, dim], d, dev⟩ :=
  ungroupHeads (RawTensor.attentionWindow! (groupHeads q hkv).raw k.raw v.raw window) hkv

/-- Attention with explicit training-mode dropout, sequenced through native IO. -/
def attentionWindowIO {batch heads kvHeads seq dim : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero heads]
    (q : Tensor ⟨#[batch, heads, seq, dim], d, dev⟩)
    (k v : Tensor ⟨#[batch, kvHeads, seq, dim], d, dev⟩)
    (dropout : Probability) (training : Bool) (window : Nat) (hkv : kvHeads ∣ heads := by attention_heads) :
    IO (Tensor ⟨#[batch, heads, seq, dim], d, dev⟩) := do
  let effective := if training then dropout.val else 0.0
  let raw ← RawTensor.attentionWindowIO! (groupHeads q hkv).raw k.raw v.raw effective window
  pure (ungroupHeads raw hkv)

def log {σ : StaticSpec} (input : Tensor σ)
    (_inexact : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.log! input.raw)


/-- Clip the parameter's accumulated gradient in place, returning its pre-clip norm. -/
def clipGradNorm {σ : StaticSpec} (input : Tensor σ) (maxNorm : Float) : IO Float :=
  RawTensor.clipGradNorm input.raw maxNorm

/-- Start a mono streaming WAV file with a placeholder header. -/
def wavBegin (path : System.FilePath) (sampleRate : PosNat := 24000) : IO Unit :=
  RawTensor.wavBegin path.toString sampleRate

/-- Append samples, converting to CPU Float32 PCM at the native file boundary. -/
def wavAppend {σ : StaticSpec} (input : Tensor σ) (path : System.FilePath) : IO Unit :=
  RawTensor.wavAppend input.raw path.toString

/-- Patch the streaming WAV header to match the final sample count. -/
def wavFinalize (path : System.FilePath) : IO Unit := RawTensor.wavFinalize path.toString

/-- Load UInt16 token data as an indexed Int64 tensor, validating native metadata. -/
def loadU16Bin (count : Nat) (path : System.FilePath) : IO (Tensor { shape := #[count], dtype := .Int64, device := .CPU }) := do
  let raw ← RawTensor.loadU16Bin count path.toString
  pure (Tensor.ofRaw! raw)

def linspace (start stop : Float) (count : Nat) : Tensor { shape := #[count], dtype := .Float32, device := .CPU } :=
  Tensor.ofRaw! (RawTensor.linspace start stop count false)

/-- Length of the end-exclusive range from `start` to `stop` by `step`. -/
def rangeLength (start stop step : Nat) : Nat :=
  (stop - start + step - 1) / step

def arangeFrom (start stop : Nat) (step : Nat := 1)
    (_step : 0 < step := by first | exact of_decide_eq_true rfl | omega)
    (_range : start ≤ stop := by first | exact of_decide_eq_true rfl | omega) :
    Tensor { shape := #[rangeLength start stop step], dtype := .Int64, device := .CPU } :=
  (Tensor.ofRaw! (RawTensor.arange! start stop step))

/-- Select entry `idx` of the leading axis; a scalar has no leading axis. -/
def getOp {σ : StaticSpec} (input : Tensor σ) (idx : Nat)
    (_bound : idx < σ.shape[0]?.getD 0 := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "index out of range")) :
    Tensor (σ.withShape (σ.shape.extract 1 σ.shape.size)) :=
  (Tensor.ofRaw! (RawTensor.getOp! input.raw idx))

def unbind {σ : StaticSpec} (input : Tensor σ) (dim : Nat := 0)
    (h : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range")) :
    Array (Tensor (σ.withShape (Shape.unbind σ.shape dim h))) :=
  (RawTensor.unbind! input.raw dim).map fun raw =>
    (Tensor.ofRaw! raw)

def logspace (start stop : Float) (steps : Nat) (base : Float := 10.0) :
    Tensor { shape := #[steps], dtype := .Float32, device := .CPU } :=
  (Tensor.ofRaw! (RawTensor.logspace start stop steps base false))

/-- Backpropagate an explicit cotangent. Saved intermediates are released by
default; omitted retention follows `createGraph`, as in PyTorch. -/
def backward {σ : StaticSpec} (output cotangent : Tensor σ)
    (retainGraph : Option Bool := none) (createGraph : Bool := false) : IO Unit :=
  RawTensor.backward! output.raw cotangent.raw (retainGraph.getD createGraph) createGraph

def hasGradFn {σ : StaticSpec} (input : Tensor σ) : Bool :=
  RawTensor.hasGradFn input.raw

/-- Find matching token positions, retaining the runtime-dependent vector length. -/
def findTokenPositions {n : Nat} {dev : Device}
    (tokens : Tensor ⟨#[n], .Int64, dev⟩) (token : Int64) :
    Sigma fun count => Tensor ⟨#[count], .Int64, dev⟩ :=
  let raw := RawTensor.findTokenPositions tokens.raw token
  let count : Nat := match raw.runtimeShape with
    | #[count] => count
    | shape => nativeInvariantFailure s!"{decl_name%}: result of shape {shape}, expected one axis"
  ⟨count, Tensor.ofRaw! raw⟩

/-- `log (1 + exp x)` elementwise. -/
def softplus {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isRealFloating = true := by first | rfl | exact DType.isRealFloating_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.softplus! t.raw)

/-- `x` where it is positive, `slope * x` elsewhere. -/
def leakyRelu {σ : StaticSpec} [DType.RealFloating σ.dtype] (x : Tensor σ) (slope : Float := 0.01) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.leakyRelu! x.raw slope)

/-- The largest integer not above each element. -/
def floor {σ : StaticSpec} [DType.RealFloating σ.dtype] (x : Tensor σ) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.floor! x.raw)

/-- The angle of `(x, y)` elementwise. -/
def atan2 {s : Shape} {d : DType} {dev : Device} [DType.RealFloating d]
    (y x : Tensor ⟨s, d, dev⟩) : Tensor ⟨s, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.atan2! y.raw x.raw)

/-- Running sum along `dim`. -/
def cumsum {σ : StaticSpec} [DType.RealFloating σ.dtype] (x : Tensor σ) (dim : Nat)
    (_axis : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range")) :
    Tensor σ :=
  Tensor.ofRaw! (RawTensor.cumsum! x.raw dim)

/-- `cap * tanh (x / cap)`. -/
def softcap {σ : StaticSpec} [DType.RealFloating σ.dtype] (x : Tensor σ) (cap : Float) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.softcap! x.raw cap)

/-- Average over non-overlapping `pool × pool` windows. -/
def avgPool2d {b c h w : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (x : Tensor ⟨#[b, c, h, w], d, dev⟩) (pool : Nat)
    (_pool : 0 < pool := by first | exact of_decide_eq_true rfl | omega) :
    Tensor ⟨#[b, c, h / pool, w / pool], d, dev⟩ :=
  if hEmpty : Shape.numel #[b, c, h / pool, w / pool] = 0 then Tensor.empty _ hEmpty
  else Tensor.ofRaw! (RawTensor.avgPool2d! x.raw #[pool, pool] #[pool, pool] #[0, 0])

/-- Group normalization over the channel axis. -/
def groupNorm {b c h w : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (x : Tensor ⟨#[b, c, h, w], d, dev⟩) (groups : Nat) (weight bias : Tensor ⟨#[c], d, dev⟩) (eps : Float)
    (_groups : 0 < groups ∧ groups ∣ c := by decide) : Tensor ⟨#[b, c, h, w], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.groupNorm! x.raw groups (some weight.raw) (some bias.raw) eps)

/-- How `resize1d` reads between input frames. -/
inductive ResizeMode where
  | nearest
  | linear

def ResizeMode.toInterpolateMode : ResizeMode → InterpolateMode
  | .nearest => .nearest
  | .linear => .linear

/-- Resize the last axis to `outFrames`. -/
def resize1d {batch channels frames : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (x : Tensor ⟨#[batch, channels, frames], d, dev⟩) (outFrames : Nat) (mode : ResizeMode)
    (_nonempty : outFrames = 0 ∨ 0 < frames := by omega) : Tensor ⟨#[batch, channels, outFrames], d, dev⟩ :=
  if hEmpty : Shape.numel #[batch, channels, outFrames] = 0 then Tensor.empty _ hEmpty
  else Tensor.ofRaw! (RawTensor.interpolate! x.raw #[outFrames] mode.toInterpolateMode false)

/-- Resize the two last axes to `height × width`; `mode` is one of the modes
libtorch defines for two resized axes. -/
def resize2d {b c h w : Nat} {d : DType} {dev : Device}
    (x : Tensor ⟨#[b, c, h, w], d, dev⟩) (height width : Nat) (mode : InterpolateMode)
    (_mode : mode ≠ .linear ∧ mode ≠ .trilinear := by decide)
    (_nonempty : (height = 0 ∨ width = 0) ∨ (0 < h ∧ 0 < w) := by omega) :
    Tensor ⟨#[b, c, height, width], d, dev⟩ :=
  if hEmpty : Shape.numel #[b, c, height, width] = 0 then Tensor.empty _ hEmpty
  else Tensor.ofRaw! (RawTensor.interpolate! x.raw #[height, width] mode false)

/-- Inverse of a one-sided STFT whose real and imaginary parts are packed in
the last axis, cut or padded to `length` samples. Frames `hopLength` apart
overlap-add under windows of `winLength`, so the hop is at most the window. A
window whose overlapped squares sum to zero at a sample is an error. -/
def istft? (nFft hopLength winLength : Nat) {frames : Nat} {dev : Device}
    (input : Tensor ⟨#[nFft / 2 + 1, frames, 2], .Float32, dev⟩)
    (window : Tensor ⟨#[winLength], .Float32, dev⟩) (center normalized : Bool) (length : Nat)
    (_valid : 0 < hopLength ∧ hopLength ≤ winLength ∧ winLength ≤ nFft := by
      first | exact of_decide_eq_true rfl | (refine ⟨?_, ?_, ?_⟩ <;> omega)) :
    Except String (Tensor ⟨#[length], .Float32, dev⟩) := do
  if hEmpty : Shape.numel #[length] = 0 then pure (Tensor.empty _ hEmpty)
  else pure (Tensor.ofRaw!
    (← RawTensor.istft? input.raw nFft hopLength winLength window.raw center normalized length))

/-- Sinusoidal embeddings `[batch, dim]` of timesteps scaled by `timeFactor`:
cosines then sines of `dim / 2` frequencies from 1 down to `1 / maxPeriod`, and
a zero column when `dim` is odd. -/
def timestepEmbedding {batch : Nat} {dev : Device}
    (t : Tensor ⟨#[batch], .Float32, dev⟩) (dim : Nat)
    (maxPeriod : Float := 10000.0) (timeFactor : Float := 1000.0) :
    Tensor ⟨#[batch, dim], .Float32, dev⟩ :=
  Tensor.ofRaw! (RawTensor.timestepEmbedding! t.raw dim maxPeriod timeFactor)

/-- The first image of a batch with values in `[-1, 1]`, as a binary PPM file. -/
def savePPM {b h w : Nat} {d : DType} {dev : Device} [NeZero b]
    (image : Tensor ⟨#[b, 3, h, w], d, dev⟩) (path : System.FilePath) : IO Unit :=
  RawTensor.savePPM! image.raw path.toString

/-- `n` tensors of one shape along a new first axis. -/
def stack {s : Shape} {d : DType} {dev : Device} {n : Nat} [NeZero n]
    (parts : Vector (Tensor ⟨s, d, dev⟩) n) : Tensor ⟨#[n] ++ s, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.catMany! (parts.toArray.map (RawTensor.reshape! ·.raw (#[1] ++ s))) 0)

end Tyr.Tensor
