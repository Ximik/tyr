/-
  Examples/NanoChat/GPT.lean

  The GPT of karpathy/nanochat (`nanochat/gpt.py`).
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.TensorStruct.Indexed
import Tyr.IO.SafeTensors.Source
import Tyr.Lib.RoPE

namespace Examples.NanoChat.GPT

open Tyr

variable {device : Device}

/-! ## Configuration -/

/-- Attention span of a layer: the whole sequence, or a short window. -/
inductive Window where
  | long
  | short
  deriving Repr, BEq, DecidableEq

structure Config where
  sequenceLen : Nat := 2048
  vocabSize : Nat := 32768
  nLayer : Nat := 12
  nHead : Nat := 6
  nKvHead : Nat := 6
  /-- Each head has `2 * halfHeadDim` channels. -/
  halfHeadDim : Nat := 64
  /-- Tiled across the layers; the last layer is always `long`. -/
  windowPattern : Array Window := #[.short, .short, .short, .long]
  vocabPos : 0 < vocabSize := by decide
  headsValid : 0 < nKvHead ∧ nKvHead ∣ nHead := by decide
  patternNonempty : 0 < windowPattern.size := by decide
  /-- The smear gate reads the first 24 channels of the embedding. -/
  smearChannels : 24 ≤ nHead * (2 * halfHeadDim) := by decide
  deriving Repr

namespace Config

def headDim (cfg : Config) : Nat := 2 * cfg.halfHeadDim

def modelDim (cfg : Config) : Nat := cfg.nHead * (2 * cfg.halfHeadDim)

def kvDim (cfg : Config) : Nat := cfg.nKvHead * (2 * cfg.halfHeadDim)

/-- The embedding and lm_head rows: `vocabSize` rounded up to a multiple of 64. -/
def paddedVocab (cfg : Config) : Nat := (cfg.vocabSize + 63) / 64 * 64

theorem vocab_le_paddedVocab (cfg : Config) : cfg.vocabSize ≤ cfg.paddedVocab := by
  unfold paddedVocab; omega

/-- Whether layer `i` mixes a value embedding into its values: every other
layer, ending with the last. -/
def hasVe (cfg : Config) (i : Nat) : Bool := i % 2 == (cfg.nLayer - 1) % 2

/-- `ceil(sequenceLen / 4)` rounded up to a multiple of 128. -/
def shortWindow (cfg : Config) : Nat := (cfg.sequenceLen + 511) / 512 * 128

/-- How many earlier positions layer `i` attends to, besides its own. -/
def window (cfg : Config) (i : Nat) : Nat :=
  if i + 1 = cfg.nLayer then cfg.sequenceLen
  else match cfg.windowPattern[i % cfg.windowPattern.size]'(Nat.mod_lt _ cfg.patternNonempty) with
    | .long => cfg.sequenceLen
    | .short => cfg.shortWindow

/-- The layer whose output the final residual subtracts. -/
def backoutLayer (cfg : Config) : Nat := cfg.nLayer / 2

/-- A `window_pattern` string: `S` or `L` per layer, in either case. -/
def parseWindowPattern (s : String) : Except String (Array Window) :=
  s.toList.toArray.mapM fun c =>
    match c.toUpper with
    | 'L' => .ok .long
    | 'S' => .ok .short
    | _ => .error s!"window_pattern: '{c}' is neither S nor L"

def windowPatternString (pattern : Array Window) : String :=
  String.ofList (pattern.toList.map fun | .long => 'L' | .short => 'S')

/-- The configuration of upstream's `GPTConfig` fields, with the facts the model
relies on checked. -/
def make? (sequenceLen vocabSize nLayer nHead nKvHead nEmbd : Nat) (windowPattern : Array Window) :
    Except String Config := do
  let ⟨vocabPos⟩ ← if h : 0 < vocabSize then pure (PLift.up h) else
    throw "vocab_size must be positive"
  let ⟨headsValid⟩ ← if h : 0 < nKvHead ∧ nKvHead ∣ nHead then pure (PLift.up h) else
    throw s!"n_kv_head {nKvHead} must be positive and divide n_head {nHead}"
  let ⟨patternNonempty⟩ ← if h : 0 < windowPattern.size then pure (PLift.up h) else
    throw "window_pattern must be nonempty"
  let halfHeadDim := nEmbd / nHead / 2
  unless 0 < nHead ∧ nHead * (2 * halfHeadDim) = nEmbd do
    throw s!"n_embd {nEmbd} must split into n_head {nHead} heads of an even width"
  let ⟨smearChannels⟩ ← if h : 24 ≤ nHead * (2 * halfHeadDim) then pure (PLift.up h) else
    throw s!"n_embd {nEmbd} must be at least 24"
  pure { sequenceLen, vocabSize, nLayer, nHead, nKvHead, halfHeadDim, windowPattern,
         vocabPos, headsValid, patternNonempty, smearChannels }

/-- The `model_config` object of a nanochat checkpoint's metadata. -/
def ofJson? (j : Lean.Json) : Except String Config := do
  make? (← j.getObjValAs? Nat "sequence_len") (← j.getObjValAs? Nat "vocab_size")
    (← j.getObjValAs? Nat "n_layer") (← j.getObjValAs? Nat "n_head") (← j.getObjValAs? Nat "n_kv_head")
    (← j.getObjValAs? Nat "n_embd") (← parseWindowPattern (← j.getObjValAs? String "window_pattern"))

def toJson (cfg : Config) : Lean.Json :=
  Lean.Json.mkObj [
    ("sequence_len", Lean.toJson cfg.sequenceLen), ("vocab_size", Lean.toJson cfg.vocabSize),
    ("n_layer", Lean.toJson cfg.nLayer), ("n_head", Lean.toJson cfg.nHead),
    ("n_kv_head", Lean.toJson cfg.nKvHead), ("n_embd", Lean.toJson cfg.modelDim),
    ("window_pattern", Lean.toJson (windowPatternString cfg.windowPattern))]

/-- The parameter counts of `GPT.num_scaling_params`. -/
structure ScalingParams where
  wte : Nat
  valueEmbeds : Nat
  lmHead : Nat
  transformerMatrices : Nat
  scalars : Nat
  deriving Repr

def ScalingParams.total (p : ScalingParams) : Nat :=
  p.wte + p.valueEmbeds + p.lmHead + p.transformerMatrices + p.scalars

private def veLayers (cfg : Config) : Nat := (List.range cfg.nLayer).countP (cfg.hasVe ·)

def numScalingParams (cfg : Config) : ScalingParams :=
  let d := cfg.modelDim
  let perLayer := d * d + 2 * (cfg.kvDim * d) + d * d + 4 * d * d + d * (4 * d)
  { wte := cfg.paddedVocab * d
    valueEmbeds := veLayers cfg * (cfg.paddedVocab * cfg.kvDim)
    lmHead := cfg.paddedVocab * d
    transformerMatrices := cfg.nLayer * perLayer + veLayers cfg * (cfg.nKvHead * 12)
    scalars := 2 * cfg.nLayer + 24 + 1 + 1 }

/-- The weights that multiply the token stream (`GPT.num_matmul_params`): the
blocks, `lm_head` and `smear_gate`. -/
def numMatmulParams (cfg : Config) : Nat :=
  let p := cfg.numScalingParams
  p.transformerMatrices + p.lmHead + 24

/-- `GPT.estimate_flops`: forward and backward FLOPs per token. -/
def estimateFlops (cfg : Config) : Nat :=
  let attention := (List.range cfg.nLayer).foldl (init := 0) fun acc i =>
    acc + 12 * cfg.nHead * cfg.headDim * min (cfg.window i) cfg.sequenceLen
  6 * cfg.numMatmulParams + attention

end Config

/-! ## Parameters

Matrices and scalars are Float32. The token and value embeddings are stored in
the compute dtype `dtype`; matrices are cast to it where they are used. -/

/-- The value-embedding gate of a layer: `nKvHead` outputs from 12 channels. -/
abbrev VeGate (cfg : Config) (hasVe : Bool) :=
  Select Unit (Tensor { shape := #[cfg.nKvHead, 12], dtype := .Float32, device := device }) hasVe

structure Attention (cfg : Config) (hasVe : Bool) where
  c_q : Tensor { shape := #[cfg.modelDim, cfg.modelDim], dtype := .Float32, device := device }
  c_k : Tensor { shape := #[cfg.kvDim, cfg.modelDim], dtype := .Float32, device := device }
  c_v : Tensor { shape := #[cfg.kvDim, cfg.modelDim], dtype := .Float32, device := device }
  c_proj : Tensor { shape := #[cfg.modelDim, cfg.modelDim], dtype := .Float32, device := device }
  ve_gate : VeGate (device := device) cfg hasVe
  deriving TensorStruct

structure MLP (cfg : Config) where
  c_fc : Tensor { shape := #[4 * cfg.modelDim, cfg.modelDim], dtype := .Float32, device := device }
  c_proj : Tensor { shape := #[cfg.modelDim, 4 * cfg.modelDim], dtype := .Float32, device := device }
  deriving TensorStruct

/-- The matrices of layer `i`. -/
structure Block (cfg : Config) (i : Nat) where
  attn : Attention (device := device) cfg (cfg.hasVe i)
  mlp : MLP (device := device) cfg
  deriving TensorStruct

/-- The value embedding of layer `i`, on the layers `Config.hasVe` selects. -/
abbrev ValueEmbed (cfg : Config) (dtype : DType) (i : Nat) :=
  Select Unit (Tensor { shape := #[cfg.paddedVocab, cfg.kvDim], dtype, device := device }) (cfg.hasVe i)

structure Layer (cfg : Config) (dtype : DType) (i : Nat) where
  block : Block (device := device) cfg i
  value_embed : ValueEmbed (device := device) cfg dtype i
  deriving TensorStruct

structure GPT (cfg : Config) (dtype : DType) where
  wte : Tensor { shape := #[cfg.paddedVocab, cfg.modelDim], dtype, device := device }
  layers : IndexedList (Layer (device := device) cfg dtype) 0 cfg.nLayer
  lm_head : Tensor { shape := #[cfg.paddedVocab, cfg.modelDim], dtype := .Float32, device := device }
  resid_lambdas : Tensor { shape := #[cfg.nLayer], dtype := .Float32, device := device }
  x0_lambdas : Tensor { shape := #[cfg.nLayer], dtype := .Float32, device := device }
  smear_gate : Tensor { shape := #[1, 24], dtype := .Float32, device := device }
  smear_lambda : Tensor { shape := #[1], dtype := .Float32, device := device }
  backout_lambda : Tensor { shape := #[1], dtype := .Float32, device := device }
  deriving TensorStruct

/-! ## Initialization (`GPT.init_weights`) -/

private def uniform (shape : Shape) (lo hi : Float) (device : Device) :
    IO (Tensor { shape, dtype := .Float32, device }) := do
  Tensor.parameter (← Tensor.uniformLike (Tensor.zeros shape (device := device)) lo hi)

private def normal (shape : Shape) (std : Float) (device : Device) :
    IO (Tensor { shape, dtype := .Float32, device }) := do
  Tensor.parameter (Tensor.mulScalar (← Tensor.randn shape (device := device)) std)

private def zeroParam (shape : Shape) (device : Device) :
    IO (Tensor { shape, dtype := .Float32, device }) :=
  Tensor.parameter (Tensor.zeros shape (device := device))

private def castParam {s : Shape} (t : Tensor { shape := s, dtype := .Float32, device := device })
    (dtype : DType) : IO (Tensor { shape := s, dtype, device := device }) :=
  Tensor.parameter (Tensor.castDType t dtype)

/-- Uniform bound with the standard deviation `1 / sqrt modelDim`. -/
private def initBound (cfg : Config) : Float :=
  Float.sqrt 3.0 / Float.sqrt cfg.modelDim.toFloat

def Block.init (cfg : Config) (i : Nat) (device : Device) : IO (Block (device := device) cfg i) := do
  let s := initBound cfg
  let ve_gate ← Select.build (cfg.hasVe i) (pure ()) (uniform #[cfg.nKvHead, 12] 0.0 0.02 device)
  pure {
    attn := {
      c_q := ← uniform _ (-s) s device
      c_k := ← uniform _ (-s) s device
      c_v := ← uniform _ (-s) s device
      c_proj := ← zeroParam _ device
      ve_gate }
    mlp := {
      c_fc := ← uniform _ (-s * 0.4) (s * 0.4) device
      c_proj := ← zeroParam _ device } }

/-- Scalar `i / (nLayer - 1)` per layer, with `nLayer - 1` taken as at least 1. -/
private def layerFractions (nLayer : Nat) : Array Float :=
  Array.ofFn fun (i : Fin nLayer) => i.val.toFloat / (max (nLayer - 1) 1).toFloat

def GPT.init (cfg : Config) (dtype : DType) (device : Device) : IO (GPT (device := device) cfg dtype) := do
  let s := initBound cfg
  let layers ← IndexedList.ofFnM (fun i => do
      let block ← Block.init cfg i device
      let value_embed ← Select.build (cfg.hasVe i) (pure ())
        (do castParam (← uniform #[cfg.paddedVocab, cfg.kvDim] (-s) s device) dtype)
      pure { block, value_embed }) 0 cfg.nLayer
  let fractions := layerFractions cfg.nLayer
  let resid := Tensor.fromFloatArrayShaped (fractions.map fun f => 1.15 - 0.10 * f) #[cfg.nLayer]
    (by simp [fractions, layerFractions])
  let x0 := Tensor.fromFloatArrayShaped (fractions.map fun f => 0.20 - 0.15 * f) #[cfg.nLayer]
    (by simp [fractions, layerFractions])
  pure {
    wte := ← castParam (← normal _ 0.8 device) dtype
    layers
    lm_head := ← normal _ 0.001 device
    resid_lambdas := ← Tensor.parameter (resid.to device)
    x0_lambdas := ← Tensor.parameter (x0.to device)
    smear_gate := ← uniform _ 0.0 0.02 device
    smear_lambda := ← zeroParam _ device
    backout_lambda := ← Tensor.parameter (Tensor.full #[1] 0.2 (device := device)) }

/-! ## Forward -/

/-- `torch.finfo(torch.float32).eps`: `F.rms_norm` without `eps` accumulates
in Float32 and uses this value, also for BFloat16 inputs. -/
def rmsEps : Float := 1.1920928955078125e-07

/-- `F.rms_norm` over the last axis, without weight. -/
def norm {s : Shape} {dtype : DType} (x : Tensor ⟨s, dtype, device⟩)
    (rank : 0 < s.size := by simp) : Tensor ⟨s, dtype, device⟩ :=
  Tensor.castDType (Tensor.rmsNorm x rmsEps rank) dtype

/-- `x @ wᵀ` with `w` cast to the dtype of `x`. -/
def linear {batch seq inDim outDim : Nat} {dtype : DType} [DType.RealFloating dtype]
    (x : Tensor ⟨#[batch, seq, inDim], dtype, device⟩)
    (w : Tensor ⟨#[outDim, inDim], .Float32, device⟩) : Tensor ⟨#[batch, seq, outDim], dtype, device⟩ :=
  Tensor.linear3d x (Tensor.castDType w dtype)

/-- `scalar * x` for a one-element Float32 tensor, computed in the dtype of `x`. -/
def scale {s : Shape} {dtype : DType} [DType.Promotes dtype dtype dtype]
    (scalar : Tensor ⟨#[1], .Float32, device⟩) (x : Tensor ⟨s, dtype, device⟩)
    (h : Shape.BroadcastToCompatible #[1] s := by broadcast_shape) : Tensor ⟨s, dtype, device⟩ :=
  Tensor.broadcastTo (Tensor.castDType scalar dtype) s h * x

/-- The positions `GPT.forward` admits: `rotary_seq_len`, ten times `sequenceLen`. -/
def Config.rotaryLen (cfg : Config) : Nat := 10 * cfg.sequenceLen

/-- The rotary tables of `GPT._precompute_rotary_embeddings` (base 100000) for
`Config.rotaryLen` positions. -/
def Config.rope (cfg : Config) (device : Device) : IO (RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim) :=
  RoPE.RoPECache.init cfg.rotaryLen cfg.halfHeadDim 100000.0 device

/-- The rotary tables of positions `[start, start + len)` in `dtype`, for
`Tensor.applyRotary`. -/
structure Rotary (cfg : Config) (dtype : DType) (len : Nat) where
  cos : Tensor { shape := #[len, cfg.halfHeadDim], dtype, device := device }
  sin : Tensor { shape := #[len, cfg.halfHeadDim], dtype, device := device }

/-- `apply_rotary_emb` rotates by `-θ` and `Tensor.applyRotary` by `θ`, so the
table holds `-sin`. -/
def Rotary.ofCache {cfg : Config} (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (dtype : DType) [DType.ScalarPromotes dtype .Float32 dtype] (start len : Nat)
    (h : start + len ≤ cfg.rotaryLen) : Rotary (device := device) cfg dtype len :=
  { cos := Tensor.castDType (Tensor.slice rope.cos 0 start len (by simp) (by simpa using h)) dtype
    sin := Tensor.mulScalar (Tensor.castDType (Tensor.slice rope.sin 0 start len (by simp) (by simpa using h)) dtype) (-1.0) }

def applyRotary {batch seq heads : Nat} {cfg : Config} {dtype : DType}
    (x : Tensor ⟨#[batch, seq, heads, 2 * cfg.halfHeadDim], dtype, device⟩)
    (rot : Rotary (device := device) cfg dtype seq) :
    Tensor ⟨#[batch, seq, heads, 2 * cfg.halfHeadDim], dtype, device⟩ :=
  Tensor.applyRotary x rot.cos rot.sin

/-- Causal attention over at most `window + 1` positions per query. -/
def attend {batch seq : Nat} {cfg : Config} {dtype : DType} [DType.RealFloating dtype]
    (q : Tensor ⟨#[batch, cfg.nHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩)
    (k v : Tensor ⟨#[batch, cfg.nKvHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩)
    (window : Nat) : Tensor ⟨#[batch, cfg.nHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ :=
  have heads : Tensor.AttentionHeads cfg.nHead cfg.nKvHead true := Or.inr ⟨rfl, cfg.headsValid.2⟩
  if window < seq then
    -- `Tensor.attentionWindow` admits `window` keys, including the query's own.
    Tensor.attentionWindow q k v true true (window + 1) heads
  else
    Tensor.attentionGQA q k v true true heads

/-- Floating compute dtypes whose arithmetic with each other and with host
scalars stays in the dtype. -/
class Compute (dtype : DType) : Prop where
  floating : DType.RealFloating dtype
  promotes : DType.Promotes dtype dtype dtype
  scalar : DType.ScalarPromotes dtype .Float32 dtype

attribute [instance] Compute.floating Compute.promotes Compute.scalar

instance : Compute .Float32 := ⟨inferInstance, inferInstance, inferInstance⟩
instance : Compute .BFloat16 := ⟨inferInstance, inferInstance, inferInstance⟩

/-- `CausalSelfAttention.forward` without a KV cache. `ve` is the layer's value
embedding of the input tokens. -/
def Attention.forward {batch seq : Nat} {cfg : Config} {hasVe : Bool} {dtype : DType} [Compute dtype]
    (attn : Attention (device := device) cfg hasVe)
    (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)
    (ve : Select Unit (Tensor ⟨#[batch, seq, cfg.kvDim], dtype, device⟩) hasVe)
    (rot : Rotary (device := device) cfg dtype seq) (window : Nat) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  have hD : 12 ≤ cfg.modelDim := by have := cfg.smearChannels; unfold Config.modelDim; omega
  let q := (linear x attn.c_q).reshape #[batch, seq, cfg.nHead, 2 * cfg.halfHeadDim]
    (by simp [Config.modelDim, Nat.mul_assoc])
  let k := (linear x attn.c_k).reshape #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
    (by simp [Config.kvDim, Nat.mul_assoc])
  let v := (linear x attn.c_v).reshape #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
    (by simp [Config.kvDim, Nat.mul_assoc])
  let v := match hasVe, attn.ve_gate, ve with
    | _, .ofFalse _, .ofFalse _ => v
    | _, .ofTrue gate, .ofTrue ve =>
      let ve := ve.reshape #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
        (by simp [Config.kvDim, Nat.mul_assoc])
      let g := Tensor.mulScalar (Tensor.sigmoid (linear (Tensor.slice x 2 0 12) gate)) 3.0
      let g := (g.reshape #[batch, seq, cfg.nKvHead, 1]).broadcastTo
        #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
      v + g * ve
  let q := Tensor.mulScalar (norm (applyRotary q rot)) 1.2
  let k := Tensor.mulScalar (norm (applyRotary k rot)) 1.2
  let y := attend (cfg := cfg) q.splitHeads k.splitHeads v.splitHeads window
  linear (y.joinHeads.reshape #[batch, seq, cfg.modelDim] (by simp [Config.modelDim, Nat.mul_assoc]))
    attn.c_proj

def MLP.forward {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (mlp : MLP (device := device) cfg) (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  let h := Tensor.relu (linear x mlp.c_fc)
  linear (h * h) mlp.c_proj

def Block.forward {batch seq : Nat} {cfg : Config} {i : Nat} {dtype : DType} [Compute dtype]
    (block : Block (device := device) cfg i)
    (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)
    (ve : Select Unit (Tensor ⟨#[batch, seq, cfg.kvDim], dtype, device⟩) (cfg.hasVe i))
    (rot : Rotary (device := device) cfg dtype seq) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  let x := x + block.attn.forward (norm x) ve rot (cfg.window i)
  x + block.mlp.forward (norm x)

/-- Each position plus `smear_lambda * σ(smear_gate · x[..., :24])` times the
previous position; the first position is unchanged. -/
def smear {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype)
    (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  have hD := cfg.smearChannels
  let gate := scale m.smear_lambda (Tensor.sigmoid (linear (Tensor.slice x 2 0 24 (by simp) (by simp [Config.modelDim]; omega)) m.smear_gate))
  let first := Tensor.castDType (Tensor.zeros #[batch, 1, cfg.modelDim] (device := device)) dtype
  let prev : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
    Tensor.slice (Tensor.cat first x 1) 1 0 seq (by simp) (by simp)
  let gate : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ := gate.broadcastTo _
  x + gate * prev

/-- One element of a per-layer scalar vector. -/
private def layerScalar {n : Nat} (t : Tensor ⟨#[n], .Float32, device⟩) (i : Nat) (h : i < n) :
    Tensor ⟨#[1], .Float32, device⟩ :=
  Tensor.slice t 0 i 1 (by simp) (by simp; omega)

private def lookupValueEmbed {batch seq vocab kvDim : Nat} {dtype : DType} {b : Bool}
    (idx : Indices #[batch, seq] vocab device)
    : Select Unit (Tensor ⟨#[vocab, kvDim], dtype, device⟩) b →
      Select Unit (Tensor ⟨#[batch, seq, kvDim], dtype, device⟩) b
  | .ofFalse () => .ofFalse ()
  | .ofTrue table => .ofTrue (Tensor.embedding idx table)

/-- `GPT.forward` without a KV cache: logits over the vocabulary, softcapped at 15, in Float32. -/
def GPT.forward {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype)
    (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (idx : Indices #[batch, seq] cfg.vocabSize device) (hseq : seq ≤ cfg.rotaryLen) :
    IO (Tensor ⟨#[batch, seq, cfg.vocabSize], .Float32, device⟩) := do
  let rot := Rotary.ofCache rope dtype 0 seq (by omega)
  let idx := idx.widen cfg.vocab_le_paddedVocab
  let x0 := smear m (norm (Tensor.embedding idx m.wte))
  let (x, backout) ← m.layers.foldlMIn (fun (x, backout) i hi layer => do
      let x := scale (layerScalar m.resid_lambdas i (by omega)) x
        + scale (layerScalar m.x0_lambdas i (by omega)) x0
      let x := layer.block.forward x (lookupValueEmbed idx layer.value_embed) rot
      pure (x, if i = cfg.backoutLayer then some x else backout))
    (x0, (none : Option (Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)))
  let x := match backout with
    | some b => x - scale m.backout_lambda b
    | none => x
  let logits := linear (norm x) m.lm_head
  let logits := Tensor.toFloat32 (Tensor.slice logits 2 0 cfg.vocabSize (by simp) (by simp [cfg.vocab_le_paddedVocab]))
  pure (Tensor.mulScalar (Tensor.tanh (Tensor.divScalar logits 15.0)) 15.0)

/-- Mean cross entropy of `logits` against `targets` over all positions. -/
def loss {batch seq vocab : Nat}
    (logits : Tensor ⟨#[batch, seq, vocab], .Float32, device⟩) (targets : Indices #[batch, seq] vocab device)
    (h : 0 < batch * seq) : Tensor ⟨#[], .Float32, device⟩ :=
  Tensor.crossEntropy (logits.reshape #[batch * seq, vocab]) (targets.reshape #[batch * seq]) h

/-- Cross entropy of each position, flattened (`loss_reduction='none'`). -/
def lossPerToken {batch seq vocab : Nat}
    (logits : Tensor ⟨#[batch, seq, vocab], .Float32, device⟩) (targets : Indices #[batch, seq] vocab device) :
    Tensor ⟨#[batch * seq], .Float32, device⟩ :=
  Tensor.crossEntropyNone (logits.reshape #[batch * seq, vocab]) (targets.reshape #[batch * seq])

/-! ## Weights

Tensors are named as in the `state_dict` of upstream's `GPT`; each is cast to
its field's dtype. -/

open Tyr.SafeTensors (Source)

private def loadAs (src : Source) (name : String) (shape : Shape) (dtype : DType) (device : Device) :
    IO (Tensor ⟨shape, dtype, device⟩) := do
  Tensor.parameter (Tensor.castDType (← src.load name shape device).2 dtype)

def Block.load (src : Source) (cfg : Config) (i : Nat) (device : Device) :
    IO (Block (device := device) cfg i) := do
  let p := s!"transformer.h.{i}"
  pure {
    attn := {
      c_q := ← loadAs src s!"{p}.attn.c_q.weight" _ .Float32 device
      c_k := ← loadAs src s!"{p}.attn.c_k.weight" _ .Float32 device
      c_v := ← loadAs src s!"{p}.attn.c_v.weight" _ .Float32 device
      c_proj := ← loadAs src s!"{p}.attn.c_proj.weight" _ .Float32 device
      ve_gate := ← Select.build (cfg.hasVe i) (pure ())
        (loadAs src s!"{p}.attn.ve_gate.weight" _ .Float32 device) }
    mlp := {
      c_fc := ← loadAs src s!"{p}.mlp.c_fc.weight" _ .Float32 device
      c_proj := ← loadAs src s!"{p}.mlp.c_proj.weight" _ .Float32 device } }

def GPT.load (src : Source) (cfg : Config) (dtype : DType) (device : Device) :
    IO (GPT (device := device) cfg dtype) := do
  let layers ← IndexedList.ofFnM (fun i => do
      let block ← Block.load src cfg i device
      let value_embed ← Select.build (cfg.hasVe i) (pure ())
        (loadAs src s!"value_embeds.{i}.weight" _ dtype device)
      pure { block, value_embed }) 0 cfg.nLayer
  pure {
    wte := ← loadAs src "transformer.wte.weight" _ dtype device
    layers
    lm_head := ← loadAs src "lm_head.weight" _ .Float32 device
    resid_lambdas := ← loadAs src "resid_lambdas" _ .Float32 device
    x0_lambdas := ← loadAs src "x0_lambdas" _ .Float32 device
    smear_gate := ← loadAs src "smear_gate.weight" _ .Float32 device
    smear_lambda := ← loadAs src "smear_lambda" _ .Float32 device
    backout_lambda := ← loadAs src "backout_lambda" _ .Float32 device }

private def selectTensors {α : Type} {b : Bool} (f : α → Array (String × RawTensor)) :
    Select Unit α b → Array (String × RawTensor)
  | .ofFalse () => #[]
  | .ofTrue x => f x

/-- Every tensor under its upstream `state_dict` name, in `state_dict` order. -/
def GPT.namedTensors {cfg : Config} {dtype : DType} (m : GPT (device := device) cfg dtype) :
    Array (String × RawTensor) :=
  let blocks := m.layers.foldl (init := #[]) fun acc i l =>
    let p := s!"transformer.h.{i}"
    acc ++ #[(s!"{p}.attn.c_q.weight", l.block.attn.c_q.raw), (s!"{p}.attn.c_k.weight", l.block.attn.c_k.raw),
      (s!"{p}.attn.c_v.weight", l.block.attn.c_v.raw), (s!"{p}.attn.c_proj.weight", l.block.attn.c_proj.raw)]
      ++ selectTensors (fun g => #[(s!"{p}.attn.ve_gate.weight", g.raw)]) l.block.attn.ve_gate
      ++ #[(s!"{p}.mlp.c_fc.weight", l.block.mlp.c_fc.raw), (s!"{p}.mlp.c_proj.weight", l.block.mlp.c_proj.raw)]
  let valueEmbeds := m.layers.foldl (init := #[]) fun acc i l =>
    acc ++ selectTensors (fun t => #[(s!"value_embeds.{i}.weight", t.raw)]) l.value_embed
  #[("resid_lambdas", m.resid_lambdas.raw), ("x0_lambdas", m.x0_lambdas.raw),
    ("smear_lambda", m.smear_lambda.raw), ("backout_lambda", m.backout_lambda.raw),
    ("transformer.wte.weight", m.wte.raw)] ++ blocks
    ++ #[("lm_head.weight", m.lm_head.raw), ("smear_gate.weight", m.smear_gate.raw)] ++ valueEmbeds

end Examples.NanoChat.GPT
