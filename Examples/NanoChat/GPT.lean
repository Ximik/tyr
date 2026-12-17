/-
  Examples/NanoChat/GPT.lean

  The GPT of karpathy/nanochat (`nanochat/gpt.py`).
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.TensorStruct.Indexed
import Tyr.Lib.Checkpoint.Plan
import Tyr.Lib.RoPE
import Tyr.Lib.Attention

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
  vocabSize : PosNat := 32768
  nLayer : Nat := 12
  nHead : Nat := 6
  nKvHead : PosNat := 6
  /-- Each head has `2 * halfHeadDim` channels. -/
  halfHeadDim : Nat := 64
  /-- Tiled across the layers; the last layer is always `long`. -/
  windowPattern : Array Window := #[.short, .short, .short, .long]
  kvHeadsDivide : nKvHead.val ∣ nHead := by decide
  patternNonempty : 0 < windowPattern.size := by decide
  /-- The smear gate reads the first 24 channels of the embedding. -/
  smearChannels : 24 ≤ nHead * (2 * halfHeadDim) := by decide
  deriving Repr

instance (cfg : Config) : NeZero cfg.nHead := ⟨fun h => by have := cfg.smearChannels; simp [h] at this⟩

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
  let some vocabSize := (if h : 0 < vocabSize then some ⟨vocabSize, h⟩ else none : Option PosNat)
    | throw "vocab_size must be positive"
  let ⟨nKvHead, kvHeadsDivide⟩ ← if h : 0 < nKvHead ∧ nKvHead ∣ nHead then
      pure (⟨⟨nKvHead, h.1⟩, h.2⟩ : (k : PosNat) ×' k.val ∣ nHead) else
    throw s!"n_kv_head {nKvHead} must be positive and divide n_head {nHead}"
  let ⟨patternNonempty⟩ ← if h : 0 < windowPattern.size then pure (PLift.up h) else
    throw "window_pattern must be nonempty"
  let halfHeadDim := nEmbd / nHead / 2
  unless 0 < nHead ∧ nHead * (2 * halfHeadDim) = nEmbd do
    throw s!"n_embd {nEmbd} must split into n_head {nHead} heads of an even width"
  let ⟨smearChannels⟩ ← if h : 24 ≤ nHead * (2 * halfHeadDim) then pure (PLift.up h) else
    throw s!"n_embd {nEmbd} must be at least 24"
  pure { sequenceLen, vocabSize, nLayer, nHead, nKvHead, halfHeadDim, windowPattern,
         kvHeadsDivide, patternNonempty, smearChannels }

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
  When (Tensor { shape := #[cfg.nKvHead, 12], dtype := .Float32, device := device }) hasVe

structure Attention (cfg : Config) (hasVe : Bool) where
  c_q : Tensor { shape := #[cfg.modelDim, cfg.modelDim], dtype := .Float32, device := device }
  c_k : Tensor { shape := #[cfg.kvDim, cfg.modelDim], dtype := .Float32, device := device }
  c_v : Tensor { shape := #[cfg.kvDim, cfg.modelDim], dtype := .Float32, device := device }
  c_proj : Tensor { shape := #[cfg.modelDim, cfg.modelDim], dtype := .Float32, device := device }
  ve_gate : VeGate (device := device) cfg hasVe
  deriving TensorStruct, TensorStructBuild

structure MLP (cfg : Config) where
  c_fc : Tensor { shape := #[4 * cfg.modelDim, cfg.modelDim], dtype := .Float32, device := device }
  c_proj : Tensor { shape := #[cfg.modelDim, 4 * cfg.modelDim], dtype := .Float32, device := device }
  deriving TensorStruct, TensorStructBuild

/-- The matrices of layer `i`. -/
structure Block (cfg : Config) (i : Nat) where
  attn : Attention (device := device) cfg (cfg.hasVe i)
  mlp : MLP (device := device) cfg
  deriving TensorStruct, TensorStructBuild

/-- The value embedding of layer `i`, on the layers `Config.hasVe` selects. -/
abbrev ValueEmbed (cfg : Config) (dtype : DType) (i : Nat) :=
  When (Tensor { shape := #[cfg.paddedVocab, cfg.kvDim], dtype, device := device }) (cfg.hasVe i)

structure Layer (cfg : Config) (dtype : DType) (i : Nat) where
  block : Block (device := device) cfg i
  value_embed : ValueEmbed (device := device) cfg dtype i
  deriving TensorStruct, TensorStructBuild

structure GPT (cfg : Config) (dtype : DType) where
  wte : Tensor { shape := #[cfg.paddedVocab, cfg.modelDim], dtype, device := device }
  layers : DVector (fun (i : Fin cfg.nLayer) => Layer (device := device) cfg dtype i)
  lm_head : Tensor { shape := #[cfg.paddedVocab, cfg.modelDim], dtype := .Float32, device := device }
  resid_lambdas : Tensor { shape := #[cfg.nLayer], dtype := .Float32, device := device }
  x0_lambdas : Tensor { shape := #[cfg.nLayer], dtype := .Float32, device := device }
  smear_gate : Tensor { shape := #[1, 24], dtype := .Float32, device := device }
  smear_lambda : Tensor { shape := #[1], dtype := .Float32, device := device }
  backout_lambda : Tensor { shape := #[1], dtype := .Float32, device := device }
  deriving TensorStruct, TensorStructBuild

/-! ## Initialization (`GPT.init_weights`) -/

private def uniform (shape : Shape) (lo hi : Float) (device : Device) :
    IO (Tensor { shape, dtype := .Float32, device }) := do
  let bounds ← IO.ofExcept (Interval.ofBounds? lo hi)
  Tensor.parameter (← Tensor.uniformLike (Tensor.zeros shape (device := device)) bounds)

private def normal (shape : Shape) (std : Float) (device : Device) :
    IO (Tensor { shape, dtype := .Float32, device }) := do
  Tensor.parameter (Tensor.mulScalar (← Tensor.randn shape (device := device)) std)

private def zeroParam (shape : Shape) (device : Device) :
    IO (Tensor { shape, dtype := .Float32, device }) :=
  Tensor.parameter (Tensor.zeros shape (device := device))

private def castParam {s : Shape} (t : Tensor { shape := s, dtype := .Float32, device := device })
    (dtype : DType) [DType.RealFloating dtype] : IO (Tensor { shape := s, dtype, device := device }) :=
  Tensor.parameter (Tensor.castDType t dtype)

/-- Uniform bound with the standard deviation `1 / sqrt modelDim`. -/
private def initBound (cfg : Config) : Float :=
  Float.sqrt 3.0 / Float.sqrt cfg.modelDim.toFloat

def Block.init (cfg : Config) (i : Nat) (device : Device) : IO (Block (device := device) cfg i) := do
  let s := initBound cfg
  let ve_gate ← When.build (cfg.hasVe i) (uniform #[cfg.nKvHead, 12] 0.0 0.02 device)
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

def GPT.init (cfg : Config) (dtype : DType) [DType.RealFloating dtype] (device : Device) : IO (GPT (device := device) cfg dtype) := do
  let s := initBound cfg
  let layers ← DVector.ofFnM (n := cfg.nLayer) (fun i => do
      let block ← Block.init cfg i device
      let value_embed ← When.build (cfg.hasVe i)
        (do castParam (← uniform #[cfg.paddedVocab, cfg.kvDim] (-s) s device) dtype)
      pure { block, value_embed })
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
def norm {s : Shape} {dtype : DType} [DType.Numeric dtype] (x : Tensor ⟨s, dtype, device⟩)
    (rank : 0 < s.size := by simp) : Tensor ⟨s, dtype, device⟩ :=
  Tensor.castDType (Tensor.rmsNorm x rmsEps rank) dtype

/-- `x @ wᵀ` with `w` cast to the dtype of `x`. -/
def linear {batch seq inDim outDim : Nat} {dtype : DType} [DType.RealFloating dtype]
    (x : Tensor ⟨#[batch, seq, inDim], dtype, device⟩)
    (w : Tensor ⟨#[outDim, inDim], .Float32, device⟩) : Tensor ⟨#[batch, seq, outDim], dtype, device⟩ :=
  Tensor.linear3d x (Tensor.castDType w dtype)

/-- `scalar * x` for a one-element Float32 tensor, computed in the dtype of `x`. -/
def scale {s : Shape} {dtype : DType} [DType.Numeric dtype] [DType.Promotes dtype dtype dtype]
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
    (dtype : DType) [DType.Numeric dtype] [DType.ScalarPromotes dtype .Float32 dtype] (start len : Nat)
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
  have heads : cfg.nKvHead.val ∣ cfg.nHead := cfg.kvHeadsDivide
  if window < seq then
    -- `Tensor.attentionWindow` admits `window` keys, including the query's own.
    Tensor.attentionWindow q k v (window + 1) heads
  else
    Tensor.attentionGQA q k v true heads

/-- Floating compute dtypes whose arithmetic with each other and with host
scalars stays in the dtype. -/
class Compute (dtype : DType) : Prop where
  floating : DType.RealFloating dtype
  promotes : DType.Promotes dtype dtype dtype
  scalar : DType.ScalarPromotes dtype .Float32 dtype

attribute [instance] Compute.floating Compute.promotes Compute.scalar

instance : Compute .Float32 := ⟨inferInstance, inferInstance, inferInstance⟩
instance : Compute .BFloat16 := ⟨inferInstance, inferInstance, inferInstance⟩

/-- `CausalSelfAttention`'s queries, keys and values of `x`, heads first: the
value embedding `ve` mixed into the values, rotary and QK norm applied, and
queries and keys scaled by 1.2. -/
def Attention.qkv {batch seq : Nat} {cfg : Config} {hasVe : Bool} {dtype : DType} [Compute dtype]
    (attn : Attention (device := device) cfg hasVe)
    (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)
    (ve : When (Tensor ⟨#[batch, seq, cfg.kvDim], dtype, device⟩) hasVe)
    (rot : Rotary (device := device) cfg dtype seq) :
    Tensor ⟨#[batch, cfg.nHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ ×
    Tensor ⟨#[batch, cfg.nKvHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ ×
    Tensor ⟨#[batch, cfg.nKvHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ :=
  have hD : 12 ≤ cfg.modelDim := by have := cfg.smearChannels; unfold Config.modelDim; omega
  let q := (linear x attn.c_q).reshape #[batch, seq, cfg.nHead, 2 * cfg.halfHeadDim]
    (by simp [Config.modelDim, Nat.mul_assoc])
  let k := (linear x attn.c_k).reshape #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
    (by simp [Config.kvDim, Nat.mul_assoc])
  let v := (linear x attn.c_v).reshape #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
    (by simp [Config.kvDim, Nat.mul_assoc])
  let v := match hasVe, attn.ve_gate, ve with
    | _, .none, .none => v
    | _, .some gate, .some ve =>
      let ve := ve.reshape #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
        (by simp [Config.kvDim, Nat.mul_assoc])
      let g := Tensor.mulScalar (Tensor.sigmoid (linear (Tensor.slice x 2 0 12) gate)) 3.0
      let g := (g.reshape #[batch, seq, cfg.nKvHead, 1]).broadcastTo
        #[batch, seq, cfg.nKvHead, 2 * cfg.halfHeadDim]
      v + g * ve
  let q := Tensor.mulScalar (norm (applyRotary q rot)) 1.2
  let k := Tensor.mulScalar (norm (applyRotary k rot)) 1.2
  (q.splitHeads, k.splitHeads, v.splitHeads)

/-- The output projection of the attended values `y`, heads first. -/
def Attention.out {batch seq : Nat} {cfg : Config} {hasVe : Bool} {dtype : DType} [Compute dtype]
    (attn : Attention (device := device) cfg hasVe)
    (y : Tensor ⟨#[batch, cfg.nHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  linear (y.joinHeads.reshape #[batch, seq, cfg.modelDim] (by simp [Config.modelDim, Nat.mul_assoc])) attn.c_proj

/-- How a layer attends: from a state `σ` (a layer's cache) and its queries,
keys and values to the attended values and the next state `σ'`. -/
abbrev Mix (σ σ' : Type) (cfg : Config) (dtype : DType) (batch seq : Nat) :=
  σ →
  Tensor ⟨#[batch, cfg.nHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ →
  Tensor ⟨#[batch, cfg.nKvHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ →
  Tensor ⟨#[batch, cfg.nKvHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ →
  Tensor ⟨#[batch, cfg.nHead, seq, 2 * cfg.halfHeadDim], dtype, device⟩ × σ'

def MLP.forward {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (mlp : MLP (device := device) cfg) (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  let h := Tensor.relu (linear x mlp.c_fc)
  linear (h * h) mlp.c_proj

def Block.forward {σ σ' : Type} {batch seq : Nat} {cfg : Config} {i : Nat}
    {dtype : DType} [Compute dtype] (block : Block (device := device) cfg i)
    (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)
    (ve : When (Tensor ⟨#[batch, seq, cfg.kvDim], dtype, device⟩) (cfg.hasVe i))
    (rot : Rotary (device := device) cfg dtype seq) (state : σ) (mix : Mix (device := device) σ σ' cfg dtype batch seq) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ × σ' :=
  let (q, k, v) := block.attn.qkv (norm x) ve rot
  let (y, state) := mix state q k v
  let x := x + block.attn.out y
  (x + block.mlp.forward (norm x), state)

/-- Each position plus `smear_lambda * σ(smear_gate · x[..., :24])` times the
position before it; `before` stands before the first. -/
def smear {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype)
    (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)
    (before : Tensor ⟨#[batch, 1, cfg.modelDim], dtype, device⟩) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  have hD := cfg.smearChannels
  let gate := scale m.smear_lambda (Tensor.sigmoid (linear (Tensor.slice x 2 0 24 (by simp) (by simp [Config.modelDim]; omega)) m.smear_gate))
  let prev : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
    Tensor.slice (Tensor.cat before x 1) 1 0 seq (by simp) (by simp)
  let gate : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ := gate.broadcastTo _
  x + gate * prev

/-- Zeros: what stands before the first position of a sequence. -/
private def noneBefore (batch : Nat) (cfg : Config) (dtype : DType) [DType.Numeric dtype] (device : Device) :
    Tensor ⟨#[batch, 1, cfg.modelDim], dtype, device⟩ :=
  Tensor.castDType (Tensor.zeros #[batch, 1, cfg.modelDim] (device := device)) dtype

/-- One element of a per-layer scalar vector. -/
private def layerScalar {n : Nat} (t : Tensor ⟨#[n], .Float32, device⟩) (i : Nat) (h : i < n) :
    Tensor ⟨#[1], .Float32, device⟩ :=
  Tensor.slice t 0 i 1 (by simp) (by simp; omega)

/-- The normed token embeddings. -/
def GPT.embed {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype) (idx : Indices #[batch, seq] cfg.paddedVocab device) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ :=
  norm (Tensor.embedding idx m.wte)

/-- Layer `i`: the residual and `x0` mix, then the block. -/
private def layerForward {σ σ' : Type} {batch seq : Nat} {cfg : Config} {dtype : DType}
    [Compute dtype]
    (m : GPT (device := device) cfg dtype) (i : Nat) (hi : i < cfg.nLayer) (layer : Layer (device := device) cfg dtype i)
    (idx : Indices #[batch, seq] cfg.paddedVocab device) (x x0 : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)
    (rot : Rotary (device := device) cfg dtype seq) (state : σ) (mix : Mix (device := device) σ σ' cfg dtype batch seq) :
    Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩ × σ' :=
  let x := scale (layerScalar m.resid_lambdas i hi) x + scale (layerScalar m.x0_lambdas i hi) x0
  layer.block.forward x (layer.value_embed.map (Tensor.embedding idx)) rot state mix

/-- Backout, norm, `lm_head`, the vocabulary slice and the softcap of 15, in Float32. -/
private def head {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype) (x : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)
    (backout : Option (Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)) :
    Tensor ⟨#[batch, seq, cfg.vocabSize], .Float32, device⟩ :=
  let x := match backout with
    | some b => x - scale m.backout_lambda b
    | none => x
  let logits := linear (norm x) m.lm_head
  let logits := Tensor.toFloat32 (Tensor.slice logits 2 0 cfg.vocabSize (by simp) (by simp [cfg.vocab_le_paddedVocab]))
  Tensor.mulScalar (Tensor.tanh (Tensor.divScalar logits 15.0)) 15.0

/-- `GPT.forward` without a KV cache: logits over the vocabulary, softcapped at 15, in Float32. -/
def GPT.forward {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype)
    (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (idx : Indices #[batch, seq] cfg.vocabSize device) (hseq : seq ≤ cfg.rotaryLen) :
    IO (Tensor ⟨#[batch, seq, cfg.vocabSize], .Float32, device⟩) := do
  let rot := Rotary.ofCache rope dtype 0 seq (by omega)
  let idx := idx.widen cfg.vocab_le_paddedVocab
  let x0 := smear m (m.embed idx) (noneBefore batch cfg dtype device)
  let (x, backout) ← m.layers.foldlM (fun (x, backout) i layer => do
      let (x, ()) := layerForward m i i.isLt layer idx x x0 rot ()
        fun () q k v => (attend (cfg := cfg) q k v (cfg.window i), ())
      pure (x, if i.val = cfg.backoutLayer then some x else backout))
    (x0, (none : Option (Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)))
  pure (head m x backout)

/-! ## KV cache (`nanochat/engine.py` `KVCache`) -/

abbrev LayerCache (cfg : Config) (dtype : DType) (batch cap len : Nat) :=
  KVCache (device := device) batch cfg.nKvHead (2 * cfg.halfHeadDim) cap len dtype

/-- Every layer's keys and values of the first `len` positions, and the
token embedding of the last one before the smear (`prev_embedding`). -/
structure Cache (cfg : Config) (dtype : DType) (batch cap len : Nat) where
  layers : DVector (fun (_ : Fin cfg.nLayer) => LayerCache (device := device) cfg dtype batch cap len)
  prev : Tensor ⟨#[batch, 1, cfg.modelDim], dtype, device⟩

/-- Layer `i` of the model. -/
private def GPT.layer {cfg : Config} {dtype : DType} (m : GPT (device := device) cfg dtype) (i : Fin cfg.nLayer) :
    Layer (device := device) cfg dtype i :=
  m.layers.get i (Nat.zero_le _)

/-- Run the layers over `caches`, updating each layer's cache with `mix`. -/
private def runCached {batch seq cap len len' : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype) (idx : Indices #[batch, seq] cfg.paddedVocab device)
    (x0 : Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩) (rot : Rotary (device := device) cfg dtype seq)
    (caches : DVector (fun (_ : Fin cfg.nLayer) => LayerCache (device := device) cfg dtype batch cap len))
    (mix : (i : Nat) → Mix (device := device) (LayerCache (device := device) cfg dtype batch cap len)
      (LayerCache (device := device) cfg dtype batch cap len') cfg dtype batch seq) :
    Tensor ⟨#[batch, seq, cfg.vocabSize], .Float32, device⟩ ×
      DVector (fun (_ : Fin cfg.nLayer) => LayerCache (device := device) cfg dtype batch cap len') :=
  let ((x, backout), caches) := caches.mapAccum (fun i (x, backout) cache =>
      let (x, cache) := layerForward m i i.isLt (m.layer i) idx x x0 rot cache (mix i)
      ((x, if i.val = cfg.backoutLayer then some x else backout), cache))
    (x0, (none : Option (Tensor ⟨#[batch, seq, cfg.modelDim], dtype, device⟩)))
  (head m x backout, caches)

/-- `GPT.forward` over a prompt with an empty cache of capacity `cap`: the
logits and the cache of the prompt. -/
def GPT.prefill {batch seq : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype)
    (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (idx : Indices #[batch, seq] cfg.vocabSize device) (cap : Nat) (hfit : seq ≤ cap) (hcap : cap ≤ cfg.rotaryLen)
    (hseq : 0 < seq) :
    IO (Tensor ⟨#[batch, seq, cfg.vocabSize], .Float32, device⟩ × Cache (device := device) cfg dtype batch cap seq) := do
  let rot := Rotary.ofCache rope dtype 0 seq (by omega)
  let idx := idx.widen cfg.vocab_le_paddedVocab
  let x := m.embed idx
  let prev : Tensor ⟨#[batch, 1, cfg.modelDim], dtype, device⟩ := Tensor.slice x 1 (seq - 1) 1 (by simp) (by simp; omega)
  let x0 := smear m x (noneBefore batch cfg dtype device)
  let empty ← DVector.ofFnM (α := fun (_ : Fin cfg.nLayer) => LayerCache (device := device) cfg dtype batch cap 0)
    (fun _ => KVCache.allocIO batch cfg.nKvHead (2 * cfg.halfHeadDim) cap device dtype (by omega))
  let (logits, layers) := runCached m idx x0 rot empty fun i cache q k v =>
    (attend (cfg := cfg) q k v (cfg.window i), Nat.zero_add seq ▸ cache.append k v (by simpa using hfit))
  pure (logits, { layers, prev })

/-- `GPT.forward` of one more token per row with the cache of the positions
before it: the logits and the extended cache. -/
def GPT.decode {batch cap len : Nat} {cfg : Config} {dtype : DType} [Compute dtype]
    (m : GPT (device := device) cfg dtype)
    (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (idx : Indices #[batch, 1] cfg.vocabSize device) (cache : Cache (device := device) cfg dtype batch cap len)
    (hlen : len < cap) (hcap : cap ≤ cfg.rotaryLen) :
    Tensor ⟨#[batch, 1, cfg.vocabSize], .Float32, device⟩ × Cache (device := device) cfg dtype batch cap (len + 1) :=
  let rot := Rotary.ofCache rope dtype len 1 (by omega)
  let idx := idx.widen cfg.vocab_le_paddedVocab
  let x := m.embed idx
  let x0 := smear m x cache.prev
  have heads : cfg.nKvHead.val ∣ cfg.nHead := cfg.kvHeadsDivide
  let (logits, layers) := runCached m idx x0 rot cache.layers fun i layerCache q k v =>
    let layerCache := layerCache.append k v (by omega)
    let n := min (len + 1) (cfg.window i + 1)
    let (keys, values) := layerCache.lastKV n (by omega) (by omega)
    (Tensor.attentionGQAQKV q keys values false heads, layerCache)
  (logits, { layers, prev := x })

/-- `KVCache.prefill`: a cache of `n` rows, each a copy of `cache`'s one row. -/
def Cache.expandIO {cfg : Config} {dtype : DType} {cap len : Nat}
    (cache : Cache (device := device) cfg dtype 1 cap len) (n : Nat) :
    IO (Cache (device := device) cfg dtype n cap len) := do
  pure { layers := ← cache.layers.mapM fun _ layer => layer.expandBatchIO n
         prev := ← Data.cloneInferenceIO (cache.prev.broadcastTo #[n, 1, cfg.modelDim]) }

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

/-- Mean cross entropy over the positions where `valid` holds; NaN when none does. -/
def maskedLoss {batch seq vocab : Nat}
    (logits : Tensor ⟨#[batch, seq, vocab], .Float32, device⟩) (targets : Indices #[batch, seq] vocab device)
    (valid : Tensor ⟨#[batch, seq], .Bool, device⟩) : Tensor ⟨#[], .Float32, device⟩ :=
  let w := Tensor.toFloat32 (valid.reshape #[batch * seq])
  Tensor.sumAll (lossPerToken logits targets * w) / Tensor.sumAll w

/-! ## Weights

Tensors are named as in the `state_dict` of upstream's `GPT`; each is converted
to its field's dtype. -/

open Tyr.SafeTensors (Source)

/-- The `state_dict` name of the tensor at `path`: `layers[i].block` is
`transformer.h.i`, `layers[i].value_embed` is `value_embeds.i`, `wte` lies
under `transformer`, and a module's tensor is its `weight`; the remaining
parameters keep their field names. -/
def stateDictName (path : TensorLeafPath) : String :=
  -- `When` is a `Select`, whose branch upstream does not name.
  let segments := path.segments.toList.filter fun
    | .field "ofTrue" | .field "ofFalse" => false
    | _ => true
  let dotted (segments : List TensorLeafSegment) : String :=
    ".".intercalate (segments.map fun | .field name => name | .index i => toString i)
  match segments with
  | [.field "layers", .index i, .field "value_embed"] => s!"value_embeds.{i}.weight"
  | .field "layers" :: .index i :: .field "block" :: rest => s!"transformer.h.{i}.{dotted rest}.weight"
  | [.field "wte"] => "transformer.wte.weight"
  | [.field "lm_head"] => "lm_head.weight"
  | [.field "smear_gate"] => "smear_gate.weight"
  | segments => dotted segments

open Tyr.Checkpoint (PlanM Build execute)
open Tyr.Checkpoint.PlanM

/-- The tensor `name`, converted to `spec` from the dtype it is stored in. -/
private def weightPlan (name : String) (spec : TensorSpec) [DType.Numeric spec.dtype] :
    PlanM device (Build (Tensor ⟨spec.shape, spec.dtype, device⟩)) :=
  tensorOf #[name] spec

private def attentionPlan (cfg : Config) (i : Nat) :
    PlanM device (Build (Attention (device := device) cfg (cfg.hasVe i))) := do
  let p := s!"transformer.h.{i}.attn"
  let c_q ← weightPlan s!"{p}.c_q.weight" ⟨#[cfg.modelDim, cfg.modelDim], .Float32⟩
  let c_k ← weightPlan s!"{p}.c_k.weight" ⟨#[cfg.kvDim, cfg.modelDim], .Float32⟩
  let c_v ← weightPlan s!"{p}.c_v.weight" ⟨#[cfg.kvDim, cfg.modelDim], .Float32⟩
  let c_proj ← weightPlan s!"{p}.c_proj.weight" ⟨#[cfg.modelDim, cfg.modelDim], .Float32⟩
  let ve_gate ← select (cfg.hasVe i) (pure (pure ()))
    (weightPlan s!"{p}.ve_gate.weight" ⟨#[cfg.nKvHead, 12], .Float32⟩)
  return return { c_q := ← c_q, c_k := ← c_k, c_v := ← c_v, c_proj := ← c_proj, ve_gate := ← ve_gate }

private def layerPlan (cfg : Config) (dtype : DType) [DType.Numeric dtype] (i : Fin cfg.nLayer) :
    PlanM device (Build (Layer (device := device) cfg dtype i)) := do
  let attn ← attentionPlan cfg i
  let c_fc ← weightPlan s!"transformer.h.{i}.mlp.c_fc.weight" ⟨#[4 * cfg.modelDim, cfg.modelDim], .Float32⟩
  let c_proj ← weightPlan s!"transformer.h.{i}.mlp.c_proj.weight" ⟨#[cfg.modelDim, 4 * cfg.modelDim], .Float32⟩
  let value_embed ← select (cfg.hasVe i) (pure (pure ()))
    (weightPlan s!"value_embeds.{i}.weight" ⟨#[cfg.paddedVocab, cfg.kvDim], dtype⟩)
  return return {
    block := { attn := ← attn, mlp := { c_fc := ← c_fc, c_proj := ← c_proj } }
    value_embed := ← value_embed }

/-- The model under upstream's `state_dict` names, every tensor converted to
its field's dtype. -/
def GPT.plan (cfg : Config) (dtype : DType) [DType.Numeric dtype] : PlanM device (Build (GPT (device := device) cfg dtype)) := do
  let wte ← weightPlan "transformer.wte.weight" ⟨#[cfg.paddedVocab, cfg.modelDim], dtype⟩
  let layers ← dvector fun i => layerPlan cfg dtype i
  let lm_head ← weightPlan "lm_head.weight" ⟨#[cfg.paddedVocab, cfg.modelDim], .Float32⟩
  let resid_lambdas ← weightPlan "resid_lambdas" ⟨#[cfg.nLayer], .Float32⟩
  let x0_lambdas ← weightPlan "x0_lambdas" ⟨#[cfg.nLayer], .Float32⟩
  let smear_gate ← weightPlan "smear_gate.weight" ⟨#[1, 24], .Float32⟩
  let smear_lambda ← weightPlan "smear_lambda" ⟨#[1], .Float32⟩
  let backout_lambda ← weightPlan "backout_lambda" ⟨#[1], .Float32⟩
  return return {
    wte := ← wte, layers := ← layers, lm_head := ← lm_head
    resid_lambdas := ← resid_lambdas, x0_lambdas := ← x0_lambdas
    smear_gate := ← smear_gate, smear_lambda := ← smear_lambda, backout_lambda := ← backout_lambda }

def GPT.load (src : Source) (cfg : Config) (dtype : DType) [DType.Numeric dtype] (device : Device) :
    IO (GPT (device := device) cfg dtype) := do
  TensorStruct.makeLeafParams (← execute src device (GPT.plan cfg dtype))

/-- Every tensor under its upstream `state_dict` name. -/
def GPT.namedTensors {cfg : Config} {dtype : DType} (m : GPT (device := device) cfg dtype) :
    Array (String × RawTensor) :=
  (TensorStruct.leaves m).map fun leaf => (stateDictName leaf.path, leaf.payload.2.raw)

end Examples.NanoChat.GPT
