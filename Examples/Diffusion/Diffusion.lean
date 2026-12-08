/-
  Discrete Diffusion Transformer for Tyr

  A masked discrete diffusion model following tiny-diffusion architecture.
  Key differences from GPT:
  - Bidirectional attention (is_causal=false)
  - Time step conditioning via embeddings
  - RMSNorm without learnable parameters
  - ReLU² activation in MLP
  - Rotary positional embeddings
  - No bias in linear layers
-/
import Tyr.Core.Torch
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Derive
import Examples.Diffusion.Parameters
import Tyr.Core.Typed.Indices

namespace Examples.Diffusion

open Tyr
open TensorStruct

/-- Diffusion model configuration -/
structure Config where
  seq_len : Nat := 256         -- sequence length for generation
  vocab_size : Nat := 128      -- ASCII vocab (0-127), where 0 = [MASK]
  mask_token_id : Fin vocab_size := by exact ⟨0, by decide⟩     -- NUL character as mask token
  n_layer : Nat := 4           -- transformer blocks (smaller for testing)
  n_head : Nat := 4            -- attention heads
  half_head_dim : Nat := 32    -- half the per-head dimension (smaller for testing)
  diffusion_steps : Nat := 64  -- timesteps for diffusion (smaller for testing)
  context_len : Nat := 16      -- prefix tokens never masked
  /-- Sampling reads a maximum over `vocab_size` and decodes at least one of
      `seq_len` positions per step; the context prefix fits the sequence. -/
  vocabPos : 0 < vocab_size := by decide
  seqPos : 0 < seq_len := by decide
  stepsPos : 0 < diffusion_steps := by decide
  contextFits : context_len ≤ seq_len := by decide
  headsPos : 0 < n_head := by decide
  deriving Repr

instance (cfg : Config) : NeZero cfg.n_head := ⟨Nat.pos_iff_ne_zero.mp cfg.headsPos⟩

/-- Embedding dimension: `n_head` heads of `headDim` channels -/
def Config.n_embd (cfg : Config) : Nat := cfg.n_head * (2 * cfg.half_head_dim)

/-- Tiny config for unit tests -/
def Config.tiny : Config :=
  { seq_len := 64, vocab_size := 128, n_layer := 2, n_head := 2, half_head_dim := 16, diffusion_steps := 16 }

/-- Small config for testing (no context for simpler sampling) -/
def Config.small : Config :=
  { seq_len := 128, vocab_size := 128, n_layer := 4, n_head := 4, half_head_dim := 32, diffusion_steps := 64, context_len := 0 }

/-- Full diffusion model parameters -/
structure DiffusionParams (cfg : Config) where
  -- Token embedding
  token_emb : Activation #[cfg.vocab_size, cfg.n_embd]
  -- Time embedding for timesteps
  time_emb : Activation #[cfg.diffusion_steps, cfg.n_embd]
  -- Transformer blocks with equal query and KV head counts.
  blocks : Vector (BlockParams cfg.n_head cfg.half_head_dim cfg.n_head) cfg.n_layer
  -- Output head (NOT tied to token_emb)
  output_head : Activation #[cfg.vocab_size, cfg.n_embd]

  deriving TensorStruct

/-- Initialize diffusion model parameters -/
def DiffusionParams.init (cfg : Config) : IO (DiffusionParams cfg) := do
  if cfg.n_head == 0 || cfg.half_head_dim == 0 || cfg.seq_len == 0 || cfg.diffusion_steps == 0 ||
      cfg.context_len > cfg.seq_len then
    throw <| IO.userError "Invalid diffusion dimensions, rotary head width or context"
  let scale := 1.0 / Float.sqrt cfg.n_embd.toFloat

  -- Token and time embeddings
  let token_emb ← Tensor.randn #[cfg.vocab_size, cfg.n_embd] false
  let time_emb ← Tensor.randn #[cfg.diffusion_steps, cfg.n_embd] false

  -- Transformer blocks
  let blocks ← Vector.ofFnM fun (_ : Fin cfg.n_layer) =>
    BlockParams.init cfg.n_head cfg.half_head_dim cfg.n_head

  -- Output head (zero-initialized like tiny-diffusion)
  let output_head := Tensor.zeros #[cfg.vocab_size, cfg.n_embd]

  return {
    token_emb := ← Tensor.parameter ((token_emb * scale))
    time_emb := ← Tensor.parameter time_emb  -- standard normal init for embeddings
    blocks := blocks
    output_head := ← Tensor.parameter output_head
  }

/-- Bidirectional attention forward pass (is_causal=false) -/
def bidirectionalAttentionForward {batch seq n_head half : Nat} [NeZero n_head]
    (params : AttentionParams n_head half n_head)
    (x : Activation #[batch, seq, n_head * (2 * half)])
    (rotaryCache : RotaryCache seq half)
    : Activation #[batch, seq, n_head * (2 * half)] :=
  let head_dim := 2 * half

  -- Project to Q, K, V (no bias)
  let q := Tensor.linear3d x params.c_q
  let k := Tensor.linear3d x params.c_k
  let v := Tensor.linear3d x params.c_v

  -- Reshape: [batch, seq, n*d] -> [batch, seq, n, d]
  let q := Tensor.reshape q #[batch, seq, n_head, head_dim]
  let k := Tensor.reshape k #[batch, seq, n_head, head_dim]
  let v := Tensor.reshape v #[batch, seq, n_head, head_dim]

  let cos := rotaryCache.cos
  let sin := rotaryCache.sin
  let q := Tensor.applyRotary q cos sin
  let k := Tensor.applyRotary k cos sin

  -- QK normalization
  let q := Tensor.rmsNorm q
  let k := Tensor.rmsNorm k

  -- Transpose for attention: [batch, seq, n, d] -> [batch, n, seq, d]
  let q := Tensor.splitHeads q
  let k := Tensor.splitHeads k
  let v := Tensor.splitHeads v

  -- Bidirectional attention (is_causal=false)
  let attn := Tensor.attentionGQA q k v false

  -- Reshape back: [batch, n, seq, d] -> [batch, seq, n*d]
  let attn := Tensor.joinHeads attn
  let attn := Tensor.reshape attn #[batch, seq, n_head * head_dim]

  -- Output projection (no bias)
  Tensor.linear3d attn params.c_proj

/-- MLP forward pass with ReLU². -/
def mlpForward {batch seq n_embd : Nat}
    (params : MLPParams n_embd)
    (x : Activation #[batch, seq, n_embd])
    : Activation #[batch, seq, n_embd] :=
  let h := Tensor.linear3d x params.c_fc      -- Expand to 4x
  let h := h.relu * h.relu            -- ReLU² activation
  Tensor.linear3d h params.c_proj             -- Project back

/-- Block forward pass (pre-norm with bidirectional attention) -/
def blockForward {batch seq n_head half : Nat} [NeZero n_head]
    (params : BlockParams n_head half n_head)
    (x : Activation #[batch, seq, n_head * (2 * half)])
    (rotaryCache : RotaryCache seq half)
    : Activation #[batch, seq, n_head * (2 * half)] :=
  -- Attention with residual (pre-norm)
  let x := x + bidirectionalAttentionForward params.attn (Tensor.rmsNorm x) rotaryCache
  -- MLP with residual (pre-norm)
  x + mlpForward params.mlp (Tensor.rmsNorm x)

/-- Full diffusion model forward pass -/
def forward {cfg : Config} {batch seq : Nat}
    (params : DiffusionParams cfg)
    (x_t : Tokens #[batch, seq] cfg.vocab_size)   -- Noisy tokens (with masks)
    (t : Tokens #[batch] cfg.diffusion_steps)     -- Timestep indices
    (rotaryCache : RotaryCache seq cfg.half_head_dim)
    : Activation #[batch, seq, cfg.vocab_size] :=
  -- Token embedding
  let x := Tensor.embedding x_t params.token_emb  -- [batch, seq, n_embd]

  -- Time embedding: lookup and broadcast to all positions
  let t_emb := Tensor.embedding1d t params.time_emb  -- [batch, n_embd]
  let t_emb := Tensor.unsqueeze t_emb 1              -- [batch, 1, n_embd]
  let t_emb := Tensor.broadcastTo t_emb #[batch, seq, cfg.n_embd]  -- [batch, seq, n_embd]
  let x := x + t_emb
  -- Norm after combining embeddings (matching tiny-diffusion)
  let x := Tensor.rmsNorm x

  -- Transformer blocks
  let x := params.blocks.foldl (fun x block =>
    blockForward block x rotaryCache
  ) x

  -- Final norm and output projection
  let x := Tensor.rmsNorm x
  Tensor.linear3d x params.output_head

/-- Helper to get mask of positions that are still masked -/
def getMaskedPositions' {batch seq vocab : Nat}
    (x : Tokens #[batch, seq] vocab)
    (mask_token_id : Fin vocab)
    : Mask #[batch, seq] :=
  x.eq mask_token_id

private def samplingMask {batch seq vocab : Nat} (x : Tokens #[batch, seq] vocab)
    (maskToken : Fin vocab) (protectedPrefix : Nat) : Mask #[batch, seq] :=
  let protectedMask := (Tensor.arange seq).ltScalar protectedPrefix.toFloat
    |>.reshape #[1, seq] |>.broadcastTo #[batch, seq]
  Tensor.logicalAnd (getMaskedPositions' x maskToken) protectedMask.logicalNot

private def validateSampling (batch : Nat) (temperature : Float) : IO Unit := do
  if batch == 0 || temperature <= 0 || !temperature.isFinite then
    throw <| IO.userError "Diffusion sampling requires a nonempty batch and finite positive temperature"

/-- Sample using confidence-aware parallel decoding.
    At each step, decode all tokens whose confidence exceeds a threshold.
    Ensures at least one token is decoded per step if any remain masked.
-/
def sampleConfidence {cfg : Config} {batch : Nat}
    (params : DiffusionParams cfg)
    (rotaryCache : RotaryCache cfg.seq_len cfg.half_head_dim)
    (confidenceThreshold : Float := 0.5)
    (temperature : Float := 1.0)
    (maxSteps : Nat := 256)
    (contextTokens : Option (Tokens #[batch, cfg.context_len] cfg.vocab_size) := none)
    : IO (Tokens #[batch, cfg.seq_len] cfg.vocab_size) := do
  validateSampling batch temperature
  have hCtx := cfg.contextFits
  -- Start with all mask tokens
  let mut x := Indices.full #[batch, cfg.seq_len] cfg.mask_token_id

  -- If context tokens provided, set them in first context_len positions
  if let some ctx := contextTokens then
    -- Create position mask: true for positions < context_len
    let positions := Tensor.arange cfg.seq_len
    let contextMask := Tensor.ltScalar positions cfg.context_len.toFloat
    let contextMaskBatch := Tensor.broadcastTo (Tensor.unsqueeze contextMask 0) #[batch, cfg.seq_len]
    -- Pad ctx to full seq_len with mask tokens
    let padding := Indices.full #[batch, cfg.seq_len - cfg.context_len] cfg.mask_token_id
    let ctxPadded := (Indices.cat ctx padding 1).reshape #[batch, cfg.seq_len]
      (by simp [Nat.add_sub_cancel' hCtx])
    -- Blend: context positions get ctx, rest stays masked
    x := Indices.whereSelect contextMaskBatch ctxPadded x

  -- Track which positions are still masked
  let mut maskedPositions := samplingMask x cfg.mask_token_id (if contextTokens.isSome then cfg.context_len else 0)

  for step in [:maxSteps] do
    -- Check if all tokens are decoded
    let anyMasked := Tensor.any maskedPositions
    if !anyMasked then
      if step < 10 then
        IO.println s!"  All tokens decoded at step {step}"
      break

    -- Create timestep tensor: start at T-1 (fully masked) and decrease toward 0
    -- During training: t=T-1 means high masking, t=0 means low masking
    -- During sampling: we start fully masked, so use t=T-1 and decrease
    let tVal := cfg.diffusion_steps - 1 - step
    let t := Indices.full #[batch] (⟨tVal, by have := cfg.stepsPos; omega⟩ : Fin cfg.diffusion_steps)

    -- Predict tokens
    let logits := forward params x t rotaryCache

    -- Apply temperature and softmax
    let scaledLogits := logits / temperature
    let probs := Tensor.softmax scaledLogits  -- [batch, seq, vocab]

    -- Get max probability and predicted token per position
    let (confidences, predictedTokens) := Tensor.maxLast3d probs cfg.vocabPos  -- along vocab dim

    if h : step < 3 ∧ 0 < batch * cfg.seq_len then
      -- Debug: show first few predicted tokens and their confidences
      let conf0 := (confidences.reshape #[batch * cfg.seq_len]).slice 0 0 1 |>.reshape #[]
      let tok0 := (predictedTokens.toTensor.reshape #[batch * cfg.seq_len]).slice 0 0 1 |>.reshape #[]
      IO.println s!"  step {step}: conf[0]={Tensor.item conf0}, tok[0]={Tensor.itemInt tok0}"

    -- Select positions above threshold AND still masked
    let aboveThreshold := Tensor.ge confidences (Tensor.full #[batch, cfg.seq_len] confidenceThreshold)
    let selectMask := Tensor.logicalAnd aboveThreshold maskedPositions

    -- Ensure at least one token decoded per step if any remain
    -- If no positions above threshold, use top-k fallback (decode k=1 position)
    let anyAbove := Tensor.any selectMask
    let selectMask ← if anyAbove then
      pure selectMask
    else do
      -- Fallback: decode top-1 most confident masked position using scatter
      let negInf := Tensor.full #[batch, cfg.seq_len] (-1e10 : Float)
      let maskedConf := Tensor.whereSelect maskedPositions confidences negInf
      let (_, topkIdx) := Tensor.topKLast2d maskedConf 1 cfg.seqPos  -- [batch, 1]
      let topkIdxLong := topkIdx
      let oneHot := Tensor.zeros #[batch, cfg.seq_len]
      let onesK := Tensor.ones #[batch, 1]
      let scattered := Tensor.scatter2d oneHot 1 topkIdxLong onesK
      pure (Tensor.logicalAnd (Tensor.lt (Tensor.zeros #[batch, cfg.seq_len]) scattered) maskedPositions)

    -- Update x where selectMask is true
    x := Indices.whereSelect selectMask predictedTokens x

    -- Update masked positions
    maskedPositions := samplingMask x cfg.mask_token_id (if contextTokens.isSome then cfg.context_len else 0)

  return x

/-- Sample using top-K parallel decoding.
    At each step, decode exactly K tokens with highest confidence.
-/
def sampleTopK {cfg : Config} {batch : Nat}
    (params : DiffusionParams cfg)
    (rotaryCache : RotaryCache cfg.seq_len cfg.half_head_dim)
    (k : Nat)
    (temperature : Float := 1.0)
    (maxSteps : Nat := 256)
    (contextTokens : Option (Tokens #[batch, cfg.context_len] cfg.vocab_size) := none)
    : IO (Tokens #[batch, cfg.seq_len] cfg.vocab_size) := do
  validateSampling batch temperature
  have hCtx := cfg.contextFits
  let ⟨hk⟩ ← if h : 0 < k ∧ k ≤ cfg.seq_len then pure (PLift.up h) else
    throw <| IO.userError "Diffusion top-k must lie between 1 and sequence length"
  -- Start with all mask tokens
  let mut x := Indices.full #[batch, cfg.seq_len] cfg.mask_token_id

  -- If context tokens provided, set them in first context_len positions
  if let some ctx := contextTokens then
    let positions := Tensor.arange cfg.seq_len
    let contextMask := Tensor.ltScalar positions cfg.context_len.toFloat
    let contextMaskBatch := Tensor.broadcastTo (Tensor.unsqueeze contextMask 0) #[batch, cfg.seq_len]
    let padding := Indices.full #[batch, cfg.seq_len - cfg.context_len] cfg.mask_token_id
    let ctxPadded := (Indices.cat ctx padding 1).reshape #[batch, cfg.seq_len]
      (by simp [Nat.add_sub_cancel' hCtx])
    x := Indices.whereSelect contextMaskBatch ctxPadded x

  -- Track which positions are still masked
  let mut maskedPositions := samplingMask x cfg.mask_token_id (if contextTokens.isSome then cfg.context_len else 0)

  for step in [:maxSteps] do
    -- Check if all tokens are decoded
    if !(Tensor.any maskedPositions) then
      break

    -- Create timestep tensor: start at T-1 (fully masked) and decrease toward 0
    let tVal := cfg.diffusion_steps - 1 - step
    let t := Indices.full #[batch] (⟨tVal, by have := cfg.stepsPos; omega⟩ : Fin cfg.diffusion_steps)

    -- Predict tokens
    let logits := forward params x t rotaryCache

    -- Apply temperature and softmax
    let scaledLogits := logits / temperature
    let probs := Tensor.softmax scaledLogits

    -- Get max probability and predicted token per position
    let (confidences, predictedTokens) := Tensor.maxLast3d probs cfg.vocabPos

    -- Mask out already-decoded positions (set confidence to -inf)
    let negInf := Tensor.full #[batch, cfg.seq_len] (-1e10)
    let maskedConfidences := Tensor.whereSelect maskedPositions confidences negInf

    -- Get top-k positions per batch (properly typed)
    let (_, topkIndices) := Tensor.topKLast2d maskedConfidences k hk.2  -- [batch, k]

    -- Create selection mask using scatter: scatter 1s at topk positions
    let selectMask := Tensor.zeros #[batch, cfg.seq_len]
    let selectedOnes := Tensor.ones #[batch, k]
    let topkIndicesLong := topkIndices
    let selectMaskScattered := Tensor.scatter2d selectMask 1 topkIndicesLong selectedOnes
    let selectMaskBool := Tensor.lt (Tensor.zeros #[batch, cfg.seq_len]) selectMaskScattered

    -- Only update positions in top-k AND still masked
    let finalMask := Tensor.logicalAnd selectMaskBool maskedPositions

    -- Update x
    x := Indices.whereSelect finalMask predictedTokens x

    -- Update masked positions
    maskedPositions := samplingMask x cfg.mask_token_id (if contextTokens.isSome then cfg.context_len else 0)

  return x

end Examples.Diffusion
