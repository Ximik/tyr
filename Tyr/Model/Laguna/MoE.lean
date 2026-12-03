/-
  Tyr/Model/Laguna/MoE.lean

  Laguna sparse MoE block for poolside Laguna-S-2.1 (NVFP4 variant):
  sigmoid top-k router (aux-loss-free bias supported), NVFP4-packed expert
  banks dequantized on the fly, and a dense shared expert.

  Mirrors the HuggingFace reference math in
  `modeling_laguna.py` of `poolside/Laguna-XS-2.1` (revision c5f36269)
  (`LagunaTopKRouter`, `LagunaExperts`, `LagunaSparseMoeBlock`, `LagunaMLP`):

    logits           = x @ routerWeightᵀ                (FP32; see note below)
    scores           = sigmoid(logits)                  (optional tanh softcap)
    selection        = scores + eScoreCorrectionBias    (bias only for picking)
    idx              = topk(selection, k)
    weights          = gather(scores, idx)              (UNbiased)
    weights          = weights / Σ weights              (norm_topk_prob)
    out              = Σ_k weights_k · expert_{idx_k}(x)   (weights on OUTPUT)
    out              = moe_routed_scaling_factor · out + sharedExpert(x)
    expert(x)        = down(silu(gate x) * up x)        (SwiGLU, BF16 matmuls)

  Deviation from the HF reference, by design: HF computes
  `F.linear(hidden, weight).float()` (BF16 matmul, then cast), while this
  implementation follows the task spec and computes the router matmul in FP32
  (cast first, then matmul). The difference is below BF16 output rounding and
  is covered by the test tolerance.

  Token-dispatch strategy: per-unique-expert gather (HF `LagunaExperts`
  style). For each expert hit by the batch we gather its token rows, dequantize
  that expert's three NVFP4 matrices ONCE per forward (regardless of token
  count), run the SwiGLU in BF16, weight the outputs, and scatter-add them into
  the accumulator. Iteration is in ascending expert index order, matching the
  HF `expert_hit` enumeration, so BF16 accumulation order (and thus rounding)
  matches the reference as closely as the op set allows.

  Expert storage is per layer and comes from the configuration
  (`Config.routedPacked`, `Config.sharedPacked`): the routed experts and the
  shared expert are each either dense banks in the model dtype or
  NVFP4-packed banks (`NVFP4.Bank`). Packed banks go through the fused CUDA
  kernel (`Fused.lean`) for BF16 on CUDA, and are dequantized otherwise.
-/
import Tyr.Model.Laguna.TypedOps
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.DeriveCast
import Tyr.Core.TensorStruct.Derive
import Tyr.Core.TensorStruct.Indexed
import Tyr.Model.Laguna.Config
import Tyr.Model.Laguna.NvFp4
import Tyr.Model.Laguna.Fused
import Tyr.Core.Typed.Indices

namespace Tyr.Laguna

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]

/-- Top-k sigmoid router for Laguna MoE (aux-loss-free load balancing). -/
structure LagunaTopKRouter (cfg : Config) where
  weight : SomeDTypeTensor #[cfg.num_experts, cfg.hidden_size] device
  /-- Optional per-expert selection bias (added to selection scores only). -/
  eScoreCorrectionBias : Option (SomeDTypeTensor #[cfg.num_experts] device) := none
  deriving TensorStruct


namespace LagunaTopKRouter

/-- Route tokens to experts.
    Returns `(selectedExperts, routingWeights)`, both `[tokens, num_experts_per_tok]`;
    `routingWeights` has `x`'s dtype. -/
def route {tokens : Nat}
    (cfg : Config) (hMoE : cfg.isMoE) (r : LagunaTopKRouter (device := device) cfg) (x : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] })
    : Indices #[tokens, cfg.num_experts_per_tok] cfg.num_experts device × Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.num_experts_per_tok] } :=
  let logits0 : Tensor { dtype := .Float32, device := device, shape := #[tokens, cfg.num_experts] } :=
    Tensor.linear (Tensor.toFloat32 x) (Tensor.toFloat32 r.weight.2)
  let logits :=
    if cfg.moe_router_logit_softcapping > 0.0 then
      let c := cfg.moe_router_logit_softcapping
      Tensor.mulScalar (Tensor.tanh (Tensor.divScalar logits0 c)) c
    else logits0
  let scores := Tensor.sigmoid logits
  let selectionScores := match r.eScoreCorrectionBias with
    | some bias => Tensor.add scores (Tensor.broadcastTo (Tensor.toFloat32 bias.2) #[tokens, cfg.num_experts])
    | none => scores
  let (_, topIdxIx) := Tensor.topKLast2d selectionScores cfg.num_experts_per_tok (cfg.expertsValid (of_decide_eq_true hMoE)).2
  let weights := Tensor.gather scores 1 topIdxIx
  let weights := if cfg.norm_topk_prob then
      Tensor.div weights (Tensor.broadcastTo (Tensor.sumDim weights 1 true) #[tokens, cfg.num_experts_per_tok])
    else weights
  (topIdxIx, Tensor.castLike x weights)

end LagunaTopKRouter

/-- Routed experts as NVFP4-packed banks: gate and up `[E, moe_intermediate, hidden]`,
    down `[E, hidden, moe_intermediate]`. -/
structure LagunaPackedExperts (cfg : Config) where
  gate : NVFP4.Bank (device := device) cfg.num_experts cfg.moe_intermediate_size cfg.hidden_size
  up : NVFP4.Bank (device := device) cfg.num_experts cfg.moe_intermediate_size cfg.hidden_size
  down : NVFP4.Bank (device := device) cfg.num_experts cfg.hidden_size cfg.moe_intermediate_size
  deriving TensorStruct

/-- Routed experts as dense banks in the model dtype: gate and up
    `[E, moe_intermediate, hidden]`, down `[E, hidden, moe_intermediate]`. -/
structure LagunaDenseExperts (cfg : Config) (dtype : DType := .Float32) where
  gateProj : Tensor { dtype := dtype, device := device, shape := #[cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size] }
  upProj : Tensor { dtype := dtype, device := device, shape := #[cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size] }
  downProj : Tensor { dtype := dtype, device := device, shape := #[cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size] }
  deriving TensorStruct

/-- The shared expert's SwiGLU projections in the model dtype. -/
structure LagunaDenseSharedExpert (cfg : Config) (dtype : DType := .Float32) where
  gateProj : Tensor { dtype := dtype, device := device, shape := #[cfg.shared_expert_intermediate_size, cfg.hidden_size] }
  upProj : Tensor { dtype := dtype, device := device, shape := #[cfg.shared_expert_intermediate_size, cfg.hidden_size] }
  downProj : Tensor { dtype := dtype, device := device, shape := #[cfg.hidden_size, cfg.shared_expert_intermediate_size] }
  deriving TensorStruct

/-- The shared expert's SwiGLU projections as one-matrix NVFP4 banks. -/
structure LagunaPackedSharedExpert (cfg : Config) where
  gate : NVFP4.Bank (device := device) 1 cfg.shared_expert_intermediate_size cfg.hidden_size
  up : NVFP4.Bank (device := device) 1 cfg.shared_expert_intermediate_size cfg.hidden_size
  down : NVFP4.Bank (device := device) 1 cfg.hidden_size cfg.shared_expert_intermediate_size
  deriving TensorStruct

/-- Routed experts: NVFP4-packed when `packed`, dense otherwise. -/
abbrev LagunaRoutedExperts (cfg : Config) (dtype : DType) (packed : Bool) :=
  Select (LagunaDenseExperts (device := device) cfg dtype) (LagunaPackedExperts (device := device) cfg) packed

/-- The shared expert: NVFP4-packed when `packed`, dense otherwise. -/
abbrev LagunaSharedExpert (cfg : Config) (dtype : DType) (packed : Bool) :=
  Select (LagunaDenseSharedExpert (device := device) cfg dtype) (LagunaPackedSharedExpert (device := device) cfg) packed

/-- Sparse MoE block of layer `layer`: sigmoid-routed experts and a shared expert. -/
structure LagunaSparseMoeBlock (cfg : Config) (dtype : DType := .Float32) (layer : Nat) where
  router : LagunaTopKRouter (device := device) cfg
  experts : LagunaRoutedExperts (device := device) cfg dtype (cfg.routedPacked layer)
  shared : LagunaSharedExpert (device := device) cfg dtype (cfg.sharedPacked layer)
  deriving TensorStruct


namespace LagunaSparseMoeBlock

/-- `down(silu(gate x) * up x)`. -/
private def swiglu {tokens inter : Nat}
    (cfg : Config)
    (x : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] })
    (gate up : Tensor { dtype := dtype, device := device, shape := #[inter, cfg.hidden_size] })
    (down : Tensor { dtype := dtype, device := device, shape := #[cfg.hidden_size, inter] })
    : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] } :=
  Tensor.linear (Tensor.mul (Tensor.silu (Tensor.linear x gate)) (Tensor.linear x up)) down

/-- Expert `e`'s three SwiGLU matrices in the model dtype. -/
private def expertWeights {layer : Nat}
    (cfg : Config) (experts : LagunaRoutedExperts (device := device) cfg dtype (cfg.routedPacked layer)) (e : Fin cfg.num_experts)
    : Tensor { dtype := dtype, device := device, shape := #[cfg.moe_intermediate_size, cfg.hidden_size] }
      × Tensor { dtype := dtype, device := device, shape := #[cfg.moe_intermediate_size, cfg.hidden_size] }
      × Tensor { dtype := dtype, device := device, shape := #[cfg.hidden_size, cfg.moe_intermediate_size] } :=
  match hPacked : cfg.routedPacked layer, experts with
  | false, .ofFalse de =>
    (Tensor.reshape (Tensor.slice de.gateProj 0 e 1) #[cfg.moe_intermediate_size, cfg.hidden_size],
     Tensor.reshape (Tensor.slice de.upProj 0 e 1) #[cfg.moe_intermediate_size, cfg.hidden_size],
     Tensor.reshape (Tensor.slice de.downProj 0 e 1) #[cfg.hidden_size, cfg.moe_intermediate_size])
  | true, .ofTrue pe =>
    have dims := Config.packedDims_of_routed hPacked
    have hH : 16 ∣ cfg.hidden_size := Nat.dvd_trans (by decide) dims.1
    have hM : 16 ∣ cfg.moe_intermediate_size := Nat.dvd_trans (by decide) dims.2.1
    ((pe.gate.dequantAt hH e).castDType dtype, (pe.up.dequantAt hH e).castDType dtype,
     (pe.down.dequantAt hM e).castDType dtype)

/-- The `k` experts `ids`' three SwiGLU matrices in the model dtype, as banks. -/
private def selectedWeights {layer k : Nat}
    (cfg : Config) (experts : LagunaRoutedExperts (device := device) cfg dtype (cfg.routedPacked layer))
    (ids : Indices #[k] cfg.num_experts device)
    : Tensor { dtype := dtype, device := device, shape := #[k, cfg.moe_intermediate_size, cfg.hidden_size] }
      × Tensor { dtype := dtype, device := device, shape := #[k, cfg.moe_intermediate_size, cfg.hidden_size] }
      × Tensor { dtype := dtype, device := device, shape := #[k, cfg.hidden_size, cfg.moe_intermediate_size] } :=
  let E := cfg.num_experts
  let mi := cfg.moe_intermediate_size
  let h := cfg.hidden_size
  match hPacked : cfg.routedPacked layer, experts with
  | false, .ofFalse de =>
    (Tensor.reshape (Tensor.embedding1d ids (Tensor.reshape de.gateProj #[E, mi * h])) #[k, mi, h],
     Tensor.reshape (Tensor.embedding1d ids (Tensor.reshape de.upProj #[E, mi * h])) #[k, mi, h],
     Tensor.reshape (Tensor.embedding1d ids (Tensor.reshape de.downProj #[E, h * mi])) #[k, h, mi])
  | true, .ofTrue pe =>
    have dims := Config.packedDims_of_routed hPacked
    have hH : 16 ∣ h := Nat.dvd_trans (by decide) dims.1
    have hM : 16 ∣ mi := Nat.dvd_trans (by decide) dims.2.1
    (((pe.gate.select ids).dequant hH).castDType dtype, ((pe.up.select ids).dequant hH).castDType dtype,
     ((pe.down.select ids).dequant hM).castDType dtype)

/-- The routed sum `Σ_k w_k · expert_{idx_k}(x)` by tyr operations: one batched
    SwiGLU over the `k` selected experts for a single token, otherwise one
    SwiGLU per hit expert in ascending expert order (the HF `expert_hit` order). -/
private def routedEager {tokens layer : Nat}
    (cfg : Config) (experts : LagunaRoutedExperts (device := device) cfg dtype (cfg.routedPacked layer))
    (x : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] })
    (topIdx : Indices #[tokens, cfg.num_experts_per_tok] cfg.num_experts device)
    (weights : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.num_experts_per_tok] })
    : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] } :=
  let flatIdx : Indices #[tokens * cfg.num_experts_per_tok] cfg.num_experts device :=
    topIdx.reshape #[tokens * cfg.num_experts_per_tok]
  let flatW : Tensor { dtype := dtype, device := device, shape := #[tokens * cfg.num_experts_per_tok] } :=
    Tensor.reshape weights #[tokens * cfg.num_experts_per_tok]
  if hOne : tokens = 1 then
    -- The k experts of one token are distinct: gather their matrices as banks
    -- and run the SwiGLU as batched GEMVs.
    let (gateW, upW, downW) := selectedWeights cfg experts
      (flatIdx.reshape #[cfg.num_experts_per_tok] (by simp [hOne]))
    let x3 : Tensor { dtype := dtype, device := device, shape := #[cfg.num_experts_per_tok, 1, cfg.hidden_size] } :=
      Tensor.broadcastTo (Tensor.reshape x #[1, 1, cfg.hidden_size] (by simp [hOne])) #[cfg.num_experts_per_tok, 1, cfg.hidden_size]
    let g := Tensor.bmm x3 (transposeMatrixBatch gateW)
    let u := Tensor.bmm x3 (transposeMatrixBatch upW)
    let o := Tensor.bmm (Tensor.mul (Tensor.silu g) u) (transposeMatrixBatch downW)
    let w : Tensor { dtype := dtype, device := device, shape := #[cfg.num_experts_per_tok, 1, cfg.hidden_size] } :=
      Tensor.broadcastTo (Tensor.reshape flatW #[cfg.num_experts_per_tok, 1, 1] (by simp [hOne])) #[cfg.num_experts_per_tok, 1, cfg.hidden_size]
    let sum : Tensor { dtype := dtype, device := device, shape := #[1, cfg.hidden_size] } :=
      by simpa using (Tensor.reshape (Tensor.sumDim (Tensor.mul w o) 0 false) #[1, cfg.hidden_size])
    hOne ▸ sum
  else
    -- Per-pair token row ids: [0..tokens) repeated k times each.
    let tokIdsFlat : Indices #[tokens * cfg.num_experts_per_tok] tokens device :=
      ((((Indices.arange tokens).to device).reshape #[tokens, 1]).broadcastTo
        #[tokens, cfg.num_experts_per_tok]).reshape #[tokens * cfg.num_experts_per_tok]
    let pairIds := (Indices.arange (tokens * cfg.num_experts_per_tok)).to device
    let hitExperts : Array (Fin cfg.num_experts) := Id.run do
      let mut seen : Array (Fin cfg.num_experts) := #[]
      for id in flatIdx.toFinArray do
        if !(seen.contains id) then
          seen := seen.push id
      pure (seen.qsort (· < ·))
    let zero : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] } :=
      Tensor.castLike x (Tensor.zeros #[tokens, cfg.hidden_size] false device)
    hitExperts.foldl (init := zero) fun acc e =>
      let ⟨nE, pairsE⟩ := pairIds.maskedSelect (flatIdx.eq e)
      let tokE := Indices.indexSelect tokIdsFlat pairsE
      let wE := Tensor.indexSelect flatW pairsE
      let (gateW, upW, downW) := expertWeights cfg experts e
      let xE : Tensor { dtype := dtype, device := device, shape := #[nE, cfg.hidden_size] } := Tensor.embedding1d tokE x
      let outE := swiglu cfg xE gateW upW downW
      -- Routing weights multiply the expert output (moe_apply_router_weight_on_input=false).
      let outEW : Tensor { dtype := dtype, device := device, shape := #[nE, cfg.hidden_size] } :=
        Tensor.mul (Tensor.broadcastTo (wE.reshape #[nE, 1]) #[nE, cfg.hidden_size]) outE
      let idxRows : Indices #[nE, cfg.hidden_size] tokens device :=
        (tokE.reshape #[nE, 1]).broadcastTo #[nE, cfg.hidden_size]
      Tensor.scatterAdd acc 0 idxRows outEW

/-- Whether the fused kernel takes `pairs` (token, expert) pairs of BF16 activations. -/
private def fusedFits (useFused : Bool) (pairs : Nat) : Bool :=
  useFused && onCuda device && dtype == .BFloat16 && 0 < pairs && pairs ≤ 65535

/-- The routed sum `Σ_k w_k · expert_{idx_k}(x)`. -/
private def routed {tokens layer : Nat}
    (cfg : Config) (hMoE : cfg.isMoE) (experts : LagunaRoutedExperts (device := device) cfg dtype (cfg.routedPacked layer))
    (x : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] })
    (topIdx : Indices #[tokens, cfg.num_experts_per_tok] cfg.num_experts device)
    (weights : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.num_experts_per_tok] })
    (useFused : Bool)
    : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] } :=
  match hPacked : cfg.routedPacked layer, experts with
  | true, .ofTrue pe =>
    if hFits : fusedFits (device := device) (dtype := dtype) useFused (tokens * cfg.num_experts_per_tok) = true then
      have hCuda : onCuda device = true := by simp [fusedFits] at hFits; simp [hFits]
      have hPairs : 0 < tokens * cfg.num_experts_per_tok ∧ tokens * cfg.num_experts_per_tok ≤ 65535 := by
        simp [fusedFits] at hFits; omega
      have dims := Config.packedDims_of_routed hPacked
      have hE : 0 < cfg.num_experts := of_decide_eq_true hMoE
      (lagunaMoeFp4Forward (x.castDType .BFloat16) topIdx (weights.castDType .BFloat16) pe.gate pe.up pe.down
        hCuda ⟨dims.1, dims.2.1⟩ hE hPairs).castDType dtype
    else routedEager cfg experts x topIdx weights
  | false, .ofFalse _ => routedEager cfg experts x topIdx weights

/-- The shared expert on `x`. -/
private def sharedOut {tokens layer : Nat}
    (cfg : Config) (shared : LagunaSharedExpert (device := device) cfg dtype (cfg.sharedPacked layer))
    (x : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] })
    (useFused : Bool)
    : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] } :=
  match hPacked : cfg.sharedPacked layer, shared with
  | false, .ofFalse ds => swiglu cfg x ds.gateProj ds.upProj ds.downProj
  | true, .ofTrue ps =>
    have dims := Config.packedDims_of_shared hPacked
    if hFits : fusedFits (device := device) (dtype := dtype) useFused (tokens * 1) = true then
      have hCuda : onCuda device = true := by simp [fusedFits] at hFits; simp [hFits]
      have hPairs : 0 < tokens * 1 ∧ tokens * 1 ≤ 65535 := by
        simp [fusedFits] at hFits; omega
      let only : Indices #[tokens, 1] 1 device := Indices.full #[tokens, 1] ⟨0, by decide⟩ device
      let one : Tensor { dtype := .BFloat16, device := device, shape := #[tokens, 1] } :=
        (Tensor.ones #[tokens, 1] (device := device)).castDType .BFloat16
      (lagunaMoeFp4Forward (x.castDType .BFloat16) only one ps.gate ps.up ps.down
        hCuda ⟨dims.1, dims.2.2⟩ (by decide) hPairs).castDType dtype
    else
      have hH : 16 ∣ cfg.hidden_size := Nat.dvd_trans (by decide) dims.1
      have hS : 16 ∣ cfg.shared_expert_intermediate_size := Nat.dvd_trans (by decide) dims.2.2
      let first : Fin 1 := ⟨0, by decide⟩
      swiglu cfg x ((ps.gate.dequantAt hH first).castDType dtype) ((ps.up.dequantAt hH first).castDType dtype)
        ((ps.down.dequantAt hS first).castDType dtype)

/-- MoE forward over a 2D `[tokens, hidden]` batch: `moe_routed_scaling_factor ·
    Σ_k w_k · expert_k(x) + sharedExpert(x)` in `x`'s dtype. Packed banks use the
    fused kernel for BF16 on CUDA unless `useFused` is false. -/
def forward2d {tokens layer : Nat}
    (cfg : Config) (hMoE : cfg.isMoE)
    (m : LagunaSparseMoeBlock (device := device) (dtype := dtype) cfg layer)
    (x : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] })
    (useFused : Bool := true)
    : Tensor { dtype := dtype, device := device, shape := #[tokens, cfg.hidden_size] } :=
  let (topIdx, weights) := m.router.route cfg hMoE x
  let routedSum := routed cfg hMoE m.experts x topIdx weights useFused
  -- HF multiplies the routed output by the scaling factor, then adds the shared expert.
  Tensor.add (Tensor.mulScalar routedSum cfg.moe_routed_scaling_factor) (sharedOut cfg m.shared x useFused)

end LagunaSparseMoeBlock

end Tyr.Laguna
