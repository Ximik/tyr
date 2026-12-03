/-
  Tests/RunLagunaModel.lean

  Validates the full Laguna model (Tyr.Model.Laguna.Model): gated attention
  with interleaved full/sliding-window layers, dense + MoE FFN, KV cache, and
  cached generation.

  Tiny config `lagunaTiny`: hidden 256, head_dim 128, heads 4 full / 6 sliding,
  kv 2, 4 layers [full, sliding, sliding, sliding], vocab 1024, 8 experts
  top-2, moe_intermediate 64, shared_expert_intermediate 64, dense layer-0
  intermediate 512, sliding_window 8, mlp_only_layers #[0], YaRN defaults.

  DTYPE NOTE: the NVFP4 MoE block is a BF16-only pipeline (dequantization
  hardcodes BF16 expert weights; libtorch `linear` requires matching dtypes),
  so every test that touches MoE layers casts the whole model to bf16.
  `denseTiny` (num_experts = 0 → all layers dense SwiGLU) is the fp32 variant
  used for the tight-tolerance parity checks.

  Tests (self-consistency, deterministic seeds, randomly initialized weights):
  (a) KV-cache parity: logits from a single full-sequence forward == logits
      from prefill + step-by-step decode (seq 20 > window 8, so sliding-layer
      decode-time KV truncation is exercised). CPU fp32 dense (tol 2e-4),
      CUDA fp32 dense (tol 1e-2). BF16 attention-cache parity is also checked
      layer by layer: full/prefill/decode receive identical normalized hidden
      states from the uncached reference. This checks the actual KV-cache
      block before residual/FFN: BF16 FFN matmul shapes introduce additional
      rounding unrelated to cache storage or attention history, which can be
      amplified through successive layers. Every attention output must satisfy
      |got-ref| <= 0.05 + 0.02*|ref|. Erased cached-history controls must fail
      this gate. Whole-model BF16 cross-shape differences are diagnostic;
      same-prefix cached/uncached equality remains exact, and FP32 cache
      parity remains tightly gated. The cache
      fixture gives MoE selection scores a guaranteed margin, so rounding
      cannot switch experts. The same dequantized weights also run through
      a tight FP32 MoE cache oracle. Unconstrained routing remains covered
      by LagunaMoeTest and the generation checks below.
  (b) Sliding-window invariance: single-layer sliding model (window 8, fp32,
      dense MLP) — changing input token 0 leaves logits at positions 8..19
      EXACTLY unchanged (window edge: position 7 sees token 0, position 8
      does not), while a full-attention model does change. Changing token 15
      changes position 19 (sanity against degenerate passes). CPU + CUDA.
  (c) Greedy generate (bf16 MoE model): budget termination, EOS termination
      (forced EOS), stream callback count, output shapes. CPU + CUDA.

  Build: lake build Tests.RunLagunaModel
  Run:   lake exe LagunaModelTest
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.TensorStruct.Cast
import Tyr.Model.Laguna.Config
import Tyr.Model.Laguna.Rope
import Tyr.Model.Laguna.MoE
import Tyr.Model.Laguna.Model

open Tyr

variable {device : Device} {dtype : DType}
open Tyr.Inference Tyr.Model
open Tyr.Laguna

private def check (cond : Bool) (msg : String) : IO Unit := do
  if cond then
    IO.println s!"PASS: {msg}"
  else
    throw (IO.userError s!"FAIL: {msg}")

/-- Tiny test config with MoE layers 1-3 (see module doc). -/
private def lagunaTiny : Config := { LagunaConfig.laguna_s_2_1 with
  vocab_size := 1024
  hidden_size := 256
  intermediate_size := 512
  num_hidden_layers := 4
  num_attention_heads := 4
  num_attention_heads_sliding := 6
  num_key_value_heads := 2
  head_dim := 128
  sliding_window := 8
  num_experts := 8
  num_experts_per_tok := 2
  moe_intermediate_size := 64
  shared_expert_intermediate_size := 64
  mlp_only_layers := #[0]
  layer_types := #[.fullAttention, .slidingAttention, .slidingAttention, .slidingAttention]
  slidingWindowPos := by decide
  kvHeadsDivideFull := by decide
  kvHeadsDivideSliding := by decide
  headsPos := by decide
  layerTypesSize := by decide
  mlpOnlyLayersValid := by decide
  expertsValid := by decide
  eosInVocab := by native_decide }

/-- Same shape as `lagunaTiny` but all-dense FFN (num_experts = 0) — the
    fp32-friendly variant for tight-tolerance parity checks. -/
private def denseTiny : Config := { lagunaTiny with
  num_experts := 0
  expertsValid := by decide }

/-- Single sliding-window layer, dense MLP (no MoE → fully deterministic). -/
private def cfgSlidingOnly : Config := { lagunaTiny with
  num_hidden_layers := 1
  layer_types := #[.slidingAttention]
  mlp_only_layers := #[0]
  layerTypesSize := by decide
  mlpOnlyLayersValid := by decide }

/-- Single full-attention layer, dense MLP. -/
private def cfgFullOnly : Config := { lagunaTiny with
  num_hidden_layers := 1
  layer_types := #[.fullAttention]
  mlp_only_layers := #[0]
  layerTypesSize := by decide
  mlpOnlyLayersValid := by decide }

private def deviceLabel (device : Device) : String :=
  match device.kind with
  | .CPU => "cpu"
  | .CUDA i => s!"cuda:{i}"
  | .MPS => "mps"

/-- Move all tensors of a model to `device`, optionally casting to bf16. -/
private def moveModel {cfg : Config} {source : Device}
    (m : LagunaForCausalLM (device := source) cfg dtype) (device : Device) (bf16 : Bool) :
    IO (LagunaForCausalLM (device := device) cfg (if bf16 then .BFloat16 else dtype)) :=
  TensorStruct.castTo (LagunaForCausalLM (device := device) cfg
    (if bf16 then .BFloat16 else dtype)) m

/-- Validate before aggregating: NaN must not disappear in `if d > max`. -/
private def maxAbsDiff {σ τ : StaticSpec} (a : Tensor σ) (b : Tensor τ) : IO Float := do
  if a.runtimeShape != b.runtimeShape then
    throw <| IO.userError "Tensor comparison runtime shape mismatch"
  let av ← Tensor.toFloatArray a.toFloat32
  let bv ← Tensor.toFloatArray b.toFloat32
  let mut largest := 0.0
  for i in [:av.size] do
    let diff := (av[i]! - bv[i]!).abs
    if !diff.isFinite then
      throw <| IO.userError "Non-finite tensor comparison"
    largest := max largest diff
  pure largest

private structure MixedErrorStats where
  count : Nat := 0
  maxAbs : Float := 0.0
  referenceAtMaxAbs : Float := 0.0
  maxReference : Float := 0.0
  maxRatio : Float := 0.0
  worstIndex : Nat := 0
  worstGot : Float := 0.0
  worstReference : Float := 0.0
  worstError : Float := 0.0
  worstBound : Float := 0.0
  violations : Nat := 0

private def MixedErrorStats.merge (a b : MixedErrorStats) : MixedErrorStats :=
  let worst := if b.count > 0 && (a.count == 0 || b.maxRatio > a.maxRatio)
    then { b with worstIndex := a.count + b.worstIndex } else a
  { count := a.count + b.count
    maxAbs := max a.maxAbs b.maxAbs
    referenceAtMaxAbs := if b.maxAbs >= a.maxAbs then b.referenceAtMaxAbs else a.referenceAtMaxAbs
    maxReference := max a.maxReference b.maxReference
    maxRatio := max a.maxRatio b.maxRatio
    worstIndex := worst.worstIndex
    worstGot := worst.worstGot
    worstReference := worst.worstReference
    worstError := worst.worstError
    worstBound := worst.worstBound
    violations := a.violations + b.violations }

/-- A per-element bound, never a fraction of the largest logit in the tensor.
The small test tensors are copied to CPU so validation and diagnostics use
the same scalar calculation, including explicit input/arithmetic checks. -/
private def mixedErrorStats {σ τ : StaticSpec} (got : Tensor σ) (expected : Tensor τ) (rtol := 0.02) (atol := 0.05) : IO MixedErrorStats := do
  if got.runtimeShape != expected.runtimeShape then
    throw <| IO.userError "Tensor comparison runtime shape mismatch"
  if !rtol.isFinite || !atol.isFinite || rtol < 0.0 || atol <= 0.0 then
    throw <| IO.userError "Invalid tensor comparison tolerance"
  let values ← Tensor.toFloatArray (got.toFloat32)
  let references ← Tensor.toFloatArray (expected.toFloat32)
  if values.size != references.size then
    throw <| IO.userError "Tensor comparison element count mismatch"
  let mut stats : MixedErrorStats := {}
  for i in [:values.size] do
    let value := values[i]!
    let reference := references[i]!
    let diff := (value - reference).abs
    let bound := atol + rtol * reference.abs
    let ratio := diff / bound
    if !value.isFinite || !reference.isFinite || !diff.isFinite ||
        !bound.isFinite || !ratio.isFinite then
      throw <| IO.userError "Non-finite tensor comparison"
    stats := stats.merge {
      count := 1, maxAbs := diff, referenceAtMaxAbs := reference.abs,
      maxReference := reference.abs, maxRatio := ratio,
      worstGot := value, worstReference := reference,
      worstError := diff, worstBound := bound,
      violations := if diff > bound then 1 else 0 }
  pure stats

private def reportMixedErrors (stats : MixedErrorStats) (label : String) : IO Unit := do
  IO.println s!"  {label}: maxAbs={stats.maxAbs} |ref|@maxAbs={stats.referenceAtMaxAbs} max|ref|={stats.maxReference} max(error/bound)={stats.maxRatio} violations={stats.violations} (atol=0.05 rtol=0.02)"
  IO.println s!"    worst flat_index={stats.worstIndex}/{stats.count} got={stats.worstGot} ref={stats.worstReference} error={stats.worstError} bound={stats.worstBound}"

private def checkComparisonFailures : IO Unit := do
  for invalid in #[Float.ofBits 0x7ff8000000000000, Float.ofBits 0x7ff0000000000000] do
    let rejected ← try
      let _ ← maxAbsDiff (Tensor.full #[1] invalid) (Tensor.zeros #[1])
      pure false
    catch _ => pure true
    check rejected "comparison rejects NaN/infinity before max aggregation"
  let rejected ← try
    let _ ← maxAbsDiff (Tensor.zeros #[1]) (Tensor.zeros #[2])
    pure false
  catch _ => pure true
  check rejected "comparison rejects broadcastable shape mismatch"
  let accepted ← mixedErrorStats (Tensor.fromFloatArray #[0.046875, 10.125])
    (Tensor.fromFloatArray #[0.0, 10.0])
  check (accepted.violations == 0 && accepted.maxAbs == 0.125)
    "mixed comparison permits bounded BF16 rounding at zero and larger scales"
  check (accepted.worstIndex == 0 && accepted.worstGot == 0.046875 &&
      accepted.worstReference == 0.0 && accepted.worstError == 0.046875 &&
      accepted.worstBound == 0.05)
    "mixed comparison identifies worst normalized error rather than largest absolute error"
  let nearZero ← mixedErrorStats (Tensor.fromFloatArray #[1000.0, 0.0546875])
    (Tensor.fromFloatArray #[1000.0, 0.0])
  check (nearZero.violations == 1 && nearZero.maxRatio > 1.0)
    "mixed comparison rejects a near-zero error despite an unrelated large logit"
  let merged := accepted.merge nearZero
  check (merged.count == 4 && merged.worstIndex == 3 && merged.worstReference == 0.0)
    "mixed comparison preserves worst-element index across decode chunks"
  let relative ← mixedErrorStats (Tensor.fromFloatArray #[10.5]) (Tensor.fromFloatArray #[10.0])
  check (relative.violations == 1) "mixed comparison rejects excessive relative error"
  for invalid in #[Float.ofBits 0x7ff8000000000000, Float.ofBits 0x7ff0000000000000] do
    for pair in #[(Tensor.full #[1] invalid, Tensor.zeros #[1]), (Tensor.zeros #[1], Tensor.full #[1] invalid)] do
      let rejected ← try
        let _ ← mixedErrorStats pair.1 pair.2
        pure false
      catch _ => pure true
      check rejected "mixed comparison rejects non-finite values on either side"
  let rejected ← try
    let _ ← mixedErrorStats (Tensor.zeros #[1]) (Tensor.zeros #[2])
    pure false
  catch _ => pure true
  check rejected "mixed comparison rejects broadcastable shape mismatch"
  for tolerances in #[(0.02, 0.0), (-0.02, 0.05), (0.02, Float.ofBits 0x7ff0000000000000)] do
    let rejected ← try
      let _ ← mixedErrorStats (Tensor.zeros #[1]) (Tensor.zeros #[1]) tolerances.1 tolerances.2
      pure false
    catch _ => pure true
    check rejected "mixed comparison rejects invalid tolerance"
  let rejected ← try
    let _ ← mixedErrorStats (Tensor.full #[1] 100.0) (Tensor.full #[1] 100.0) 1e308
    pure false
  catch _ => pure true
  check rejected "mixed comparison rejects overflow in a finite tolerance bound"

/-- Deterministic int64 token-id tensor `[1, seq]` on `device`. -/
private def mkIds (vals : Array Int64) (device : Device) : Tensor { shape := #[1, vals.size], dtype := .Int64, device := device } :=
  Tensor.reshape ((Tensor.fromInt64Array vals).to device) #[1, vals.size]

/-- Base 20-token prompt (deterministic). -/
private def baseIds : Array Int64 :=
  Array.ofFn (n := 20) fun i => Int64.ofNat ((i.val * 37 + 11) % 1024)

/-! ## (a) KV-cache parity -/

/-- Sigmoid router scores lie in [0,1]. Biases spaced by 2 guarantee the
selected set even when differently sized BF16 matmuls perturb the scores.
Only selection is stabilized: the distinct expert weights and input-dependent
routing weights still participate in every cache comparison. -/
private def mapMoeM {m : Type → Type} [Monad m] {cfg : Config}
    (f : LagunaSparseMoeBlock (device := device) (dtype := dtype) cfg → m (LagunaSparseMoeBlock (device := device) (dtype := dtype) cfg)) :
    {b : Bool} → LagunaFfn (device := device) cfg dtype b → m (LagunaFfn (device := device) cfg dtype b)
  | true, .moe block => .moe <$> f block
  | false, .dense mlp => pure (.dense mlp)

private def withStableRoutes (cfg : Config) (m : LagunaForCausalLM (device := device) cfg dtype) : LagunaForCausalLM (device := device) cfg dtype :=
  { m with model := { m.model with layers := m.model.layers.map fun _ layer =>
      { layer with ffn := Id.run <| mapMoeM (m := Id) (fun moe =>
          let bias : Tensor { shape := #[cfg.num_experts], device := device, dtype := .Float32 } := Tensor.reshape
            (Tensor.mulScalar (Tensor.toFloat32 ((Tensor.arange cfg.num_experts).to moe.router.weight.2.device)) 2.0)
            #[cfg.num_experts]
          { moe with router := { moe.router with eScoreCorrectionBias := some (bias.packDType) } }) layer.ffn } } }

/-- Materialize the original NVFP4 weights once, preserving their BF16
rounding, then upcast the entire model. The oracle exercises the same MoE
weights and routing, including the single-token expert dispatch path. -/
private def floatReference (cfg : Config) (m : LagunaForCausalLM (device := device) cfg dtype) : IO (LagunaForCausalLM (device := device) cfg .Float32) := do
  let m ← TensorStruct.castTo (LagunaForCausalLM (device := device) cfg .Float32) m
  let layers ← m.model.layers.mapM fun _ layer => do
    let ffn ← layer.ffn |> mapMoeM fun moe => do
      let p := moe.experts
      let gateProj ← NVFP4.dequantBank p.gatePacked.2 p.gateScale.2 p.gateGlobal.2
        cfg.num_experts cfg.moe_intermediate_size cfg.hidden_size
      let upProj ← NVFP4.dequantBank p.upPacked.2 p.upScale.2 p.upGlobal.2
        cfg.num_experts cfg.moe_intermediate_size cfg.hidden_size
      let downProj ← NVFP4.dequantBank p.downPacked.2 p.downScale.2 p.downGlobal.2
        cfg.num_experts cfg.hidden_size cfg.moe_intermediate_size
      pure { moe with denseExperts := some { gateProj := gateProj.toFloat32, upProj := upProj.toFloat32, downProj := downProj.toFloat32 } }
    pure { layer with ffn }
  pure { m with model := { m.model with layers } }

private def runCacheParityModel {dtype : DType} [DType.RealFloating dtype]
    (cfg : Config) (device : Device) (lbl : String)
    (model : LagunaForCausalLM (device := device) cfg dtype) (tol : Float) (bf16Diagnostic := false) : IO Unit := do
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let seq : Nat := 20
  let ids : Tensor { shape := #[1, seq], dtype := .Int64, device := device } := mkIds baseIds device

  -- Single full-sequence forward (uncached path).
  let logitsAll ← model.forward cfg (← IO.ofExcept (Indices.ofTensor? ids _))

  let tables ← precomputeRotaryTables cfg seq device

  -- Cached prefill over the SAME 20 tokens: all positions must match.
  let cache0 := LagunaModel.initCache (batch := 1) cfg model.model seq device
  let (hiddenPre, _) ← model.model.forwardWithCache cfg (model.embedTokens (← IO.ofExcept (Indices.ofTensor? ids _))) tables cache0 (Nat.le_refl _)
  let logitsPre : Tensor { shape := #[1, seq, cfg.vocab_size], device := device, dtype := dtype } := Tensor.linear3d hiddenPre model.lmHead
  let dPrefill ← maxAbsDiff (logitsPre) (logitsAll)

  -- Prefill 12 tokens, then decode positions 12..19 one token at a time.
  let prefillLen : Nat := 12
  let idsPre ← IO.ofExcept (Indices.ofTensor? (Tensor.slice ids 1 0 prefillLen) _)
  let cacheP0 := LagunaModel.initCache (batch := 1) cfg model.model seq device
  let (hiddenP, cacheP1) ←
    model.model.forwardWithCache cfg (model.embedTokens idsPre) tables cacheP0 (by decide)
  let logitsP : Tensor { shape := #[1, prefillLen, cfg.vocab_size], device := device, dtype := dtype } := Tensor.linear3d hiddenP model.lmHead
  let logitsPRef : Tensor { shape := #[1, prefillLen, cfg.vocab_size], device := device, dtype := dtype } := Tensor.slice logitsAll 1 0 prefillLen
  let dPrefillPart ← maxAbsDiff (logitsP) (logitsPRef)
  -- This isolates cache writes from batch-size-dependent arithmetic: both
  -- forwards consume exactly the same prefix with the same operation shapes.
  let logitsUncachedPrefix ← model.forward cfg idsPre
  let dSamePrefix ← maxAbsDiff (logitsP) (logitsUncachedPrefix)
  check (dSamePrefix == 0.0) s!"(a) [{lbl}] same-prefix prefill is exactly equal to uncached forward"

  let rec decodeFrom (pos : Nat) (cache : LagunaCache (device := device) (dtype := dtype) cfg 1 20 pos)
      (worst : Float) : IO Float := do
    if h : pos < 20 then
      let tok ← IO.ofExcept (Indices.ofTensor? (Tensor.slice ids 1 pos 1) _)
      let (hiddenStep, cache') ← model.model.forwardStep cfg (model.embedTokens tok) tables cache h
      let logitsStep : Tensor { shape := #[1, 1, cfg.vocab_size], device := device, dtype := dtype } := Tensor.linear3d hiddenStep model.lmHead
      let logitsRef : Tensor { shape := #[1, 1, cfg.vocab_size], device := device, dtype := dtype } := Tensor.slice logitsAll 1 pos 1
      let d ← maxAbsDiff (logitsStep) (logitsRef)
      decodeFrom (pos + 1) cache' (max worst d)
    else
      pure worst
  termination_by 20 - pos
  let dStep ← decodeFrom prefillLen cacheP1 0.0

  let crossShapeStatus := if bf16Diagnostic then "diagnostic" else s!"tol={tol}"
  IO.println s!"  [{lbl}] prefill-20 maxAbs={dPrefill} (same-shape tol={tol}); prefill-12 maxAbs={dPrefillPart} decode maxAbs={dStep} (cross-shape {crossShapeStatus})"
  check (dPrefill ≤ tol) s!"(a) [{lbl}] prefill-20 logits match full forward (maxAbs={dPrefill})"
  if !bf16Diagnostic then
    check (dPrefillPart ≤ tol) s!"(a) [{lbl}] prefill-12 logits match full forward (maxAbs={dPrefillPart})"
    check (dStep ≤ tol) s!"(a) [{lbl}] decode-step logits match full forward (maxAbs={dStep})"

/-- Check the public attention-cache block before the residual/FFN. Inputs,
normalization and RoPE rows are shared between all three operation shapes.
Return numeric violations and undetected erased-history controls separately;
the caller reports every layer before asserting their aggregate counts. -/
private def runBf16AttentionCacheParity {numHeads rotaryHalf cap : Nat}
    (cfg : Config) (lbl : String) (attention : LagunaAttention (device := device) cfg numHeads .BFloat16)
    (hkv : cfg.num_key_value_heads ∣ numHeads) (hrot : 2 * rotaryHalf ≤ cfg.head_dim)
    (inputs : Tensor { shape := #[1, 20, cfg.hidden_size], device := device, dtype := .BFloat16 })
    (cos sin : Tensor { shape := #[20, rotaryHalf], dtype := .Float32, device := device }) (window : Option Nat)
    (fresh : LagunaAttention.KVCache (device := device) cfg 1 cap 0 .BFloat16) : IO (Nat × Nat) := do
  let fullOutput : Tensor { shape := #[1, 20, cfg.hidden_size], device := device, dtype := .BFloat16 } := attention.forward (rotaryHalf := rotaryHalf) cfg hkv hrot inputs cos sin window
  let inputsPre : Tensor { shape := #[1, 12, cfg.hidden_size], device := device, dtype := .BFloat16 } := Tensor.slice inputs 1 0 12
  let cosPre : Tensor { shape := #[12, rotaryHalf], dtype := .Float32, device := device } := Tensor.slice cos 0 0 12
  let sinPre : Tensor { shape := #[12, rotaryHalf], dtype := .Float32, device := device } := Tensor.slice sin 0 0 12
  let ⟨hfit⟩ ← if h : 12 ≤ cap then pure (PLift.up h) else
    throw <| IO.userError s!"attention cache capacity {cap} cannot hold the 12-token prefix"
  let (prefill, initialCache) := attention.forwardWithCache
    (rotaryHalf := rotaryHalf) cfg hkv hrot inputsPre cosPre sinPre window fresh hfit
  let expectedPre : Tensor { shape := #[1, 12, cfg.hidden_size], device := device, dtype := .BFloat16 } := Tensor.slice fullOutput 1 0 12
  let preStats ← mixedErrorStats (prefill) (expectedPre)
  reportMixedErrors preStats s!"(a) [{lbl}] attention prefill"
  let rec decodeFrom (pos : Nat) (cache : LagunaAttention.KVCache (device := device) cfg 1 cap pos .BFloat16)
      (stepStats : MixedErrorStats) (undetected : Nat) : IO (MixedErrorStats × Nat) := do
    let ⟨_hMore⟩ ← if h : pos < 20 then pure (PLift.up h) else return (stepStats, undetected)
    let input : Tensor { shape := #[1, 1, cfg.hidden_size], device := device, dtype := .BFloat16 } := Tensor.slice inputs 1 pos 1 (_bounds := by simp; omega)
    let expected : Tensor { shape := #[1, 1, cfg.hidden_size], device := device, dtype := .BFloat16 } := Tensor.slice fullOutput 1 pos 1 (_bounds := by simp; omega)
    let cosStep : Tensor { shape := #[1, rotaryHalf], dtype := .Float32, device := device } := Tensor.slice cos 0 pos 1 (_bounds := by simp; omega)
    let sinStep : Tensor { shape := #[1, rotaryHalf], dtype := .Float32, device := device } := Tensor.slice sin 0 pos 1 (_bounds := by simp; omega)
    let ⟨hpos⟩ ← if h : pos < cap then pure (PLift.up h) else
      throw <| IO.userError s!"attention cache capacity {cap} cannot hold position {pos}"
    let mut undetected := undetected
    if pos == 12 then
      let erased := { cache with vStore := Tensor.zerosLike cache.vStore }
      let (bad, _) := attention.forwardStep
        (rotaryHalf := rotaryHalf) cfg hkv hrot input cosStep sinStep window erased hpos
      let badStats ← mixedErrorStats (bad) (expected)
      IO.println s!"  (a) [{lbl}] erased cached history: violations={badStats.violations} (must be positive)"
      if badStats.violations == 0 then undetected := undetected + 1
    let (out, next) := attention.forwardStep
      (rotaryHalf := rotaryHalf) cfg hkv hrot input cosStep sinStep window cache hpos
    decodeFrom (pos + 1) next (stepStats.merge (← mixedErrorStats (out) (expected))) undetected
  termination_by 20 - pos
  let (stepStats, undetected) ← decodeFrom 12 initialCache {} 0
  reportMixedErrors stepStats s!"(a) [{lbl}] attention decode positions 12..19"
  pure (preStats.violations + stepStats.violations, undetected)

/-- Isolate cache arithmetic within each BF16 attention block. Every path
receives the same normalized states from the full reference, never a previous
cached layer's rounded outputs. The complete layer forward only supplies the
next layer's reference inputs; its residual/FFN is outside this cache gate. -/
private def runBf16LayerCacheParity (cfg : Config) (device : Device) (lbl : String)
    (model : LagunaForCausalLM (device := device) cfg .BFloat16) : IO Unit := do
  let support ← DType.BFloat16.acquireConstantSupport device
  let _ := support.down
  let ids ← IO.ofExcept (Indices.ofTensor? (mkIds baseIds device) _)
  let tables ← precomputeRotaryTables cfg 20 device
  let inputs0 : Tensor { shape := #[1, 20, cfg.hidden_size], device := device, dtype := .BFloat16 } := model.embedTokens ids
  let fresh := model.model.initCache (batch := 1) cfg 20 device
  let (_, violations, undetected) ← model.model.layers.foldlM (fun (inputs, violations, undetected) layerIdx layer => do
    let normalized : Tensor { shape := #[1, 20, cfg.hidden_size], device := device, dtype := .BFloat16 } :=
      ((Tensor.rmsNorm inputs cfg.rms_norm_eps *
        Tensor.broadcastTo layer.input_layernorm.2.toFloat32 #[1, 20, cfg.hidden_size]).toBFloat16)
    let some kv := fresh.kvCaches[layerIdx]? |
      throw <| IO.userError "Missing layer cache in BF16 attention reference"
    let (count, missed) ← match cfg.isFullAttentionLayer layerIdx, layer.attn with
      | true, .full attention =>
        let cos : Tensor { shape := #[20, cfg.half_rotary_dim_full], dtype := .Float32, device := device } := sliceRotaryRows tables.fullCos 0 20
        let sin : Tensor { shape := #[20, cfg.half_rotary_dim_full], dtype := .Float32, device := device } := sliceRotaryRows tables.fullSin 0 20
        runBf16AttentionCacheParity (rotaryHalf := cfg.half_rotary_dim_full) cfg
          s!"{lbl} layer {layerIdx} full" attention cfg.kvHeadsDivideFull cfg.rotaryDimFull_le normalized cos sin none kv
      | false, .sliding attention =>
        let cos : Tensor { shape := #[20, cfg.half_rotary_dim_sliding], dtype := .Float32, device := device } := sliceRotaryRows tables.slidingCos 0 20
        let sin : Tensor { shape := #[20, cfg.half_rotary_dim_sliding], dtype := .Float32, device := device } := sliceRotaryRows tables.slidingSin 0 20
        runBf16AttentionCacheParity (rotaryHalf := cfg.half_rotary_dim_sliding) cfg
          s!"{lbl} layer {layerIdx} sliding" attention cfg.kvHeadsDivideSliding cfg.rotaryDimSliding_le normalized cos sin (some cfg.sliding_window) kv
    pure (← layer.forward cfg inputs tables, violations + count, undetected + missed)) (inputs0, 0, 0)
  check (undetected == 0) s!"(a) [{lbl}] every attention layer rejects erased cached history"
  check (violations == 0) s!"(a) [{lbl}] every attention cache output satisfies the BF16 mixed bound ({violations} violations)"

private def runCacheParity (cfg : Config) (device : Device) (bf16 : Bool) (tol : Float) : IO Unit := do
  let _ : DType.RealFloating (if bf16 then .BFloat16 else .Float32) := by
    cases bf16 <;> exact ⟨rfl⟩
  let lbl := s!"{deviceLabel device}{(if bf16 then "/bf16" else "/fp32")}"
  Tyr.manualSeed 1234
  let model := withStableRoutes cfg (← moveModel (← LagunaForCausalLM.init cfg) device bf16)
  if bf16 then
    let reference ← floatReference cfg model
    let referenceTol := match device.kind with | .CPU => 2e-4 | _ => 1e-2
    runCacheParityModel cfg device s!"{deviceLabel device}/fp32-moe-oracle" reference referenceTol
  runCacheParityModel cfg device lbl model tol bf16
  if h : bf16 then runBf16LayerCacheParity cfg device lbl (by simpa [h] using model)

/-! ## (b) Sliding-window invariance -/

private def runSlidingWindowCheck (device : Device) : IO Unit := do
  let lbl := deviceLabel device
  Tyr.manualSeed 99
  let mSlide : LagunaForCausalLM (device := device) cfgSlidingOnly ← moveModel (← LagunaForCausalLM.init cfgSlidingOnly) device false
  Tyr.manualSeed 199
  let mFull : LagunaForCausalLM (device := device) cfgFullOnly ← moveModel (← LagunaForCausalLM.init cfgFullOnly) device false

  -- idsB: token 0 changed; idsC: token 15 changed.
  let idsB : Array Int64 := baseIds.set 0 (Int64.ofNat ((11 + 500) % 1024))
  let idsC : Array Int64 := baseIds.set 15 (Int64.ofNat (((15 * 37 + 11) + 500) % 1024))
  let idsA' : Tensor { shape := #[1, 20], dtype := .Int64, device := device } := mkIds baseIds device
  let idsB' : Tensor { shape := #[1, 20], dtype := .Int64, device := device } := mkIds idsB device
  let idsC' : Tensor { shape := #[1, 20], dtype := .Int64, device := device } := mkIds idsC device

  let logitsA ← mSlide.forward cfgSlidingOnly (← IO.ofExcept (Indices.ofTensor? idsA' _))
  let logitsB ← mSlide.forward cfgSlidingOnly (← IO.ofExcept (Indices.ofTensor? idsB' _))
  let logitsC ← mSlide.forward cfgSlidingOnly (← IO.ofExcept (Indices.ofTensor? idsC' _))

  -- Window edge: position 7 attends to token 0 (7-0 < 8); position 8 does not.
  let dAt7 ← maxAbsDiff ((Tensor.slice logitsA 1 7 1)) ((Tensor.slice logitsB 1 7 1))
  let dAt8 ← maxAbsDiff ((Tensor.slice logitsA 1 8 1)) ((Tensor.slice logitsB 1 8 1))
  let dAt19 ← maxAbsDiff ((Tensor.slice logitsA 1 19 1)) ((Tensor.slice logitsB 1 19 1))
  let dInside ← maxAbsDiff ((Tensor.slice logitsA 1 19 1)) ((Tensor.slice logitsC 1 19 1))
  IO.println s!"  [{lbl}] sliding 1L: Δ@7(tok0)={dAt7}  Δ@8(tok0)={dAt8}  Δ@19(tok0)={dAt19}  Δ@19(tok15)={dInside}"
  check (dAt7 > 1e-3) s!"(b) [{lbl}] token 0 affects position 7 (inside window, Δ={dAt7})"
  check (dAt8 ≤ 1e-6) s!"(b) [{lbl}] token 0 does NOT affect position 8 (window edge, Δ={dAt8})"
  check (dAt19 ≤ 1e-6) s!"(b) [{lbl}] token 0 does NOT affect position 19 (outside window, Δ={dAt19})"
  check (dInside > 1e-3) s!"(b) [{lbl}] token 15 affects position 19 (inside window, Δ={dInside})"

  -- Full-attention control: token 0 DOES change position 19.
  let logitsFA ← mFull.forward cfgFullOnly (← IO.ofExcept (Indices.ofTensor? idsA' _))
  let logitsFB ← mFull.forward cfgFullOnly (← IO.ofExcept (Indices.ofTensor? idsB' _))
  let dFull ← maxAbsDiff ((Tensor.slice logitsFA 1 19 1)) ((Tensor.slice logitsFB 1 19 1))
  IO.println s!"  [{lbl}] full 1L: Δ@19(tok0)={dFull}"
  check (dFull > 1e-3) s!"(b) [{lbl}] full-attention layer: token 0 affects position 19 (Δ={dFull})"

/-! ## (c) Generation -/

private def runGenerateCheck (device : Device) : IO Unit := do
  let lbl := deviceLabel device
  Tyr.manualSeed 77
  let model : LagunaForCausalLM (device := device) lagunaTiny .BFloat16 ← moveModel (← LagunaForCausalLM.init lagunaTiny) device true
  let prompt : Array Int64 := #[100, 200, 300, 400, 500]
  let ids ← IO.ofExcept (Indices.ofTensor? (mkIds prompt device) _)

  -- 1) Budget termination with EOS disabled: exactly 5 + 6 tokens.
  let r1 ← model.generate lagunaTiny ids 6 .greedy #[]
  check (r1.1 == 11) s!"(c) [{lbl}] budget termination: outSeq={r1.1} == 11"

  -- 2) Forced EOS: first greedy token of run 1 as EOS → stops after 1 token.
  let ⟨hLen⟩ ← if h : 6 ≤ r1.1 then pure (PLift.up h) else throw (IO.userError s!"generated {r1.1} tokens, expected at least 6")
  let firstCol : Tensor { shape := #[1, 1], dtype := .Int64, device := device } := r1.2.toTensor.slice 1 5 1 (_bounds := by simp; omega)
  let toks ← Tensor.toUInt64Array (firstCol)
  let t0 := toks.getD 0 0
  let r2 ← model.generate lagunaTiny ids 6 .greedy #[t0.toUInt32]
  check (r2.1 == 6) s!"(c) [{lbl}] EOS termination (eos={t0}): outSeq={r2.1} == 6"

  -- 3) Streaming callback fires once per generated token.
  let counter ← IO.mkRef 0
  let onStep : StreamCallback 1 _ := fun _ _ => counter.modify (· + 1)
  let r3 ← model.generateStream lagunaTiny ids onStep 6 .greedy #[]
  let ncb ← counter.get
  check (r3.1 == 11) s!"(c) [{lbl}] stream run outSeq={r3.1} == 11"
  check (ncb == 6) s!"(c) [{lbl}] stream callback fired {ncb} == 6 times"

private def expectRejected (action : IO α) (label : String) : IO Unit := do
  let rejected ← try
    let _ ← action
    pure false
  catch _ => pure true
  check rejected label

/-- Covers partial and over-window prefill, repeated ring wrap, earlier session
values kept intact, preserved functional snapshots, and inference graphs.
BF16 MoE uses stable expert selection and compares identical decode positions
against the functional cache. The 0.1 bound permits BF16 reduction rounding
when ring order permutes paired keys/values; FP32 retains the tight bound. -/
private def runOwnedCacheCheck (device : Device) (bf16 : Bool := false) : IO Unit := do
  let _ : DType.RealFloating (if bf16 then .BFloat16 else .Float32) := by
    cases bf16 <;> exact ⟨rfl⟩
  let support ← (if bf16 then DType.BFloat16 else DType.Float32).acquireConstantSupport device
  let _ := support.down
  let cfg := if bf16 then lagunaTiny else denseTiny
  let lbl := s!"{deviceLabel device}/{if bf16 then "bf16-moe" else "fp32-dense"}"
  let tol := if bf16 then 0.1 else if device == .CPU then 2e-4 else 1e-2
  Tyr.manualSeed 987
  let model := withStableRoutes cfg (← moveModel (← LagunaForCausalLM.init cfg) device bf16)
  let ids : Tensor { shape := #[1, 20], dtype := .Int64, device := device } := mkIds baseIds device
  let tables ← precomputeRotaryTables cfg 20 device
  for hp : promptLen in #[5, 12] do
    let session ← model.model.initCacheSession (batch := 1) cfg 20 device
    let capacities := session.capacities
    check (capacities == #[20, 8, 8, 8]) s!"(d) [{lbl}] sliding caches allocate only one window"
    let promptLenIds ← IO.ofExcept (Indices.ofTensor? ( Tensor.slice ids 1 0 promptLen (_bounds := by simp at hp ⊢; omega)) _)
    let embeds := model.embedTokens promptLenIds
    let shortTables ← precomputeRotaryTables cfg 1 device
    expectRejected (model.prefillSession cfg shortTables embeds session)
      "session rejects short rotary tables without damaging state"
    let functional0 := model.model.initCache cfg 20 device
    let (expected, functional) ← model.prefill cfg tables embeds functional0 (by simp at hp; omega) (by simp at hp; omega)
    let (actual, session) ← model.prefillSession cfg tables embeds session
    let prefillDiff ← maxAbsDiff (actual) (expected)
    check (prefillDiff == 0.0) s!"(d) [{lbl}] owned prefill {promptLen} matches functional exactly"
    check (!hasGradFn actual) s!"(d) [{lbl}] inference output has no autograd graph"
    let tok : Tensor { shape := #[1, 1], dtype := .Int64, device := device } :=
      Tensor.slice ids 1 promptLen 1 (_bounds := by simp at hp ⊢; omega)
    let earlier := session
    -- Keep an actual old cache tensor alive across subsequent functional calls.
    let some oldEntry := functional.kvCaches[1]? | throw <| IO.userError "missing sliding cache"
    let oldCache := oldEntry
    let oldK := oldCache.kStore
    let oldKCopy ← Data.cloneInferenceIO oldK
    let rec decodeFrom (pos : Nat)
        (functional : LagunaCache (device := device) (dtype := (if bf16 then .BFloat16 else .Float32)) cfg 1 20 pos)
        (session : LagunaCacheSession (device := device) (dtype := (if bf16 then .BFloat16 else .Float32)) cfg 1 20 pos)
        (firstLogits : Option (Tensor { shape := #[1, cfg.vocab_size], device := device, dtype := (if bf16 then .BFloat16 else .Float32) }))
        (maxDiff : Float) :
        IO (Option (Tensor { shape := #[1, cfg.vocab_size], device := device, dtype := (if bf16 then .BFloat16 else .Float32) }) × Float) := do
      if h : pos < 20 then
        let tok ← IO.ofExcept (Indices.ofTensor? (Tensor.slice ids 1 pos 1) _)
        let emb := model.embedTokens tok
        let (expected, next) ← model.decodeStep cfg tables emb functional h
        let (actual, session') ← model.decodeSession cfg tables emb session h
        let diff ← maxAbsDiff (actual) (expected)
        decodeFrom (pos + 1) next session' (if pos == promptLen then some actual else firstLogits) (max maxDiff diff)
      else
        pure (firstLogits, maxDiff)
    termination_by 20 - pos
    let (firstLogits, maxDiff) ← decodeFrom promptLen functional session none 0.0
    IO.println s!"  [{lbl}] owned decode maxAbs={maxDiff} before the earlier-value comparison"
    check ((← maxAbsDiff oldK oldKCopy) == 0.0) "functional decode preserves earlier cache snapshots"
    -- The ring has wrapped repeatedly. Had the decodes written into the earlier
    -- value's buffers, it would read overwritten prompt slots here.
    let (earlierLogits, _) ← model.decodeSession cfg tables (model.embedTokens (← IO.ofExcept (Indices.ofTensor? tok _))) earlier (by simp at hp; omega)
    let some first := firstLogits | throw <| IO.userError "missing first decode output"
    check ((← maxAbsDiff (earlierLogits) (first)) == 0.0)
      s!"(d) [{lbl}] an earlier session value keeps its cache after ring wrap"
    IO.println s!"  [{lbl}] owned cache promptLen={promptLen} decode maxAbs={maxDiff} (tol={tol}), capacities={capacities}"
    check (maxDiff ≤ tol) s!"(d) [{lbl}] ring decode matches functional cache"
  expectRejected (model.model.initCacheSession (batch := 1) cfg 0 device)
    "session rejects zero capacity"

set_option linter.unusedVariables false in
example (m : LagunaForCausalLM (device := .CPU) denseTiny .Float32)
    (tables : LagunaRotaryTables (device := .CPU) denseTiny 20)
    (emb : Tensor { shape := #[1, 1, denseTiny.hidden_size], dtype := .Float32, device := .CPU })
    (embeds : Tensor { shape := #[1, 5, denseTiny.hidden_size], dtype := .Float32, device := .CPU })
    (prefilled : LagunaCacheSession (device := .CPU) denseTiny 1 20 5)
    (full : LagunaCacheSession (device := .CPU) denseTiny 1 20 20) : True := by
  -- A decode step continues at the session's position.
  have : IO (_ × LagunaCacheSession (device := .CPU) denseTiny 1 20 6) :=
    m.decodeSession denseTiny tables emb prefilled (by decide)
  -- A step cannot skip a position.
  fail_if_success
    have : IO (_ × LagunaCacheSession (device := .CPU) denseTiny 1 20 7) :=
      m.decodeSession denseTiny tables emb prefilled (by decide)
  -- Prefill needs a fresh session.
  fail_if_success
    have := m.prefillSession denseTiny tables embeds prefilled
  -- A full session has no room.
  fail_if_success
    have := m.decodeSession denseTiny tables emb full (by decide)
  trivial

/-- Opt-in timing of identical eight-token decode workloads. Allocation and
prefill are outside the timer; CUDA is synchronized at both boundaries. -/
private def runCacheBenchmark (device : Device) : IO Unit := do
  let cfg := denseTiny
  Tyr.manualSeed 987
  let model : LagunaForCausalLM (device := device) cfg .Float32 ←
    moveModel (← LagunaForCausalLM.init cfg) device false
  let model := TensorStruct.detach model
  let ids : Tensor { shape := #[1, 20], dtype := .Int64, device := device } := mkIds baseIds device
  let prompt ← IO.ofExcept (Indices.ofTensor? (Tensor.slice ids 1 0 12) _)
  let synchronize : IO Unit := if device == .CPU then pure () else Tyr.cuda_synchronize
  for hc : capacity in #[(128 : Nat), 8192] do
    let tables ← precomputeRotaryTables cfg capacity device
    let mut functionalMs : Nat := 0
    let mut ownedMs : Nat := 0
    let mut ownedCapacity : Nat := 0
    for _ in [:3] do
      let (_, initial) ← model.prefill cfg tables (model.embedTokens prompt)
        (model.model.initCache cfg capacity device (by simp at hc; omega)) (by simp at hc; omega) (by decide)
      let rec decodeFrom (pos : Nat) (cache : LagunaCache (device := device) (dtype := .Float32) cfg 1 capacity pos) : IO Unit := do
        if h : pos < 20 then
          let tok : Tensor { shape := #[1, 1], dtype := .Int64, device := device } := Tensor.slice ids 1 pos 1
          let (_, next) ← model.decodeStep cfg tables (model.embedTokens (← IO.ofExcept (Indices.ofTensor? tok _))) cache
            (by simp at hc; omega)
          decodeFrom (pos + 1) next
      termination_by 20 - pos
      synchronize
      let start ← IO.monoMsNow
      decodeFrom 12 initial
      synchronize
      functionalMs := functionalMs + ((← IO.monoMsNow) - start)
      let session ← model.model.initCacheSession (batch := 1) cfg capacity device
      ownedCapacity := session.capacities.foldl (· + ·) 0
      let (_, prefilled) ← model.prefillSession cfg tables (model.embedTokens prompt) session
      let rec decodeSessionFrom (pos : Nat)
          (session : LagunaCacheSession (device := device) (dtype := .Float32) cfg 1 capacity pos) : IO Unit := do
        if h : pos < 20 then
          let tok ← IO.ofExcept (Indices.ofTensor? (Tensor.slice ids 1 pos 1) _)
          let (_, next) ← model.decodeSession cfg tables (model.embedTokens tok) session
            (by simp at hc; omega)
          decodeSessionFrom (pos + 1) next
      termination_by 20 - pos
      synchronize
      let start ← IO.monoMsNow
      decodeSessionFrom 12 prefilled
      synchronize
      ownedMs := ownedMs + ((← IO.monoMsNow) - start)
    let bytesPerPosition := 2 * cfg.num_key_value_heads * cfg.head_dim * 4
    IO.println s!"CACHE_BENCH device={deviceLabel device} capacity={capacity} tokens=24 functional_ms={functionalMs} owned_ms={ownedMs} functional_cache_bytes={capacity * cfg.num_hidden_layers * bytesPerPosition} owned_cache_bytes={ownedCapacity * bytesPerPosition}"

def main : IO Unit := do
  for name in #["OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"] do
    IO.println s!"runtime {name}={(← IO.getEnv name).getD "<unset>"}"
  checkComparisonFailures
  IO.println "-- (a) KV-cache parity: full forward vs prefill + decode"
  -- fp32 all-dense 4-layer model: tight tolerance on CPU, looser on CUDA
  -- (different SDPA kernels between causal prefill and q_seq=1 decode).
  runCacheParity denseTiny Device.CPU false 2e-4
  -- BF16 layer cache paths use identical incoming reference hidden states.
  runCacheParity lagunaTiny Device.CPU true 0.1
  if ← Tyr.cuda_is_available then
    let device ← Device.cuda 0
    runCacheParity denseTiny device false 1e-2
    runCacheParity lagunaTiny device true 0.1
    Tyr.cuda_synchronize
  else
    IO.println "CUDA not available; skipped CUDA (a) cases."

  IO.println "-- (b) sliding-window invariance (single-layer fp32 dense models)"
  runSlidingWindowCheck Device.CPU
  if ← Tyr.cuda_is_available then
    let device ← Device.cuda 0
    runSlidingWindowCheck device
    Tyr.cuda_synchronize
  else
    IO.println "CUDA not available; skipped CUDA (b) cases."

  IO.println "-- (c) cached generation (bf16 MoE model)"
  runGenerateCheck Device.CPU
  if ← Tyr.cuda_is_available then
    let device ← Device.cuda 0
    runGenerateCheck device
    Tyr.cuda_synchronize
  else
    IO.println "CUDA not available; skipped CUDA (c) cases."

  IO.println "-- (d) owned cache sessions and ring storage"
  runOwnedCacheCheck Device.CPU
  runOwnedCacheCheck Device.CPU true
  if ← Tyr.cuda_is_available then
    let device ← Device.cuda 0
    runOwnedCacheCheck device
    runOwnedCacheCheck device true
    Tyr.cuda_synchronize
  else
    IO.println "CUDA not available; skipped CUDA (d) cases."

  if (← IO.getEnv "TYR_LAGUNA_CACHE_BENCH") == some "1" then
    runCacheBenchmark Device.CPU
    if ← Tyr.cuda_is_available then
      let device ← Device.cuda 0
      runCacheBenchmark device
  IO.println "All Laguna model tests passed."
