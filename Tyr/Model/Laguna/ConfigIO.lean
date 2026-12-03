/-
  Tyr/Model/Laguna/ConfigIO.lean

  HuggingFace `config.json` loader for poolside Laguna causal-LM.
-/
import Tyr.Model.Laguna.Config
import Tyr.IO.SafeTensors.Source
import Tyr.IO.ConfigJson
import Tyr.Lib.Tokenizer.ConfigJson
open Tyr.Tokenizer

namespace Tyr.Laguna

open Lean ConfigJson

private def layerType? (name : String) : Except String LayerType :=
  match LayerType.ofString? name with
  | some t => pure t
  | none => throw s!"unknown layer type \"{name}\"; expected full_attention or sliding_attention"

/-- `rope_parameters.<section>.<field>`, `none` when absent. -/
private def ropeField? {α : Type} [FromJson α] (j : Json) (layerKind field : String) : Except String (Option α) := do
  let some rope ← objectField? j "rope_parameters" | pure none
  let some params ← objectField? rope layerKind | pure none
  ConfigJson.field? params field

/-- Rotary channels `headDim * factor`, which must be a positive even whole number of channels. -/
private def rotaryDim? (headDim : Nat) (factor : Float) (kind : String) : Except String Nat := do
  let r := (headDim.toFloat * factor).round.toUInt64.toNat
  unless r.toFloat == headDim.toFloat * factor do
    throw s!"Invalid Laguna config: {kind} partial_rotary_factor={factor} does not select a whole number of the {headDim} head channels"
  pure r

/-- The `compressed-tensors` pattern naming the routed experts' projections. -/
private def routedExpertsTarget : String := "re:.*experts\\.[0-9]+\\.(gate_proj|up_proj|down_proj)$"

private def isNullOrAbsent (j : Json) (key : String) : Except String Bool := do
  match ← member? j key with
  | none | some .null => pure true
  | some _ => pure false

private def isEmptyOrAbsent (j : Json) (key : String) : Except String Bool := do
  match ← member? j key with
  | none | some .null => pure true
  | some (.obj fields) => pure fields.isEmpty
  | some _ => pure false

/-- `quantization_config` must be absent, or name exactly what the loader
implements: `compressed-tensors` NVFP4 weights (4-bit float, groups of 16,
symmetric, static) on the routed experts only, with activations and the KV
cache unquantized. -/
private def checkQuantization (j : Json) : Except String Unit := do
  let some q ← member? j "quantization_config" | pure ()
  if q matches .null then return
  let unsupported (what : String) :=
    s!"unsupported quantization_config: {what}; tyr implements NVFP4 weights on the routed experts only"
  let method : Option String ← field? q "quant_method"
  unless method == some "compressed-tensors" do throw (unsupported s!"quant_method {method}")
  let format : Option String ← field? q "format"
  unless format == some "nvfp4-pack-quantized" do throw (unsupported s!"format {format}")
  unless ← isNullOrAbsent q "kv_cache_scheme" do throw (unsupported "a kv_cache_scheme")
  unless (← isEmptyOrAbsent q "sparsity_config") && (← isEmptyOrAbsent q "transform_config") do
    throw (unsupported "a sparsity_config or transform_config")
  let some (.obj groups) ← member? q "config_groups" | throw (unsupported "no config_groups object")
  if groups.isEmpty then throw (unsupported "no config groups")
  for (name, group) in groups.toArray do
    let groupFormat : Option String ← field? group "format"
    unless groupFormat.all (· == "nvfp4-pack-quantized") do
      throw (unsupported s!"group {name} format {groupFormat}")
    unless (← isNullOrAbsent group "input_activations") && (← isNullOrAbsent group "output_activations") do
      throw (unsupported s!"group {name} quantizes activations")
    let targets : Array String ← fieldD? group "targets" #[]
    unless targets.all (· == routedExpertsTarget) && !targets.isEmpty do
      throw (unsupported s!"group {name} targets {targets}")
    let some weights ← objectField? group "weights" | throw (unsupported s!"group {name} has no weights scheme")
    let numBits : Option Nat ← field? weights "num_bits"
    let kind : Option String ← field? weights "type"
    let strategy : Option String ← field? weights "strategy"
    let groupSize : Option Nat ← field? weights "group_size"
    let symmetric : Option Bool ← field? weights "symmetric"
    let dynamic : Option Bool ← field? weights "dynamic"
    unless numBits == some 4 && kind == some "float" && strategy == some "tensor_group" &&
        groupSize == some 16 && symmetric == some true && dynamic == some false do
      throw (unsupported s!"group {name} weights {weights.compress}")

/-- Parse a Laguna `config.json` root. Behavior the model hard-codes (SiLU MLP, no
attention bias, the quantization `checkQuantization` admits) is required of the file. -/
def Config.parseJson (j : Json) (d : Config := Config.laguna_s_2_1) : Except String Config := do
  checkQuantization j
  requireOneOf j "hidden_act" ["silu"]
  requireEq j "attention_bias" false
  let numLayers ← fieldD? j "num_hidden_layers" d.num_hidden_layers
  let layerTypes ← match ← field? j "layer_types" with
    | some (names : Array String) => names.mapM layerType?
    | none => pure (defaultLayerTypes numLayers)
  let ⟨hLayers⟩ ← if h : layerTypes.size = numLayers then pure (PLift.up h) else
    throw s!"Invalid Laguna config: layer_types has {layerTypes.size} entries for num_hidden_layers={numLayers}"
  -- Per-layer head counts, which must agree within each attention kind.
  let mut numHeadsFull ← fieldD? j "num_attention_heads" d.num_attention_heads
  let mut numHeadsSliding := d.num_attention_heads_sliding
  if let some (perLayer : Array Nat) ← field? j "num_attention_heads_per_layer" then
    unless perLayer.size = numLayers do
      throw s!"Invalid Laguna config: num_attention_heads_per_layer has {perLayer.size} entries for {numLayers} layers"
    for kind in [LayerType.fullAttention, .slidingAttention] do
      let counts := ((layerTypes.zip perLayer).filter (·.1 == kind)).map (·.2)
      if let some first := counts[0]? then
        unless counts.all (· == first) do
          throw s!"Invalid Laguna config: num_attention_heads_per_layer varies within {kind.toString} layers"
        if kind == .fullAttention then numHeadsFull := first else numHeadsSliding := first
  let kvHeads ← fieldD? j "num_key_value_heads" d.num_key_value_heads
  let ⟨hHeads⟩ ← if h : 0 < numHeadsFull ∧ 0 < numHeadsSliding ∧ 0 < kvHeads then pure (PLift.up h) else
    throw s!"Invalid Laguna config: head counts ({numHeadsFull}, {numHeadsSliding}, kv {kvHeads}) must be positive"
  let ⟨hFull⟩ ← if h : kvHeads ∣ numHeadsFull then pure (PLift.up h) else
    throw s!"Invalid Laguna config: num_attention_heads ({numHeadsFull}) must be divisible by num_key_value_heads ({kvHeads})"
  let ⟨hSliding⟩ ← if h : kvHeads ∣ numHeadsSliding then pure (PLift.up h) else
    throw s!"Invalid Laguna config: sliding-layer heads ({numHeadsSliding}) must be divisible by num_key_value_heads ({kvHeads})"
  let slidingWindow ← fieldD? j "sliding_window" d.sliding_window
  let ⟨hWindow⟩ ← if h : 0 < slidingWindow then pure (PLift.up h) else
    throw "Invalid Laguna config: sliding_window must be positive"
  let headDim ← fieldD? j "head_dim" d.head_dim
  let fullFactor := (← ropeField? j "full_attention" "partial_rotary_factor").getD
    (d.rotaryDimFull.toFloat / d.head_dim.toFloat)
  let slidingFactor := (← ropeField? j "sliding_attention" "partial_rotary_factor").getD
    (d.rotaryDimSliding.toFloat / d.head_dim.toFloat)
  let rotaryFull ← rotaryDim? headDim fullFactor "full_attention"
  let rotarySliding ← rotaryDim? headDim slidingFactor "sliding_attention"
  let ⟨hRotary⟩ ← if h : 0 < rotaryFull ∧ 2 ∣ rotaryFull ∧ rotaryFull ≤ headDim ∧
      0 < rotarySliding ∧ 2 ∣ rotarySliding ∧ rotarySliding ≤ headDim then pure (PLift.up h) else
    throw s!"Invalid Laguna config: rotary dims ({rotaryFull}, {rotarySliding}) must be positive, even and at most head_dim={headDim}"
  let mlpOnly ← fieldD? j "mlp_only_layers" d.mlp_only_layers
  let ⟨hMlpOnly⟩ ← if h : ∀ i ∈ mlpOnly, i < numLayers then pure (PLift.up h) else
    throw s!"Invalid Laguna config: mlp_only_layers {mlpOnly} must name layers below {numLayers}"
  let numExperts ← fieldD? j "num_experts" d.num_experts
  let perTok ← fieldD? j "num_experts_per_tok" d.num_experts_per_tok
  let ⟨hExperts⟩ ← if h : 0 < numExperts → 0 < perTok ∧ perTok ≤ numExperts then pure (PLift.up h) else
    throw s!"Invalid Laguna config: num_experts_per_tok={perTok} must be between 1 and num_experts={numExperts}"
  let yarnContext := (← ropeField? j "full_attention" "original_max_position_embeddings").getD
    d.yarn_original_max_position_embeddings
  let ⟨hYarnContext⟩ ← if h : 0 < yarnContext then pure (PLift.up h) else
    throw "Invalid Laguna config: original_max_position_embeddings must be positive"
  let eps ← fieldD? j "rms_norm_eps" d.rms_norm_eps
  let thetaSliding := (← ropeField? j "sliding_attention" "rope_theta").getD d.rope_theta_sliding
  let thetaFull ← match ← ropeField? j "full_attention" "rope_theta" with
    | some theta => pure theta
    | none => fieldD? j "rope_theta" d.rope_theta_full
  let yarnFactor := (← ropeField? j "full_attention" "factor").getD d.yarn_factor
  let ⟨hFloats⟩ ← if h : 0 < eps ∧ 0 < thetaSliding ∧ 0 < thetaFull ∧ 0 < yarnFactor then pure (PLift.up h) else
    throw s!"Invalid Laguna config: rms_norm_eps={eps}, rope thetas ({thetaSliding}, {thetaFull}) and yarn factor={yarnFactor} must be positive"
  let vocab ← fieldD? j "vocab_size" d.vocab_size
  let eos ← match ← member? j "eos_token_id" with
    | none | some .null => pure d.eos_token_ids
    | some (.arr _) => tokenIdArrayFieldD? j "eos_token_id" d.eos_token_ids
    | some _ => pure #[← tokenIdFieldD? j "eos_token_id" 0]
  let ⟨hEos⟩ ← if h : eos.all (·.toNat < vocab) = true then pure (PLift.up h) else
    throw s!"Invalid Laguna config: eos_token_id must be below vocab_size={vocab}"
  pure {
    vocab_size := vocab
    hidden_size := ← fieldD? j "hidden_size" d.hidden_size
    intermediate_size := ← fieldD? j "intermediate_size" d.intermediate_size
    num_hidden_layers := numLayers
    num_attention_heads := numHeadsFull
    num_attention_heads_sliding := numHeadsSliding
    num_key_value_heads := kvHeads
    head_dim := headDim
    rms_norm_eps := eps
    sliding_window := slidingWindow
    rope_theta_sliding := thetaSliding
    half_rotary_dim_sliding := rotarySliding / 2
    rope_theta_full := thetaFull
    half_rotary_dim_full := rotaryFull / 2
    yarn_factor := yarnFactor
    yarn_original_max_position_embeddings := yarnContext
    yarn_beta_fast := (← ropeField? j "full_attention" "beta_fast").getD d.yarn_beta_fast
    yarn_beta_slow := (← ropeField? j "full_attention" "beta_slow").getD d.yarn_beta_slow
    yarn_attention_factor := (← ropeField? j "full_attention" "attention_factor").getD d.yarn_attention_factor
    num_experts := numExperts
    num_experts_per_tok := perTok
    moe_intermediate_size := ← fieldD? j "moe_intermediate_size" d.moe_intermediate_size
    shared_expert_intermediate_size := ← fieldD? j "shared_expert_intermediate_size" d.shared_expert_intermediate_size
    norm_topk_prob := ← fieldD? j "norm_topk_prob" d.norm_topk_prob
    moe_routed_scaling_factor := ← fieldD? j "moe_routed_scaling_factor" d.moe_routed_scaling_factor
    moe_router_logit_softcapping := ← fieldD? j "moe_router_logit_softcapping" d.moe_router_logit_softcapping
    mlp_only_layers := mlpOnly
    layer_types := layerTypes
    eos_token_ids := eos
    slidingWindowPos := hWindow
    kvHeadsDivideFull := hFull
    kvHeadsDivideSliding := hSliding
    headsPos := hHeads
    rotaryValid := by obtain ⟨_, _, _, _, _, _⟩ := hRotary; omega
    layerTypesSize := hLayers
    mlpOnlyLayersValid := hMlpOnly
    expertsValid := hExperts
    yarnContextPos := hYarnContext
    floatsPos := hFloats
    eosInVocab := hEos
  }

/-- Load a Laguna config from a JSON file path. -/
def Config.loadFromFile (path : String) (defaults : Config := Config.laguna_s_2_1) : IO Config := do
  IO.ofExcept (Config.parseJson (← parseFile path) defaults)

/-- `cfg` with the layers whose routed experts and shared expert are NVFP4-packed. -/
def Config.withPackedLayers (cfg : Config) (routed shared : Vector Bool cfg.num_hidden_layers) :
    Except String Config :=
  if h : (routed.any id || shared.any id) = true →
      32 ∣ cfg.hidden_size ∧ 32 ∣ cfg.moe_intermediate_size ∧ 32 ∣ cfg.shared_expert_intermediate_size then
    .ok { cfg with routed_experts_packed := routed, shared_expert_packed := shared, packedDims := h }
  else
    .error s!"Invalid Laguna config: NVFP4-packed experts need hidden_size={cfg.hidden_size}, moe_intermediate_size={cfg.moe_intermediate_size} and shared_expert_intermediate_size={cfg.shared_expert_intermediate_size} to be multiples of 32"

/-- Load a Laguna config from a pretrained model directory. Which layers store
their routed experts or shared expert NVFP4-packed is read from the checkpoint's
tensor names (`weight_packed`). -/
def Config.loadFromPretrainedDir (modelDir : String) (defaults : Config := Config.laguna_s_2_1) : IO Config := do
  let cfg ← Config.loadFromFile (modelDir ++ "/config.json") defaults
  let src ← SafeTensors.Source.open modelDir
  let packed (name : Nat → String) : Vector Bool cfg.num_hidden_layers :=
    Vector.ofFn fun i => src.contains (name i.val)
  IO.ofExcept <| cfg.withPackedLayers
    (packed fun i => s!"model.layers.{i}.mlp.experts.0.gate_proj.weight_packed")
    (packed fun i => s!"model.layers.{i}.mlp.shared_expert.gate_proj.weight_packed")

end Tyr.Laguna
