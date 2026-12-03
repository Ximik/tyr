/-
  Tyr/Model/Qwen35/Model.lean

  Standalone Qwen3.5 text causal-LM for Tyr.
  Features:
  - Hybrid layer schedule (`linear_attention` + `full_attention`)
  - Dense FFN and MoE FFN variants
  - Full-attention Q-gate + per-head Q/K RMSNorm
  - Linear GatedDeltaNet with depthwise causal conv and recurrent state cache
  - Cached and uncached generation
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.GatedDelta
import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Indexed
import Tyr.Lib.Module.Core
import Tyr.Core.TensorStruct.Derive
import Tyr.Lib.Attention
import Tyr.Model.Qwen35.Config
import Tyr.Lib.Module.Init
import Tyr.Lib.Inference.Generation
import Tyr.Core.Typed.Indices

namespace Tyr.Qwen35

variable {device : Device} {dtype : DType}
variable [DType.RealFloating dtype]
variable [DType.ConstantSupported dtype device]

open Tyr
open Tyr.Inference Tyr.Model

private def l2NormLast4d {b s h d : Nat}
    (x : Tensor { device := device, shape := #[b, s, h, d], dtype := dtype })
    (eps : Float := 1e-6)
    : Tensor { device := device, shape := #[b, s, h, d], dtype := dtype } :=
  let flat : Tensor { device := device, shape := #[b * s * h, d], dtype := dtype } := Tensor.reshape x #[b * s * h, d]
  let n2 : Tensor { device := device, shape := #[b * s * h, 1], dtype := dtype } := by simpa using Tensor.sumDim (Tensor.mul flat flat) 1 true
  let inv : Tensor { device := device, shape := #[b * s * h, 1], dtype := dtype } := Tensor.rsqrt (Tensor.addScalar n2 eps)
  let inv : Tensor { device := device, shape := #[b * s * h, d], dtype := dtype } := Tensor.broadcastTo inv #[b * s * h, d]
  Tensor.reshape (Tensor.mul flat inv) #[b, s, h, d]

private def applyMaskToPaddingStates {batch seq hidden : Nat}
    (x : Tensor { device := device, shape := #[batch, seq, hidden], dtype := dtype })
    (attentionMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }))
    : Tensor { device := device, shape := #[batch, seq, hidden], dtype := dtype } :=
  if batch <= 1 || seq <= 1 then
    x
  else
    match attentionMask with
    | none => x
    | some m =>
      let me : Tensor { device := device, shape := #[batch, seq, hidden], dtype := .Int64 } :=
        Tensor.broadcastTo (Tensor.reshape m #[batch, seq, 1]) #[batch, seq, hidden]
      Tensor.mul x (me.castDType dtype)

/-- Qwen3.5 RMSNorm with `(1 + weight)` scaling. -/
structure Qwen35RMSNorm (dim : Nat) where
  weight : SomeDTypeTensor #[dim] device
  eps : Float := 1e-6
  deriving TensorStruct

namespace Qwen35RMSNorm

def initZeroCentered (dim : Nat) (eps : Float := 1e-6) (device : Device := .CPU) : IO (Qwen35RMSNorm (device := device) dim) := do
  pure { weight := ⟨.Float32, (← Tensor.parameter (Tensor.zeros #[dim] (device := device)))⟩, eps }

def initOneCentered (dim : Nat) (eps : Float := 1e-6) (device : Device := .CPU) : IO (Qwen35RMSNorm (device := device) dim) := do
  pure { weight := ⟨.Float32, (← Tensor.parameter (Tensor.ones #[dim] (device := device)))⟩, eps }

/-- HuggingFace Qwen3.5 checkpoints already store the zero-centered RMSNorm
    parameter used by the `(1 + weight)` formulation, so the raw tensor should
    be preserved as-is. -/
def fromCheckpointWeight {dim : Nat}
    (weight : SomeDTypeTensor #[dim] device)
    (eps : Float := 1e-6)
    : Qwen35RMSNorm (device := device) dim :=
  { weight := weight, eps }

def forward2d {n dim : Nat}
    (m : Qwen35RMSNorm (device := device) dim)
    (x : Tensor { device := device, shape := #[n, dim], dtype := dtype })
    : Tensor { device := device, shape := #[n, dim], dtype := dtype } :=
  let xf : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.toFloat32 x
  let var : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.meanDim (Tensor.mul xf xf) 1 true
  let inv : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.rsqrt (Tensor.addScalar var m.eps)
  let inv : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.broadcastTo inv #[n, dim]
  let normed : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.mul xf inv
  let scale1 : Tensor { device := device, shape := #[dim], dtype := .Float32 } := Tensor.addScalar (Tensor.toFloat32 m.weight.2) 1.0
  let scale : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.broadcastTo (Tensor.reshape scale1 #[1, dim]) #[n, dim]
  Tensor.castLike x (Tensor.mul normed scale)

def forward3d {batch seq dim : Nat}
    (m : Qwen35RMSNorm (device := device) dim)
    (x : Tensor { device := device, shape := #[batch, seq, dim], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, dim], dtype := dtype } :=
  let flat : Tensor { device := device, shape := #[batch * seq, dim], dtype := dtype } := Tensor.reshape x #[batch * seq, dim]
  Tensor.reshape (forward2d m flat) #[batch, seq, dim]

end Qwen35RMSNorm

/-- Gated RMSNorm used at linear-attention output. -/
structure Qwen35RMSNormGated (dim : Nat) where
  weight : SomeDTypeTensor #[dim] device
  eps : Float := 1e-6
  deriving TensorStruct

namespace Qwen35RMSNormGated

def init (dim : Nat) (eps : Float := 1e-6) (device : Device := .CPU) : IO (Qwen35RMSNormGated (device := device) dim) := do
  pure { weight := ⟨.Float32, (← Tensor.parameter (Tensor.ones #[dim] (device := device)))⟩, eps }

def forward2d {n dim : Nat}
    (m : Qwen35RMSNormGated (device := device) dim)
    (x : Tensor { device := device, shape := #[n, dim], dtype := dtype })
    (gate : Tensor { device := device, shape := #[n, dim], dtype := dtype })
    : Tensor { device := device, shape := #[n, dim], dtype := dtype } :=
  let xf : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.toFloat32 x
  let var : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.meanDim (Tensor.mul xf xf) 1 true
  let inv : Tensor { device := device, shape := #[n, 1], dtype := .Float32 } := Tensor.rsqrt (Tensor.addScalar var m.eps)
  let inv : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.broadcastTo inv #[n, dim]
  let normed : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.mul xf inv
  let scale : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.broadcastTo (Tensor.reshape (Tensor.toFloat32 m.weight.2) #[1, dim]) #[n, dim]
  let g : Tensor { device := device, shape := #[n, dim], dtype := .Float32 } := Tensor.silu (Tensor.toFloat32 gate)
  Tensor.castLike x (Tensor.mul (Tensor.mul normed scale) g)

end Qwen35RMSNormGated

/-- SwiGLU MLP block (dense FFN). -/
structure Qwen35MLP (hidden_size intermediate_size : Nat) (dtype : DType := .Float32) where
  gate_proj : Tensor { device := device, shape := #[intermediate_size, hidden_size], dtype := dtype }
  up_proj : Tensor { device := device, shape := #[intermediate_size, hidden_size], dtype := dtype }
  down_proj : Tensor { device := device, shape := #[hidden_size, intermediate_size], dtype := dtype }
  deriving TensorStruct

namespace Qwen35MLP

def init (hidden_size intermediate_size : Nat) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35MLP (dtype := dtype) (device := device) hidden_size intermediate_size) := do
  let gate ← Module.initWeight (dtype := dtype) (device := device) #[intermediate_size, hidden_size] hidden_size
  let up ← Module.initWeight (dtype := dtype) (device := device) #[intermediate_size, hidden_size] hidden_size
  let down ← Module.initWeight (dtype := dtype) (device := device) #[hidden_size, intermediate_size] intermediate_size
  pure { gate_proj := gate, up_proj := up, down_proj := down }

def forward2d {tokens hidden inter : Nat}
    (m : Qwen35MLP (dtype := dtype) (device := device) hidden inter)
    (x : Tensor { device := device, shape := #[tokens, hidden], dtype := dtype })
    : Tensor { device := device, shape := #[tokens, hidden], dtype := dtype } :=
  let hid : Tensor { device := device, shape := #[tokens, inter], dtype := dtype } :=
    Tensor.mul (Tensor.silu (Tensor.linear x m.gate_proj)) (Tensor.linear x m.up_proj)
  Tensor.linear hid m.down_proj

def forward {batch seq hidden inter : Nat}
    (m : Qwen35MLP (dtype := dtype) (device := device) hidden inter)
    (x : Tensor { device := device, shape := #[batch, seq, hidden], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, hidden], dtype := dtype } :=
  Tensor.linear3d (Tensor.mul (Tensor.silu (Tensor.linear3d x m.gate_proj)) (Tensor.linear3d x m.up_proj)) m.down_proj

end Qwen35MLP

/-- Top-k router for Qwen3.5 MoE. -/
structure Qwen35TopKRouter (cfg : Config) (dtype : DType := .Float32) where
  weight : Tensor { device := device, shape := #[cfg.num_experts, cfg.hidden_size], dtype := dtype }
  deriving TensorStruct

namespace Qwen35TopKRouter

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35TopKRouter (dtype := dtype) (device := device) cfg) := do
  let w ← Module.initWeight (dtype := dtype) (device := device) #[cfg.num_experts, cfg.hidden_size] cfg.hidden_size
  pure { weight := w }

def forward {tokens : Nat}
    (cfg : Config) (hMoE : cfg.isMoE)
    (m : Qwen35TopKRouter (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[tokens, cfg.num_experts], dtype := dtype } × Tensor { device := device, shape := #[tokens, cfg.num_experts_per_tok], dtype := dtype } × Indices #[tokens, cfg.num_experts_per_tok] cfg.num_experts device :=
  let probs : Tensor { device := device, shape := #[tokens, cfg.num_experts], dtype := dtype } :=
    Tensor.softmax (Tensor.linear hidden m.weight)
  let (topValsRaw, topIdx) := Tensor.topKLast2d probs cfg.num_experts_per_tok (cfg.expertsValid (of_decide_eq_true hMoE)).2
  let denom : Tensor { device := device, shape := #[tokens, 1], dtype := dtype } := by simpa using Tensor.sumDim topValsRaw 1 true
  let denom : Tensor { device := device, shape := #[tokens, cfg.num_experts_per_tok], dtype := dtype } := Tensor.broadcastTo denom #[tokens, cfg.num_experts_per_tok]
  let topVals : Tensor { device := device, shape := #[tokens, cfg.num_experts_per_tok], dtype := dtype } := by simpa using Tensor.div topValsRaw denom
  (probs, topVals, topIdx)

end Qwen35TopKRouter

/-- Expert weight bank for Qwen3.5 MoE FFN. -/
structure Qwen35MoeExperts (cfg : Config) (dtype : DType := .Float32) where
  gate_up_proj : Tensor { device := device, shape := #[cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size], dtype := dtype }
  down_proj : Tensor { device := device, shape := #[cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size], dtype := dtype }
  deriving TensorStruct

namespace Qwen35MoeExperts

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35MoeExperts (dtype := dtype) (device := device) cfg) := do
  let gu ← Module.initWeight (dtype := dtype) (device := device) #[cfg.num_experts, 2 * cfg.moe_intermediate_size, cfg.hidden_size] cfg.hidden_size
  let down ← Module.initWeight (dtype := dtype) (device := device) #[cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size] cfg.moe_intermediate_size
  pure { gate_up_proj := gu, down_proj := down }

def forward2d {tokens : Nat}
    (cfg : Config)
    (m : Qwen35MoeExperts (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype })
    (topVals : Tensor { device := device, shape := #[tokens, cfg.num_experts_per_tok], dtype := .Float32 })
    (topIdx : Indices #[tokens, cfg.num_experts_per_tok] cfg.num_experts device)
    : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
  Id.run do
    let mut acc : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := .Float32 } :=
      Tensor.zeros #[tokens, cfg.hidden_size] (device := device)

    for hSlot : slot in [:cfg.num_experts_per_tok] do
      -- Gather ONLY the routed expert's weights per token (an embedding row
      -- lookup) instead of a one-hot contraction over all `num_experts`. This is
      -- numerically identical to the one-hot selection but ~num_experts x cheaper.
      let idx2d : Indices #[tokens, 1] cfg.num_experts device := topIdx.slice 1 slot 1 (_bounds := by have := hSlot.upper; simp at this ⊢; omega)
      let idxRow : Indices #[1, tokens] cfg.num_experts device := idx2d.reshape #[1, tokens]
      let gateUp2d : Tensor { device := device, shape := #[cfg.num_experts, 2 * cfg.moe_intermediate_size * cfg.hidden_size], dtype := dtype } :=
        Tensor.reshape m.gate_up_proj #[cfg.num_experts, 2 * cfg.moe_intermediate_size * cfg.hidden_size]
      let tokGateUpE : Tensor { device := device, shape := #[1, tokens, 2 * cfg.moe_intermediate_size * cfg.hidden_size], dtype := dtype } :=
        Tensor.embedding idxRow gateUp2d
      let tokGateUp : Tensor { device := device, shape := #[tokens, 2 * cfg.moe_intermediate_size, cfg.hidden_size], dtype := dtype } :=
        Tensor.reshape tokGateUpE #[tokens, 2 * cfg.moe_intermediate_size, cfg.hidden_size]

      let gu : Tensor { device := device, shape := #[tokens, 2 * cfg.moe_intermediate_size], dtype := dtype } :=
        Tensor.reshape (Tensor.bmm tokGateUp (Tensor.reshape hidden #[tokens, cfg.hidden_size, 1])) #[tokens, 2 * cfg.moe_intermediate_size]

      let gate : Tensor { device := device, shape := #[tokens, cfg.moe_intermediate_size], dtype := dtype } := Tensor.slice gu 1 0 cfg.moe_intermediate_size
      let up : Tensor { device := device, shape := #[tokens, cfg.moe_intermediate_size], dtype := dtype } :=
        Tensor.slice gu 1 cfg.moe_intermediate_size cfg.moe_intermediate_size
      let inter : Tensor { device := device, shape := #[tokens, cfg.moe_intermediate_size], dtype := dtype } := Tensor.mul (Tensor.silu gate) up

      let down2d : Tensor { device := device, shape := #[cfg.num_experts, cfg.hidden_size * cfg.moe_intermediate_size], dtype := dtype } :=
        Tensor.reshape m.down_proj #[cfg.num_experts, cfg.hidden_size * cfg.moe_intermediate_size]
      let tokDownE : Tensor { device := device, shape := #[1, tokens, cfg.hidden_size * cfg.moe_intermediate_size], dtype := dtype } :=
        Tensor.embedding idxRow down2d
      let tokDown : Tensor { device := device, shape := #[tokens, cfg.hidden_size, cfg.moe_intermediate_size], dtype := dtype } :=
        Tensor.reshape tokDownE #[tokens, cfg.hidden_size, cfg.moe_intermediate_size]

      let out : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
        Tensor.reshape (Tensor.bmm tokDown (Tensor.reshape inter #[tokens, cfg.moe_intermediate_size, 1])) #[tokens, cfg.hidden_size]

      let w2d : Tensor { device := device, shape := #[tokens, 1], dtype := .Float32 } := Tensor.slice topVals 1 slot 1 (_bounds := by have := hSlot.upper; simp at this ⊢; omega)
      let w : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := .Float32 } := Tensor.broadcastTo w2d #[tokens, cfg.hidden_size]
      acc := Tensor.add acc (Tensor.mul (Tensor.toFloat32 out) w)

    -- Restore the model dtype so downstream layers see consistent dtypes.
    return Tensor.castLike hidden acc

end Qwen35MoeExperts

/-- Sparse MoE block (routed experts + shared expert). -/
structure Qwen35SparseMoeBlock (cfg : Config) (dtype : DType := .Float32) where
  router : Qwen35TopKRouter (dtype := dtype) (device := device) cfg
  experts : Qwen35MoeExperts (dtype := dtype) (device := device) cfg
  shared_expert : Qwen35MLP (dtype := dtype) (device := device) cfg.hidden_size cfg.shared_expert_intermediate_size
  shared_expert_gate : Tensor { device := device, shape := #[1, cfg.hidden_size], dtype := dtype }
  deriving TensorStruct

namespace Qwen35SparseMoeBlock

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35SparseMoeBlock (dtype := dtype) (device := device) cfg) := do
  let router ← Qwen35TopKRouter.init (dtype := dtype) (device := device) cfg
  let experts ← Qwen35MoeExperts.init (dtype := dtype) (device := device) cfg
  let sharedExpert ← Qwen35MLP.init (dtype := dtype) (device := device) cfg.hidden_size cfg.shared_expert_intermediate_size
  let sharedGate ← Module.initWeight (dtype := dtype) (device := device) #[1, cfg.hidden_size] cfg.hidden_size
  pure {
    router := router
    experts := experts
    shared_expert := sharedExpert
    shared_expert_gate := sharedGate
  }

def forward {batch seq : Nat}
    (cfg : Config) (hMoE : cfg.isMoE)
    (m : Qwen35SparseMoeBlock (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let tokens := batch * seq
  let hidden2d : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } := Tensor.reshape hidden #[tokens, cfg.hidden_size]

  let (_routerProbs, topVals, topIdx) := m.router.forward cfg hMoE hidden2d
  let expertOut : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
    m.experts.forward2d cfg hidden2d (Tensor.toFloat32 topVals) topIdx

  let sharedOut : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
    m.shared_expert.forward2d hidden2d

  let gate : Tensor { device := device, shape := #[tokens, cfg.hidden_size], dtype := dtype } :=
    Tensor.broadcastTo (Tensor.sigmoid (Tensor.linear hidden2d m.shared_expert_gate)) #[tokens, cfg.hidden_size]

  Tensor.reshape (Tensor.add expertOut (Tensor.mul sharedOut gate)) #[batch, seq, cfg.hidden_size]

end Qwen35SparseMoeBlock

/-- A layer's feed-forward block: the sparse MoE block when the configuration
    has experts (`cfg.isMoE`), the dense MLP otherwise. -/
abbrev Qwen35Ffn (cfg : Config) (dtype : DType := .Float32) :=
  Select (Qwen35MLP (dtype := dtype) (device := device) cfg.hidden_size cfg.intermediate_size)
    (Qwen35SparseMoeBlock (dtype := dtype) (device := device) cfg)

@[match_pattern] abbrev Qwen35Ffn.dense {device : Device} {cfg : Config} {dtype : DType}
    (mlp : Qwen35MLP (dtype := dtype) (device := device) cfg.hidden_size cfg.intermediate_size) :
    Qwen35Ffn (device := device) cfg dtype false :=
  .ofFalse mlp

@[match_pattern] abbrev Qwen35Ffn.moe {device : Device} {cfg : Config} {dtype : DType}
    (moe : Qwen35SparseMoeBlock (dtype := dtype) (device := device) cfg) : Qwen35Ffn (device := device) cfg dtype true :=
  .ofTrue moe

def Qwen35Ffn.forward {batch seq : Nat}
    (cfg : Config)
    (ffn : Qwen35Ffn (device := device) cfg dtype cfg.isMoE)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  match hMoE : cfg.isMoE, ffn with
  | false, .dense mlp => mlp.forward x
  | true, .moe block => block.forward cfg hMoE x

/-- Full-attention token mixer for Qwen3.5 (Q-gate + Q/K RMSNorm + partial RoPE). -/
structure Qwen35Attention (cfg : Config) (dtype : DType := .Float32) where
  q_proj : Tensor { device := device, shape := #[cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size], dtype := dtype }
  k_proj : Tensor { device := device, shape := #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size], dtype := dtype }
  v_proj : Tensor { device := device, shape := #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size], dtype := dtype }
  o_proj : Tensor { device := device, shape := #[cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim], dtype := dtype }
  q_norm : Qwen35RMSNorm (device := device) cfg.head_dim
  k_norm : Qwen35RMSNorm (device := device) cfg.head_dim
  deriving TensorStruct

namespace Qwen35Attention

abbrev KVCache (cfg : Config) (batch cap len : Nat) (dtype : DType := .Float32) :=
  Tyr.KVCache (device := device) batch cfg.num_key_value_heads cfg.head_dim cap len dtype

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35Attention (dtype := dtype) (device := device) cfg) := do
  let q ← Module.initWeight (dtype := dtype) (device := device) #[cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size] cfg.hidden_size
  let k ← Module.initWeight (dtype := dtype) (device := device) #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size] cfg.hidden_size
  let v ← Module.initWeight (dtype := dtype) (device := device) #[cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size] cfg.hidden_size
  let o ← Module.initWeight (dtype := dtype) (device := device) #[cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim] (cfg.num_attention_heads * cfg.head_dim)
  pure {
    q_proj := q
    k_proj := k
    v_proj := v
    o_proj := o
    q_norm := (← Qwen35RMSNorm.initZeroCentered (device := device) cfg.head_dim cfg.rms_norm_eps)
    k_norm := (← Qwen35RMSNorm.initZeroCentered (device := device) cfg.head_dim cfg.rms_norm_eps)
  }

private def applyHeadNorm {batch seq n_heads head_dim : Nat}
    (norm : Qwen35RMSNorm (device := device) head_dim)
    (x : Tensor { device := device, shape := #[batch, seq, n_heads, head_dim], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, n_heads, head_dim], dtype := dtype } :=
  let flat : Tensor { device := device, shape := #[batch * seq * n_heads, head_dim], dtype := dtype } := Tensor.reshape x #[batch * seq * n_heads, head_dim]
  Tensor.reshape (norm.forward2d flat) #[batch, seq, n_heads, head_dim]

private def applyRotaryPartial {batch seq n_head head_dim half : Nat}
    (x : Tensor { device := device, shape := #[batch, seq, n_head, head_dim], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, half], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, half], dtype := .Float32 })
    (hrot : 2 * half ≤ head_dim)
    : Tensor { device := device, shape := #[batch, seq, n_head, head_dim], dtype := dtype } :=
  let xRot := Tensor.applyRotary (Tensor.slice x 3 0 (2 * half)) cos sin
  let xPass := Tensor.slice x 3 (2 * half) (head_dim - 2 * half)
  (Tensor.cat xRot xPass 3).reshape #[batch, seq, n_head, head_dim] (by simp [Nat.add_sub_cancel' hrot])

private def splitQProjAndGate {batch seq : Nat}
    (cfg : Config)
    (qgFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * cfg.head_dim * 2], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim], dtype := dtype }
      × Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * cfg.head_dim], dtype := dtype } :=
  let qg : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim * 2], dtype := dtype } :=
    Tensor.reshape qgFlat #[batch, seq, cfg.num_attention_heads, cfg.head_dim * 2]
  let q : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.slice qg 3 0 cfg.head_dim
  let gate : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.slice qg 3 cfg.head_dim cfg.head_dim
  let gateFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * cfg.head_dim], dtype := dtype } :=
    Tensor.reshape gate #[batch, seq, cfg.num_attention_heads * cfg.head_dim]
  (q, gateFlat)

def forward {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (is_causal : Bool := true)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let qg : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * cfg.head_dim * 2], dtype := dtype } := Tensor.linear3d x m.q_proj
  let qLen : Nat := cfg.num_attention_heads * cfg.head_dim
  let (q, gateFlat) := splitQProjAndGate cfg qg

  let kFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads * cfg.head_dim], dtype := dtype } := Tensor.linear3d x m.k_proj
  let vFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads * cfg.head_dim], dtype := dtype } := Tensor.linear3d x m.v_proj

  let k : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape kFlat #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]
  let v : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape vFlat #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]

  let q := applyHeadNorm m.q_norm q
  let k := applyHeadNorm m.k_norm k

  let q := applyRotaryPartial q cos sin cfg.rotaryDim_le
  let k := applyRotaryPartial k cos sin cfg.rotaryDim_le

  let qh : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, cfg.head_dim], dtype := dtype } := Tensor.splitHeads q
  let kh : Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim], dtype := dtype } := Tensor.splitHeads k
  let vh : Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim], dtype := dtype } := Tensor.splitHeads v

  let attn : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, cfg.head_dim], dtype := dtype } :=
    Tensor.attentionGQA qh kh vh is_causal true (_heads := .ofDvd cfg.kvHeadsDivide)

  let attn : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } := Tensor.joinHeads attn
  let attnFlat : Tensor { device := device, shape := #[batch, seq, qLen], dtype := dtype } := Tensor.reshape attn #[batch, seq, qLen]
  let gated : Tensor { device := device, shape := #[batch, seq, qLen], dtype := dtype } := Tensor.mul attnFlat (Tensor.sigmoid gateFlat)
  Tensor.linear3d gated m.o_proj

/-- The attention block on `n` positions after the `len` in `cache`, which the
block extends; `cos`/`sin` are the block's rotary rows. -/
def forwardCached {batch n cap len : Nat}
    (cfg : Config)
    (m : Qwen35Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (cache : KVCache (dtype := dtype) (device := device) cfg batch cap len)
    (fits : len + n ≤ cap) (pad : Option (Tyr.KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } × KVCache (dtype := dtype) (device := device) cfg batch cap (len + n) :=
  let qg : Tensor { device := device, shape := #[batch, n, cfg.num_attention_heads * cfg.head_dim * 2], dtype := dtype } := Tensor.linear3d x m.q_proj
  let qLen : Nat := cfg.num_attention_heads * cfg.head_dim
  let (q, gateFlat) := splitQProjAndGate cfg qg

  let kFlat : Tensor { device := device, shape := #[batch, n, cfg.num_key_value_heads * cfg.head_dim], dtype := dtype } := Tensor.linear3d x m.k_proj
  let vFlat : Tensor { device := device, shape := #[batch, n, cfg.num_key_value_heads * cfg.head_dim], dtype := dtype } := Tensor.linear3d x m.v_proj

  let k : Tensor { device := device, shape := #[batch, n, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape kFlat #[batch, n, cfg.num_key_value_heads, cfg.head_dim]
  let v : Tensor { device := device, shape := #[batch, n, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape vFlat #[batch, n, cfg.num_key_value_heads, cfg.head_dim]

  let q := applyHeadNorm m.q_norm q
  let k := applyHeadNorm m.k_norm k

  let q := applyRotaryPartial q cos sin cfg.rotaryDim_le
  let k := applyRotaryPartial k cos sin cfg.rotaryDim_le

  let (attn, cache) := cache.attend cfg.kvHeadsDivide
    (Tensor.splitHeads q : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, n, cfg.head_dim], dtype := dtype })
    (Tensor.splitHeads k) (Tensor.splitHeads v) fits pad

  let attn : Tensor { device := device, shape := #[batch, n, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } := Tensor.joinHeads attn
  let attnFlat : Tensor { device := device, shape := #[batch, n, qLen], dtype := dtype } := Tensor.reshape attn #[batch, n, qLen]
  let gated : Tensor { device := device, shape := #[batch, n, qLen], dtype := dtype } := Tensor.mul attnFlat (Tensor.sigmoid gateFlat)
  (Tensor.linear3d gated m.o_proj, cache)

def forwardMasked {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35Attention (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (attn_mask : Tensor { device := device, shape := #[batch, seq], dtype := .Int64 })
    (is_causal : Bool := true)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let qg : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads * cfg.head_dim * 2], dtype := dtype } := Tensor.linear3d x m.q_proj
  let qLen : Nat := cfg.num_attention_heads * cfg.head_dim
  let (q, gateFlat) := splitQProjAndGate cfg qg

  let kFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads * cfg.head_dim], dtype := dtype } := Tensor.linear3d x m.k_proj
  let vFlat : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads * cfg.head_dim], dtype := dtype } := Tensor.linear3d x m.v_proj

  let k : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape kFlat #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]
  let v : Tensor { device := device, shape := #[batch, seq, cfg.num_key_value_heads, cfg.head_dim], dtype := dtype } :=
    Tensor.reshape vFlat #[batch, seq, cfg.num_key_value_heads, cfg.head_dim]

  let q := applyHeadNorm m.q_norm q
  let k := applyHeadNorm m.k_norm k

  let q := applyRotaryPartial q cos sin cfg.rotaryDim_le
  let k := applyRotaryPartial k cos sin cfg.rotaryDim_le

  let qh : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, cfg.head_dim], dtype := dtype } := Tensor.splitHeads q
  let kh : Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim], dtype := dtype } := Tensor.splitHeads k
  let vh : Tensor { device := device, shape := #[batch, cfg.num_key_value_heads, seq, cfg.head_dim], dtype := dtype } := Tensor.splitHeads v

  let attn : Tensor { device := device, shape := #[batch, cfg.num_attention_heads, seq, cfg.head_dim], dtype := dtype } :=
    Tensor.attentionGQAMask qh kh vh attn_mask is_causal true (_heads := .ofDvd cfg.kvHeadsDivide)

  let attn : Tensor { device := device, shape := #[batch, seq, cfg.num_attention_heads, cfg.head_dim], dtype := dtype } := Tensor.joinHeads attn
  let attnFlat : Tensor { device := device, shape := #[batch, seq, qLen], dtype := dtype } := Tensor.reshape attn #[batch, seq, qLen]
  let gated : Tensor { device := device, shape := #[batch, seq, qLen], dtype := dtype } := Tensor.mul attnFlat (Tensor.sigmoid gateFlat)
  Tensor.linear3d gated m.o_proj

end Qwen35Attention

/-- Linear token mixer for Qwen3.5 (`GatedDeltaNet`). -/
structure Qwen35GatedDeltaNet (cfg : Config) (dtype : DType := .Float32) where
  in_proj_qkv : Tensor { device := device, shape := #[Config.linearConvDim cfg, cfg.hidden_size], dtype := dtype }
  in_proj_z : Tensor { device := device, shape := #[Config.linearValueDim cfg, cfg.hidden_size], dtype := dtype }
  in_proj_b : Tensor { device := device, shape := #[cfg.linear_num_value_heads, cfg.hidden_size], dtype := dtype }
  in_proj_a : Tensor { device := device, shape := #[cfg.linear_num_value_heads, cfg.hidden_size], dtype := dtype }

  conv1d_weight : Tensor { device := device, shape := #[Config.linearConvDim cfg, 1, cfg.linear_conv_kernel_dim], dtype := dtype }
  conv1d_bias : Tensor { device := device, shape := #[Config.linearConvDim cfg], dtype := dtype }

  dt_bias : Tensor { device := device, shape := #[cfg.linear_num_value_heads], dtype := .Float32 }
  a_log : Tensor { device := device, shape := #[cfg.linear_num_value_heads], dtype := .Float32 }

  norm : Qwen35RMSNormGated (device := device) cfg.linear_value_head_dim
  out_proj : Tensor { device := device, shape := #[cfg.hidden_size, Config.linearValueDim cfg], dtype := dtype }
  deriving TensorStruct

/-- What a linear layer carries from one block to the next: the last
`linear_conv_kernel_dim` convolution inputs and the delta-rule state. -/
structure LinearState (cfg : Config) (batch : Nat) (dtype : DType := .Float32) where
  conv : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, cfg.linear_conv_kernel_dim], dtype := dtype }
  recurrent : Tensor { device := device, shape := #[batch, cfg.linear_num_value_heads, cfg.linear_key_head_dim, cfg.linear_value_head_dim], dtype := .Float32 }

namespace Qwen35GatedDeltaNet

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35GatedDeltaNet (dtype := dtype) (device := device) cfg) := do
  let inQKV ← Module.initWeight (dtype := dtype) (device := device) #[Config.linearConvDim cfg, cfg.hidden_size] cfg.hidden_size
  let inZ ← Module.initWeight (dtype := dtype) (device := device) #[Config.linearValueDim cfg, cfg.hidden_size] cfg.hidden_size
  let inB ← Module.initWeight (dtype := dtype) (device := device) #[cfg.linear_num_value_heads, cfg.hidden_size] cfg.hidden_size
  let inA ← Module.initWeight (dtype := dtype) (device := device) #[cfg.linear_num_value_heads, cfg.hidden_size] cfg.hidden_size

  let convW ← Module.initWeight (dtype := dtype) (device := device) #[Config.linearConvDim cfg, 1, cfg.linear_conv_kernel_dim] cfg.linear_conv_kernel_dim
  let convB ← Module.initBias (dtype := dtype) (device := device) #[Config.linearConvDim cfg]

  let dtBias ← Tensor.parameter (Tensor.ones #[cfg.linear_num_value_heads] (device := device))

  let aRand ← Tensor.rand (device := device) #[cfg.linear_num_value_heads]
  let aScaled : Tensor { device := device, shape := #[cfg.linear_num_value_heads], dtype := .Float32 } := Tensor.addScalar (Tensor.mulScalar aRand 16.0) 1e-6
  let aLog ← Tensor.parameter (Tensor.log aScaled)

  let outProj ← Module.initWeight (dtype := dtype) (device := device) #[cfg.hidden_size, Config.linearValueDim cfg] (Config.linearValueDim cfg)
  pure {
    in_proj_qkv := inQKV
    in_proj_z := inZ
    in_proj_b := inB
    in_proj_a := inA
    conv1d_weight := convW
    conv1d_bias := convB
    dt_bias := dtBias
    a_log := aLog
    norm := (← Qwen35RMSNormGated.init (device := device) cfg.linear_value_head_dim cfg.rms_norm_eps)
    out_proj := outProj
  }

private def repeatHeads {batch seq n_head head_dim rep : Nat}
    (x : Tensor { device := device, shape := #[batch, seq, n_head, head_dim], dtype := dtype })
    : Tensor { device := device, shape := #[batch, seq, n_head * rep, head_dim], dtype := dtype } :=
  if h : rep = 1 then
    Tensor.reshape x #[batch, seq, n_head * rep, head_dim] (by simp [h])
  else
    let x5 : Tensor { device := device, shape := #[batch, seq, n_head, 1, head_dim], dtype := dtype } := x.reshape #[batch, seq, n_head, 1, head_dim]
    let x5 : Tensor { device := device, shape := #[batch, seq, n_head, rep, head_dim], dtype := dtype } := Tensor.broadcastTo x5 #[batch, seq, n_head, rep, head_dim]
    Tensor.reshape x5 #[batch, seq, n_head * rep, head_dim]

/-- Causal depthwise conv over the sequence: pad by `K - 1` on both sides and
    keep the first `seq` outputs. Only an empty sequence with a one-tap kernel has
    no valid convolution; its output is empty. -/
private def causalDepthwiseConv {batch seq : Nat} (cfg : Config)
    (x : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype })
    (weight : Tensor { device := device, shape := #[Config.linearConvDim cfg, 1, cfg.linear_conv_kernel_dim], dtype := dtype })
    (bias : Tensor { device := device, shape := #[Config.linearConvDim cfg], dtype := dtype })
    : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype } :=
  have hK := cfg.convKernelPos
  if hv : Tensor.ConvValid seq cfg.linear_conv_kernel_dim 1 (cfg.linear_conv_kernel_dim - 1) 1 then
    let raw := Tensor.conv1dGroups x weight bias 1 (cfg.linear_conv_kernel_dim - 1) 1
      (Config.linearConvDim cfg) hv
      ⟨Qwen35Config.linearConvDim_pos cfg, (Nat.one_mul _).symm, Nat.dvd_refl _⟩
    Tensor.slice raw 2 0 seq (_bounds := by simp [Shape.convLength]; omega)
  else
    have hSeq : seq = 0 := by unfold Tensor.ConvValid at hv; omega
    hSeq ▸ (Tensor.zerosFor _ :
      Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, 0], dtype := dtype })

/-- The linear mixer on `seq` positions after those `state` summarizes, or from
the start without a state; returns the state after them. -/
def forward {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35GatedDeltaNet (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (attentionMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    (state : Option (LinearState (dtype := dtype) (device := device) cfg batch) := none)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype }
      × LinearState (dtype := dtype) (device := device) cfg batch :=
  let hidden := applyMaskToPaddingStates hidden attentionMask
  let device := hidden.device

  let mixedQKV : Tensor { device := device, shape := #[batch, seq, Config.linearConvDim cfg], dtype := dtype } := Tensor.linear3d hidden m.in_proj_qkv
  let mixedQKVc : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype } := mixedQKV.transpose 1 2

  let zFlat : Tensor { device := device, shape := #[batch, seq, Config.linearValueDim cfg], dtype := dtype } := Tensor.linear3d hidden m.in_proj_z
  let z : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads, cfg.linear_value_head_dim], dtype := dtype } :=
    Tensor.reshape zFlat #[batch, seq, cfg.linear_num_value_heads, cfg.linear_value_head_dim]

  let b : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads], dtype := dtype } := Tensor.linear3d hidden m.in_proj_b
  let a : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads], dtype := dtype } := Tensor.linear3d hidden m.in_proj_a

  let fullConv : Unit →
      Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype }
        × Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, cfg.linear_conv_kernel_dim], dtype := dtype } := fun _ =>
    let convIn : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype } :=
      Tensor.castLike m.conv1d_weight mixedQKVc
    let y : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype } :=
      causalDepthwiseConv cfg convIn m.conv1d_weight m.conv1d_bias
    let nextState :=
      if hge : seq >= cfg.linear_conv_kernel_dim then
        Tensor.slice mixedQKVc 2 (seq - cfg.linear_conv_kernel_dim) cfg.linear_conv_kernel_dim
      else
        let padLen : Nat := cfg.linear_conv_kernel_dim - seq
        let z0 : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, padLen], dtype := dtype } := Tensor.zerosFor _
        (Tensor.cat z0 mixedQKVc 2).reshape #[batch, Config.linearConvDim cfg, cfg.linear_conv_kernel_dim]
          (by simp [padLen, Nat.sub_add_cancel (Nat.le_of_lt (Nat.lt_of_not_ge hge))])
    (Tensor.silu y, nextState)

  let (convOut, nextConvState) :
      Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype }
        × Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, cfg.linear_conv_kernel_dim], dtype := dtype } :=
    match state with
    | none => fullConv ()
    | some st =>
      let kernel := cfg.linear_conv_kernel_dim
      let catIn : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, kernel + seq], dtype := dtype } :=
        (Tensor.cat st.conv mixedQKVc 2).reshape #[batch, Config.linearConvDim cfg, kernel + seq]
      let convIn : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, kernel + seq], dtype := dtype } :=
        Tensor.castLike m.conv1d_weight catIn
      let stNext : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, kernel], dtype := dtype } :=
        Tensor.slice catIn 2 seq kernel
      have hK := cfg.convKernelPos
      have hExtent : Shape.convLength (kernel + seq) kernel 1 0 1 = seq + 1 := by
        simp [Shape.convLength]; omega
      -- Window `j` of the `kernel` state slots and the block ends at slot
      -- `j + kernel - 1`: the block's position `i` is window `i + 1`.
      let raw : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq + 1], dtype := dtype } :=
        (Tensor.conv1dGroups convIn m.conv1d_weight m.conv1d_bias 1 0 1 (Config.linearConvDim cfg)
          ⟨by decide, by decide, hK, by omega⟩
          ⟨Qwen35Config.linearConvDim_pos cfg, (Nat.one_mul _).symm, Nat.dvd_refl _⟩).reshape
          #[batch, Config.linearConvDim cfg, seq + 1] (by rw [hExtent])
      let y : Tensor { device := device, shape := #[batch, Config.linearConvDim cfg, seq], dtype := dtype } := Tensor.slice raw 2 1 seq
      (Tensor.silu y, stNext)

  let mixed : Tensor { device := device, shape := #[batch, seq, Config.linearConvDim cfg], dtype := dtype } := convOut.transpose 1 2

  let keyDim : Nat := Config.linearKeyDim cfg
  let valDim : Nat := Config.linearValueDim cfg

  let qRaw : Tensor { device := device, shape := #[batch, seq, keyDim], dtype := dtype } := Tensor.slice mixed 2 0 keyDim (_bounds := by simp [keyDim]; omega)
  let kRaw : Tensor { device := device, shape := #[batch, seq, keyDim], dtype := dtype } := Tensor.slice mixed 2 keyDim keyDim (_bounds := by simp [keyDim]; omega)
  let vRaw : Tensor { device := device, shape := #[batch, seq, valDim], dtype := dtype } := Tensor.slice mixed 2 (keyDim * 2) valDim (_bounds := by simp [keyDim, valDim])

  let q0 : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_key_heads, cfg.linear_key_head_dim], dtype := dtype } :=
    Tensor.reshape qRaw #[batch, seq, cfg.linear_num_key_heads, cfg.linear_key_head_dim]
  let k0 : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_key_heads, cfg.linear_key_head_dim], dtype := dtype } :=
    Tensor.reshape kRaw #[batch, seq, cfg.linear_num_key_heads, cfg.linear_key_head_dim]
  let v : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads, cfg.linear_value_head_dim], dtype := dtype } :=
    Tensor.reshape vRaw #[batch, seq, cfg.linear_num_value_heads, cfg.linear_value_head_dim]

  let beta : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads], dtype := dtype } := Tensor.sigmoid b

  let dt : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads], dtype := .Float32 } :=
    Tensor.broadcastTo (Tensor.reshape m.dt_bias #[1, 1, cfg.linear_num_value_heads]) #[batch, seq, cfg.linear_num_value_heads]
  let aExp : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads], dtype := .Float32 } :=
    Tensor.broadcastTo (Tensor.reshape (Tensor.exp m.a_log) #[1, 1, cfg.linear_num_value_heads]) #[batch, seq, cfg.linear_num_value_heads]
  let gPos : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads], dtype := .Float32 } := Tensor.softplus (Tensor.add (Tensor.toFloat32 a) dt)
  let g : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads], dtype := .Float32 } := Tensor.mulScalar (Tensor.mul gPos aExp) (-1.0)

  let rep := Config.linearKVRepeat cfg
  let q : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads, cfg.linear_key_head_dim], dtype := dtype } :=
    (repeatHeads (rep := rep) q0).reshape #[batch, seq, cfg.linear_num_value_heads, cfg.linear_key_head_dim]
      (by simp [rep, Config.linear_key_heads_mul_repeat])
  let k : Tensor { device := device, shape := #[batch, seq, cfg.linear_num_value_heads, cfg.linear_key_head_dim], dtype := dtype } :=
    (repeatHeads (rep := rep) k0).reshape #[batch, seq, cfg.linear_num_value_heads, cfg.linear_key_head_dim]
      (by simp [rep, Config.linear_key_heads_mul_repeat])

  let (core, finalState) :=
    match state with
    | some st => Tensor.recurrentGatedDeltaRule q k v g beta st.recurrent
    | none => Tensor.chunkGatedDeltaRule q k v g beta

  let core2d : Tensor { device := device, shape := #[batch * seq * cfg.linear_num_value_heads, cfg.linear_value_head_dim], dtype := dtype } :=
    Tensor.reshape core #[batch * seq * cfg.linear_num_value_heads, cfg.linear_value_head_dim]
  let z2d : Tensor { device := device, shape := #[batch * seq * cfg.linear_num_value_heads, cfg.linear_value_head_dim], dtype := dtype } :=
    Tensor.reshape z #[batch * seq * cfg.linear_num_value_heads, cfg.linear_value_head_dim]
  let core2d := m.norm.forward2d core2d z2d
  let core3d : Tensor { device := device, shape := #[batch, seq, valDim], dtype := dtype } := Tensor.reshape core2d #[batch, seq, valDim]

  let out : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := Tensor.linear3d core3d m.out_proj
  (out, { conv := nextConvState, recurrent := finalState })

end Qwen35GatedDeltaNet

/-- A layer's state between blocks: a linear layer's `LinearState`, a
full-attention layer's keys and values after `len` positions. -/
abbrev LayerState (cfg : Config) (batch cap len : Nat) (dtype : DType) (full : Bool) :=
  Select (LinearState (dtype := dtype) (device := device) cfg batch)
    (Qwen35Attention.KVCache (dtype := dtype) (device := device) cfg batch cap len) full

/-- Every layer's state after `len` positions, keys and values of capacity `cap`. -/
abbrev HybridCache (cfg : Config) (batch cap len : Nat) (dtype : DType := .Float32) :=
  IndexedList (fun i => LayerState (device := device) cfg batch cap len dtype (cfg.isFullAttentionLayer i))
    0 cfg.num_hidden_layers

/-- A layer's token mixer: full attention on full-attention layers
    (`Config.isFullAttentionLayer`), gated delta-net linear attention otherwise. -/
abbrev Qwen35Mixer (cfg : Config) (dtype : DType := .Float32) :=
  Select (Qwen35GatedDeltaNet (dtype := dtype) (device := device) cfg)
    (Qwen35Attention (dtype := dtype) (device := device) cfg)

@[match_pattern] abbrev Qwen35Mixer.linear {device : Device} {cfg : Config} {dtype : DType}
    (l : Qwen35GatedDeltaNet (dtype := dtype) (device := device) cfg) : Qwen35Mixer (device := device) cfg dtype false :=
  .ofFalse l

@[match_pattern] abbrev Qwen35Mixer.full {device : Device} {cfg : Config} {dtype : DType}
    (a : Qwen35Attention (dtype := dtype) (device := device) cfg) : Qwen35Mixer (device := device) cfg dtype true :=
  .ofTrue a

/-- Qwen3.5 decoder layer `layerIdx` (token mixer + dense/MoE FFN). The
    configuration selects its mixer and FFN variants. -/
structure Qwen35Layer (cfg : Config) (dtype : DType := .Float32) (layerIdx : Nat) where
  input_layernorm : Qwen35RMSNorm (device := device) cfg.hidden_size
  mixer : Qwen35Mixer (device := device) cfg dtype (cfg.isFullAttentionLayer layerIdx)
  post_attention_layernorm : Qwen35RMSNorm (device := device) cfg.hidden_size
  ffn : Qwen35Ffn (device := device) cfg dtype cfg.isMoE
  deriving TensorStruct

namespace Qwen35Layer

def init (cfg : Config) (layerIdx : Nat) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35Layer (device := device) cfg dtype layerIdx) := do
  let inputNorm ← Qwen35RMSNorm.initZeroCentered (device := device) cfg.hidden_size cfg.rms_norm_eps
  let postNorm ← Qwen35RMSNorm.initZeroCentered (device := device) cfg.hidden_size cfg.rms_norm_eps

  let mixer ← Select.build (cfg.isFullAttentionLayer layerIdx)
    (Qwen35GatedDeltaNet.init (dtype := dtype) (device := device) cfg)
    (Qwen35Attention.init (dtype := dtype) (device := device) cfg)

  let ffn ← Select.build cfg.isMoE
    (Qwen35MLP.init (dtype := dtype) (device := device) cfg.hidden_size cfg.intermediate_size)
    (Qwen35SparseMoeBlock.init (dtype := dtype) (device := device) cfg)

  pure {
    input_layernorm := inputNorm
    mixer := mixer
    post_attention_layernorm := postNorm
    ffn := ffn
  }

def forward {batch seq layerIdx : Nat}
    (cfg : Config)
    (layer : Qwen35Layer (device := device) cfg dtype layerIdx)
    (x : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[seq, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[seq, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (attnMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let residual1 := x
  let h1 := layer.input_layernorm.forward3d x
  let mixed :=
    match cfg.isFullAttentionLayer layerIdx, layer.mixer, attnMask with
    | true, .full a, some m => a.forwardMasked cfg h1 cos sin m true
    | true, .full a, none => a.forward cfg h1 cos sin true
    | false, .linear l, _ => (l.forward cfg h1 attnMask).1
  let h2 := Tensor.add residual1 mixed

  let residual2 := h2
  let h3 := layer.post_attention_layernorm.forward3d h2
  let ffn := layer.ffn.forward cfg h3
  Tensor.add residual2 ffn

/-- The layer on a block of `n` positions after the `len` in `state`, which the
block extends; `cos`/`sin` are the block's rotary rows. -/
def forwardCached {batch n cap len layerIdx : Nat}
    (cfg : Config)
    (layer : Qwen35Layer (device := device) cfg dtype layerIdx)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (cos : Tensor { device := device, shape := #[n, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (sin : Tensor { device := device, shape := #[n, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (state : LayerState (device := device) cfg batch cap len dtype (cfg.isFullAttentionLayer layerIdx))
    (fits : len + n ≤ cap) (pad : Option (Tyr.KVCache.Padding batch) := none)
    (tokens : Option (Tensor { device := device, shape := #[batch, n], dtype := .Int64 }) := none)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      LayerState (device := device) cfg batch cap (len + n) dtype (cfg.isFullAttentionLayer layerIdx) :=
  let h1 := layer.input_layernorm.forward3d x
  let (mixed, state) : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } ×
      LayerState (device := device) cfg batch cap (len + n) dtype (cfg.isFullAttentionLayer layerIdx) :=
    match cfg.isFullAttentionLayer layerIdx, layer.mixer, state with
    | true, .full a, .ofTrue kv =>
      let (out, kv) := a.forwardCached cfg h1 cos sin kv fits pad
      (out, .ofTrue kv)
    | false, .linear l, .ofFalse st =>
      let (out, st) := l.forward cfg h1 tokens (if len = 0 then none else some st)
      (out, .ofFalse st)
  let h2 := Tensor.add x mixed
  let h3 := layer.post_attention_layernorm.forward3d h2
  (Tensor.add h2 (layer.ffn.forward cfg h3), state)

end Qwen35Layer

/-- Text-only Qwen3.5 base model. -/
structure Qwen35Model (cfg : Config) (dtype : DType := .Float32) where
  embed_tokens : Tensor { device := device, shape := #[cfg.vocab_size, cfg.hidden_size], dtype := dtype }
  layers : IndexedList (Qwen35Layer (device := device) cfg dtype) 0 cfg.num_hidden_layers
  norm : Qwen35RMSNorm (device := device) cfg.hidden_size
  deriving TensorStruct

namespace Qwen35Model

def init (cfg : Config) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35Model (dtype := dtype) (device := device) cfg) := do
  let embRaw ← Tensor.randn (device := device) #[cfg.vocab_size, cfg.hidden_size]
  let embedTokens ← Tensor.parameter ((Tensor.mulScalar embRaw 0.02).castDType dtype)

  let layers ← IndexedList.ofFnM (fun i => Qwen35Layer.init (dtype := dtype) (device := device) cfg i) 0 cfg.num_hidden_layers

  let norm ← Qwen35RMSNorm.initZeroCentered (device := device) cfg.hidden_size cfg.rms_norm_eps
  pure { embed_tokens := embedTokens, layers := layers, norm := norm }

/-- Empty layer states, the keys and values of capacity `cap`, each layer's with
its own storage. -/
def allocCacheIO (cfg : Config) (batch cap : Nat) (cacheDevice : Device)
    [DType.ConstantSupported dtype cacheDevice] (h : 0 < cap) :
    IO (HybridCache (dtype := dtype) (device := cacheDevice) cfg batch cap 0) :=
  IndexedList.ofFnM (fun i => Select.build (cfg.isFullAttentionLayer i)
    (pure { conv := Tensor.zerosFor _, recurrent := Tensor.zerosFor _ })
    (KVCache.allocIO batch cfg.num_key_value_heads cfg.head_dim cap cacheDevice dtype h))
    0 cfg.num_hidden_layers

def forward {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35Model (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (attnMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  let x0 : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } := Tensor.embedding inputIds m.embed_tokens
  let (cos, sin) := Tensor.rotaryFreqs seq (Config.rotaryHalfDim cfg) cfg.rope_theta x0.device
  let h :=
    m.layers.foldl
      (fun h _ layer => layer.forward cfg h cos sin attnMask)
      x0
  m.norm.forward3d h

/-- The final normalized hidden states of a block of `n` positions after the
`len` in `caches`, which the block extends; `cosAll`/`sinAll` are the rotary
rows of every position up to the capacity. -/
def forwardCached {batch n cap len : Nat}
    (cfg : Config)
    (m : Qwen35Model (dtype := dtype) (device := device) cfg)
    (x : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
    (cosAll sinAll : Tensor { device := device, shape := #[cap, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (caches : HybridCache (dtype := dtype) (device := device) cfg batch cap len)
    (fits : len + n ≤ cap) (pad : Option (Tyr.KVCache.Padding batch) := none)
    : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype } × HybridCache (dtype := dtype) (device := device) cfg batch cap (len + n) :=
  let cos : Tensor { device := device, shape := #[n, Config.rotaryHalfDim cfg], dtype := .Float32 } := Tensor.slice cosAll 0 len n
  let sin : Tensor { device := device, shape := #[n, Config.rotaryHalfDim cfg], dtype := .Float32 } := Tensor.slice sinAll 0 len n
  -- Positions after the first block hold tokens in every row.
  let tokens := if len = 0 then pad.map (·.tokens n device) else none
  let step (i : Nat) (layer : Qwen35Layer (device := device) cfg dtype i)
      (state : LayerState (device := device) cfg batch cap len dtype (cfg.isFullAttentionLayer i)) :
      StateM (Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype })
        (LayerState (device := device) cfg batch cap (len + n) dtype (cfg.isFullAttentionLayer i)) := do
    let (h, state) := layer.forwardCached cfg (← get) cos sin state fits pad tokens
    set h
    pure state
  let (caches, h) := (m.layers.zipWithM step caches).run x
  (m.norm.forward3d h, caches)

end Qwen35Model

/-- Full standalone Qwen3.5 causal language model (dense or MoE depending on config). -/
structure Qwen35ForCausalLM (cfg : Config) (dtype : DType := .Float32) where
  model : Qwen35Model (dtype := dtype) (device := device) cfg
  lmHead : Tensor { device := device, shape := #[cfg.vocab_size, cfg.hidden_size], dtype := dtype }
  tieWordEmbeddings : Bool := true
  deriving TensorStruct

namespace Qwen35ForCausalLM

def init (cfg : Config) (tieWordEmbeddings : Bool := true) (device : Device := .CPU) (dtype : DType := .Float32) : IO (Qwen35ForCausalLM (dtype := dtype) (device := device) cfg) := do
  let model ← Qwen35Model.init (dtype := dtype) (device := device) cfg
  let lmHead ←
    if tieWordEmbeddings then
      pure model.embed_tokens
    else
      Module.initWeight (dtype := dtype) (device := device) #[cfg.vocab_size, cfg.hidden_size] cfg.hidden_size
  pure { model := model, lmHead := lmHead, tieWordEmbeddings := tieWordEmbeddings }

def embedTokens {batch seq : Nat}
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype } :=
  Tensor.embedding inputIds m.model.embed_tokens

abbrev RotaryTables (cfg : Config) (rows : Nat) :=
  Tensor { device := device, shape := #[rows, Config.rotaryHalfDim cfg], dtype := .Float32 } ×
    Tensor { device := device, shape := #[rows, Config.rotaryHalfDim cfg], dtype := .Float32 }

/-- `rotary` replaces the tables of positions `0 .. seq - 1`. -/
def forwardEmbeds {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (attnMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    (rotary : Option (RotaryTables (device := device) cfg seq) := none)
    : Tensor { device := device, shape := #[batch, seq, cfg.vocab_size], dtype := dtype } :=
  let (cos, sin) := rotary.getD (Tensor.rotaryFreqs seq (Config.rotaryHalfDim cfg) cfg.rope_theta inputsEmbeds.device)
  let hidden := m.model.layers.foldl (fun h _ layer => layer.forward cfg h cos sin attnMask) inputsEmbeds
  let hidden := m.model.norm.forward3d hidden
  Tensor.linear3d hidden m.lmHead

def forward {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (attnMask : Option (Tensor { device := device, shape := #[batch, seq], dtype := .Int64 }) := none)
    : Tensor { device := device, shape := #[batch, seq, cfg.vocab_size], dtype := dtype } :=
  let embeds := m.embedTokens inputIds
  m.forwardEmbeds cfg embeds attnMask

/-- The logits at the last of a block's `n` positions. -/
private def lastLogits {batch n : Nat}
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (hidden : Tensor { device := device, shape := #[batch, n, cfg.hidden_size], dtype := dtype }) (hn : 0 < n)
    : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype } :=
  let last : Tensor { device := device, shape := #[batch, 1, cfg.hidden_size], dtype := dtype } := Tensor.slice hidden 1 (n - 1) 1
  Tensor.reshape (Tensor.linear3d last m.lmHead) #[batch, cfg.vocab_size]

/-- The prompt as one block into fresh caches; the logits after its last position. -/
private def prefill {batch seq maxLen : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (cosAll sinAll : Tensor { device := device, shape := #[maxLen, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (caches : HybridCache (dtype := dtype) (device := device) cfg batch maxLen 0)
    (fits : seq ≤ maxLen) (hseq : 0 < seq) (pad : Option (Tyr.KVCache.Padding batch))
    : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype } × HybridCache (dtype := dtype) (device := device) cfg batch maxLen seq :=
  let (hidden, caches) := m.model.forwardCached cfg inputsEmbeds cosAll sinAll caches (by omega) pad
  (lastLogits m hidden hseq, Nat.zero_add seq ▸ caches)

/-- The logits after one more token, whose state extends `caches`. -/
private def decodeStep {batch maxLen len : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (cosAll sinAll : Tensor { device := device, shape := #[maxLen, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (tokenEmbed : Tensor { device := device, shape := #[batch, 1, cfg.hidden_size], dtype := dtype })
    (caches : HybridCache (dtype := dtype) (device := device) cfg batch maxLen len) (fits : len < maxLen)
    (pad : Option (Tyr.KVCache.Padding batch))
    : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype } × HybridCache (dtype := dtype) (device := device) cfg batch maxLen (len + 1) :=
  let (hidden, caches) := m.model.forwardCached cfg tokenEmbed cosAll sinAll caches fits pad
  (Tensor.reshape (Tensor.linear3d hidden m.lmHead) #[batch, cfg.vocab_size], caches)

private def decodeLoopCached {batch maxLen : Nat}    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (cosAll : Tensor { device := device, shape := #[maxLen, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (sinAll : Tensor { device := device, shape := #[maxLen, Config.rotaryHalfDim cfg], dtype := .Float32 })
    (strategy : SamplingStrategy)
    (eosTokenIds : Array (Fin cfg.vocab_size))
    (pad : Option (Tyr.KVCache.Padding batch))
    (finished : Tensor { device := device, shape := #[batch], dtype := .Bool })
    (remaining : Nat)
    {curSeq : Nat}
    (cache : HybridCache (dtype := dtype) (device := device) cfg batch maxLen curSeq)
    (lastLogits : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype })
    (onStep : Option (StreamCallback (device := device) batch cfg.vocab_size))
    (generatedSoFar : Nat)
    (curIds : Indices #[batch, curSeq] cfg.vocab_size device)
    (hfit : curSeq + remaining ≤ maxLen)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let ⟨hr⟩ ← if h : remaining ≠ 0 then pure (PLift.up h) else
    return ⟨curSeq, curIds⟩

  let nextTokRaw ← sampleFromLogits lastLogits.toFloat32 strategy
  let finished' : Tensor { device := device, shape := #[batch], dtype := .Bool } :=
    if eosTokenIds.isEmpty then
      finished
    else
      Tensor.logicalOr finished (tokenInSet nextTokRaw eosTokenIds)
  let nextTok : Indices #[batch] cfg.vocab_size device :=
    match eosTokenIds[0]? with
    | none => nextTokRaw
    | some eos => applyFinishedEos nextTokRaw finished eos

  match onStep with
  | some cb => cb generatedSoFar nextTok
  | none => pure ()

  let nextCol : Indices #[batch, 1] cfg.vocab_size device := nextTok.reshape #[batch, 1]
  let appended : Indices #[batch, curSeq + 1] cfg.vocab_size device := Indices.cat curIds nextCol 1

  let stop :=
    if eosTokenIds.isEmpty then
      false
    else
      !(Tensor.any (Tensor.logicalNot finished'))
  if hStop : stop || remaining = 1 then
    return ⟨curSeq + 1, appended⟩
  else
    have hMore : 1 < remaining := by
      have h1 : remaining ≠ 1 := fun h => hStop (by simp [h])
      omega
    let (nextLogits, cache) := decodeStep cfg m cosAll sinAll (m.embedTokens nextCol) cache (by omega) pad
    decodeLoopCached cfg m cosAll sinAll strategy eosTokenIds pad finished' (remaining - 1) cache nextLogits onStep (generatedSoFar + 1) appended (by omega)
termination_by remaining

private def decodeLoopUncached {batch : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (strategy : SamplingStrategy)
    (eosTokenIds : Array (Fin cfg.vocab_size))
    (finished : Tensor { device := device, shape := #[batch], dtype := .Bool })
    (remaining : Nat)
    {curSeq : Nat}
    (curIds : Indices #[batch, curSeq] cfg.vocab_size device)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let ⟨_hr⟩ ← if h : remaining ≠ 0 then pure (PLift.up h) else
    return ⟨curSeq, curIds⟩
  let ⟨hSeq⟩ ← if h : 0 < curSeq then pure (PLift.up h) else
    throw <| IO.userError "generate requires non-empty prompt sequence"

  let logits := m.forward cfg curIds none
  let lastPos := curSeq - 1
  let last3 : Tensor { device := device, shape := #[batch, 1, cfg.vocab_size], dtype := dtype } := Tensor.slice logits 1 lastPos 1
  let last2 : Tensor { device := device, shape := #[batch, cfg.vocab_size], dtype := dtype } := Tensor.reshape last3 #[batch, cfg.vocab_size]

  let nextTokRaw ← sampleFromLogits last2.toFloat32 strategy
  let finished' : Tensor { device := device, shape := #[batch], dtype := .Bool } :=
    if eosTokenIds.isEmpty then
      finished
    else
      Tensor.logicalOr finished (tokenInSet nextTokRaw eosTokenIds)
  let nextTok : Indices #[batch] cfg.vocab_size device :=
    match eosTokenIds[0]? with
    | none => nextTokRaw
    | some eos => applyFinishedEos nextTokRaw finished eos

  let nextCol : Indices #[batch, 1] cfg.vocab_size device := nextTok.reshape #[batch, 1]
  let appended : Indices #[batch, curSeq + 1] cfg.vocab_size device := Indices.cat curIds nextCol 1

  let stop :=
    if eosTokenIds.isEmpty then
      false
    else
      !(Tensor.any (Tensor.logicalNot finished'))
  if stop then
    return ⟨curSeq + 1, appended⟩
  else
    decodeLoopUncached cfg m strategy eosTokenIds finished' (remaining - 1) appended
termination_by remaining

/-- Exact generation entry point using KV-caching. -/
private def generateFromEmbedsCore {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (onStep : Option (StreamCallback (device := device) batch cfg.vocab_size) := none)
    (rotary : Option (RotaryTables (device := device) cfg (seq + maxNewTokens)) := none)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let eosTokenIds ← IO.ofExcept (eosIndices? eosTokenIds cfg.vocab_size)
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "generate requires non-empty prompt sequence"
  if maxNewTokens == 0 then
    return ⟨seq, inputIds⟩

  let maxLen := seq + maxNewTokens
  let (cosAll, sinAll) := rotary.getD
    (Tensor.rotaryFreqs maxLen (Config.rotaryHalfDim cfg) cfg.rope_theta inputsEmbeds.device)
  let caches ← Qwen35Model.allocCacheIO cfg batch maxLen device (by omega)
  let (logits, caches) := prefill cfg m cosAll sinAll inputsEmbeds caches (Nat.le_add_right _ _) hSeq pad
  let finished0 : Tensor { device := device, shape := #[batch], dtype := .Bool } := Tensor.falseMask (n := batch) device
  let finalIds ← decodeLoopCached
    (maxLen := maxLen)
    cfg m cosAll sinAll strategy eosTokenIds pad finished0 maxNewTokens
    caches logits onStep 0 inputIds (Nat.le_refl _)

  pure finalIds


/-- Exact generation from explicit input embeddings.
    Useful for multimodal wrappers that inject vision features into token embeddings. -/
def generateFromEmbeds {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (rotary : Option (RotaryTables (device := device) cfg (seq + maxNewTokens)) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateFromEmbedsCore cfg m inputIds inputsEmbeds maxNewTokens strategy eosTokenIds none rotary

/-- Exact generation from explicit input embeddings with per-step token callback. -/
def generateFromEmbedsStream {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (onStep : StreamCallback (device := device) batch cfg.vocab_size)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (rotary : Option (RotaryTables (device := device) cfg (seq + maxNewTokens)) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generateFromEmbedsCore cfg m inputIds inputsEmbeds maxNewTokens strategy eosTokenIds (some onStep) rotary

/-- Exact generation entry point for token IDs. -/
def generate {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let inputsEmbeds := m.embedTokens inputIds
  generateFromEmbedsCore cfg m inputIds inputsEmbeds maxNewTokens strategy eosTokenIds none none pad

/-- Exact generation with per-step token callback (streaming). -/
def generateStream {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (onStep : StreamCallback (device := device) batch cfg.vocab_size)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let inputsEmbeds := m.embedTokens inputIds
  generateFromEmbedsCore cfg m inputIds inputsEmbeds maxNewTokens strategy eosTokenIds (some onStep)

/-- Reference generation path by full re-forward each decode step. -/
def generateUncached {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (maxNewTokens : Nat := 256)
    (strategy : SamplingStrategy := .greedy)
    (eosTokenIds : Array UInt32 := #[])
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) := do
  let eosTokenIds ← IO.ofExcept (eosIndices? eosTokenIds cfg.vocab_size)
  let finished0 : Tensor { device := device, shape := #[batch], dtype := .Bool } := Tensor.falseMask (n := batch) device
  decodeLoopUncached cfg m strategy eosTokenIds finished0 maxNewTokens inputIds

/-- Logits after `inputsEmbeds` and after each token of `forced` but the last:
the prompt is one block and those tokens another. Position `i` of the result
scores the choice of `forced[:, i]`. -/
def forcedLogitsFromEmbeds {batch seq steps : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (rotary : Option (RotaryTables (device := device) cfg (seq + steps)) := none)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogits requires at least one forced token"
  let maxLen := seq + steps
  let (cosAll, sinAll) := rotary.getD
    (Tensor.rotaryFreqs maxLen (Config.rotaryHalfDim cfg) cfg.rope_theta inputsEmbeds.device)
  let caches ← Qwen35Model.allocCacheIO cfg batch maxLen device (by omega)
  let (logits, caches) := prefill cfg m cosAll sinAll inputsEmbeds caches (by omega) hSeq pad
  let first : Tensor { device := device, shape := #[batch, 1, cfg.vocab_size], dtype := dtype } := logits.reshape #[batch, 1, cfg.vocab_size]
  if h1 : steps = 1 then
    return first.reshape #[batch, steps, cfg.vocab_size] (by simp [h1])
  let fed : Indices #[batch, steps - 1] cfg.vocab_size device := forced.slice 1 0 (steps - 1)
  let (hidden, _) := m.model.forwardCached cfg (m.embedTokens fed) cosAll sinAll caches (by omega) pad
  let rest := Tensor.linear3d hidden m.lmHead
  have hcount : 1 + (steps - 1) = steps := by omega
  return (Tensor.cat first rest 1).reshape #[batch, steps, cfg.vocab_size] (by simp [hcount])

/-- `forcedLogitsFromEmbeds` with the prompt as one block and each forced token
a decode step, the path `generate` takes. -/
def forcedLogitsByStepFromEmbeds {batch seq steps : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputsEmbeds : Tensor { device := device, shape := #[batch, seq, cfg.hidden_size], dtype := dtype })
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (rotary : Option (RotaryTables (device := device) cfg (seq + steps)) := none)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) := do
  let pad := pad.map (·.map (·.val))
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  let ⟨hSeq⟩ ← if h : 0 < seq then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires non-empty prompt sequence"
  let ⟨hSteps⟩ ← if h : 0 < steps then pure (PLift.up h) else
    throw <| IO.userError "forcedLogitsByStep requires at least one forced token"
  let maxLen := seq + steps
  let (cosAll, sinAll) := rotary.getD
    (Tensor.rotaryFreqs maxLen (Config.rotaryHalfDim cfg) cfg.rope_theta inputsEmbeds.device)
  let caches ← Qwen35Model.allocCacheIO cfg batch maxLen device (by omega)
  let (first, caches) := prefill cfg m cosAll sinAll inputsEmbeds caches (by omega) hSeq pad
  let step {len : Nat} (tok : Indices #[batch, 1] cfg.vocab_size device)
      (caches : HybridCache (dtype := dtype) (device := device) cfg batch maxLen len) (h : len < maxLen) :=
    decodeStep cfg m cosAll sinAll (m.embedTokens tok) caches h pad
  return Id.run (Inference.forcedByStep step forced hSteps caches first)

def forcedLogitsByStep {batch seq steps : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) :=
  m.forcedLogitsByStepFromEmbeds cfg (m.embedTokens inputIds) forced none pad

def forcedLogits {batch seq steps : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (forced : Indices #[batch, steps] cfg.vocab_size device)
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Tensor { device := device, shape := #[batch, steps, cfg.vocab_size], dtype := dtype }) :=
  m.forcedLogitsFromEmbeds cfg (m.embedTokens inputIds) forced none pad

/-- Convenience wrapper for greedy generation. -/
def generateGreedy {batch seq : Nat}
    (cfg : Config)
    (m : Qwen35ForCausalLM (dtype := dtype) (device := device) cfg)
    (inputIds : Indices #[batch, seq] cfg.vocab_size device)
    (maxNewTokens : Nat := 256)
    (eosTokenIds : Array UInt32 := #[])
    (pad : Option (Vector (Fin seq) batch) := none)
    : IO (Sigma (fun outSeq => Indices #[batch, outSeq] cfg.vocab_size device)) :=
  generate cfg m inputIds maxNewTokens .greedy eosTokenIds pad

end Qwen35ForCausalLM

end Tyr.Qwen35
