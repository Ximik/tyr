/-
  Examples/NanoChat/Optim.lean

  `GPT.setup_optimizer` and `MuonAdamW.step` of karpathy/nanochat: the
  transformer blocks' matrices take Muon steps, everything else AdamW steps
  with per-group hyperparameters.
-/
import Examples.NanoChat.GPT
import Tyr.Lib.Optim.DistAdam
import Tyr.Lib.Optim.NorMuon

namespace Examples.NanoChat.Optim

open Tyr Tyr.Optim Examples.NanoChat.GPT

variable {device : Device}

/-- The arguments of `setup_optimizer`. -/
structure Setup where
  unembeddingLr : Float := 0.004
  embeddingLr : Float := 0.2
  matrixLr : Float := 0.02
  scalarLr : Float := 0.5
  deriving Repr

/-- What the training loop sets each step: a multiplier of every group's
initial learning rate, and the Muon momentum and weight decay. -/
structure Schedule where
  lrMultiplier : Float := 1.0
  muonMomentum : Float := 0.95
  muonWeightDecay : Float

/-! ## Optimizer state, shaped like `GPT` -/

structure AttentionState (cfg : GPT.Config) (hasVe : Bool) where
  c_q : NorMuon.MatrixState cfg.modelDim cfg.modelDim device
  c_k : NorMuon.MatrixState cfg.kvDim cfg.modelDim device
  c_v : NorMuon.MatrixState cfg.kvDim cfg.modelDim device
  c_proj : NorMuon.MatrixState cfg.modelDim cfg.modelDim device
  ve_gate : Select Unit (NorMuon.MatrixState cfg.nKvHead 12 device) hasVe
  deriving TensorStruct

structure MLPState (cfg : GPT.Config) where
  c_fc : NorMuon.MatrixState (4 * cfg.modelDim) cfg.modelDim device
  c_proj : NorMuon.MatrixState cfg.modelDim (4 * cfg.modelDim) device
  deriving TensorStruct

structure BlockState (cfg : GPT.Config) (i : Nat) where
  attn : AttentionState (device := device) cfg (cfg.hasVe i)
  mlp : MLPState (device := device) cfg
  deriving TensorStruct

/-- AdamW state of a parameter of shape `s` and dtype `dtype`. -/
abbrev Adam (s : Shape) (dtype : DType) := DistAdam.ParamState ⟨s, dtype, device⟩

structure LayerState (cfg : GPT.Config) (dtype : DType) (i : Nat) where
  block : BlockState (device := device) cfg i
  value_embed : Select Unit (Adam (device := device) #[cfg.paddedVocab, cfg.kvDim] dtype) (cfg.hasVe i)
  deriving TensorStruct

structure State (cfg : GPT.Config) (dtype : DType) where
  wte : Adam (device := device) #[cfg.paddedVocab, cfg.modelDim] dtype
  layers : IndexedList (LayerState (device := device) cfg dtype) 0 cfg.nLayer
  lm_head : Adam (device := device) #[cfg.paddedVocab, cfg.modelDim] .Float32
  resid_lambdas : Adam (device := device) #[cfg.nLayer] .Float32
  x0_lambdas : Adam (device := device) #[cfg.nLayer] .Float32
  smear_gate : Adam (device := device) #[1, 24] .Float32
  smear_lambda : Adam (device := device) #[1] .Float32
  backout_lambda : Adam (device := device) #[1] .Float32
  deriving TensorStruct

private def selectMap {α β : Type} {b : Bool} (f : α → β) : Select Unit α b → Select Unit β b
  | .ofFalse () => .ofFalse ()
  | .ofTrue x => .ofTrue (f x)

def State.init {cfg : GPT.Config} {dtype : DType} (m : GPT (device := device) cfg dtype) :
    State (device := device) cfg dtype :=
  let block {i : Nat} (b : Block (device := device) cfg i) : BlockState (device := device) cfg i :=
    { attn := { c_q := .init b.attn.c_q, c_k := .init b.attn.c_k, c_v := .init b.attn.c_v,
                c_proj := .init b.attn.c_proj, ve_gate := selectMap NorMuon.MatrixState.init b.attn.ve_gate }
      mlp := { c_fc := .init b.mlp.c_fc, c_proj := .init b.mlp.c_proj } }
  { wte := DistAdam.initParamState m.wte
    layers := m.layers.map fun _ l =>
      { block := block l.block, value_embed := selectMap DistAdam.initParamState l.value_embed }
    lm_head := DistAdam.initParamState m.lm_head
    resid_lambdas := DistAdam.initParamState m.resid_lambdas
    x0_lambdas := DistAdam.initParamState m.x0_lambdas
    smear_gate := DistAdam.initParamState m.smear_gate
    smear_lambda := DistAdam.initParamState m.smear_lambda
    backout_lambda := DistAdam.initParamState m.backout_lambda }

/-- `s` with every AdamW step count `steps`. -/
def State.withAdamSteps {cfg : GPT.Config} {dtype : DType} (s : State (device := device) cfg dtype) (steps : Nat) :
    State (device := device) cfg dtype :=
  let set {σ : StaticSpec} (a : DistAdam.ParamState σ) : DistAdam.ParamState σ := { a with step := steps }
  { s with
    wte := set s.wte
    layers := s.layers.map fun _ l => { l with value_embed := selectMap set l.value_embed }
    lm_head := set s.lm_head, resid_lambdas := set s.resid_lambdas, x0_lambdas := set s.x0_lambdas
    smear_gate := set s.smear_gate, smear_lambda := set s.smear_lambda, backout_lambda := set s.backout_lambda }

/-! ## Groups -/

/-- The AdamW hyperparameters of each group at the schedule's step. -/
structure AdamGroups where
  lmHead : DistAdam.Config
  embedding : DistAdam.Config
  valueEmbeds : DistAdam.Config
  resid : DistAdam.Config
  x0 : DistAdam.Config
  smear : DistAdam.Config

def adamGroups (cfg : GPT.Config) (opt : Setup) (lrm : Float) : AdamGroups :=
  let dmodelScale := Float.pow (cfg.modelDim.toFloat / 768.0) (-0.5)
  let group (lr beta1 beta2 wd : Float) : DistAdam.Config :=
    { lr := lr * lrm, beta1, beta2, eps := 1e-10, weightDecay := wd }
  { lmHead := group (opt.unembeddingLr * dmodelScale) 0.8 0.96 0.01
    embedding := group (opt.embeddingLr * dmodelScale) 0.8 0.995 0.001
    valueEmbeds := group (opt.embeddingLr * dmodelScale * 0.5) 0.8 0.995 0.01
    resid := group (opt.scalarLr * 0.01) 0.8 0.95 0.05
    x0 := group opt.scalarLr 0.96 0.95 0.0
    smear := group 0.2 0.8 0.95 0.0 }

def muonGroup (opt : Setup) (s : Schedule) : NorMuon.Muon :=
  { lr := opt.matrixLr * s.lrMultiplier, momentum := s.muonMomentum, beta2 := 0.9,
    weightDecay := s.muonWeightDecay }

/-! ## Step -/

private def select3 {α σ : Type} {b : Bool} (f : α → α → σ → α × σ) :
    Select Unit α b → Select Unit α b → Select Unit σ b → Select Unit α b × Select Unit σ b
  | .ofFalse (), .ofFalse (), .ofFalse () => (.ofFalse (), .ofFalse ())
  | .ofTrue p, .ofTrue g, .ofTrue s => let (p, s) := f p g s; (.ofTrue p, .ofTrue s)

def Block.step {cfg : GPT.Config} {i : Nat} (h : NorMuon.Muon) (bfloat16 : Bool)
    (p g : Block (device := device) cfg i) (s : BlockState (device := device) cfg i) :
    Block (device := device) cfg i × BlockState (device := device) cfg i :=
  let muon {m n : Nat} := NorMuon.matrixStep (m := m) (n := n) (dev := device) h bfloat16
  let (c_q, sq) := muon p.attn.c_q g.attn.c_q s.attn.c_q
  let (c_k, sk) := muon p.attn.c_k g.attn.c_k s.attn.c_k
  let (c_v, sv) := muon p.attn.c_v g.attn.c_v s.attn.c_v
  let (a_proj, sap) := muon p.attn.c_proj g.attn.c_proj s.attn.c_proj
  let (ve_gate, sve) := select3 muon p.attn.ve_gate g.attn.ve_gate s.attn.ve_gate
  let (c_fc, sfc) := muon p.mlp.c_fc g.mlp.c_fc s.mlp.c_fc
  let (m_proj, smp) := muon p.mlp.c_proj g.mlp.c_proj s.mlp.c_proj
  ({ attn := { c_q, c_k, c_v, c_proj := a_proj, ve_gate }, mlp := { c_fc, c_proj := m_proj } },
   { attn := { c_q := sq, c_k := sk, c_v := sv, c_proj := sap, ve_gate := sve },
     mlp := { c_fc := sfc, c_proj := smp } })

/-- One `MuonAdamW.step` from the gradients `g`; the result's tensors are fresh
trainable leaves. -/
def step {cfg : GPT.Config} {dtype : DType} (opt : Setup) (sched : Schedule)
    (p g : GPT (device := device) cfg dtype) (s : State (device := device) cfg dtype) :
    IO (GPT (device := device) cfg dtype × State (device := device) cfg dtype) := do
  let a := adamGroups cfg opt sched.lrMultiplier
  let muon := muonGroup opt sched
  let bfloat16 := dtype == .BFloat16
  let layers := (p.layers.zipWith (fun _ p g => (p, g)) g.layers).zipWith
    (fun _ (p, g) s =>
      let (block, sb) := Block.step muon bfloat16 p.block g.block s.block
      let (ve, sve) := select3 (DistAdam.update a.valueEmbeds 1.0 1.0) p.value_embed g.value_embed s.value_embed
      (({ block, value_embed := ve } : Layer (device := device) cfg dtype _),
       ({ block := sb, value_embed := sve } : LayerState (device := device) cfg dtype _)))
    s.layers
  let (wte, swte) := DistAdam.update a.embedding 1.0 1.0 p.wte g.wte s.wte
  let (lm_head, slm) := DistAdam.update a.lmHead 1.0 1.0 p.lm_head g.lm_head s.lm_head
  let (resid, sr) := DistAdam.update a.resid 1.0 1.0 p.resid_lambdas g.resid_lambdas s.resid_lambdas
  let (x0, sx0) := DistAdam.update a.x0 1.0 1.0 p.x0_lambdas g.x0_lambdas s.x0_lambdas
  let (smear_gate, ssg) := DistAdam.update a.smear 1.0 1.0 p.smear_gate g.smear_gate s.smear_gate
  let (smear_lambda, ssl) := DistAdam.update a.smear 1.0 1.0 p.smear_lambda g.smear_lambda s.smear_lambda
  let (backout_lambda, sbl) := DistAdam.update a.smear 1.0 1.0 p.backout_lambda g.backout_lambda s.backout_lambda
  let next : GPT (device := device) cfg dtype :=
    { wte, layers := layers.map (fun _ x => x.1), lm_head, resid_lambdas := resid, x0_lambdas := x0,
      smear_gate, smear_lambda, backout_lambda }
  pure (← TensorStruct.mapM (fun t => Tensor.parameter (Tensor.detach t)) next,
    { wte := swte, layers := layers.map (fun _ x => x.2), lm_head := slm, resid_lambdas := sr,
      x0_lambdas := sx0, smear_gate := ssg, smear_lambda := ssl, backout_lambda := sbl })

end Examples.NanoChat.Optim
