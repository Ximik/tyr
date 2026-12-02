/-
  Examples/NanoChat/Optim.lean

  `GPT.setup_optimizer` and `MuonAdamW.step` of karpathy/nanochat: the
  transformer blocks' matrices take Muon steps, everything else AdamW steps
  with per-group hyperparameters.

  Across `world` ranks the state is split as upstream splits it: each rank
  keeps the AdamW state of its slice of rows of the vocabulary tables and the
  Muon state of the matrices it owns; the AdamW state of the small parameters
  is on every rank. Gradients are averaged over the ranks. Where upstream
  reduce-scatters and all-gathers stacked matrices of one shape, here each
  matrix's gradient is all-reduced and its owner broadcasts the new value.
-/
import Examples.NanoChat.GPT
import Tyr.Lib.Optim.DistAdam
import Tyr.Lib.Optim.NorMuon
import Tyr.Lib.Distributed

namespace Examples.NanoChat.Optim

open Tyr Tyr.Optim Examples.NanoChat.GPT

variable {device : Device}

/-- The arguments of `setup_optimizer`. -/
structure Setup where
  unembeddingLr : Float := 0.004
  embeddingLr : Float := 0.2
  matrixLr : Float := 0.02
  scalarLr : Float := 0.5
  /-- The fraction of each group's learning rate it starts from (`init_lr_frac` of SFT). -/
  initialLrFrac : Float := 1.0
  deriving Repr

/-- What the training loop sets each step: a multiplier of every group's
initial learning rate, and the Muon momentum and weight decay. -/
structure Schedule where
  lrMultiplier : Float := 1.0
  muonMomentum : Float := 0.95
  muonWeightDecay : Float

/-! ## Sharding -/

/-- The matrices of a transformer block, in the order of upstream's
`transformer.h.parameters()`. -/
inductive Matrix where
  | cq | ck | cv | cproj | veGate | cfc | mproj
  deriving BEq, Repr

def Matrix.shape (cfg : GPT.Config) : Matrix → Nat × Nat
  | .cq => (cfg.modelDim, cfg.modelDim)
  | .ck => (cfg.kvDim, cfg.modelDim)
  | .cv => (cfg.kvDim, cfg.modelDim)
  | .cproj => (cfg.modelDim, cfg.modelDim)
  | .veGate => (cfg.nKvHead, 12)
  | .cfc => (4 * cfg.modelDim, cfg.modelDim)
  | .mproj => (cfg.modelDim, 4 * cfg.modelDim)

/-- Every Muon matrix as (layer, matrix), in upstream's order. -/
def matrices (cfg : GPT.Config) : List (Nat × Matrix) :=
  (List.range cfg.nLayer).flatMap fun i =>
    [(i, .cq), (i, .ck), (i, .cv), (i, .cproj)] ++ (if cfg.hasVe i then [(i, .veGate)] else [])
      ++ [(i, .cfc), (i, .mproj)]

/-- The rank that updates matrix `m` of layer `i`: upstream groups the
matrices by shape and gives rank `r` the `r`-th run of `ceil(K / world)` of a
group of `K`. -/
def owner (cfg : GPT.Config) (world i : Nat) (m : Matrix) : Nat :=
  let same := (matrices cfg).filter (fun (_, m') => m'.shape cfg == m.shape cfg)
  let position := (same.takeWhile (· != (i, m))).length
  position / ((same.length + world - 1) / world)

/-- Rank `rank` of `world` with its slice of `vocabRows` rows of the
vocabulary tables. -/
structure Sharding (cfg : GPT.Config) where
  world : PosNat
  rank : Nat
  rankLt : rank < world.val
  vocabRows : Nat
  vocabSplit : world.val * vocabRows = cfg.paddedVocab

def Sharding.single (cfg : GPT.Config) : Sharding cfg :=
  { world := ⟨1, by decide⟩, rank := 0, rankLt := by decide, vocabRows := cfg.paddedVocab
    vocabSplit := Nat.one_mul _ }

/-- Upstream all-reduces parameters under 1024 elements and splits the rows of
the others, asserting the world divides them. tyr splits exactly the
vocabulary tables, so the others must be small. -/
def Sharding.make? (cfg : GPT.Config) (world : PosNat) (rank : Nat) : Except String (Sharding cfg) := do
  let ⟨rankLt⟩ ← if h : rank < world.val then pure (PLift.up h) else throw s!"rank {rank} of {world.val}"
  if h1 : world.val = 1 then
    return { world, rank, rankLt, vocabRows := cfg.paddedVocab, vocabSplit := by simp [h1] }
  if cfg.paddedVocab * cfg.kvDim < 1024 then
    throw "vocabulary tables under 1024 elements are not split across ranks"
  if cfg.nLayer ≥ 1024 then throw "per-layer scalars of 1024 or more elements are not split across ranks"
  let ⟨vocabSplit⟩ ← if h : world.val * (cfg.paddedVocab / world.val) = cfg.paddedVocab then pure (PLift.up h) else
    throw s!"the padded vocabulary {cfg.paddedVocab} does not split into {world.val} ranks"
  pure { world, rank, rankLt, vocabRows := cfg.paddedVocab / world.val, vocabSplit }

def Sharding.owns {cfg : GPT.Config} (sh : Sharding cfg) (i : Nat) (m : Matrix) : Bool :=
  owner cfg sh.world.val i m == sh.rank

/-- This rank's rows of a vocabulary table. -/
def Sharding.slice {cfg : GPT.Config} {c : Nat} {d : DType} (sh : Sharding cfg)
    (t : Tensor ⟨#[cfg.paddedVocab, c], d, device⟩) : Tensor ⟨#[sh.vocabRows, c], d, device⟩ :=
  have h : sh.rank * sh.vocabRows + sh.vocabRows ≤ cfg.paddedVocab := by
    have h1 : (sh.rank + 1) * sh.vocabRows ≤ sh.world.val * sh.vocabRows :=
      Nat.mul_le_mul_right _ sh.rankLt
    have := sh.vocabSplit
    rw [Nat.add_mul, Nat.one_mul] at h1
    omega
  Tensor.slice t 0 (sh.rank * sh.vocabRows) sh.vocabRows (by simp) (by simpa using h)

/-! ## Optimizer state, shaped like `GPT` -/

/-- The Muon state of a matrix, on the rank that owns it. -/
abbrev Owned (m n : Nat) (owned : Bool) := Select Unit (NorMuon.MatrixState m n device) owned

structure AttentionState (cfg : GPT.Config) (sh : Sharding cfg) (i : Nat) where
  c_q : Owned (device := device) cfg.modelDim cfg.modelDim (sh.owns i .cq)
  c_k : Owned (device := device) cfg.kvDim cfg.modelDim (sh.owns i .ck)
  c_v : Owned (device := device) cfg.kvDim cfg.modelDim (sh.owns i .cv)
  c_proj : Owned (device := device) cfg.modelDim cfg.modelDim (sh.owns i .cproj)
  ve_gate : Select Unit (Owned (device := device) cfg.nKvHead 12 (sh.owns i .veGate)) (cfg.hasVe i)
  deriving TensorStruct

structure MLPState (cfg : GPT.Config) (sh : Sharding cfg) (i : Nat) where
  c_fc : Owned (device := device) (4 * cfg.modelDim) cfg.modelDim (sh.owns i .cfc)
  c_proj : Owned (device := device) cfg.modelDim (4 * cfg.modelDim) (sh.owns i .mproj)
  deriving TensorStruct

structure BlockState (cfg : GPT.Config) (sh : Sharding cfg) (i : Nat) where
  attn : AttentionState (device := device) cfg sh i
  mlp : MLPState (device := device) cfg sh i
  deriving TensorStruct

/-- AdamW state of a parameter of shape `s` and dtype `dtype`. -/
abbrev Adam (s : Shape) (dtype : DType) := DistAdam.ParamState ⟨s, dtype, device⟩

structure LayerState (cfg : GPT.Config) (sh : Sharding cfg) (dtype : DType) (i : Nat) where
  block : BlockState (device := device) cfg sh i
  value_embed : Select Unit (Adam (device := device) #[sh.vocabRows, cfg.kvDim] dtype) (cfg.hasVe i)
  deriving TensorStruct

structure State (cfg : GPT.Config) (sh : Sharding cfg) (dtype : DType) where
  wte : Adam (device := device) #[sh.vocabRows, cfg.modelDim] dtype
  layers : IndexedList (LayerState (device := device) cfg sh dtype) 0 cfg.nLayer
  lm_head : Adam (device := device) #[sh.vocabRows, cfg.modelDim] .Float32
  resid_lambdas : Adam (device := device) #[cfg.nLayer] .Float32
  x0_lambdas : Adam (device := device) #[cfg.nLayer] .Float32
  smear_gate : Adam (device := device) #[1, 24] .Float32
  smear_lambda : Adam (device := device) #[1] .Float32
  backout_lambda : Adam (device := device) #[1] .Float32
  deriving TensorStruct

private def selectMap {α β : Type} {b : Bool} (f : α → β) : Select Unit α b → Select Unit β b
  | .ofFalse () => .ofFalse ()
  | .ofTrue x => .ofTrue (f x)

private def owned {m n : Nat} (b : Bool) (p : Tensor ⟨#[m, n], .Float32, device⟩) : Owned (device := device) m n b :=
  Id.run (Select.build b (pure ()) (pure (NorMuon.MatrixState.init p)))

def State.init {cfg : GPT.Config} {dtype : DType} (sh : Sharding cfg) (m : GPT (device := device) cfg dtype) :
    State (device := device) cfg sh dtype :=
  let block {i : Nat} (b : Block (device := device) cfg i) : BlockState (device := device) cfg sh i :=
    { attn := { c_q := owned _ b.attn.c_q, c_k := owned _ b.attn.c_k, c_v := owned _ b.attn.c_v,
                c_proj := owned _ b.attn.c_proj, ve_gate := selectMap (owned _) b.attn.ve_gate }
      mlp := { c_fc := owned _ b.mlp.c_fc, c_proj := owned _ b.mlp.c_proj } }
  { wte := DistAdam.initParamState (sh.slice m.wte)
    layers := m.layers.map fun _ l =>
      { block := block l.block, value_embed := selectMap (fun t => DistAdam.initParamState (sh.slice t)) l.value_embed }
    lm_head := DistAdam.initParamState (sh.slice m.lm_head)
    resid_lambdas := DistAdam.initParamState m.resid_lambdas
    x0_lambdas := DistAdam.initParamState m.x0_lambdas
    smear_gate := DistAdam.initParamState m.smear_gate
    smear_lambda := DistAdam.initParamState m.smear_lambda
    backout_lambda := DistAdam.initParamState m.backout_lambda }

/-- `s` with every AdamW step count `steps`. -/
def State.withAdamSteps {cfg : GPT.Config} {sh : Sharding cfg} {dtype : DType}
    (s : State (device := device) cfg sh dtype) (steps : Nat) : State (device := device) cfg sh dtype :=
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
    { lr := lr * opt.initialLrFrac * lrm, beta1, beta2, eps := 1e-10, weightDecay := wd }
  { lmHead := group (opt.unembeddingLr * dmodelScale) 0.8 0.96 0.01
    embedding := group (opt.embeddingLr * dmodelScale) 0.8 0.995 0.001
    valueEmbeds := group (opt.embeddingLr * dmodelScale * 0.5) 0.8 0.995 0.01
    resid := group (opt.scalarLr * 0.01) 0.8 0.95 0.05
    x0 := group opt.scalarLr 0.96 0.95 0.0
    smear := group 0.2 0.8 0.95 0.0 }

def muonGroup (opt : Setup) (s : Schedule) : NorMuon.Muon :=
  { lr := opt.matrixLr * opt.initialLrFrac * s.lrMultiplier, momentum := s.muonMomentum, beta2 := 0.9,
    weightDecay := s.muonWeightDecay }

/-! ## Step -/

/-- One AdamW step on this rank's rows of a vocabulary table: the gradient is
reduce-scattered (averaged) and the updated rows all-gathered. -/
private def splitStep {cfg : GPT.Config} {c : Nat} {d : DType} (sh : Sharding cfg) (h : DistAdam.Config)
    (p g : Tensor ⟨#[cfg.paddedVocab, c], d, device⟩) (s : Adam (device := device) #[sh.vocabRows, c] d) :
    IO (Tensor ⟨#[cfg.paddedVocab, c], d, device⟩ × Adam (device := device) #[sh.vocabRows, c] d) := do
  have hW := sh.world.property
  have hSplit := sh.vocabSplit
  if h1 : sh.world.val = 1 then
    let (p', s') := DistAdam.update h 1.0 1.0 (sh.slice p) (sh.slice g) s
    return (p'.reshape #[cfg.paddedVocab, c] (by simp [← hSplit, h1]), s')
  let gs ← Distributed.reduceScatter sh.world.val (Tensor.detach g) .avg
  let gs : Tensor ⟨#[sh.vocabRows, c], d, device⟩ := gs.reshape #[sh.vocabRows, c] (by
    simp [← hSplit, Nat.mul_div_cancel_left _ hW])
  let (p', s') := DistAdam.update h 1.0 1.0 (sh.slice p) gs s
  let full ← Distributed.allGather sh.world.val p'
  pure (full.reshape #[cfg.paddedVocab, c] (by simp [← hSplit, Nat.mul_comm]), s')

/-- One AdamW step of a parameter every rank updates whole, from the averaged gradient. -/
private def wholeStep {cfg : GPT.Config} {s : Shape} {d : DType} (sh : Sharding cfg) (h : DistAdam.Config)
    (p g : Tensor ⟨s, d, device⟩) (st : Adam (device := device) s d) :
    IO (Tensor ⟨s, d, device⟩ × Adam (device := device) s d) := do
  let g ← if sh.world.val == 1 then pure g else Distributed.allReduce (Tensor.detach g) .avg
  pure (DistAdam.update h 1.0 1.0 p g st)

private def ownedStep {m n : Nat} {b : Bool} (h : NorMuon.Muon) (bfloat16 : Bool)
    (p g : Tensor ⟨#[m, n], .Float32, device⟩) :
    Owned (device := device) m n b → Tensor ⟨#[m, n], .Float32, device⟩ × Owned (device := device) m n b
  | .ofTrue st => let (p', st') := NorMuon.matrixStep h bfloat16 p g st; (p', .ofTrue st')
  | .ofFalse () => (Tensor.detach p, .ofFalse ())

/-- One Muon step of a matrix: its owner updates it from the averaged gradient
and sends it to the other ranks. -/
private def matrixStep {cfg : GPT.Config} {m n : Nat} {b : Bool} (sh : Sharding cfg) (owner : Nat)
    (h : NorMuon.Muon) (bfloat16 : Bool) (p g : Tensor ⟨#[m, n], .Float32, device⟩) (s : Owned (device := device) m n b) :
    IO (Tensor ⟨#[m, n], .Float32, device⟩ × Owned (device := device) m n b) := do
  let distributed := sh.world.val != 1
  let g ← if distributed then Distributed.allReduce (Tensor.detach g) .avg else pure g
  let (p', s') := ownedStep h bfloat16 p g s
  let p' ← if distributed then Distributed.broadcast p' owner else pure p'
  pure (p', s')

private def selectStepM {α σ : Type} {b : Bool} (f : α → α → σ → IO (α × σ)) :
    Select Unit α b → Select Unit α b → Select Unit σ b → IO (Select Unit α b × Select Unit σ b)
  | .ofFalse (), .ofFalse (), .ofFalse () => pure (.ofFalse (), .ofFalse ())
  | .ofTrue p, .ofTrue g, .ofTrue s => do let (p, s) ← f p g s; pure (.ofTrue p, .ofTrue s)

def Block.step {cfg : GPT.Config} {i : Nat} (sh : Sharding cfg) (h : NorMuon.Muon) (bfloat16 : Bool)
    (p g : Block (device := device) cfg i) (s : BlockState (device := device) cfg sh i) :
    IO (Block (device := device) cfg i × BlockState (device := device) cfg sh i) := do
  let muon {m n : Nat} {b : Bool} (k : Matrix) := matrixStep (m := m) (n := n) (b := b) (device := device)
    sh (owner cfg sh.world.val i k) h bfloat16
  let (c_q, sq) ← muon .cq p.attn.c_q g.attn.c_q s.attn.c_q
  let (c_k, sk) ← muon .ck p.attn.c_k g.attn.c_k s.attn.c_k
  let (c_v, sv) ← muon .cv p.attn.c_v g.attn.c_v s.attn.c_v
  let (a_proj, sap) ← muon .cproj p.attn.c_proj g.attn.c_proj s.attn.c_proj
  let (ve_gate, sve) ← selectStepM (muon .veGate) p.attn.ve_gate g.attn.ve_gate s.attn.ve_gate
  let (c_fc, sfc) ← muon .cfc p.mlp.c_fc g.mlp.c_fc s.mlp.c_fc
  let (m_proj, smp) ← muon .mproj p.mlp.c_proj g.mlp.c_proj s.mlp.c_proj
  pure ({ attn := { c_q, c_k, c_v, c_proj := a_proj, ve_gate }, mlp := { c_fc, c_proj := m_proj } },
   { attn := { c_q := sq, c_k := sk, c_v := sv, c_proj := sap, ve_gate := sve },
     mlp := { c_fc := sfc, c_proj := smp } })

/-- One `MuonAdamW.step` from this rank's gradients `g`; the result's tensors
are fresh trainable leaves, equal on every rank. -/
def step {cfg : GPT.Config} {dtype : DType} {sh : Sharding cfg} (opt : Setup) (sched : Schedule)
    (p g : GPT (device := device) cfg dtype) (s : State (device := device) cfg sh dtype) :
    IO (GPT (device := device) cfg dtype × State (device := device) cfg sh dtype) := do
  let a := adamGroups cfg opt sched.lrMultiplier
  let muon := muonGroup opt sched
  let bfloat16 := dtype == .BFloat16
  let layers ← (p.layers.zipWith (fun _ p g => (p, g)) g.layers).zipWith
    (fun _ (p, g) s => (p, g, s)) s.layers |>.mapM
    (β := fun i => Layer (device := device) cfg dtype i × LayerState (device := device) cfg sh dtype i)
    fun _ (p, g, s) => do
      let (block, sb) ← Block.step sh muon bfloat16 p.block g.block s.block
      let (ve, sve) ← selectStepM (splitStep sh a.valueEmbeds) p.value_embed g.value_embed s.value_embed
      pure ({ block, value_embed := ve }, { block := sb, value_embed := sve })
  let (wte, swte) ← splitStep sh a.embedding p.wte g.wte s.wte
  let (lm_head, slm) ← splitStep sh a.lmHead p.lm_head g.lm_head s.lm_head
  let (resid, sr) ← wholeStep sh a.resid p.resid_lambdas g.resid_lambdas s.resid_lambdas
  let (x0, sx0) ← wholeStep sh a.x0 p.x0_lambdas g.x0_lambdas s.x0_lambdas
  let (smear_gate, ssg) ← wholeStep sh a.smear p.smear_gate g.smear_gate s.smear_gate
  let (smear_lambda, ssl) ← wholeStep sh a.smear p.smear_lambda g.smear_lambda s.smear_lambda
  let (backout_lambda, sbl) ← wholeStep sh a.smear p.backout_lambda g.backout_lambda s.backout_lambda
  let next : GPT (device := device) cfg dtype :=
    { wte, layers := layers.map (fun _ x => x.1), lm_head, resid_lambdas := resid, x0_lambdas := x0,
      smear_gate, smear_lambda, backout_lambda }
  pure (← TensorStruct.mapM (fun t => Tensor.parameter (Tensor.detach t)) next,
    { wte := swte, layers := layers.map (fun _ x => x.2), lm_head := slm, resid_lambdas := sr,
      x0_lambdas := sx0, smear_gate := ssg, smear_lambda := ssl, backout_lambda := sbl })

end Examples.NanoChat.Optim
