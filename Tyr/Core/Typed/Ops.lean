/-
  Tyr/Core/Typed/Ops.lean

  Typed operation surface over the untyped `torch.*` FFI, indexed by
  `StaticSpec` (shape, dtype, device).

  Native operation results pass through checked construction before acquiring
  a static specification. Result specs
  follow PyTorch's semantics as encoded in the `StaticSpec`/`DType` algebra;
  runtime metadata checks validate those claims.

  Conventions:
  - Ops that preserve the whole spec are `Tensor σ → Tensor σ`.
  - Ops that need spec components use anonymous-constructor binders
    (`Tensor ⟨s, d, dev⟩`); the device variable flows through unchanged.
  - Elementwise binary ops promote dtypes; true division and float-scalar
    arithmetic float integer results (`atLeastFloat`).
  - Float-only math requires an `isFloating` proof, discharged by `decide`
    for literal dtypes; integer tensors must be cast explicitly first.
  - Matmul-family ops require both operands to share dtype AND device — PyTorch throws on mixed operands; here it cannot compile.
    Generic `matmul` also requires `Shape.MatmulCompatible` for
    the shape pair (auto-param, `decide` for concrete shapes), so inner-dim
    mismatches fail to compile instead of throwing inside libtorch.
-/
import Tyr.Core.FFI.RawTensor
import Tyr.Core.FFI.ConstantSupport
import Tyr.Core.Typed.Tensor
import Tyr.Core.Typed.Domain

namespace Tyr

@[simp] theorem StaticSpec.sumSpec_of_realFloating {σ : StaticSpec}
    [DType.RealFloating σ.dtype] : σ.sumSpec = σ.withShape #[] := by
  simp [StaticSpec.sumSpec, StaticSpec.withShape]

namespace Tensor

/-! ## Creation

The runtime defaults are Float32 for float factories and Int64 for
`fullInt`; the indices state exactly that. Factories with a device argument
index their result by that device, and host factories return CPU tensors. -/

def zeros (shape : Shape) (requiresGrad : Bool := false)
    (device : Device := Device.CPU) (noGrad : requiresGrad = false := by exact of_decide_eq_true rfl) : Tensor { shape, dtype := .Float32, device } :=
  Tensor.ofRaw! (RawTensor.zeros shape requiresGrad device noGrad)

/-- The tensor of a shape without elements. -/
def empty (σ : StaticSpec) (_empty : Shape.numel σ.shape = 0) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.castDType (RawTensor.zeros σ.shape false σ.device) σ.dtype)

def ones (shape : Shape) (requiresGrad : Bool := false)
    (device : Device := Device.CPU) (noGrad : requiresGrad = false := by exact of_decide_eq_true rfl) : Tensor { shape, dtype := .Float32, device } :=
  Tensor.ofRaw! (RawTensor.ones shape requiresGrad device noGrad)

def full (shape : Shape) (value : Float) (requiresGrad : Bool := false)
    (device : Device := Device.CPU) (noGrad : requiresGrad = false := by exact of_decide_eq_true rfl) : Tensor { shape, dtype := .Float32, device } :=
  Tensor.ofRaw! (RawTensor.full shape value requiresGrad device noGrad)

def fullInt (shape : Shape) (value : Int64) : Tensor { shape, dtype := .Int64, device := .CPU } :=
  Tensor.ofRaw! (RawTensor.fullInt shape value)

def zerosLike {σ : StaticSpec} (t : Tensor σ) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.zerosLike t.raw)

def onesLike {σ : StaticSpec} (t : Tensor σ) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.onesLike t.raw)

def randn (shape : Shape) (requiresGrad : Bool := false)
    (device : Device := Device.CPU) : IO (Tensor { shape, dtype := .Float32, device }) := do
  let raw ← RawTensor.randn shape requiresGrad device
  pure (Tensor.ofRaw! raw)

/-- Fresh samples `lo + (hi - lo) * u`, `u` uniform in `[0, 1)`, with the
reference's shape, dtype and placement, without gradient tracking. -/
def uniformLike {σ : StaticSpec} [DType.RealFloating σ.dtype] (reference : Tensor σ) (lo : Float := 0.0)
    (hi : Float := 1.0) : IO (Tensor σ) := do
  let raw ← RawTensor.uniformLike reference.shape reference.raw lo hi
  pure (Tensor.ofRaw! raw)

/-- A valid one value for a complete specification, mirroring `zerosFor`. -/
def onesFor (σ : StaticSpec) [DType.ConstantSupported σ.dtype σ.device] : Tensor σ :=
  let raw := RawTensor.ones σ.shape false σ.device
  let raw := RawTensor.castDType raw σ.dtype
  Tensor.ofRaw! raw

/-- Transfer a tensor to the requested device, preserving its shape and dtype.
The result's device index is the destination, including a runtime-selected one. -/
def to {σ : StaticSpec} (t : Tensor σ) (device : Device) :
    Tensor { σ with device } :=
  Tensor.ofRaw! (RawTensor.toDevice t.raw device)

/-- The values in `dtype` on `device`, converted in one native step. A
conversion the backend does not implement aborts. -/
def convert {σ : StaticSpec} (t : Tensor σ) (dtype : DType) (device : Device) :
    Tensor ⟨σ.shape, dtype, device⟩ :=
  if σ.dtype = dtype ∧ σ.device = device then Tensor.ofRaw! t.raw
  else Tensor.ofRaw! (RawTensor.convert! σ.shape t.raw device (if σ.dtype = dtype then none else some dtype))

def requiresGrad {σ : StaticSpec} (t : Tensor σ) : Bool :=
  RawTensor.requiresGrad t.raw

/-- Read a real or Boolean scalar as a host Float. -/
def item {d : DType} {dev : Device} [DType.Ordered d] (t : Tensor ⟨#[], d, dev⟩) : Float :=
  RawTensor.item! t.raw

def l2Norm {n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[n], d, dev⟩) : Float :=
  RawTensor.l2Norm! t.raw

def maximum {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result] [DType.Ordered l] [DType.Ordered r]
    (a : Tensor ⟨s, l, dev⟩) (b : Tensor ⟨s, r, dev⟩) : Tensor ⟨s, result, dev⟩ :=
  Tensor.ofRaw! (RawTensor.maximum! a.raw b.raw)

/-- Diagonal of a square matrix, retaining dtype and device. -/
def diag {n : Nat} {d : DType} {dev : Device}
    (t : Tensor ⟨#[n, n], d, dev⟩) : Tensor ⟨#[n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.diag! t.raw)

def frobeniusNorm {m n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[m, n], d, dev⟩) : Float :=
  RawTensor.frobeniusNorm! t.raw

/-- Row norms are real, including for a complex input matrix. -/
def rowNorms {m n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[m, n], d, dev⟩) : Tensor ⟨#[m], d.realResult, dev⟩ :=
  Tensor.ofRaw! (RawTensor.rowNorms! t.raw)

/-- Frobenius norm, kept as a `[1, 1]` tensor of the real dtype. -/
def matrixNorm {m n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[m, n], d, dev⟩) : Tensor ⟨#[1, 1], d.realResult, dev⟩ :=
  Tensor.ofRaw! (RawTensor.matrixNorm! t.raw)

def maxRowNorm {m n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[m, n], d, dev⟩)
    (_rows : 0 < m := by first | exact of_decide_eq_true rfl | omega | exact Nat.pos_of_ne_zero (NeZero.ne _)) : Float :=
  RawTensor.maxRowNorm! t.raw

/-- Apply dropout while retaining shape, dtype and device. -/
def dropout {σ : StaticSpec} [DType.RealFloating σ.dtype] (t : Tensor σ) (p : Probability) (training : Bool := true) :
    IO (Tensor σ) := do
  let raw ← RawTensor.dropout t.raw p.val training
  pure (Tensor.ofRaw! raw)

/-- Matrix exponential with a checked dtype/device-preserving result. -/
def matrixExp {n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[n, n], d, dev⟩) : Tensor ⟨#[n, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.matrixExp! t.raw)

/-- Real matrix logarithm. Whether it exists depends on the values, so there is
no plain variant: a matrix with no real logarithm and a defective or
ill-conditioned matrix are returned as errors. A non-finite input gives NaN. -/
def matrixLog? {n : Nat} {d : DType} {dev : Device} [DType.RealFloating d] [NeZero n]
    (t : Tensor ⟨#[n, n], d, dev⟩) : Except String (Tensor ⟨#[n, n], d, dev⟩) := do
  pure (Tensor.ofRaw! (← RawTensor.matrixLog? t.raw))

/-- Inverse of a square matrix. Whether it exists depends on the values, so
there is no plain variant: a singular matrix is returned as an error. -/
def inv? {n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[n, n], d, dev⟩) : Except String (Tensor ⟨#[n, n], d, dev⟩) := do
  pure (Tensor.ofRaw! (← RawTensor.inv? t.raw))

/-- Float32 identity matrix on CPU. -/
def eye (n : Nat) : Tensor ⟨#[n, n], .Float32, .CPU⟩ :=
  Tensor.ofRaw! (RawTensor.eye n)

/-- Identity matrix for a complete specification. The native factory produces
    Float32 on CPU; the value is cast and moved to match the specification. -/
def eyeFor {n : Nat} (d : DType) (dev : Device := .CPU)
    [DType.ConstantSupported d dev] : Tensor ⟨#[n, n], d, dev⟩ :=
  let raw := RawTensor.eye n
  let raw := RawTensor.castDType raw d
  let raw := RawTensor.toDevice raw dev
  Tensor.ofRaw! raw

/-- Complete QR decomposition: `Q` is m×m orthogonal and `R` is m×n upper
    triangular, retaining dtype and device. -/
def qrComplete {m n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[m, n], d, dev⟩) : Tensor ⟨#[m, m], d, dev⟩ × Tensor ⟨#[m, n], d, dev⟩ :=
  let (q, r) := RawTensor.qr! t.raw
  (Tensor.ofRaw! q, Tensor.ofRaw! r)

/-- Reduced QR decomposition of a tall or square matrix (`n ≤ m`): `Q` is m×n
    with orthonormal columns and `R` is n×n upper triangular. The shape contract
    is a precondition on the libtorch reduced factorization; wide inputs do not
    typecheck at concrete dimensions. -/
def qrReduced {m n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d] [NeZero n]
    (t : Tensor ⟨#[m, n], d, dev⟩) (_tall : n ≤ m := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Tensor ⟨#[m, n], d, dev⟩ × Tensor ⟨#[n, n], d, dev⟩ :=
  let (q, r) := RawTensor.qrReduced! t.raw
  (Tensor.ofRaw! q, Tensor.ofRaw! r)

/-- Reduced SVD of a tall or square matrix (`n ≤ m`). Singular values have
the real component dtype; `U` and `Vh` retain the input dtype. Convergence
depends on the values, so there is no plain variant: a factorization that does
not converge is returned as an error. -/
def svdReduced? {m n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[m, n], d, dev⟩) (_tall : n ≤ m := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Except String (Tensor ⟨#[m, n], d, dev⟩ × Tensor ⟨#[n], d.realResult, dev⟩ ×
      Tensor ⟨#[n, n], d, dev⟩) := do
  let (u, s, vh) ← RawTensor.svd? t.raw
  return (Tensor.ofRaw! u, Tensor.ofRaw! s, Tensor.ofRaw! vh)

/-- Real singular values of a square matrix in descending order. Convergence
depends on the values, so there is no plain variant: a factorization that does
not converge is returned as an error. A non-finite input gives NaN. -/
def svdvals? {n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (t : Tensor ⟨#[n, n], d, dev⟩) : Except String (Tensor ⟨#[n], d.realResult, dev⟩) := do
  pure (Tensor.ofRaw! (← RawTensor.svdvals? t.raw))

/-- Diagonal matrix built from a vector, retaining dtype and device. -/
def diagflat {n : Nat} {d : DType} {dev : Device}
    (t : Tensor ⟨#[n], d, dev⟩) : Tensor ⟨#[n, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.diagflat t.raw)

/-- Proves a shape has elements: literal shapes by evaluation, symbolic ones
    from a positivity hypothesis for every dimension. -/
macro "numel_pos" : tactic => `(tactic| first
  | exact of_decide_eq_true rfl
  | omega
  | (simp [Nat.pos_iff_ne_zero, Nat.mul_eq_zero] <;> omega)
  | (simp [Nat.pos_iff_ne_zero, Nat.mul_eq_zero] <;> (try constructor) <;> exact NeZero.ne _))

/-- Largest singular value of a nonempty floating or complex matrix. A
factorization that does not converge is returned as an error; a non-finite
input gives NaN. -/
def spectralNorm? {m n : Nat} {d : DType} {dev : Device}
    [DType.FloatingOrComplex d] (t : Tensor ⟨#[m, n], d, dev⟩)
    (_nonempty : 0 < Shape.numel #[m, n] := by numel_pos) : Except String Float :=
  RawTensor.spectralNorm? t.raw

/-- Sum of the singular values of a floating or complex matrix. A
factorization that does not converge is returned as an error; a non-finite
input gives NaN. -/
def nuclearNorm? {m n : Nat} {d : DType} {dev : Device}
    [DType.FloatingOrComplex d] (t : Tensor ⟨#[m, n], d, dev⟩) : Except String Float :=
  RawTensor.nuclearNorm? t.raw

/-! ## Casts -/

def toFloat32 {σ : StaticSpec} (t : Tensor σ) : Tensor (σ.withDType .Float32) :=
  Tensor.ofRaw! (RawTensor.castDType t.raw .Float32)

def toBFloat16 {σ : StaticSpec} (t : Tensor σ) : Tensor (σ.withDType .BFloat16) :=
  Tensor.ofRaw! (RawTensor.castDType t.raw .BFloat16)

def toInt64 {σ : StaticSpec} (t : Tensor σ) : Tensor (σ.withDType .Int64) :=
  Tensor.ofRaw! (RawTensor.castDType t.raw .Int64)

/-! ## Elementwise binary (same shape and device, witnessed promotion)

The result dtype is an output parameter of `DType.Promotes`. Its proof ties
that dtype to a successful `promote?` result; unsupported pairs have no
instance. This witnesses dtype inference, not backend kernel availability.
-/

def add {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result]
    (a : Tensor ⟨s, l, dev⟩) (b : Tensor ⟨s, r, dev⟩) :
    Tensor ⟨s, result, dev⟩ :=
  Tensor.ofRaw! (RawTensor.add! a.raw b.raw)

def sub {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result] [DType.NonBool l] [DType.NonBool r]
    (a : Tensor ⟨s, l, dev⟩) (b : Tensor ⟨s, r, dev⟩) :
    Tensor ⟨s, result, dev⟩ :=
  Tensor.ofRaw! (RawTensor.sub! a.raw b.raw)

def mul {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result]
    (a : Tensor ⟨s, l, dev⟩) (b : Tensor ⟨s, r, dev⟩) :
    Tensor ⟨s, result, dev⟩ :=
  Tensor.ofRaw! (RawTensor.mul! a.raw b.raw)

def div {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result]
    (a : Tensor ⟨s, l, dev⟩) (b : Tensor ⟨s, r, dev⟩) :
    Tensor ⟨s, result.atLeastFloat, dev⟩ :=
  Tensor.ofRaw! (RawTensor.div! a.raw b.raw)

instance {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result] :
    HAdd (Tensor ⟨s, l, dev⟩) (Tensor ⟨s, r, dev⟩) (Tensor ⟨s, result, dev⟩) := ⟨add⟩

instance {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result] [DType.NonBool l] [DType.NonBool r] :
    HSub (Tensor ⟨s, l, dev⟩) (Tensor ⟨s, r, dev⟩) (Tensor ⟨s, result, dev⟩) := ⟨sub⟩

instance {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result] :
    HMul (Tensor ⟨s, l, dev⟩) (Tensor ⟨s, r, dev⟩) (Tensor ⟨s, result, dev⟩) := ⟨mul⟩

instance {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result] :
    HDiv (Tensor ⟨s, l, dev⟩) (Tensor ⟨s, r, dev⟩)
      (Tensor ⟨s, result.atLeastFloat, dev⟩) := ⟨div⟩

/-- `a + weight * (b - a)`, as `torch.lerp`. -/
def lerp {s : Shape} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (a b : Tensor ⟨s, d, dev⟩) (weight : Float) : Tensor ⟨s, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.lerp! a.raw b.raw weight)

/-- Generic homogeneous arithmetic must also carry promotion evidence. -/
instance {σ : StaticSpec} [DType.Promotes σ.dtype σ.dtype σ.dtype] : Add (Tensor σ) :=
  ⟨add⟩

instance {σ : StaticSpec} [DType.Promotes σ.dtype σ.dtype σ.dtype]
    [DType.NonBool σ.dtype] : Sub (Tensor σ) := ⟨sub⟩

instance {σ : StaticSpec} [DType.Promotes σ.dtype σ.dtype σ.dtype] : Mul (Tensor σ) :=
  ⟨mul⟩

/-! ## Scalar arithmetic (host Float uses the Float32 default category) -/

def addScalar {σ : StaticSpec} {result : DType}
    [DType.ScalarPromotes σ.dtype .Float32 result]
    (t : Tensor σ) (value : Float) : Tensor (σ.withDType result) :=
  Tensor.ofRaw! (RawTensor.addScalar! t.raw value)

def subScalar {σ : StaticSpec} {result : DType}
    [DType.ScalarPromotes σ.dtype .Float32 result] [DType.NonBool σ.dtype]
    (t : Tensor σ) (value : Float) : Tensor (σ.withDType result) :=
  Tensor.ofRaw! (RawTensor.subScalar! t.raw value)

def mulScalar {σ : StaticSpec} {result : DType}
    [DType.ScalarPromotes σ.dtype .Float32 result]
    (t : Tensor σ) (value : Float) : Tensor (σ.withDType result) :=
  Tensor.ofRaw! (RawTensor.mulScalar! t.raw value)

def divScalar {σ : StaticSpec} {result : DType}
    [DType.ScalarPromotes σ.dtype .Float32 result]
    (t : Tensor σ) (value : Float) : Tensor (σ.withDType result) :=
  Tensor.ofRaw! (RawTensor.divScalar! t.raw value)

instance {σ : StaticSpec} {result : DType} [DType.ScalarPromotes σ.dtype .Float32 result] :
    HAdd (Tensor σ) Float (Tensor (σ.withDType result)) := ⟨addScalar⟩

instance {σ : StaticSpec} {result : DType} [DType.ScalarPromotes σ.dtype .Float32 result]
    [DType.NonBool σ.dtype] : HSub (Tensor σ) Float (Tensor (σ.withDType result)) := ⟨subScalar⟩

instance {σ : StaticSpec} {result : DType} [DType.ScalarPromotes σ.dtype .Float32 result] :
    HMul (Tensor σ) Float (Tensor (σ.withDType result)) := ⟨mulScalar⟩

instance {σ : StaticSpec} {result : DType} [DType.ScalarPromotes σ.dtype .Float32 result] :
    HDiv (Tensor σ) Float (Tensor (σ.withDType result)) := ⟨divScalar⟩

/-- Floating clamp bounds follow weak scalar promotion, including integral
inputs becoming Float32. The result index records that native dtype. -/
def clampFloat {σ : StaticSpec} {result : DType}
    [DType.ScalarPromotes σ.dtype .Float32 result] [DType.Ordered σ.dtype]
    (t : Tensor σ) (lo hi : Float) : Tensor (σ.withDType result) :=
  Tensor.ofRaw! (RawTensor.clampFloat t.raw lo hi)

/-- `max t lo` elementwise. -/
def clampMin {σ : StaticSpec} {result : DType}
    [DType.ScalarPromotes σ.dtype .Float32 result] [DType.Ordered σ.dtype]
    (t : Tensor σ) (lo : Float) : Tensor (σ.withDType result) :=
  Tensor.ofRaw! (RawTensor.clampFloat t.raw lo (1.0 / 0.0))

/-! ## Elementwise unary -/

def relu {σ : StaticSpec} [DType.Relu σ.dtype] (t : Tensor σ) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.relu! t.raw)

def abs {σ : StaticSpec} [DType.NonBool σ.dtype] (t : Tensor σ) : Tensor (σ.withDType σ.dtype.absResult) :=
  Tensor.ofRaw! (RawTensor.abs! t.raw)

/-! ## Dtype-preserving unary math

Complex-capable operations accept inexact dtypes. Real-only activations use
standard real floating dtypes. Integer-to-floating promotion is not hidden behind a preserving index. -/

def exp {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.exp! t.raw)

def sqrt {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.sqrt! t.raw)

def rsqrt {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.rsqrt! t.raw)

def sigmoid {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.sigmoid! t.raw)

def tanh {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.tanh! t.raw)

def atan {σ : StaticSpec} (t : Tensor σ)
    (_inexact : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.atan! t.raw)

def gelu {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isRealFloating = true := by first | rfl | exact DType.isRealFloating_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.gelu! t.raw)

def geluTanh {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isRealFloating = true := by first | rfl | exact DType.isRealFloating_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.geluTanh! t.raw)

def silu {σ : StaticSpec} (t : Tensor σ)
    (_domain : σ.dtype.isRealFloating = true := by first | rfl | exact DType.isRealFloating_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.silu! t.raw)

def pow {σ : StaticSpec} (t : Tensor σ) (exponent : Float)
    (_domain : σ.dtype.isInexact = true := by first | rfl | exact DType.isInexact_of_realFloating | decide) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.pow! t.raw exponent)

def softmax {σ : StaticSpec} (t : Tensor σ) (dim : Nat := σ.shape.size - 1)
    (_domain : σ.dtype.isRealFloating = true := by first | rfl | exact DType.isRealFloating_of_realFloating | decide)
    (_axis : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range")) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.softmax! t.raw dim)

/-! ## Matmul family (operands must share dtype and device) -/

/-- Discharges `Shape.MatmulCompatible` for shapes with symbolic dimensions, including
    broadcast batch axes; fails hard on incompatible shapes. -/
macro "matmul_shape" : tactic => `(tactic| first
  | exact of_decide_eq_true rfl
  | (simp [List.range_succ] <;> (repeat' split) <;> (repeat' split at *) <;> simp_all <;>
      fail "incompatible matmul shapes"))

def matmul {s1 s2 : Shape} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (a : Tensor ⟨s1, d, dev⟩) (b : Tensor ⟨s2, d, dev⟩)
    (_h : Shape.MatmulCompatible s1 s2 := by matmul_shape) :
    Tensor ⟨Shape.matmul s1 s2, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.matmul! a.raw b.raw)

def mm {m k n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (a : Tensor ⟨#[m, k], d, dev⟩) (b : Tensor ⟨#[k, n], d, dev⟩) :
    Tensor ⟨#[m, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.mm! a.raw b.raw)

def linear {m n b : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (x : Tensor ⟨#[b, m], d, dev⟩) (weight : Tensor ⟨#[n, m], d, dev⟩) :
    Tensor ⟨#[b, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.linear! x.raw weight.raw)

def linear3d {batch seq inDim outDim : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (x : Tensor ⟨#[batch, seq, inDim], d, dev⟩)
    (weight : Tensor ⟨#[outDim, inDim], d, dev⟩) :
    Tensor ⟨#[batch, seq, outDim], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.linear! x.raw weight.raw)

def matmul3d {batch seq k n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (a : Tensor ⟨#[batch, seq, k], d, dev⟩) (b : Tensor ⟨#[k, n], d, dev⟩) :
    Tensor ⟨#[batch, seq, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.matmul! a.raw b.raw)

def bmm {b m k n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (a : Tensor ⟨#[b, m, k], d, dev⟩) (x : Tensor ⟨#[b, k, n], d, dev⟩) :
    Tensor ⟨#[b, m, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.bmm! a.raw x.raw)

def bmm4d {b h m k n : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (a : Tensor ⟨#[b, h, m, k], d, dev⟩) (x : Tensor ⟨#[b, h, k, n], d, dev⟩) :
    Tensor ⟨#[b, h, m, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.matmul! a.raw x.raw)

/-! ## Broadcasting elementwise ops

The result spec is `σ₁.pointwise σ₂` (NumPy/PyTorch rules, including weak
scalar promotion and scalar placement), and the auto-param proof —
discharged by `rfl` for concrete shapes — guarantees the pair actually
broadcasts, so incompatible shape pairs fail to compile.

At runtime libtorch broadcasts the native handles directly; no shape erasure
or reshaping is required at the raw boundary. -/

/-- Discharges `Shape.BroadcastCompatible` for shapes with symbolic dimensions. -/
macro "broadcast_compatible" : tactic => `(tactic| first
  | exact of_decide_eq_true rfl
  | (simp [List.range_succ] <;> fail "shapes do not broadcast"))

/-- Broadcasting elementwise addition (`a +ᵇ b`). -/
def addB {σ₁ σ₂ : StaticSpec} {result : DType}
    [Device.SameDeviceCompatible σ₁.device σ₂.device]
    [TensorSpec.Promotes σ₁.toTensorSpec σ₂.toTensorSpec result]
    (a : Tensor σ₁) (b : Tensor σ₂)
    (_h : Shape.BroadcastCompatible σ₁.shape σ₂.shape := by broadcast_compatible) :
    Tensor (σ₁.pointwise σ₂) :=
  Tensor.ofRaw! (RawTensor.add! a.raw b.raw)

/-- Broadcasting elementwise subtraction (`a -ᵇ b`). -/
def subB {σ₁ σ₂ : StaticSpec} {result : DType}
    [Device.SameDeviceCompatible σ₁.device σ₂.device]
    [TensorSpec.Promotes σ₁.toTensorSpec σ₂.toTensorSpec result] [DType.NonBool σ₁.dtype] [DType.NonBool σ₂.dtype]
    (a : Tensor σ₁) (b : Tensor σ₂)
    (_h : Shape.BroadcastCompatible σ₁.shape σ₂.shape := by broadcast_compatible) :
    Tensor (σ₁.pointwise σ₂) :=
  Tensor.ofRaw! (RawTensor.sub! a.raw b.raw)

/-- Broadcasting elementwise multiplication (`a *ᵇ b`). -/
def mulB {σ₁ σ₂ : StaticSpec} {result : DType}
    [Device.SameDeviceCompatible σ₁.device σ₂.device]
    [TensorSpec.Promotes σ₁.toTensorSpec σ₂.toTensorSpec result]
    (a : Tensor σ₁) (b : Tensor σ₂)
    (_h : Shape.BroadcastCompatible σ₁.shape σ₂.shape := by broadcast_compatible) :
    Tensor (σ₁.pointwise σ₂) :=
  Tensor.ofRaw! (RawTensor.mul! a.raw b.raw)

/-- Broadcasting elementwise division (`a /ᵇ b`). -/
def divB {σ₁ σ₂ : StaticSpec} {result : DType}
    [Device.SameDeviceCompatible σ₁.device σ₂.device]
    [TensorSpec.Promotes σ₁.toTensorSpec σ₂.toTensorSpec result]
    (a : Tensor σ₁) (b : Tensor σ₂)
    (_h : Shape.BroadcastCompatible σ₁.shape σ₂.shape := by broadcast_compatible) :
    Tensor (σ₁.division σ₂) :=
  Tensor.ofRaw! (RawTensor.div! a.raw b.raw)

/-- Discharges `Shape.BroadcastToCompatible` for shapes with symbolic dimensions. -/
macro "broadcast_shape" : tactic => `(tactic| first
  | exact of_decide_eq_true rfl
  | (simp [List.range_succ] <;> (repeat' split) <;> simp_all <;> fail "shapes do not broadcast"))

/-- Asymmetric broadcast: stretch `t` to `target` (a libtorch `expand` view,
    no copy). The fixed-side proof `Shape.BroadcastToCompatible s target` rules out targets
    that would themselves be stretched. -/
def broadcastTo {σ : StaticSpec} (t : Tensor σ) (target : Shape)
    (_h : Shape.BroadcastToCompatible σ.shape target := by broadcast_shape) :
    Tensor (σ.withShape target) :=
  Tensor.ofRaw! (RawTensor.expand! t.raw target)

/-! ## Reductions -/

def sumAll {σ : StaticSpec} (t : Tensor σ) : Tensor σ.sumSpec :=
  Tensor.ofRaw! (RawTensor.sum! t.raw none false)

/-- Maximum over a nonempty ordered tensor. -/
def maxAll {σ : StaticSpec} [DType.Ordered σ.dtype] (t : Tensor σ)
    (_nonempty : 0 < Shape.numel σ.shape := by numel_pos) :
    Tensor (σ.withShape #[]) :=
  Tensor.ofRaw! (RawTensor.maxAll! t.raw)

/-- Reduce one axis using libtorch's accumulation dtype. -/
def sumDim {σ : StaticSpec} (t : Tensor σ) (dim : Nat) (keepdim : Bool := false)
    (_axis : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range")) :
    Tensor (σ.sumSpec.withShape (Shape.reduce σ.shape dim keepdim)) :=
  Tensor.ofRaw! (RawTensor.sum! t.raw (some #[dim]) keepdim)

def meanAll {σ : StaticSpec} [DType.Mean σ.dtype] (t : Tensor σ) :
    Tensor (σ.withShape #[]) :=
  Tensor.ofRaw! (RawTensor.mean! t.raw none false)

/-! ## Shape ops (dtype/device-preserving) -/

/-- Reshape without changing the element count; an empty target creates a scalar.
Native code rejects extents not representable as signed 64-bit integers. -/
def reshape {σ : StaticSpec} (t : Tensor σ) (shape' : Shape)
    (_h : Shape.numel σ.shape = Shape.numel shape' := by
      first
      | exact of_decide_eq_true rfl
      | (simp +zetaDelta [Nat.mul_assoc, Nat.mul_comm, Nat.mul_left_comm] <;> omega)) :
    Tensor (σ.withShape shape') :=
  Tensor.ofRaw! (RawTensor.reshape! t.raw shape')

def slice {σ : StaticSpec} (t : Tensor σ) (dim : Nat) (start len : Nat)
    (_axis : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range"))
    (_bounds : start + len ≤ σ.shape[dim]'_axis := by first | exact of_decide_eq_true rfl | omega | (simp <;> omega)) :
    Tensor (σ.withShape (σ.shape.setIfInBounds dim len)) :=
  Tensor.ofRaw! (RawTensor.slice! t.raw dim start len)

def permute {σ : StaticSpec} (t : Tensor σ) (permutation : Array Nat)
    (_h : Shape.IsPermutation permutation σ.shape.size := by
      first | exact of_decide_eq_true rfl | (simp <;> fail "not a permutation of the axes")) :
    Tensor (σ.withShape (Shape.permute σ.shape permutation)) :=
  Tensor.ofRaw! (RawTensor.permute! t.raw permutation)

def transpose {σ : StaticSpec} (t : Tensor σ) (dim0 dim1 : Nat)
    (_h0 : dim0 < σ.shape.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range"))
    (_h1 : dim1 < σ.shape.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range")) :
    Tensor (σ.withShape (Shape.transpose σ.shape dim0 dim1)) :=
  Tensor.ofRaw! (RawTensor.transpose! t.raw dim0 dim1)

def transpose2d {m n : Nat} {d : DType} {dev : Device}
    (t : Tensor ⟨#[m, n], d, dev⟩) : Tensor ⟨#[n, m], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.transpose2d! t.raw)

def unsqueeze {σ : StaticSpec} (t : Tensor σ) (dim : Nat)
    (h : dim ≤ σ.shape.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range")) :
    Tensor (σ.withShape (Shape.unsqueeze σ.shape dim h)) :=
  Tensor.ofRaw! (RawTensor.unsqueeze! t.raw dim)

def squeeze {σ : StaticSpec} (t : Tensor σ) (dim : Nat)
    (_h : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | (simp <;> fail "axis out of range")) :
    Tensor (σ.withShape (Shape.squeeze σ.shape dim)) :=
  Tensor.ofRaw! (RawTensor.squeeze! t.raw dim)

/-- Discharges `Shape.CatCompatible` for shapes with symbolic dimensions; fails hard on
    a rank mismatch, an out-of-range axis or disagreeing extents. -/
macro "cat_shape" : tactic => `(tactic| first
  | exact of_decide_eq_true rfl
  | (simp <;> fail "incompatible cat shapes"))

def cat {s1 s2 : Shape} {d : DType} {dev : Device}
    (t1 : Tensor ⟨s1, d, dev⟩) (t2 : Tensor ⟨s2, d, dev⟩) (dim : Nat)
    (_h : Shape.CatCompatible s1 s2 dim := by cat_shape) :
    Tensor ⟨Shape.cat s1 s2 dim, d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.cat! t1.raw t2.raw dim)

/-- Stack a nonempty runtime list of equal vectors along a new leading axis; the
    result shape records the actual list length. -/
def stack1d {cols : Nat} {d : DType} {dev : Device}
    (tensors : Array (Tensor ⟨#[cols], d, dev⟩))
    (_nonempty : 0 < tensors.size := by first | exact of_decide_eq_true rfl | simp | omega) :
    Tensor ⟨#[tensors.size, cols], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.stack1d! (tensors.map Tensor.toTensor) 0)

/-- Vector-Jacobian product, checked against `x`'s spec. Saved intermediates
are released by default. As in PyTorch, omitted retention follows `createGraph`.
Unused inputs produce zero gradients; parameter gradient buffers are unchanged. -/
def grad {σ τ : StaticSpec} (y : Tensor τ) (x : Tensor σ) (dy : Tensor τ)
    (retainGraph : Option Bool := none) (createGraph : Bool := false) : IO (Tensor σ) := do
  let raw ← RawTensor.grad y.raw x.raw dy.raw
    (retainGraph.getD createGraph) createGraph
  pure (Tensor.ofRaw! raw)

/-- 1-D Float32 tensor from a host array; the result shape records the actual
    array length. -/
def fromFloatArray (arr : Array Float) : Tensor ⟨#[arr.size], .Float32, .CPU⟩ :=
  Tensor.ofRaw! (RawTensor.fromFloatArray arr)

/-- 1-D Int64 tensor from a host array; the result shape records the actual
    array length. -/
def fromInt64Array (arr : Array Int64) : Tensor ⟨#[arr.size], .Int64, .CPU⟩ :=
  Tensor.ofRaw! (RawTensor.fromInt64Array arr)

/-- Float32 tensor of `shape` from a host array whose length is known to match. -/
def fromFloatArrayShaped (arr : Array Float) (shape : Shape)
    (h : arr.size = Shape.numel shape) : Tensor ⟨shape, .Float32, .CPU⟩ :=
  (fromFloatArray arr).reshape shape (by rw [← h]; simp)

/-- Int64 tensor of `shape` from a host array whose length is known to match. -/
def fromInt64ArrayShaped (arr : Array Int64) (shape : Shape)
    (h : arr.size = Shape.numel shape) : Tensor ⟨shape, .Int64, .CPU⟩ :=
  (fromInt64Array arr).reshape shape (by rw [← h]; simp)

/-- Float32 tensor of `shape` from host data, rejecting a length mismatch where the data enters. -/
def fromFloatArrayAs? (arr : Array Float) (shape : Shape) : Except String (Tensor ⟨shape, .Float32, .CPU⟩) :=
  if h : arr.size = Shape.numel shape then .ok (fromFloatArrayShaped arr shape h)
  else .error s!"expected {Shape.numel shape} values for shape {shape}, got {arr.size}"

/-- Int64 tensor of `shape` from host data, rejecting a length mismatch where the data enters. -/
def fromInt64ArrayAs? (arr : Array Int64) (shape : Shape) : Except String (Tensor ⟨shape, .Int64, .CPU⟩) :=
  if h : arr.size = Shape.numel shape then .ok (fromInt64ArrayShaped arr shape h)
  else .error s!"expected {Shape.numel shape} values for shape {shape}, got {arr.size}"

/-- Top-k filter over logits (entries outside the top k become -inf), spec-preserving. -/
def topKFilter {σ : StaticSpec} [DType.RealFloating σ.dtype] (logits : Tensor σ) (k : PosNat)
    (_rank : 0 < σ.shape.size := by
      first | exact of_decide_eq_true rfl | omega | (simp <;> fail "a scalar has no last axis")) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.topKFilter! logits.raw k.val)

/-- Top-p (nucleus) filter over logits, spec-preserving. -/
def topPFilter {σ : StaticSpec} [DType.RealFloating σ.dtype] (logits : Tensor σ) (p : Float)
    (_rank : 0 < σ.shape.size := by
      first | exact of_decide_eq_true rfl | omega | (simp <;> fail "a scalar has no last axis")) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.topPFilter! logits.raw p)

/-- Elementwise equality with a scalar: Bool tensor of the same shape. -/
def eqScalar {s : Shape} {d : DType} {dev : Device} (t : Tensor ⟨s, d, dev⟩) (scalar : Int64) :
    Tensor ⟨s, .Bool, dev⟩ :=
  Tensor.ofRaw! (RawTensor.eqScalar t.raw scalar)

/-- The value of a scalar whose dtype holds only `Int64` values. -/
def itemInt {d : DType} {dev : Device} (t : Tensor ⟨#[], d, dev⟩)
    (_fits : d.fitsInt64 = true := by first | rfl | decide) : Int64 :=
  RawTensor.itemInt! t.raw

def whereSelect {s : Shape} {l r result : DType} {dev : Device}
    [DType.Promotes l r result]
    (condition : Tensor ⟨s, .Bool, dev⟩) (x : Tensor ⟨s, l, dev⟩)
    (y : Tensor ⟨s, r, dev⟩) : Tensor ⟨s, result, dev⟩ :=
  Tensor.ofRaw! (RawTensor.whereSelect! condition.raw x.raw y.raw)

/-- Elementwise logical negation of a Bool tensor. -/
def logicalNot {s : Shape} {dev : Device} (t : Tensor ⟨s, .Bool, dev⟩) :
    Tensor ⟨s, .Bool, dev⟩ :=
  Tensor.ofRaw! (RawTensor.logicalNot t.raw)

/-- Elementwise logical conjunction of two Bool tensors. -/
def logicalAnd {s : Shape} {dev : Device} (a b : Tensor ⟨s, .Bool, dev⟩) :
    Tensor ⟨s, .Bool, dev⟩ :=
  Tensor.ofRaw! (RawTensor.logicalAnd! a.raw b.raw)

/-- Elementwise logical disjunction of two Bool tensors. -/
def logicalOr {s : Shape} {dev : Device} (a b : Tensor ⟨s, .Bool, dev⟩) :
    Tensor ⟨s, .Bool, dev⟩ :=
  logicalNot (logicalAnd (logicalNot a) (logicalNot b))

/-- All-close predicate over two tensors of the same spec. -/
def allclose {σ : StaticSpec} [DType.FloatingOrComplex σ.dtype] (a b : Tensor σ) (rtol : Float := 1e-05) (atol : Float := 1e-08) :
    Bool :=
  RawTensor.allclose! a.raw b.raw rtol atol

/-- Whether the tensor is an autograd leaf. -/
def isLeaf {σ : StaticSpec} (t : Tensor σ) : Bool :=
  RawTensor.isLeaf t.raw

/-- Log-softmax for standard real floating tensors. -/
def logSoftmax {σ : StaticSpec} (t : Tensor σ) (dim : Nat := σ.shape.size - 1)
    (_real : σ.dtype.isRealFloating = true := by first | rfl | exact DType.isRealFloating_of_realFloating | decide)
    (_axis : dim < σ.shape.size := by first | exact of_decide_eq_true rfl | omega | (simp <;> fail "axis out of range")) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.logSoftmax! t.raw dim)

/-- Backward from a scalar loss (gradient = 1.0). Saved intermediates are released
by default; omitted retention follows `createGraph`, as in PyTorch. -/
def backwardLoss {d : DType} {dev : Device} (loss : Tensor ⟨#[], d, dev⟩)
    (retainGraph : Option Bool := none) (createGraph : Bool := false) : IO Unit :=
  RawTensor.backwardLoss loss.raw (retainGraph.getD createGraph) createGraph

/-! ## Autograd and fused layer primitives -/

def detach {σ : StaticSpec} (t : Tensor σ) : Tensor σ :=
  Tensor.ofRaw! (RawTensor.detach t.raw)

/-- Read a detached gradient snapshot that remains stable across later backward,
    clipping, and zeroing operations. Missing gradients produce zeros. -/
def gradOf {σ : StaticSpec} (t : Tensor σ) : IO (Tensor σ) := do
  let raw ← RawTensor.gradOf t.raw
  pure (Tensor.ofRaw! raw)

/-- Clear accumulated gradients. The default releases the gradient and breaks
cycles created by higher-order backward. Pass false to zero an existing buffer. -/
def zeroGrad {σ : StaticSpec} (t : Tensor σ) (setToNone : Bool := true) : IO Unit :=
  RawTensor.zeroGrad t.raw setToNone


/-- Change the autograd flag without changing other aliases. Creating mutable
    gradient identity is effectful, even when the tensor values are equal. -/
def setRequiresGrad {σ : StaticSpec} (t : Tensor σ) (requiresGrad : Bool) :
    IO (Tensor σ) := do
  pure (Tensor.ofRaw! (← RawTensor.setRequiresGrad t.raw requiresGrad))

/-- Create an independent trainable leaf. Detaching first ensures fresh gradient
    identity even when the source is already a parameter. -/
def parameter {σ : StaticSpec} (t : Tensor σ) : IO (Tensor σ) :=
  setRequiresGrad (detach t) true

/-- Fused affine for 3D input: `x @ Wᵀ + b`. -/
def affine3d {batch seq inDim outDim : Nat} {d : DType} {dev : Device} [DType.FloatingOrComplex d]
    (x : Tensor ⟨#[batch, seq, inDim], d, dev⟩)
    (weight : Tensor ⟨#[outDim, inDim], d, dev⟩)
    (bias : Tensor ⟨#[outDim], d, dev⟩) :
    Tensor ⟨#[batch, seq, outDim], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.affine3d! x.raw weight.raw bias.raw)

/-- Fused layer normalization over the last dimension, preserving the spec. -/
def layerNorm {batch seq n : Nat} {d : DType} {dev : Device} [DType.RealFloating d]
    (x : Tensor ⟨#[batch, seq, n], d, dev⟩)
    (weight : Tensor ⟨#[n], d, dev⟩)
    (bias : Tensor ⟨#[n], d, dev⟩) (eps : Float := 1e-5) :
    Tensor ⟨#[batch, seq, n], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.layerNorm! x.raw weight.raw bias.raw eps)

/-- Weighted RMS normalization over the last dimension.

The runtime computes in Float32 before multiplying the weight. A non-scalar
Float64 weight promotes the result; a scalar weight follows weak scalar
promotion. The weight must broadcast to the input shape without expanding it.
Cast the result back explicitly for HF-style dtype restoration. -/
def rmsNormWeighted {σ : StaticSpec} {w : Shape} {result : DType}
    [TensorSpec.Promotes ⟨σ.shape, .Float32⟩ ⟨w, σ.dtype⟩ result]
    (x : Tensor σ) (weight : Tensor (σ.withShape w)) (eps : Float := 1e-6)
    (_float : σ.dtype.isFloating = true := by first | rfl | decide)
    (_rank : 0 < σ.shape.size := by simp)
    (_weight : Shape.BroadcastToCompatible w σ.shape := by broadcast_shape) :
    Tensor (σ.withDType (TensorSpec.pointwiseDType ⟨σ.shape, .Float32⟩ ⟨w, σ.dtype⟩)) :=
  Tensor.ofRaw! (RawTensor.rmsNormWeighted! x.raw weight.raw eps)

end Tensor

/-- Top-k sampling filter size; `none` keeps every token. -/
abbrev TopK := Option PosNat

namespace TopK

/-- The `k` largest logits, or all of them for `none`. -/
def filter {σ : StaticSpec} [DType.RealFloating σ.dtype] (topK : TopK) (logits : Tensor σ)
    (rank : 0 < σ.shape.size := by
      first | exact of_decide_eq_true rfl | omega | (simp <;> fail "a scalar has no last axis")) : Tensor σ :=
  match topK with
  | none => logits
  | some k => logits.topKFilter k rank

end TopK

/-! ## Checked broadcasting operators

`+`/`-`/`*`/`/` stay same-shape (resolved by unification). Broadcasting
gets its own operators, which expand to `addB`/`subB`/`mulB`/`divB` —
unlike typeclass instances, notation produces a plain application, so the
broadcastability auto-param IS discharged and incompatible shapes fail to
compile. (A broadcasting `HAdd` instance cannot be guarded: instance
resolution never runs auto-param tactics.) -/

@[inherit_doc Tensor.addB] scoped infixl:65 " +ᵇ " => Tensor.addB
@[inherit_doc Tensor.subB] scoped infixl:65 " -ᵇ " => Tensor.subB
@[inherit_doc Tensor.mulB] scoped infixl:70 " *ᵇ " => Tensor.mulB
@[inherit_doc Tensor.divB] scoped infixl:70 " /ᵇ " => Tensor.divB

end Tyr

namespace Tyr.Tensor

/-- Positive length, stride, dilation and kernel, with the dilated window fitting
the padded input. -/
def ConvValid (length kernel stride padding dilation : Nat) : Prop :=
  0 < length ∧ 0 < stride ∧ 0 < dilation ∧ 0 < kernel ∧ dilation * (kernel - 1) + 1 ≤ length + 2 * padding

instance (length kernel stride padding dilation : Nat) :
    Decidable (ConvValid length kernel stride padding dilation) := by
  unfold ConvValid; infer_instance

/-- Discharges `ConvValid` for literal parameters, or from facts in scope. -/
macro "conv_valid" : tactic => `(tactic| first
  | exact of_decide_eq_true rfl
  | assumption
  | (refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> omega))

/-- One-dimensional convolution without bias. -/
def conv1d {batch inChannels outChannels length kernel : Nat}
    {d : DType} {dev : Device} [DType.FloatingOrComplex d] [NeZero inChannels] [NeZero outChannels]
    (input : Tensor ⟨#[batch, inChannels, length], d, dev⟩)
    (weight : Tensor ⟨#[outChannels, inChannels, kernel], d, dev⟩)
    (stride : Nat := 1) (padding : Nat := 0) (dilation : Nat := 1)
    (_valid : ConvValid length kernel stride padding dilation := by conv_valid) :
    Tensor ⟨#[batch, outChannels, Shape.convLength length kernel stride padding dilation], d, dev⟩ :=
  Tensor.ofRaw! (RawTensor.conv1d! input.raw weight.raw stride padding dilation)

/-- Copy tensor values to a host Float array through the native conversion. -/
def toFloatArray {σ : StaticSpec} (t : Tensor σ) : Array Float :=
  RawTensor.toFloatArray t.raw

/-- Whether any Boolean entry is true. -/
def any {s : Shape} {dev : Device} (t : Tensor ⟨s, .Bool, dev⟩) : Bool :=
  RawTensor.any t.raw
/-- Copy integral tensor values to host UInt64 values. -/
def toUInt64Array {s : Shape} {dev : Device}
    (t : Tensor ⟨s, .Int64, dev⟩) : Array UInt64 :=
  RawTensor.toUInt64Array t.raw
/-- Integral tensor values as host values, one per element. The native
conversion returns one value per element; another count aborts with a report. -/
def toUInt64Vector {s : Shape} {dev : Device}
    (t : Tensor ⟨s, .Int64, dev⟩) : Vector UInt64 (Shape.numel s) :=
  let values := toUInt64Array t
  if h : values.size = Shape.numel s then ⟨values, h⟩
  else nativeInvariantFailure s!"{decl_name%}: {values.size} values for {Shape.numel s} elements"

/-- Tensor values as host floats, one per element. The native conversion
returns one value per element; another count aborts with a report. -/
def toFloatVector {σ : StaticSpec} (t : Tensor σ) : Vector Float (Shape.numel σ.shape) :=
  let values := toFloatArray t
  if h : values.size = Shape.numel σ.shape then ⟨values, h⟩
  else nativeInvariantFailure s!"{decl_name%}: {values.size} values for {Shape.numel σ.shape} elements"

/-- Integral tensor values as host indices below `bound`; an error names the
first value outside `[0, bound)`. -/
def toFinArray? {s : Shape} {dev : Device} (bound : Nat)
    (t : Tensor ⟨s, .Int64, dev⟩) : Except String (Array (Fin bound)) :=
  (toUInt64Array t).mapM fun v =>
    if h : v.toNat < bound then pure ⟨v.toNat, h⟩ else
      throw s!"index {v.toInt64} outside [0, {bound})"
/-- Uniform integral samples in the half-open interval `[low, high)`. -/
def randint (low high : Int64) (shape : Shape) (device : Device := .CPU)
    (_range : low < high := by decide) :
    IO (Tensor { shape := shape, dtype := .Int64, device }) := do
  let raw ← RawTensor.randint low high shape device
  pure (Tensor.ofRaw! raw)

/-- Uniform integral samples in `[0, n)`. A bound above the largest `Int64`
aborts with a report. -/
def randintBelow (n : PosNat) (shape : Shape) (device : Device := .CPU) :
    IO (Tensor { shape := shape, dtype := .Int64, device }) := do
  if n.val > Int64.maxValue.toInt.toNat then
    nativeInvariantFailure s!"{decl_name%}: the bound {n.val} exceeds the largest Int64"
  else
    let raw ← RawTensor.randint 0 n.val.toInt64 shape device
    pure (Tensor.ofRaw! raw)

/-- Uniform samples in `[0, 1)`. -/
def rand (shape : Shape) (device : Device := .CPU) (dtype : DType := .Float32) [DType.RealFloating dtype] :
    IO (Tensor { device, shape, dtype }) := do
  let support ← dtype.acquireConstantSupport device
  let _ := support.down
  uniformLike (Tensor.zerosFor { shape, dtype, device })

/-- A Bool vector of `false`. -/
def falseMask {n : Nat} (device : Device) : Tensor { device := device, shape := #[n], dtype := .Bool } :=
  Tensor.eqScalar ((Tensor.fullInt #[n] 0).to device) 1

end Tyr.Tensor
