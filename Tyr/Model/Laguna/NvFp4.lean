/-
  Tyr/Model/Laguna/NvFp4.lean

  NVFP4 dequantization for the poolside Laguna-S-2.1-NVFP4 checkpoint
  (compressed-tensors `nvfp4-pack-quantized` format).

  Format (verified against the real checkpoint):
  - `weight_packed`: U8 `[out, in/2]`, two E2M1 values per byte along dim -1;
    LOW nibble = element `2i`, HIGH nibble = element `2i+1`.
  - `weight_scale`: F8_E4M3 `[out, in/16]`, one scale per 16-element group
    along the input dim.
  - `weight_global_scale`: F32 scalar (one per expert for stacked banks).
  - Dequant: `W[i,j] = e2m1(nibble) * (scale[i, j/16].to(float32) / globalScale)`.
    E2M1: bits 0-2 index into magnitudes `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`,
    bit 3 is the sign.

  Implementation notes:
  - Nibble unpacking uses a byte-level lookup table (`e2m1LutLo`/`e2m1LutHi`,
    256 F32 entries each) plus an embedding gather, avoiding per-element bit
    math (`index_select_1d` would be the natural choice but its FFI binding is
    ABI-mismatched and segfaults; see `dequantCore`).
  - F8_E4M3 scales are cast to F32 with the libtorch `.to(kFloat32)` cast
    (`toFloat'`), which handles float8 dtypes in this vendored build.
  - The arithmetic is done in F32 in the same op order as the reference
    (`e2m1 * (scale / global)`), then rounded once to BF16, so results are
    bitwise-identical to a PyTorch F32 dequant followed by `.to(bfloat16)`.
-/
import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices

namespace Tyr.Laguna.NVFP4

variable {device : Device}
/-- E2M1 magnitude table indexed by the low 3 bits of a nibble. -/
private def e2m1Magnitudes : Array Float :=
  #[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

/-- Decode one E2M1 nibble (bits 0-2 magnitude index, bit 3 sign). -/
private def e2m1Value (nibble : Nat) : Float :=
  let mag := e2m1Magnitudes.getD (nibble % 8) 0.0
  if nibble >= 8 then -mag else mag

/-- F32 lookup table for the LOW nibble (element `2i`) of each byte. -/
private def e2m1LutLo : Tensor { device := .CPU, shape := #[256], dtype := .Float32 } :=
  (Tensor.fromFloatArray (Array.ofFn (n := 256) fun b => e2m1Value (b.val % 16))).reshape #[256] (by simp)

/-- F32 lookup table for the HIGH nibble (element `2i+1`) of each byte. -/
private def e2m1LutHi : Tensor { device := .CPU, shape := #[256], dtype := .Float32 } :=
  (Tensor.fromFloatArray (Array.ofFn (n := 256) fun b => e2m1Value (b.val / 16))).reshape #[256] (by simp)

/-- Shared dequant kernel.

    - `packed`: U8 tensor, runtime shape `[lead, out, in/2]`
    - `scales`: F8_E4M3 tensor, runtime shape `[lead, out, in/16]`
    - `globalB`: F32 tensor broadcastable against `[lead, 1, 1, 1]`
      (i.e. one global scale per leading slice)

    Returns BF16 tensor of runtime shape `[lead, out, in]`. -/
private def dequantCore {sd : DType}
    (lead outFeatures inFeatures : Nat)
    (packed : Tensor { device := device, shape := #[lead, outFeatures, inFeatures / 2], dtype := .UInt8 })
    (scales : Tensor { device := device, shape := #[lead, outFeatures, inFeatures / 16], dtype := sd })
    (globalB : Tensor { device := device, shape := #[lead, 1, 1, 1], dtype := .Float32 })
    : IO (Tensor { device := device, shape := #[lead, outFeatures, inFeatures], dtype := .BFloat16 }) := do
  let ⟨h16⟩ ← if h : 16 ∣ inFeatures then pure (PLift.up h) else
    throw <| IO.userError
      s!"nvfp4.dequantCore: inFeatures={inFeatures} not divisible by 16"
  have h2 : 2 ∣ inFeatures := Nat.dvd_trans (by decide) h16
  let numGroups := inFeatures / 16
  let numPacked := lead * outFeatures * (inFeatures / 2)
  let device := packed.device
  let lutLo := (e2m1LutLo.to device).reshape #[256, 1]
  let lutHi := (e2m1LutHi.to device).reshape #[256, 1]
  let idx := Indices.ofBytes (packed.reshape #[numPacked])
  let lo := (Tensor.embedding1d idx lutLo).reshape #[numPacked, 1]
  let hi := (Tensor.embedding1d idx lutHi).reshape #[numPacked, 1]
  let pairs := Tensor.cat lo hi 1
  let vals4 := pairs.reshape #[lead, outFeatures, numGroups, 16]
    (by simp +zetaDelta [Nat.mul_assoc, Nat.div_mul_cancel h2, Nat.div_mul_cancel h16])
  let scalesF := scales.toFloat32.reshape #[lead, outFeatures, numGroups, 1]
  -- Preserve reference rounding: divide in F32, multiply in F32, then cast once.
  let globalExpanded := Tensor.broadcastTo globalB #[lead, outFeatures, numGroups, 1]
  let scaleDiv := scalesF / globalExpanded
  let prod4 := (Tensor.broadcastTo scaleDiv #[lead, outFeatures, numGroups, 16]) * vals4
  pure (prod4.reshape #[lead, outFeatures, inFeatures]
    (by simp +zetaDelta [Nat.mul_assoc, Nat.div_mul_cancel h16])).toBFloat16

/-- Validate the caller's indexed input shape before reshaping a packed bank. -/
private def checkShape {s : Shape} {d : DType}
    (name : String) (_tensor : Tensor { device := device, shape := s, dtype := d }) (expected : Shape) :
    IO (PLift (s = expected)) := do
  if h : s = expected then pure ⟨h⟩ else
    throw <| IO.userError s!"nvfp4: {name} must have shape {expected}, got {s}"

private def checkBytes {s : Shape} {d : DType} (_packed : Tensor { device := device, shape := s, dtype := d }) :
    IO (PLift (d = .UInt8)) :=
  if h : d = .UInt8 then pure (PLift.up h) else
    throw <| IO.userError s!"nvfp4: packed values must be UInt8, got {d}"

/-- Dequantize an NVFP4 matrix into a shape- and BF16-indexed result.
Packed values must be UInt8; float8 scales retain their actual checkpoint dtype.
Shapes are validated before any reshape. Global scale must contain one value. -/
def dequantMatrix {ps ss gs : Shape} {pd sd gd : DType}
    (packed : Tensor { device := device, shape := ps, dtype := pd }) (scales : Tensor { device := device, shape := ss, dtype := sd }) (globalScale : Tensor { device := device, shape := gs, dtype := gd })
    (outFeatures inFeatures : Nat)
    : IO (Tensor { device := device, shape := #[outFeatures, inFeatures], dtype := .BFloat16 }) := do
  let ⟨hp⟩ ← checkShape "packed" packed #[outFeatures, inFeatures / 2]
  let ⟨hpd⟩ ← checkBytes packed
  let packed : Tensor { device := device, shape := ps, dtype := .UInt8 } := hpd ▸ packed
  let ⟨hs⟩ ← checkShape "scales" scales #[outFeatures, inFeatures / 16]
  let ⟨hg⟩ ← if h : gs = #[] ∨ gs = #[1] then pure (PLift.up h) else
    throw <| IO.userError s!"nvfp4: global scale must be scalar or [1], got {gs}"
  let globalB := globalScale.toFloat32.reshape #[1, 1, 1, 1] (by rcases hg with rfl | rfl <;> simp)
  let packed3 := packed.reshape #[1, outFeatures, inFeatures / 2] (by subst hp; simp)
  let scales3 := scales.reshape #[1, outFeatures, inFeatures / 16] (by subst hs; simp)
  let out3 ← dequantCore 1 outFeatures inFeatures packed3 scales3 globalB
  pure (out3.reshape #[outFeatures, inFeatures])

/-- Dequantize an NVFP4 expert bank, preserving expert and matrix dimensions. -/
def dequantBank {ps ss gs : Shape} {pd sd gd : DType}
    (packed : Tensor { device := device, shape := ps, dtype := pd }) (scales : Tensor { device := device, shape := ss, dtype := sd }) (globalScale : Tensor { device := device, shape := gs, dtype := gd })
    (numExperts outFeatures inFeatures : Nat)
    : IO (Tensor { device := device, shape := #[numExperts, outFeatures, inFeatures], dtype := .BFloat16 }) := do
  let ⟨hp⟩ ← checkShape "packed" packed #[numExperts, outFeatures, inFeatures / 2]
  let ⟨hpd⟩ ← checkBytes packed
  let packed : Tensor { device := device, shape := ps, dtype := .UInt8 } := hpd ▸ packed
  let ⟨hs⟩ ← checkShape "scales" scales #[numExperts, outFeatures, inFeatures / 16]
  let ⟨hg⟩ ← checkShape "global scale" globalScale #[numExperts]
  let globalB := globalScale.toFloat32.reshape #[numExperts, 1, 1, 1] (by subst hg; simp)
  dequantCore numExperts outFeatures inFeatures
    (packed.reshape #[numExperts, outFeatures, inFeatures / 2] (by subst hp; simp))
    (scales.reshape #[numExperts, outFeatures, inFeatures / 16] (by subst hs; simp)) globalB

end Tyr.Laguna.NVFP4
