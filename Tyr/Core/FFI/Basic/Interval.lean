/-!
# Tyr.Core.FFI.Basic.Interval

`Interval`, finite `Float` bounds `lo ≤ hi`. Only the functions of this module
build one, each from bounds it has checked or that hold by construction.
-/

namespace Tyr

/-- Finite bounds `lo ≤ hi`. -/
structure Interval where
  private mk ::
  lo : Float
  hi : Float
  deriving Repr, BEq

namespace Interval

/-- `[0, 1]`. -/
def unit : Interval := ⟨0.0, 1.0⟩

instance : Inhabited Interval := ⟨unit⟩

/-- `[lo, hi]` if both bounds are finite and `lo ≤ hi`. -/
def ofBounds? (lo hi : Float) : Except String Interval :=
  if lo.isFinite && hi.isFinite && lo ≤ hi then .ok ⟨lo, hi⟩
  else .error s!"expected finite bounds lo ≤ hi, got [{lo}, {hi}]"

instance : ToString Interval := ⟨fun i => s!"[{i.lo}, {i.hi}]"⟩

end Interval

end Tyr
