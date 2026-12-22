import Tyr.Lib.Manifolds.Basic
import Tyr.Lib.Manifolds.Embedded
import Tyr.Lib.Manifolds.Sphere
import Tyr.Lib.Manifolds.Stiefel
import Tyr.Lib.Manifolds.Orthogonal
import Tyr.Lib.Manifolds.Grassmann
import Tyr.Lib.Manifolds.Oblique
import Tyr.Lib.Manifolds.Positive
import Tyr.Lib.Manifolds.PoincareBall
import Tyr.Lib.Manifolds.PositiveDefinite
import Tyr.Lib.Manifolds.PSD
import Tyr.Lib.Manifolds.FixedRank
import Tyr.Lib.Manifolds.Hyperbolic

/-!
# Tyr.Lib.Manifolds

`Tyr.Lib.Manifolds` is the umbrella import for manifold geometry support in Tyr.
It re-exports the core manifold interfaces plus every concrete manifold family
currently shipped under `Tyr/Lib/Manifolds`, so geometry-aware optimization and
constrained parameterization code can depend on a single import.

## Major Components

- [`Basic`](##Tyr.Lib.Manifolds.Basic): foundational manifold/typeclass definitions.
- [`Embedded`](##Tyr.Lib.Manifolds.Embedded): embedded-manifold interface for ambient/tangent projections.
- [`Sphere`](##Tyr.Manifolds.Sphere): unit-norm vectors in Euclidean space.
- [`Stiefel`](##Tyr.Manifolds.Stiefel): orthonormal-column matrix manifold geometry.
- [`Orthogonal`](##Tyr.Manifolds.Orthogonal): orthogonal-group manifold utilities.
- [`Grassmann`](##Tyr.Manifolds.Grassmann): subspace-valued manifold representation.
- [`Oblique`](##Tyr.Manifolds.Oblique): matrices with unit-norm columns.
- [`Positive`](##Tyr.Manifolds.Positive): elementwise-positive matrices.
- [`PositiveDefinite`](##Tyr.Lib.Manifolds.PositiveDefinite): symmetric positive definite matrix geometry.
- [`PSD`](##Tyr.Lib.Manifolds.PSD): fixed-rank PSD factor and elliptope manifolds.
- [`FixedRank`](##Tyr.Lib.Manifolds.FixedRank): matrices of bounded rank held as two factors.
- [`PoincareBall`](##Tyr.Manifolds.PoincareBall): hyperbolic geometry in the ball model.
- [`Hyperbolic`](##Tyr.Manifolds.Hyperbolic): hyperboloid-model hyperbolic geometry.

## Scope

Use this module when you want full manifold support through one import.
Geometry-specialized code can import individual manifold modules directly.
-/
