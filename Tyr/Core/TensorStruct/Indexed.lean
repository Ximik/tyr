import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Cast
import Tyr.Core.TensorStruct.Schema

/-!
# Index-determined containers

`Select α β b` holds an `α` when `b` is `false` and a `β` when `b` is `true`.
`When α b` is the case with nothing on `false`.

`DVector α` holds one value per position of `Fin n`; the value at position `i`
has type `α i`.

Two values of the same type have the same structure, so `zipWith` pairs their
contents element for element.
-/

namespace Tyr

inductive Select (onFalse onTrue : Type) : Bool → Type where
  | ofFalse : onFalse → Select onFalse onTrue false
  | ofTrue : onTrue → Select onFalse onTrue true

namespace Select

variable {α β α' β' : Type} {b : Bool}

/-- Run the action that `b` selects. -/
def build {m : Type → Type} [Monad m] : (b : Bool) → m α → m β → m (Select α β b)
  | false, onFalse, _ => .ofFalse <$> onFalse
  | true, _, onTrue => .ofTrue <$> onTrue

instance [TensorStruct α] [TensorStruct β] : TensorStruct (Select α β b) where
  map f
    | .ofFalse x => .ofFalse (TensorStruct.map f x)
    | .ofTrue x => .ofTrue (TensorStruct.map f x)
  mapM f
    | .ofFalse x => return .ofFalse (← TensorStruct.mapM f x)
    | .ofTrue x => return .ofTrue (← TensorStruct.mapM f x)
  fold f init
    | .ofFalse x => TensorStruct.fold f init x
    | .ofTrue x => TensorStruct.fold f init x

instance {P : StaticSpec → Prop} [TensorStructFor P α] [TensorStructFor P β] :
    TensorStructFor P (Select α β b) where
  map f
    | .ofFalse x => .ofFalse (TensorStructFor.map f x)
    | .ofTrue x => .ofTrue (TensorStructFor.map f x)
  mapM f
    | .ofFalse x => return .ofFalse (← TensorStructFor.mapM f x)
    | .ofTrue x => return .ofTrue (← TensorStructFor.mapM f x)
  fold f init
    | .ofFalse x => TensorStructFor.fold f init x
    | .ofTrue x => TensorStructFor.fold f init x

instance {P : StaticSpec → Prop} [TensorStructZip P α] [TensorStructZip P β] :
    TensorStructZip P (Select α β b) where
  zipWith f
    | .ofFalse x, .ofFalse y => .ofFalse (TensorStructZip.zipWith f x y)
    | .ofTrue x, .ofTrue y => .ofTrue (TensorStructZip.zipWith f x y)

instance [TensorTreeCast α α'] [TensorTreeCast β β'] :
    TensorTreeCast (Select α β b) (Select α' β' b) where
  castAt path
    | .ofFalse x => return .ofFalse (← TensorTreeCast.castAt path x)
    | .ofTrue x => return .ofTrue (← TensorTreeCast.castAt path x)

instance [ToTensorStructSchema α] [ToTensorStructSchema β] : ToTensorStructSchema (Select α β b) where
  describeLeaves
    | .ofFalse x, path => ToTensorStructSchema.describeLeaves x path
    | .ofTrue x, path => ToTensorStructSchema.describeLeaves x path

instance [TensorStructFlatten α] [TensorStructFlatten β] : TensorStructFlatten (Select α β b) where
  flattenAt
    | .ofFalse x, path, selection => TensorStructFlatten.flattenAt x path selection
    | .ofTrue x, path, selection => TensorStructFlatten.flattenAt x path selection
  rebuildAt
    | .ofFalse x, path, selection, leaves => return .ofFalse (← TensorStructFlatten.rebuildAt x path selection leaves)
    | .ofTrue x, path, selection, leaves => return .ofTrue (← TensorStructFlatten.rebuildAt x path selection leaves)

instance [TensorStructBuild α] [TensorStructBuild β] : TensorStructBuild (Select α β b) where
  buildAt leaf path := build b (TensorStructBuild.buildAt leaf path) (TensorStructBuild.buildAt leaf path)

end Select

/-- An `α` when `b` holds, nothing otherwise. -/
abbrev When (α : Type) (b : Bool) := Select Unit α b

namespace When

variable {α β γ : Type} {b : Bool}

@[match_pattern] abbrev none : When α false := .ofFalse ()

@[match_pattern] abbrev some (x : α) : When α true := .ofTrue x

/-- Run `x` when `b` holds. -/
def build {m : Type → Type} [Monad m] (b : Bool) (x : m α) : m (When α b) :=
  Select.build b (pure ()) x

def mapM {m : Type → Type} [Monad m] (f : α → m β) (x : When α b) : m (When β b) :=
  match b, x with
  | false, .none => pure .none
  | true, .some x => return .some (← f x)

def map (f : α → β) (x : When α b) : When β b :=
  Id.run (x.mapM fun x => pure (f x))

def zipWith (f : α → β → γ) (x : When α b) (y : When β b) : When γ b :=
  match b, x, y with
  | false, .none, .none => .none
  | true, .some x, .some y => .some (f x y)

def toOption (x : When α b) : Option α :=
  match b, x with
  | false, .none => Option.none
  | true, .some x => Option.some x

end When

/-- The values at positions `start, start + 1, …, n - 1`; the value at `i` has type `α i`. -/
inductive DVector.From {n : Nat} (α : Fin n → Type) : Nat → Type where
  | nil {start : Nat} (h : n ≤ start) : DVector.From α start
  | cons {start : Nat} (h : start < n) : α ⟨start, h⟩ → DVector.From α (start + 1) → DVector.From α start

/-- One value per position of `Fin n`; the value at `i` has type `α i`. -/
abbrev DVector {n : Nat} (α : Fin n → Type) := DVector.From α 0

namespace DVector.From

variable {n : Nat} {α β : Fin n → Type}

/-- Run `f` at `start, start + 1, …` in order and collect the results. -/
def ofFnM {m : Type → Type} [Monad m] (f : (i : Fin n) → m (α i)) (start : Nat) : m (From α start) :=
  if h : start < n then do
    let head ← f ⟨start, h⟩
    pure (.cons h head (← ofFnM f (start + 1)))
  else
    pure (.nil (by omega))
termination_by n - start

def mapM {m : Type → Type} [Monad m] (f : (i : Fin n) → α i → m (β i)) {start : Nat} :
    From α start → m (From β start)
  | .nil h => pure (.nil h)
  | .cons h head tail => do
    let head ← f _ head
    pure (.cons h head (← mapM f tail))

def map (f : (i : Fin n) → α i → β i) {start : Nat} (xs : From α start) : From β start :=
  Id.run (xs.mapM fun i x => pure (f i x))

def zipWith {γ : Fin n → Type} (f : (i : Fin n) → α i → β i → γ i) {start : Nat} :
    From α start → From β start → From γ start
  | .nil h, _ => .nil h
  | .cons h x xs, .cons _ y ys => .cons h (f _ x y) (zipWith f xs ys)
  | .cons h _ _, .nil h' => absurd h (by omega)

/-- `zipWith` threading `s` through the pairs in order. Each element is an
argument of `f`, not held by a pending action, so the only reference to an
element of vectors held once reaches `f` as the only reference. -/
def zipWithAccum {σ : Type} {γ : Fin n → Type} (f : (i : Fin n) → σ → α i → β i → σ × γ i) (s : σ)
    {start : Nat} : From α start → From β start → σ × From γ start
  | .nil h, _ => (s, .nil h)
  | .cons h x xs, .cons _ y ys =>
    let (s, head) := f _ s x y
    let (s, tail) := zipWithAccum f s xs ys
    (s, .cons h head tail)
  | .cons h _ _, .nil h' => absurd h (by omega)

/-- Fold in order; `f` receives each element's position. -/
def foldlM {m : Type → Type} [Monad m] {γ : Type} (f : γ → (i : Fin n) → α i → m γ) (init : γ)
    {start : Nat} : From α start → m γ
  | .nil _ => pure init
  | .cons _ head tail => do foldlM f (← f init _ head) tail

def foldl {γ : Type} (f : γ → (i : Fin n) → α i → γ) (init : γ) {start : Nat} (xs : From α start) : γ :=
  Id.run (xs.foldlM (fun acc i x => pure (f acc i x)) init)

/-- `map` threading `s` through the elements in order. Each element is an
argument of `f`, not held by a pending action, so the only reference to an
element of a vector held once reaches `f` as the only reference. -/
def mapAccum {σ : Type} (f : (i : Fin n) → σ → α i → σ × β i) (s : σ) {start : Nat} :
    From α start → σ × From β start
  | .nil h => (s, .nil h)
  | .cons h x xs =>
    let (s, head) := f _ s x
    let (s, tail) := mapAccum f s xs
    (s, .cons h head tail)

/-- The element at `i`. -/
def get {start : Nat} : From α start → (i : Fin n) → start ≤ i.val → α i
  | .nil h, i, _ => absurd i.isLt (by omega)
  | .cons h head tail, i, hi =>
    if heq : start = i.val then (Fin.ext heq : (⟨start, h⟩ : Fin n) = i) ▸ head
    else tail.get i (by omega)

instance {start : Nat} [∀ i, TensorStruct (α i)] : TensorStruct (From α start) where
  map f xs := xs.map fun _ x => TensorStruct.map f x
  mapM f xs := xs.mapM fun _ x => TensorStruct.mapM f x
  fold f init xs := xs.foldl (fun acc _ x => TensorStruct.fold f acc x) init

instance {P : StaticSpec → Prop} {start : Nat} [∀ i, TensorStructFor P (α i)] :
    TensorStructFor P (From α start) where
  map f xs := xs.map fun _ x => TensorStructFor.map f x
  mapM f xs := xs.mapM fun _ x => TensorStructFor.mapM f x
  fold f init xs := xs.foldl (fun acc _ x => TensorStructFor.fold f acc x) init

instance {P : StaticSpec → Prop} {start : Nat} [∀ i, TensorStructZip P (α i)] :
    TensorStructZip P (From α start) where
  zipWith f xs ys := xs.zipWith (fun _ x y => TensorStructZip.zipWith f x y) ys

instance {start : Nat} [∀ i, ToTensorStructSchema (α i)] : ToTensorStructSchema (From α start) where
  describeLeaves xs path :=
    xs.foldl (fun acc i x => acc ++ ToTensorStructSchema.describeLeaves x (path.pushIndex i.val)) #[]

instance {start : Nat} [∀ i, TensorStructFlatten (α i)] : TensorStructFlatten (From α start) where
  flattenAt xs path selection :=
    xs.foldl (fun acc i x => acc ++ TensorStructFlatten.flattenAt x (path.pushIndex i.val) selection) #[]
  rebuildAt xs path selection leaves :=
    xs.mapM fun i x => TensorStructFlatten.rebuildAt x (path.pushIndex i.val) selection leaves

instance {start : Nat} [∀ i, TensorStructBuild (α i)] : TensorStructBuild (From α start) where
  buildAt leaf path := ofFnM (fun i => TensorStructBuild.buildAt leaf (path.pushIndex i.val)) start

instance {start : Nat} [∀ i, TensorTreeCast (α i) (β i)] :
    TensorTreeCast (From α start) (From β start) where
  castAt path xs := xs.mapM fun i x => TensorTreeCast.castAt (TensorTreeCast.indexPath path i.val) x

end DVector.From

namespace DVector

variable {n : Nat} {α : Fin n → Type}

/-- Run `f` at every position in order and collect the results. -/
def ofFnM {m : Type → Type} [Monad m] (f : (i : Fin n) → m (α i)) : m (DVector α) :=
  From.ofFnM f 0

/-- `f` at every position. -/
def ofFn (f : (i : Fin n) → α i) : DVector α :=
  Id.run (ofFnM fun i => pure (f i))

end DVector

end Tyr
