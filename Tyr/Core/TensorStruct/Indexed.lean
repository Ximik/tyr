import Tyr.Core.TensorStruct
import Tyr.Core.TensorStruct.Cast
import Tyr.Core.TensorStruct.Schema

/-!
# Index-determined containers

`Select α β b` holds an `α` when `b` is `false` and a `β` when `b` is `true`.
`When α b` is the case with nothing on `false`.

`IndexedList α start count` holds `count` values; the value at position `i` has
type `α i`.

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

inductive IndexedList (α : Nat → Type) : (start count : Nat) → Type where
  | nil {start : Nat} : IndexedList α start 0
  | cons {start count : Nat} : α start → IndexedList α (start + 1) count → IndexedList α start (count + 1)

namespace IndexedList

variable {α β : Nat → Type}

/-- Run `f start, f (start + 1), …` in order and collect the results. -/
def ofFnM {m : Type → Type} [Monad m] (f : (i : Nat) → m (α i)) :
    (start count : Nat) → m (IndexedList α start count)
  | _, 0 => pure .nil
  | start, count + 1 => do
    let head ← f start
    pure (.cons head (← ofFnM f (start + 1) count))

private def ofFnInAux {lo hi : Nat} (f : (i : Nat) → lo ≤ i ∧ i < hi → α i) :
    (start count : Nat) → lo ≤ start → start + count ≤ hi → IndexedList α start count
  | _, 0, _, _ => .nil
  | start, count + 1, hlo, hhi =>
    .cons (f start ⟨hlo, by omega⟩) (ofFnInAux f (start + 1) count (by omega) (by omega))

/-- `f start, f (start + 1), …`, where `f` receives each position `i` with
`start ≤ i < start + count`. -/
def ofFnIn {start count : Nat} (f : (i : Nat) → start ≤ i ∧ i < start + count → α i) :
    IndexedList α start count :=
  ofFnInAux f start count (Nat.le_refl _) (Nat.le_refl _)

def mapM {m : Type → Type} [Monad m] (f : (i : Nat) → α i → m (β i)) {start count : Nat} :
    IndexedList α start count → m (IndexedList β start count)
  | .nil => pure .nil
  | .cons head tail => do
    let head ← f _ head
    pure (.cons head (← mapM f tail))

def map (f : (i : Nat) → α i → β i) {start count : Nat} (xs : IndexedList α start count) :
    IndexedList β start count :=
  Id.run (xs.mapM fun i x => pure (f i x))

def zipWith {γ : Nat → Type} (f : (i : Nat) → α i → β i → γ i) {start count : Nat} :
    IndexedList α start count → IndexedList β start count → IndexedList γ start count
  | .nil, .nil => .nil
  | .cons x xs, .cons y ys => .cons (f _ x y) (zipWith f xs ys)

/-- `zipWith` threading `s` through the pairs in order. Each element is an
argument of `f`, not held by a pending action, so the only reference to an
element of lists held once reaches `f` as the only reference. -/
def zipWithAccum {σ : Type} {γ : Nat → Type} (f : (i : Nat) → σ → α i → β i → σ × γ i) (s : σ)
    {start count : Nat} : IndexedList α start count → IndexedList β start count → σ × IndexedList γ start count
  | .nil, .nil => (s, .nil)
  | .cons x xs, .cons y ys =>
    let (s, head) := f _ s x y
    let (s, tail) := zipWithAccum f s xs ys
    (s, .cons head tail)

/-- Fold in order; `f` receives each element's position. -/
def foldlM {m : Type → Type} [Monad m] {γ : Type} (f : γ → (i : Nat) → α i → m γ) (init : γ)
    {start count : Nat} : IndexedList α start count → m γ
  | .nil => pure init
  | .cons head tail => do foldlM f (← f init _ head) tail

private def foldlMInAux {m : Type → Type} [Monad m] {γ : Type} {lo hi : Nat}
    (f : γ → (i : Nat) → lo ≤ i ∧ i < hi → α i → m γ) (init : γ) :
    {start count : Nat} → lo ≤ start → start + count ≤ hi → IndexedList α start count → m γ
  | _, _, _, _, .nil => pure init
  | _, _, hlo, hhi, .cons head tail => do
    foldlMInAux f (← f init _ ⟨hlo, by omega⟩ head) (by omega) (by omega) tail

/-- Fold in order; `f` receives each element's position `i` with
`start ≤ i < start + count`. -/
def foldlMIn {m : Type → Type} [Monad m] {γ : Type} {start count : Nat}
    (f : γ → (i : Nat) → start ≤ i ∧ i < start + count → α i → m γ) (init : γ)
    (xs : IndexedList α start count) : m γ :=
  foldlMInAux f init (Nat.le_refl _) (Nat.le_refl _) xs

private def mapAccumInAux {σ : Type} {lo hi : Nat}
    (f : (i : Nat) → lo ≤ i ∧ i < hi → σ → α i → σ × β i) (s : σ) :
    {start count : Nat} → lo ≤ start → start + count ≤ hi → IndexedList α start count →
      σ × IndexedList β start count
  | _, _, _, _, .nil => (s, .nil)
  | _, _, hlo, hhi, .cons x xs =>
    let (s, head) := f _ ⟨hlo, by omega⟩ s x
    let (s, tail) := mapAccumInAux f s (by omega) (by omega) xs
    (s, .cons head tail)

/-- `map` threading `s` through the elements in order; `f` receives each
element's position `i` with `start ≤ i < start + count`. Each element is an
argument of `f`, not held by a pending action, so the only reference to an
element of a list held once reaches `f` as the only reference. -/
def mapAccumIn {σ : Type} {start count : Nat}
    (f : (i : Nat) → start ≤ i ∧ i < start + count → σ → α i → σ × β i) (s : σ)
    (xs : IndexedList α start count) : σ × IndexedList β start count :=
  mapAccumInAux f s (Nat.le_refl _) (Nat.le_refl _) xs

def foldl {γ : Type} (f : γ → (i : Nat) → α i → γ) (init : γ) {start count : Nat}
    (xs : IndexedList α start count) : γ :=
  Id.run (xs.foldlM (fun acc i x => pure (f acc i x)) init)

/-- The element at offset `k`. -/
def get {start count : Nat} : IndexedList α start count → (k : Nat) → k < count → α (start + k)
  | .cons head _, 0, _ => head
  | .cons _ tail, k + 1, h =>
    (by omega : start + 1 + k = start + (k + 1)) ▸ tail.get k (by omega)

instance {start count : Nat} [∀ i, TensorStruct (α i)] : TensorStruct (IndexedList α start count) where
  map f xs := xs.map fun _ x => TensorStruct.map f x
  mapM f xs := xs.mapM fun _ x => TensorStruct.mapM f x
  fold f init xs := xs.foldl (fun acc _ x => TensorStruct.fold f acc x) init

instance {P : StaticSpec → Prop} {start count : Nat} [∀ i, TensorStructFor P (α i)] :
    TensorStructFor P (IndexedList α start count) where
  map f xs := xs.map fun _ x => TensorStructFor.map f x
  mapM f xs := xs.mapM fun _ x => TensorStructFor.mapM f x
  fold f init xs := xs.foldl (fun acc _ x => TensorStructFor.fold f acc x) init

instance {P : StaticSpec → Prop} {start count : Nat} [∀ i, TensorStructZip P (α i)] :
    TensorStructZip P (IndexedList α start count) where
  zipWith f xs ys := xs.zipWith (fun _ x y => TensorStructZip.zipWith f x y) ys

instance {start count : Nat} [∀ i, ToTensorStructSchema (α i)] : ToTensorStructSchema (IndexedList α start count) where
  describeLeaves xs path :=
    xs.foldl (fun acc i x => acc ++ ToTensorStructSchema.describeLeaves x (path.pushIndex i)) #[]

instance {start count : Nat} [∀ i, TensorStructFlatten (α i)] : TensorStructFlatten (IndexedList α start count) where
  flattenAt xs path selection :=
    xs.foldl (fun acc i x => acc ++ TensorStructFlatten.flattenAt x (path.pushIndex i) selection) #[]
  rebuildAt xs path selection leaves :=
    xs.mapM fun i x => TensorStructFlatten.rebuildAt x (path.pushIndex i) selection leaves

instance {start count : Nat} [∀ i, TensorStructBuild (α i)] : TensorStructBuild (IndexedList α start count) where
  buildAt leaf path := ofFnM (fun i => TensorStructBuild.buildAt leaf (path.pushIndex i)) start count

instance {start count : Nat} [∀ i, TensorTreeCast (α i) (β i)] :
    TensorTreeCast (IndexedList α start count) (IndexedList β start count) where
  castAt path xs := xs.mapM fun i x => TensorTreeCast.castAt (TensorTreeCast.indexPath path i) x

end IndexedList

end Tyr
