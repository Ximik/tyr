import Tyr.Lib.Checkpoint.Plan
import Tyr.Lib.Checkpoint.Snapshot

/-!
# Tyr.Lib.Checkpoint

A checkpoint as typed values.

- `Tyr.Lib.Checkpoint.Plan`: what to read from a checkpoint and how to build a value of it, and the executor.
- `Tyr.Lib.Checkpoint.Snapshot`: training snapshots: a tree of tensors saved and restored by leaf path.
-/
