import Tyr.Lib.Checkpoint.Plan.Step
import Tyr.Lib.Checkpoint.Plan.Basic
import Tyr.Lib.Checkpoint.Plan.Tensors
import Tyr.Lib.Checkpoint.Plan.Containers
import Tyr.Lib.Checkpoint.Plan.Quantized
import Tyr.Lib.Checkpoint.Plan.Execute

/-! Plans: what a loader needs from a checkpoint, declared against its header
before any tensor data is read.

A loader is a computation in `PlanM device`. It reads the header (`present`,
`stored?`), declares the results it needs, each a `Step` over stored tensors,
and gets back, for each, a `Build`: how to obtain the typed tensor once
everything is loaded. A loader returns the `Build` of its whole record, so its
result is a description, not tensors.

Planning does not stop at the first problem. Every missing name, wrong shape
and wrong dtype is recorded, and `execute`
reports them together before it reads a byte of tensor data. -/
