import Tyr.IO.SafeTensors.File
import Tyr.IO.SafeTensors.Source
import Tyr.IO.SafeTensors.Record

/-!
# Tyr.IO.SafeTensors

The SafeTensors file format.

- `Tyr.IO.SafeTensors.File`: one file: its header, parsed and validated, and writing.
- `Tyr.IO.SafeTensors.Source`: a checkpoint: one file or a directory of shards, and one table of its tensors.
- `Tyr.IO.SafeTensors.Record`: the tensors of a checkpoint as a list and as a typed record.
-/
