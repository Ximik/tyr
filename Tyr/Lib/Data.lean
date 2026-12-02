import Tyr.Lib.Data.Task
import Tyr.Lib.Data.TaskClass
import Tyr.IO.Download
import Tyr.IO.HuggingFace

/-!
# Tyr.Lib.Data

`Tyr.Lib.Data` is the umbrella import for Tyr's task/data pipeline surface.
It re-exports chat conversations, datasets of examples and dataset downloads.

## Major Components

- `Tyr.Lib.Data.Task`: conversations, their rendering and row packing.
- `Tyr.Lib.Data.TaskClass`: datasets read by position, slices, shuffles and mixtures.
- `Tyr.IO.Download`: download utilities with retry and caching.
- `Tyr.IO.HuggingFace`: HuggingFace dataset loading via parquet FFI.

## Scope

Use this module when you want the standard data/task stack through one import.
Domain-specific suites can still live in separate modules and be composed on top.
-/
