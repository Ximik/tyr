import Tyr.Lib.Data.Task
import Tyr.Lib.Data.TaskClass
import Tyr.Lib.Data.HubDataset

/-!
# Tyr.Lib.Data

`Tyr.Lib.Data` is the umbrella import for Tyr's task/data pipeline surface.
It re-exports chat conversations, datasets of examples and dataset downloads.

## Major Components

- `Tyr.Lib.Data.Task`: conversations, their rendering and row packing.
- `Tyr.Lib.Data.TaskClass`: datasets read by position, slices, shuffles and mixtures.
- `Tyr.Lib.Data.HubDataset`: rows of a hub dataset split from its parquet export.

## Scope

Use this module when you want the standard data/task stack through one import.
Domain-specific suites can still live in separate modules and be composed on top.
-/
