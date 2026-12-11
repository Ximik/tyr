/-
  Checkpoints of diffusion model training: parameters, AdamW moments and
  metadata in one snapshot (`Tyr.Checkpoint.saveTrainingCheckpoint`).
-/
import Examples.Diffusion.Diffusion
import Tyr.Lib.Checkpoint.Snapshot
import Tyr.Lib.Optim

namespace Examples.Diffusion.Checkpoint

open Tyr
open Examples.Diffusion
open Tyr.Optim

/-- Save the parameters, the AdamW state and the metadata as one snapshot in `dir`. -/
def saveFullCheckpoint {cfg : Config}
    (params : DiffusionParams cfg)
    (optState : AdamWState (DiffusionParams cfg))
    (iteration : Nat)
    (bestValLoss : Float)
    (trainLoss : Float)
    (dir : System.FilePath) : IO Unit := do
  Tyr.Checkpoint.saveTrainingCheckpoint params optState.fst.mu optState.fst.nu
    { iteration, bestValLoss, trainLoss, optimCount := optState.fst.count } dir
  IO.println s!"Full diffusion checkpoint saved at iteration {iteration}"

/-- The parameters of the snapshot in `dir`; a fresh initialization gives
every shape, dtype and device. -/
def loadDiffusionParams (cfg : Config) (dir : System.FilePath) : IO (DiffusionParams cfg) := do
  let (params, _, _, _) ← Tyr.Checkpoint.loadTrainingCheckpoint (← DiffusionParams.init cfg) dir
  IO.println s!"Diffusion model loaded from {dir}"
  pure params

/-- The parameters, AdamW state and metadata of the snapshot in `dir`; a fresh
initialization gives every shape, dtype and device. -/
def loadFullCheckpoint (cfg : Config) (dir : System.FilePath) :
    IO (DiffusionParams cfg × AdamWState (DiffusionParams cfg) × Tyr.Checkpoint.CheckpointMeta) := do
  let (params, mu, nu, ckptMeta) ← Tyr.Checkpoint.loadTrainingCheckpoint (← DiffusionParams.init cfg) dir
  IO.println s!"Full diffusion checkpoint loaded from iteration {ckptMeta.iteration}"
  pure (params, ({ count := ckptMeta.optimCount, mu, nu }, (), ()), ckptMeta)

end Examples.Diffusion.Checkpoint
