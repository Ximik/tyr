/-
  Examples.lean

  Root module for Tyr examples.

  This module imports all example implementations:
  - GPT: Simple GPT-2 style training (Shakespeare, etc.)
  - NanoChat: tasks and CORE evaluation of nanochat
-/

-- Simple GPT
import Examples.GPT.GPT
import Examples.GPT.Train
import Examples.GPT.GPTDataLoader
import Examples.GPT.Pretraining
import Examples.GPT.NanoGPTCopy
import Examples.GPT.RiemannianNanoGPT

-- NanoChat
import Examples.NanoChat.Tasks.LLM
import Examples.NanoChat.Eval.CORE



-- Executable entry points excluded (they define global `main`):
-- import Examples.TrainGPT
-- import Examples.TrainDiffusion
-- import Examples.NanoChat.TrainNanoChat
