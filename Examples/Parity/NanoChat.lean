/-
  Examples/Parity/NanoChat.lean

  Parity probe for `tests/suites/parity/tests/nanochat.py`. `--weights` holds
  `model.safetensors` and `config.json` (the `model_config` of a nanochat
  checkpoint). The request gives `dtype`, `tokens` and `targets`; the result is
  `logits` (`[batch, seq, vocab]`), the mean `loss` and `bpb` (as the bit
  pattern of its Float64 value) with the byte counts of
  `token_bytes.safetensors`.
-/
import Examples.Parity.LM
import Examples.NanoChat.GPT
import Examples.NanoChat.Bpb

namespace Examples.Parity.NanoChat

open Lean Tyr Examples.NanoChat.GPT

structure Request where
  dtype : String
  tokens : Array (Array Nat)
  targets : Array (Array Nat)
  deriving FromJson

def run (cfg : Config) (dtype : DType) [Compute dtype] (request : Request) (args : Args) (device : Device) :
    IO Output := do
  let batch := request.tokens.size
  let seq := request.tokens[0]?.map (·.size) |>.getD 0
  let ⟨hRows⟩ ← if h : 0 < batch * seq then pure (PLift.up h) else
    throw <| IO.userError "request has no tokens"
  let ⟨hSeq⟩ ← if h : seq ≤ cfg.rotaryLen then pure (PLift.up h) else
    throw <| IO.userError s!"{seq} tokens exceed the {cfg.rotaryLen} positions of the rotary tables"
  let rope ← cfg.rope device
  let tokens ← LM.tokenMatrix request.tokens batch seq cfg.vocabSize device
  let targets ← LM.tokenMatrix request.targets batch seq cfg.vocabSize device
  let src ← SafeTensors.Source.open (args.weights / "model.safetensors").toString
  let model ← GPT.load src cfg dtype device
  let logits ← model.forward rope tokens hSeq
  let loss := Examples.NanoChat.GPT.loss logits targets hRows
  let tokenBytes ← Tyr.Tokenizer.TokenBytes.load (args.weights / "token_bytes.safetensors") cfg.vocabSize device
  let bpb ← Examples.NanoChat.Bpb.evaluate model rope hSeq tokenBytes (pure { inputs := tokens, targets }) 1
  pure { json := Json.mkObj [("bpb", toJson #[bpb.toBits.toNat])],
         tensors := #[("logits", (logits.to .CPU).raw), ("loss", (loss.to .CPU).raw)] }

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let cfg ← IO.ofExcept (Config.ofJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile (args.weights / "config.json")))))
  match request.dtype with
  | "float32" => run cfg .Float32 request args device
  | "bfloat16" => run cfg .BFloat16 request args device
  | other => throw <| IO.userError s!"nanochat computes in float32 or bfloat16, not '{other}'"

end Examples.Parity.NanoChat

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChat.probe
