/-
  Examples/Parity/NanoChatEngine.lean

  Parity probe for `tests/suites/parity/tests/nanochat_engine.py`. `--weights` holds
  `model.safetensors`, `config.json` and `tokenizer/tokenizer.tiktoken`. The
  request gives `dtype`, `prompt`, `max_tokens`, the reference's generated
  tokens `forced` and `calculator` expressions; the result is the greedy
  `tokens` of `Engine.generateBatch` (`[[token]]`, without the prompt), the
  `logits` (`[1, steps, vocab]`) that chose each forced token through the KV
  cache, the `frequencies` of `draws` tokens sampled from the first step's
  logits at `temperature` and `top_k` (0 for none), and each expression's `Calculator.use` as Python's `str` prints it.
-/
import Examples.Parity.Common
import Examples.NanoChat.Engine
import Examples.NanoChat.Tokenizer

namespace Examples.Parity.NanoChatEngine

open Lean Tyr Examples.NanoChat Examples.NanoChat.GPT

structure Request where
  dtype : String
  prompt : Array Nat
  max_tokens : Nat
  forced : Array Nat
  calculator : Array String
  temperature : Float
  top_k : Nat
  draws : Nat
  deriving FromJson

/-- The share of each token among `draws` tokens sampled from `logits`. -/
def frequencies {vocab : Nat} {device : Device} (logits : Tensor ⟨#[1, vocab], .Float32, device⟩)
    (temperature : Float) (topK : TopK) (draws : Nat) (hVocab : 0 < vocab) : IO (Array Float) := do
  let ids ← Inference.sampleNextToken (logits.broadcastTo #[draws, vocab]) temperature topK hVocab
  let counts := (ids.toTensor.toUInt64Array).foldl (fun c t => c.modify t.toNat (· + 1)) (Array.replicate vocab 0)
  pure (counts.map fun c => c.toFloat / draws.toFloat)

/-- The logits after the prompt and after each forced token but the last. -/
def forcedLogits {cfg : Config} {dtype : DType} {device : Device} [Compute dtype] [DType.ConstantSupported dtype device]
    (m : GPT (device := device) cfg dtype) (rope : RoPE.RoPECache (device := device) cfg.rotaryLen cfg.halfHeadDim)
    (prompt forced : Array Nat) : IO (Array (Tensor ⟨#[1, 1, cfg.vocabSize], .Float32, device⟩)) := do
  let T := prompt.size
  let cap := T + forced.size
  let ⟨hT⟩ ← if h : 0 < T then pure (PLift.up h) else throw <| IO.userError "empty prompt"
  let ⟨hCap⟩ ← if h : cap ≤ cfg.rotaryLen then pure (PLift.up h) else
    throw <| IO.userError s!"{cap} positions exceed the {cfg.rotaryLen} of the rotary tables"
  let ids ← IO.ofExcept (Indices.ofArray? prompt cfg.vocabSize)
  let (logits, cache) ← m.prefill rope ((ids.reshape #[1, T] (by simp [T])).to device) cap (by omega) hCap hT
  let first := logits.slice 1 (T - 1) 1 (by simp) (by simp; omega)
  let rec loop (k len : Nat) (fits : len + k = cap) (cache : Cache (device := device) cfg dtype 1 cap len)
      (acc : Array (Tensor ⟨#[1, 1, cfg.vocabSize], .Float32, device⟩)) : IO (Array _) := do
    match k with
    | 0 | 1 => pure acc
    | k + 2 =>
      let ids ← IO.ofExcept (Indices.ofArray? #[forced[len - T]!] cfg.vocabSize)
      let (next, cache) := m.decode rope ((ids.reshape #[1, 1] (by simp)).to device) cache (by omega) hCap
      loop (k + 1) (len + 1) (by omega) cache (acc.push next)
  loop forced.size T (by omega) cache #[first]

def run (cfg : Config) (dtype : DType) [Compute dtype] (device : Device) [DType.ConstantSupported dtype device]
    (request : Request) (args : Args) : IO Output := do
  let tok ← Tokenizer.load (args.weights / "tokenizer" / "tokenizer.tiktoken")
  let rope ← cfg.rope device
  let model ← GPT.load (← SafeTensors.Source.open (args.weights / "model.safetensors").toString) cfg dtype device
  let prompt := request.prompt.map (·.toUInt32)
  let (rows, _) ← Engine.generateBatch model rope tok prompt ⟨1, by decide⟩ request.max_tokens 0.0 none
  let tokens := rows.map fun r => (r.extract prompt.size r.size).map (·.toNat)
  let steps ← forcedLogits model rope request.prompt request.forced
  let some first := steps[0]? | throw <| IO.userError "no logits"
  let logits := (steps.extract 1 steps.size).foldl (fun acc t => RawTensor.cat! acc (t.to .CPU).raw 1) (first.to .CPU).raw
  have hVocab := cfg.vocabSize.property
  let freq ← frequencies (first.reshape #[1, cfg.vocabSize]) request.temperature
    (if h : 0 < request.top_k then some ⟨request.top_k, h⟩ else none) request.draws hVocab
  let calculator := request.calculator.map fun e => (Calculator.use e).getD "None"
  pure { json := Json.mkObj [("tokens", toJson tokens), ("calculator", toJson calculator)],
         tensors := #[("logits", logits), ("frequencies", (Tensor.fromFloatArray freq).raw)] }

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let cfg ← IO.ofExcept (Config.ofJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile (args.weights / "config.json")))))
  match request.dtype with
  | "float32" => run cfg .Float32 device request args
  | "bfloat16" =>
    let support ← DType.BFloat16.acquireConstantSupport device
    let _ := support.down
    run cfg .BFloat16 device request args
  | other => throw <| IO.userError s!"nanochat computes in float32 or bfloat16, not '{other}'"

end Examples.Parity.NanoChatEngine

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatEngine.probe
