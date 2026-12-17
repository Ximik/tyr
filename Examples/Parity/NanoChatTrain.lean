/-
  Examples/Parity/NanoChatTrain.lean

  Parity probe for `tests/suites/parity/tests/nanochat_train.py`. `--weights` holds
  `model.safetensors` and `config.json` as for `Examples.Parity.NanoChat`.
  The request gives `dtype`, `tokens`, `targets`, `steps`, the `setup` of the
  optimizer and the Muon `momentum` and `weight_decay`. Each step computes the
  loss on the same batch, backpropagates and takes an optimizer step. The
  result is each step's loss (`losses`), every parameter's gradient at the first step
  (`grad.<name>`) and every parameter after the last step (`param.<name>`).
-/
import Examples.Parity.LM
import Examples.NanoChat.Optim

namespace Examples.Parity.NanoChatTrain

open Lean Tyr Examples.NanoChat.GPT Examples.NanoChat

structure Setup where
  unembedding_lr : Float
  embedding_lr : Float
  matrix_lr : Float
  scalar_lr : Float
  deriving FromJson

structure Request where
  dtype : String
  tokens : Array (Array Nat)
  targets : Array (Array Nat)
  steps : Nat
  setup : Setup
  momentum : Float
  weight_decay : Float
  deriving FromJson

private def hostFloat32 (t : RawTensor) : RawTensor :=
  RawTensor.castDType! (RawTensor.toDevice t .CPU) .Float32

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
  let setup : Optim.Setup := {
    unembeddingLr := request.setup.unembedding_lr, embeddingLr := request.setup.embedding_lr,
    matrixLr := request.setup.matrix_lr, scalarLr := request.setup.scalar_lr }
  let sched : Optim.Schedule := { muonMomentum := request.momentum, muonWeightDecay := request.weight_decay }
  let mut model ← GPT.load src cfg dtype device
  let mut state := Optim.State.init (Optim.Sharding.single cfg) model
  let mut losses : Array Float := #[]
  let mut firstGrads : Array (String × RawTensor) := #[]
  for step in [:request.steps] do
    let loss := Examples.NanoChat.GPT.loss (← model.forward rope tokens hSeq) targets hRows
    Tensor.backwardLoss loss
    let grads ← TensorStruct.grads model
    if step == 0 then
      firstGrads := grads.namedTensors.map fun (name, t) => (s!"grad.{name}", hostFloat32 t)
    losses := losses.push (Tensor.item loss)
    (model, state) ← Optim.step setup sched model grads state
  let params := model.namedTensors.map fun (name, t) => (s!"param.{name}", hostFloat32 t)
  pure { json := Json.mkObj [], tensors := #[("losses", (Tensor.fromFloatArray losses).raw)] ++ firstGrads ++ params }

def probe (args : Args) (device : Device) (json : Json) : IO Output := do
  let request : Request ← IO.ofExcept (fromJson? json)
  let cfg ← IO.ofExcept (Config.ofJson? (← IO.ofExcept (Json.parse (← IO.FS.readFile (args.weights / "config.json")))))
  match request.dtype with
  | "float32" => run cfg .Float32 request args device
  | "bfloat16" => run cfg .BFloat16 request args device
  | other => throw <| IO.userError s!"nanochat computes in float32 or bfloat16, not '{other}'"

end Examples.Parity.NanoChatTrain

def main (argv : List String) : IO UInt32 :=
  Examples.Parity.run argv Examples.Parity.NanoChatTrain.probe
