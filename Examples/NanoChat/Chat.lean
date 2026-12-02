/-
  Examples/NanoChat/Chat.lean

  The `NanoChatChat` executable: `scripts/chat_cli.py`. Unlike upstream, the
  compute dtype is `NANOCHAT_DTYPE` or Float32.
-/
import Examples.NanoChat.Checkpoint
import Examples.NanoChat.Cli
import Examples.NanoChat.Data
import Examples.NanoChat.Engine
import Examples.NanoChat.Tokenizer

namespace Examples.NanoChat.Chat

open Tyr Tyr.Tokenizer Examples.NanoChat

structure Options where
  source : Checkpoint.Source
  modelTag : Option String
  step : Option Nat
  prompt : String
  temperature : Float
  topK : TopK
  device : Option DeviceKind

def options : List String := ["source", "model-tag", "step", "prompt", "temperature", "top-k", "device-type"]

def short : List (String × String) :=
  [("-i", "source"), ("-g", "model-tag"), ("-s", "step"), ("-p", "prompt"), ("-t", "temperature"), ("-k", "top-k")]

def Options.parse (argv : List String) : Except String Options := do
  let a ← Cli.parse argv options short
  let some source := Checkpoint.Source.ofString? (a.string "source" "sft")
    | throw s!"--source: '{a.string "source" "sft"}' is none of base, sft, rl"
  let tag := a.string "model-tag" ""
  let step ← a.int "step" (-1)
  let topK ← a.int "top-k" 50
  let device ← match a.string "device-type" "" with
    | "" => pure none
    | name => match DeviceKind.ofString? name with
      | some d => pure (some d)
      | none => throw s!"--device-type: unknown device '{name}'"
  pure {
    source, modelTag := if tag.isEmpty then none else some tag
    step := if step ≥ 0 then some step.toNat else none
    prompt := a.string "prompt" "", temperature := ← a.float "temperature" 0.6
    topK := if h : 0 < topK.toNat then some ⟨topK.toNat, h⟩ else none, device }

/-- `autodetect_device_type`: CUDA, else MPS, else the CPU. -/
def autodetect : IO DeviceKind := do
  if ← cuda_is_available then pure (.CUDA 0)
  else if ← mps_is_available_stable then pure .MPS
  else pure .CPU

def chat {cfg : GPT.Config} {dtype : DType} {device : Device} [GPT.Compute dtype]
    [DType.ConstantSupported dtype device] (o : Options) (model : GPT.GPT (device := device) cfg dtype)
    (tok : BPETokenizer) : IO Unit := do
  let rope ← cfg.rope device
  let special (name : String) : IO UInt32 := match tok.specialId? name with
    | some id => pure id
    | none => throw <| IO.userError s!"the tokenizer has no {name}"
  let bos ← special "<|bos|>"
  let userStart ← special "<|user_start|>"
  let userEnd ← special "<|user_end|>"
  let assistantStart ← special "<|assistant_start|>"
  let assistantEnd ← special "<|assistant_end|>"
  let stdout ← IO.getStdout
  let stdin ← IO.getStdin
  IO.println "\nNanoChat Interactive Mode"
  IO.println ("".pushn '-' 50)
  IO.println "Type 'quit' or 'exit' to end the conversation"
  IO.println "Type 'clear' to start a new conversation"
  IO.println ("".pushn '-' 50)
  let mut conversation : Array UInt32 := #[bos]
  repeat
    let input ← if !o.prompt.isEmpty then pure o.prompt else do
      stdout.putStr "\nUser: "
      stdout.flush
      let line ← stdin.getLine
      if line.isEmpty then
        IO.println "\nGoodbye!"
        break
      pure line.trimAscii.toString
    let lower := input.toLower
    if lower == "quit" || lower == "exit" then
      IO.println "Goodbye!"
      break
    if lower == "clear" then
      conversation := #[bos]
      IO.println "Conversation cleared."
      continue
    if input.isEmpty then continue
    conversation := (conversation.push userStart ++ encode tok input).push userEnd |>.push assistantStart
    stdout.putStr "\nAssistant: "
    stdout.flush
    let response ← IO.mkRef (#[] : Array UInt32)
    Engine.generate model rope tok conversation ⟨1, by decide⟩ 256 o.temperature o.topK fun column _ => do
      let token := column[0]!
      response.modify (·.push token)
      stdout.putStr (← IO.ofExcept (decode? tok #[token]))
      stdout.flush
    IO.println ""
    let mut response ← response.get
    if response.back? != some assistantEnd then response := response.push assistantEnd
    conversation := conversation ++ response
    if !o.prompt.isEmpty then break

def run (o : Options) : IO Unit := do
  let device ← Device.acquire (← match o.device with
    | some d => pure d
    | none => autodetect)
  let base ← Data.baseDir
  let (dir, step) ← Checkpoint.locate base o.source o.modelTag o.step
  let cfg := (← Checkpoint.loadMeta dir step).modelConfig
  let tok ← Tokenizer.load (base / "tokenizer" / "tokenizer.tiktoken")
  match (← IO.getEnv "NANOCHAT_DTYPE").getD "float32" with
  | "float32" => chat o (← Checkpoint.loadModel dir step cfg .Float32 device) tok
  | "bfloat16" =>
    if device == .CPU then chat o (← Checkpoint.loadModel dir step cfg .BFloat16 .CPU) tok
    else throw <| IO.userError "the KV cache allocates bfloat16 on the CPU only"
  | other => throw <| IO.userError s!"NANOCHAT_DTYPE: '{other}' is neither float32 nor bfloat16"

end Examples.NanoChat.Chat

def main (argv : List String) : IO UInt32 := do
  match Examples.NanoChat.Chat.Options.parse argv with
  | .ok o =>
    Examples.NanoChat.Chat.run o
    pure 0
  | .error e =>
    IO.eprintln e
    pure 2
