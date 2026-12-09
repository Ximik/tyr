/-
  Examples/NanoChat/Tasks.lean

  nanochat's tasks (`tasks/*.py`): SmolTalk, ARC, MMLU, GSM8K and HumanEval
  rows as conversations, and how a reply to each is scored. Rows are parsed
  and checked when a task is loaded. Each task is shuffled with seed 42 by
  `TaskClass.shuffle`, whose order differs from upstream's numpy permutation.
-/
import Tyr.Lib.Data.HubDataset
import Tyr.Lib.Data.Task
import Tyr.Lib.Data.TaskClass
import Examples.NanoChat.Execution
import Examples.NanoChat.Data

namespace Examples.NanoChat.Tasks

open Lean Tyr Tyr.Data.Task Tyr.Data.TaskClass

/-- What scoring a reply needs. -/
inductive Grading where
  /-- No scoring (SmolTalk). -/
  | none
  /-- The reply is one of `letters`; correct when it is `answer`. -/
  | choice (letters : Array String) (answer : String)
  /-- `extract_answer` of the reference solution. -/
  | gsm8k (answer : Option String)
  /-- The program's imports, its tests and the function they check. -/
  | program (imports test entryPoint : String)
  deriving Repr, Inhabited

structure Example where
  conversation : Conversation
  grading : Grading
  deriving Repr

/-! ## Text helpers -/

private def startsAt (s : Array Char) (i : Nat) (p : String) : Bool :=
  let p := p.toList.toArray
  i + p.size ≤ s.size && (List.range p.size).all fun k => s[i + k]! == p[k]!

private def slice (s : Array Char) (a b : Nat) : String := String.ofList (s.extract a b).toList

/-- Python's `str.strip`. -/
private def strip (s : String) : String := (s.trimAscii).toString

/-- `render_mc`. -/
def renderMC (question : String) (letters choices : Array String) : String :=
  s!"Multiple Choice question: {question}\n" ++
  String.join ((letters.zip choices).toList.map fun (l, c) => s!"- {c}={l}\n") ++
  "\nRespond only with the letter of the correct answer."

/-- GSM8K's `extract_answer`: the first match of `#### (\-?[0-9\.\,]+)`
without commas. -/
def extractAnswer (completion : String) : Option String := Id.run do
  let s := completion.toList.toArray
  let digit (c : Char) := c.isDigit || c == '.' || c == ','
  for i in [:s.size] do
    if startsAt s i "#### " then
      let j := i + 5
      let j := if j < s.size && s[j]! == '-' && j + 1 < s.size && digit s[j + 1]! then j + 1 else j
      let mut k := j
      while k < s.size && digit s[k]! do k := k + 1
      if k > j then
        let start := if j > i + 5 then i + 5 else j
        return some ((strip (slice s start k)).replace "," "")
  return none

/-- `re.split(r'(<<[^>]+>>)', answer)`: the text between matches and each match. -/
private def splitCalls (answer : String) : Array String := Id.run do
  let s := answer.toList.toArray
  let mut parts : Array String := #[]
  let mut last := 0
  let mut i := 0
  while i + 1 < s.size do
    if s[i]! == '<' && s[i + 1]! == '<' then
      let mut j := i + 2
      while j < s.size && s[j]! != '>' do j := j + 1
      if j > i + 2 && j + 1 < s.size && s[j + 1]! == '>' then
        parts := (parts.push (slice s last i)).push (slice s i (j + 2))
        last := j + 2
        i := j + 2
        continue
    i := i + 1
  parts.push (slice s last s.size)

/-- GSM8K's answer as parts: each `<<expr=result>>` a tool call and its output. -/
def gsm8kParts (answer : String) : Array Part :=
  (splitCalls answer).flatMap fun p =>
    if p.startsWith "<<" && p.endsWith ">>" && p.length ≥ 4 then
      let inner := ((p.drop 2).dropEnd 2).toString
      let pieces := inner.splitOn "="
      if pieces.length > 1 then
        #[.python (String.intercalate "=" pieces.dropLast), .pythonOutput pieces.getLast!]
      else #[.python inner, .pythonOutput ""]
    else #[.text p]

/-- HumanEval's `extract_imports`: the leading import lines of a prompt. -/
def extractImports (prompt : String) : String := Id.run do
  let mut imports : Array String := #[]
  for line in prompt.splitOn "\n" do
    let stripped := strip line
    if stripped.startsWith "import " || stripped.startsWith "from " then imports := imports.push stripped
    else if !stripped.isEmpty && !stripped.startsWith "#" then break
  "\n".intercalate imports.toList

/-- HumanEval's `extract_program`: the first match of
``` ```(?:python)?\s*\n(.*?)\n``` ``` (dot matching newlines), stripped, or the
whole completion stripped. -/
def extractProgram (completion : String) : String := Id.run do
  let s := completion.toList.toArray
  for i in [:s.size] do
    if startsAt s i "```" then
      let starts := (if startsAt s (i + 3) "python" then #[i + 9] else #[]).push (i + 3)
      for k in starts do
        let mut w := k
        while w < s.size && s[w]!.isWhitespace do w := w + 1
        let newlines := ((List.range (w - k)).map (k + ·)).filter (s[·]! == '\n') |>.reverse
        for n in newlines do
          let mut m := n + 1
          while m < s.size && !startsAt s m "\n```" do m := m + 1
          if m < s.size then return strip (slice s (n + 1) m)
  return strip completion

/-! ## Rows -/

private def str (row : Json) (key : String) : Except String String := row.getObjValAs? String key

/-- SmolTalk: string messages alternating from the user, after an optional system message. -/
def smolTalkOfRow? (row : Json) : Except String Example := do
  let messages ← row.getObjValAs? (Array Json) "messages"
  let c ← Conversation.ofMessages? messages
  if c.exchanges.any (fun e => match e.assistant with | .text _ => false | .parts _ => true) then
    throw "SmolTalk content must be a string"
  if c.exchanges.isEmpty then throw "SmolTalk messages must have at least 2 messages"
  pure { conversation := c, grading := .none }

def arcOfRow? (row : Json) : Except String Example := do
  let choices ← row.getObjVal? "choices"
  let texts ← choices.getObjValAs? (Array String) "text"
  let letters ← choices.getObjValAs? (Array String) "label"
  let answer ← str row "answerKey"
  if !letters.contains answer then throw s!"ARC answer {answer} must be one of {letters}"
  pure { conversation := .single (renderMC (← str row "question") letters texts) (.text answer)
         grading := .choice letters answer }

def mmluLetters : Array String := #["A", "B", "C", "D"]

def mmluOfRow? (row : Json) : Except String Example := do
  let choices ← row.getObjValAs? (Array String) "choices"
  if choices.size != 4 then throw "MMLU should have 4 choices"
  let answer ← row.getObjValAs? Nat "answer"
  let some letter := mmluLetters[answer]? | throw s!"MMLU answer {answer} is not a choice"
  pure { conversation := .single (renderMC (← str row "question") mmluLetters choices) (.text letter)
         grading := .choice mmluLetters letter }

def gsm8kOfRow? (row : Json) : Except String Example := do
  let parts := gsm8kParts (← str row "answer")
  let lastText := match parts.back? with
    | some (.text t) | some (.python t) | some (.pythonOutput t) => t
    | none => ""
  pure { conversation := .single (← str row "question") (.parts parts), grading := .gsm8k (extractAnswer lastText) }

def humanEvalOfRow? (row : Json) : Except String Example := do
  let prompt ← str row "prompt"
  pure { conversation := .single prompt (.text s!"{prompt}\n{← str row "canonical_solution"}")
         grading := .program (extractImports prompt) (← str row "test") (← str row "entry_point") }

/-! ## Scoring -/

def Grading.evalType : Grading → Option EvalType
  | .choice .. => some .categorical
  | .gsm8k _ | .program .. => some .generative
  | .none => Option.none

/-- `evaluate`: whether `reply` is correct. A choice reply must be one of the letters. -/
def evaluate (e : Example) (reply : String) : IO Bool := do
  match e.grading with
  | .none => throw <| IO.userError "this task has no evaluation"
  | .choice letters answer =>
    if !letters.contains reply then throw <| IO.userError s!"answer {reply} is expected to be one of {letters}"
    pure (reply == answer)
  | .gsm8k answer => pure (extractAnswer reply == answer)
  | .program imports test entryPoint =>
    Execution.succeeds (imports ++ "\n\n" ++ extractProgram reply ++ "\n\n" ++ test ++ "\n" ++ s!"check({entryPoint})")

/-- `reward`: 1 for a correct reply, else 0. -/
def reward (e : Example) (reply : String) : IO Float := do
  pure (if ← evaluate e reply then 1.0 else 0.0)

/-! ## Loading -/

/-- The rows of `files`, parsed, in file order; `what` names them in errors. -/
private def parseRows (what : String) (files : Array System.FilePath) (ofRow? : Json → Except String Example) :
    IO (Dataset Example) := do
  let rows ← Tyr.Data.HubDataset.rows files
  let examples ← rows.mapIdxM fun i row => match ofRow? row with
    | .ok e => pure e
    | .error err => throw <| IO.userError s!"{what} row {i}: {err}"
  pure (Dataset.ofArray examples)

/-- The rows of a split of the dataset the entry `key` of `data.lock.json`
pins, fetched and verified into `<base>/task_data/<key>`. -/
def loadRows (base : System.FilePath) (key subset split : String) (ofRow? : Json → Except String Example) :
    IO (Dataset Example) := do
  let entry ← IO.ofExcept ((← Tyr.Fetch.Lock.read Data.dataLock).entry key)
  let files ← Tyr.Data.HubDataset.fetch (base / "task_data" / key) entry subset split
    (token? := ← Tyr.HuggingFace.envToken)
  parseRows s!"{key} {subset}/{split}" files ofRow?

/-- The rows of a split of the hub dataset `repoId` that is already in
`<base>/task_data/<repo with / as -->/<subset>/<split>`, listed by its
`manifest.json`; nothing is fetched or verified. -/
def loadPreparedRows (base : System.FilePath) (repoId subset split : String)
    (ofRow? : Json → Except String Example) : IO (Dataset Example) := do
  let files ← Tyr.Data.HubDataset.prepared (base / "task_data" / repoId.replace "/" "--" / subset / split)
  parseRows s!"{repoId} {subset}/{split}" files ofRow?

def smolTalk (base : System.FilePath) (split : String) : IO (Dataset Example) := do
  if split != "train" && split != "test" then throw <| IO.userError "SmolTalk split must be train|test"
  pure ((← loadRows base "smol-smoltalk" "default" split smolTalkOfRow?).shuffle 42)

def arc (base : System.FilePath) (subset split : String) : IO (Dataset Example) := do
  if subset != "ARC-Easy" && subset != "ARC-Challenge" then
    throw <| IO.userError "ARC subset must be ARC-Easy or ARC-Challenge"
  if !["train", "validation", "test"].contains split then throw <| IO.userError "ARC split must be train|validation|test"
  pure ((← loadRows base "ai2_arc" subset split arcOfRow?).shuffle 42)

def mmlu (base : System.FilePath) (split : String) : IO (Dataset Example) := do
  if !["auxiliary_train", "validation", "dev", "test"].contains split then
    throw <| IO.userError s!"split {split} must be auxiliary_train|validation|dev|test"
  pure ((← loadRows base "mmlu" "all" split mmluOfRow?).shuffle 42)

def gsm8k (base : System.FilePath) (subset split : String) : IO (Dataset Example) := do
  if subset != "main" && subset != "socratic" then throw <| IO.userError "GSM8K subset must be main|socratic"
  if split != "train" && split != "test" then throw <| IO.userError "GSM8K split must be train|test"
  pure ((← loadRows base "gsm8k" subset split gsm8kOfRow?).shuffle 42)

def humanEval (base : System.FilePath) : IO (Dataset Example) := do
  pure ((← loadRows base "openai_humaneval" "openai_humaneval" "test" humanEvalOfRow?).shuffle 42)

end Examples.NanoChat.Tasks
