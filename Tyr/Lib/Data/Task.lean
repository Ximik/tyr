/-
  Tyr/Lib/Data/Task.lean

  Chat conversations and their rendering into token ids with a training mask.
  A conversation is an optional system message, then user/assistant
  exchanges, then optionally a user message awaiting its reply, so the roles
  alternate starting with the user by construction.
-/
import Lean.Data.Json

namespace Tyr.Data.Task

/-- A part of an assistant reply. -/
inductive Part where
  | text (s : String)
  /-- A tool call. -/
  | python (s : String)
  /-- A tool's output, which the model does not produce. -/
  | pythonOutput (s : String)
  deriving Repr, BEq, Inhabited

inductive Reply where
  | text (s : String)
  | parts (ps : Array Part)
  deriving Repr, BEq, Inhabited

structure Exchange where
  user : String
  assistant : Reply
  deriving Repr, BEq, Inhabited

structure Conversation where
  system : Option String := none
  exchanges : Array Exchange
  /-- A last user message without a reply. -/
  next : Option String := none
  nonempty : 0 < exchanges.size ∨ next.isSome

instance : Repr Conversation where
  reprPrec c _ := repr (c.system, c.exchanges, c.next)

/-- One exchange. -/
def Conversation.single (user : String) (assistant : Reply) : Conversation :=
  { exchanges := #[{ user, assistant }], nonempty := .inl (by simp) }

private def partOfJson? (j : Lean.Json) : Except String Part := do
  let text ← j.getObjValAs? String "text"
  match ← j.getObjValAs? String "type" with
  | "text" => pure (.text text)
  | "python" => pure (.python text)
  | "python_output" => pure (.pythonOutput text)
  | t => throw s!"unknown part type '{t}'"

private def replyOfJson? (j : Lean.Json) : Except String Reply :=
  match j with
  | .str s => pure (.text s)
  | .arr ps => .parts <$> ps.mapM partOfJson?
  | _ => throw "an assistant message is a string or a list of parts"

/-- Messages as `{"role", "content"}` objects: an optional system message,
then user and assistant messages in turn, user content a string. -/
def Conversation.ofMessages? (messages : Array Lean.Json) : Except String Conversation := do
  let role (j : Lean.Json) : Except String String := j.getObjValAs? String "role"
  let (system, rest) ← match messages[0]? with
    | some m =>
      if (← role m) == "system" then pure (some (← m.getObjValAs? String "content"), messages.extract 1 messages.size)
      else pure (none, messages)
    | none => throw "a conversation has at least one message"
  let mut exchanges : Array Exchange := #[]
  let mut i := 0
  while h : i + 1 < rest.size do
    let u := rest[i]
    let a := rest[i + 1]
    if (← role u) != "user" then throw s!"message {i} is from {← role u}, not user"
    if (← role a) != "assistant" then throw s!"message {i + 1} is from {← role a}, not assistant"
    exchanges := exchanges.push { user := ← u.getObjValAs? String "content",
                                  assistant := ← replyOfJson? (← a.getObjVal? "content") }
    i := i + 2
  let next ← if h : i < rest.size then do
      let u := rest[i]
      if (← role u) != "user" then throw s!"message {i} is from {← role u}, not user"
      pure (some (← u.getObjValAs? String "content"))
    else pure none
  if h : 0 < exchanges.size ∨ next.isSome then pure { system, exchanges, next, nonempty := h }
  else throw "a system message must be followed by a user message"

/-- The special tokens of the chat format. -/
structure ChatTokens where
  bos : UInt32
  userStart : UInt32
  userEnd : UInt32
  assistantStart : UInt32
  assistantEnd : UInt32
  pythonStart : UInt32
  pythonEnd : UInt32
  outputStart : UInt32
  outputEnd : UInt32

/-- Token ids and, for each, whether the model is trained to produce it. -/
structure Rendered where
  ids : Array UInt32
  mask : Array Bool
  deriving Repr, BEq

private def Rendered.add (r : Rendered) (ids : Array UInt32) (train : Bool) : Rendered :=
  { ids := r.ids ++ ids, mask := r.mask ++ Array.replicate ids.size train }

/-- BOS, each user message between its markers (a system message joined to
the first one with a blank line), each assistant reply between its markers
with tool calls between the python markers and tool outputs between the
output markers; only the assistant's tokens and its end marker, tool calls
included, are trained. The first `maxTokens` tokens. -/
def render (tok : ChatTokens) (encode : String → Array UInt32) (c : Conversation) (maxTokens : Nat := 2048) :
    Rendered := Id.run do
  let withSystem (user : String) := match c.system with
    | some s => s ++ "\n\n" ++ user
    | none => user
  let userMsg (r : Rendered) (u : String) := (r.add #[tok.userStart] false |>.add (encode u) false).add #[tok.userEnd] false
  let mut r : Rendered := { ids := #[tok.bos], mask := #[false] }
  for h : i in [:c.exchanges.size] do
    let e := c.exchanges[i]
    r := userMsg r (if i == 0 then withSystem e.user else e.user)
    r := r.add #[tok.assistantStart] false
    match e.assistant with
    | .text s => r := r.add (encode s) true
    | .parts ps =>
      for p in ps do
        match p with
        | .text s => r := r.add (encode s) true
        | .python s => r := ((r.add #[tok.pythonStart] true).add (encode s) true).add #[tok.pythonEnd] true
        | .pythonOutput s => r := ((r.add #[tok.outputStart] false).add (encode s) false).add #[tok.outputEnd] false
    r := r.add #[tok.assistantEnd] true
  if let some u := c.next then
    r := userMsg r (if c.exchanges.isEmpty then withSystem u else u)
  { ids := r.ids.extract 0 maxTokens, mask := r.mask.extract 0 maxTokens }

/-- The conversation without its last reply, rendered and followed by the
assistant start marker. -/
def renderForCompletion (tok : ChatTokens) (encode : String → Array UInt32) (c : Conversation)
    (h : c.next = none) : Array UInt32 :=
  have : 0 < c.exchanges.size := by
    rcases c.nonempty with h' | h'
    · exact h'
    · simp [h] at h'
  let last := c.exchanges[c.exchanges.size - 1]
  let prompt : Conversation :=
    { c with exchanges := c.exchanges.pop, next := some last.user, nonempty := .inr rfl }
  (render tok encode prompt).ids.push tok.assistantStart

/-! ## Packing -/

/-- A row of rendered conversations, padded at the end, and how many of its
tokens precede the padding. -/
structure PaddedRow where
  ids : Array UInt32
  mask : Array Bool
  content : Nat

/-- Fill a row of `capacity` tokens from `buffer`, which `fetch` tops up to
`size` conversations before each choice: the longest conversation that fits
in what is left (the first of equal ones), until none does; then the rest of
the row is `pad` tokens, untrained. The row, the buffer and the number of
conversations taken. -/
def packRow (capacity size : Nat) (pad : UInt32) (fetch : IO Rendered) (buffer : Array Rendered) :
    IO (PaddedRow × Array Rendered × Nat) := do
  let mut buffer := buffer
  let mut ids : Array UInt32 := #[]
  let mut mask : Array Bool := #[]
  let mut taken := 0
  while ids.size < capacity do
    while buffer.size < size do buffer := buffer.push (← fetch)
    let remaining := capacity - ids.size
    let fits (i : Fin buffer.size) := 0 < buffer[i].ids.size && buffer[i].ids.size ≤ remaining
    let best := (Array.finRange buffer.size).foldl (init := (none : Option (Fin buffer.size))) fun best i =>
      if fits i && best.all (buffer[·].ids.size < buffer[i].ids.size) then some i else best
    match best with
    | some i =>
      ids := ids ++ buffer[i].ids
      mask := mask ++ buffer[i].mask
      buffer := buffer.eraseIdx i
      taken := taken + 1
    | none =>
      return ({ ids := ids ++ Array.replicate remaining pad, mask := mask ++ Array.replicate remaining false
                content := ids.size }, buffer, taken)
  return ({ ids, mask, content := capacity }, buffer, taken)

end Tyr.Data.Task
