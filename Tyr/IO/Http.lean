import Tyr.Core.FFI.Http
import Tyr.IO.Log

/-! HTTP downloads over the native client: redirects are followed here, so this
module decides which headers travel to which host. -/

namespace Tyr.Http

open Tyr.Log

/-- `scheme://host[:port]` of an absolute URL. -/
def origin (url : String) : String :=
  match url.splitOn "://" with
  | scheme :: rest :: _ => scheme ++ "://" ++ (rest.splitOn "/").headD ""
  | _ => url

/-- The absolute URL a `Location` value names, relative to `base`. -/
def resolve (base location : String) : String :=
  if (location.splitOn "://").length > 1 then location
  else if location.startsWith "/" then origin base ++ location
  else
    let parts := (base.splitOn "?").headD base |>.splitOn "/"
    "/".intercalate (parts.dropLast ++ [location])

/-- The first value of header `name` (lowercase). -/
def header? (headers : Array (String × String)) (name : String) : Option String :=
  headers.findSome? fun (n, v) => if n == name then some v else none

private def isRedirect (status : Nat) : Bool :=
  status == 301 || status == 302 || status == 303 || status == 307 || status == 308

/-- A status worth retrying: the server is overloaded or failing, not refusing. -/
private def isTransient (status : Nat) : Bool :=
  status == 429 || (500 ≤ status && status < 600)

private def maxRedirects : Nat := 10

/-- `headers` for a request to `url` in a chain that started at `first`.
`authorization` goes only to the origin it was given for: a redirect to a
storage host must not carry the user's token. -/
private def headersFor (first url : String) (headers : Array (String × String)) :
    Array (String × String) :=
  if origin first == origin url then headers
  else headers.filter fun (name, _) => name.toLower != "authorization"

private def bodyText (body : ByteArray) : String :=
  (String.fromUTF8? body).getD s!"<{body.size} bytes>"

/-- The body of a 200 response to `GET url`, after redirects. -/
def get (url : String) (headers : Array (String × String) := #[]) : IO ByteArray := do
  let mut current := url
  for _ in [0:maxRedirects + 1] do
    let response ← fetchOnce current (headersFor url current headers)
    if isRedirect response.status then
      let some location := header? response.headers "location"
        | throw <| IO.userError s!"{current}: redirect without a location"
      current := resolve current location
    else if response.status == 200 then
      return response.body
    else
      throw <| IO.userError s!"{current}: HTTP {response.status}: {bodyText response.body}"
  throw <| IO.userError s!"{url}: more than {maxRedirects} redirects"

/-- `get url` as UTF-8 text. -/
def getText (url : String) (headers : Array (String × String) := #[]) : IO String := do
  let body ← get url headers
  let some text := String.fromUTF8? body
    | throw <| IO.userError s!"{url}: response is not UTF-8"
  pure text

/-- A finished download: the file's length and SHA-256 (lowercase hex). -/
structure Downloaded where
  size : Nat
  sha256 : String

/-- One pass of `download`: follows redirects; `none` means a transient
failure worth another attempt. -/
private def downloadPass (url : String) (headers : Array (String × String)) (path : String) :
    IO (Option Downloaded) := do
  let mut current := url
  for _ in [0:maxRedirects + 1] do
    let transfer ← downloadOnce current (headersFor url current headers) path
    if isRedirect transfer.status then
      let some location := header? transfer.headers "location"
        | throw <| IO.userError s!"{current}: redirect without a location"
      current := resolve current location
    else if transfer.status == 200 || transfer.status == 206 then
      return some { size := transfer.size, sha256 := transfer.sha256 }
    else if transfer.status == 416 && transfer.size > 0 then
      -- The file already holds every byte the server has.
      return some { size := transfer.size, sha256 := ← Tyr.Sha256.ofFile path }
    else if isTransient transfer.status then
      return none
    else
      throw <| IO.userError s!"{current}: HTTP {transfer.status}: {bodyText transfer.body}"
  throw <| IO.userError s!"{url}: more than {maxRedirects} redirects"

/-- Download `url` into `path`, continuing from the bytes `path` already holds.
A network failure or a transient status (429, 5xx) is retried with doubling
pauses, `attempts` passes in all; every pass continues where the last one
stopped. -/
def download (url : String) (path : System.FilePath) (headers : Array (String × String) := #[])
    (attempts : Nat := 5) (log : Handlers := {}) : IO Downloaded := do
  if let some parent := path.parent then IO.FS.createDirAll parent
  let mut pause : UInt32 := 1000
  for attempt in [1:attempts + 1] do
    let outcome ← tryCatch (some <$> downloadPass url headers path.toString) fun err => do
      if attempt == attempts then throw err
      log.onWarn s!"{url}: {err}"
      pure none
    match outcome with
    | some (some done) => return done
    | some none => if attempt == attempts then break
    | none => pure ()
    log.onInfo s!"{url}: attempt {attempt} of {attempts} failed, retrying in {pause / 1000} s"
    IO.sleep pause
    pause := pause * 2
  throw <| IO.userError s!"{url}: failed after {attempts} attempts"

end Tyr.Http
