import Tyr.Core.FFI.Http
import Tyr.Core.FFI.Sha256

/-! HTTP downloads over the native client: redirects are followed here, so this
module decides which headers travel to which host. -/

namespace Tyr.Http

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

/-- A finished download: the file's length and SHA-256 (lowercase hex). -/
structure Downloaded where
  size : Nat
  sha256 : String

/-- The outcome of one pass of `download`. -/
private inductive Pass where
  | done (file : Downloaded)
  /-- The network failed or the server is overloaded: another pass may succeed. -/
  | again (why : String)

/-- One pass of `download`, following redirects. Fails when a server refuses. -/
private def downloadPass (url : String) (headers : Array (String × String)) (path : String) :
    IO Pass := do
  let mut current := url
  for _ in [0:maxRedirects + 1] do
    let transfer ← try downloadOnce current (headersFor url current headers) path
      catch err => return .again (toString err)
    match transfer with
    | .saved size sha256 => return .done { size, sha256 }
    | .refused status responseHeaders body fileSize =>
      if isRedirect status then
        let some location := header? responseHeaders "location"
          | throw <| IO.userError s!"{current}: redirect without a location"
        current := resolve current location
      else if status == 416 && fileSize > 0 then
        -- The file already holds every byte the server has.
        return .done { size := fileSize, sha256 := ← Tyr.Sha256.ofFile path }
      else if isTransient status then
        return .again s!"{current}: HTTP {status}"
      else
        throw <| IO.userError s!"{current}: HTTP {status}: {bodyText body}"
  throw <| IO.userError s!"{url}: more than {maxRedirects} redirects"

/-- Download `url` into `path`, continuing from the bytes `path` already holds.
A network failure or a transient status (429, 5xx) is retried with doubling
pauses, `attempts` passes in all; every pass continues where the last one
stopped. Any other refusal fails at once. -/
def download (url : String) (path : System.FilePath) (headers : Array (String × String) := #[])
    (attempts : Nat := 5) : IO Downloaded := do
  if let some parent := path.parent then IO.FS.createDirAll parent
  let mut pause : UInt32 := 1000
  let mut last := "no attempt was made"
  for attempt in [1:attempts + 1] do
    match ← downloadPass url headers path.toString with
    | .done file => return file
    | .again why => last := why
    if attempt < attempts then
      IO.sleep pause
      pause := pause * 2
  throw <| IO.userError s!"{url}: failed after {attempts} attempts: {last}"

end Tyr.Http
