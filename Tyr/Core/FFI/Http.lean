/-! Native HTTP requests and file digests.

A request follows no redirect: the response to the URL asked for is returned,
whatever its status. Server certificates are checked against root certificates
compiled into the library. -/

namespace Tyr.Http

/-- A response read into memory. Header names are lowercase; a name may occur
more than once. -/
structure Response where
  status : Nat
  headers : Array (String × String)
  body : ByteArray

/-- The outcome of `downloadOnce`. On a 200 or 206 response `size` and `sha256`
describe the whole file after the transfer and `body` is empty. On any other
status the file is unchanged, `size` is its length, `sha256` is empty and
`body` holds the start of the response body. -/
structure Transfer where
  status : Nat
  headers : Array (String × String)
  body : ByteArray
  size : Nat
  sha256 : String

/-- `GET url` with `headers`. Fails on a network or TLS failure and on a body
larger than 64 MiB. -/
@[extern "lean_tyr_http_fetch_once"]
opaque fetchOnce (url : @& String) (headers : @& Array (String × String)) : IO Response

/-- `GET url` with `headers` into the file `path`. If `path` holds `n > 0`
bytes, the request asks for the bytes from `n` on: a 206 response that
continues at `n` is appended, a 200 response replaces the file. Fails on a
network or TLS failure, leaving the bytes received so far in the file. -/
@[extern "lean_tyr_http_download_once"]
opaque downloadOnce (url : @& String) (headers : @& Array (String × String)) (path : @& String) :
    IO Transfer

end Tyr.Http

namespace Tyr.Sha256

/-- The SHA-256 of the file at `path`, as lowercase hex. -/
@[extern "lean_tyr_sha256_of_file"]
opaque ofFile (path : @& String) : IO String

end Tyr.Sha256
