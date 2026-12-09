/-! Native HTTP requests.

A request follows no redirect: the response to the URL asked for is returned,
whatever its status. Server certificates are checked against root certificates
compiled into the library. -/

namespace Tyr.Http

/-- The outcome of `downloadOnce`. Header names are lowercase; a name may
occur more than once. -/
inductive Transfer where
  /-- A 200 or 206 response: the file now holds `size` bytes with digest
  `sha256` (lowercase hex). -/
  | saved (size : Nat) (sha256 : String)
  /-- Any other status: the file is unchanged, `fileSize` bytes long, and
  `body` holds the start of the response body. -/
  | refused (status : Nat) (headers : Array (String × String)) (body : ByteArray) (fileSize : Nat)

/-- `GET url` with `headers` into the file `path`. If `path` holds `n > 0`
bytes, the request asks for the bytes from `n` on: a 206 response that
continues at `n` is appended, a 200 response replaces the file. Fails on a
network or TLS failure, leaving the bytes received so far in the file. -/
@[extern "lean_tyr_http_download_once"]
opaque downloadOnce (url : @& String) (headers : @& Array (String × String)) (path : @& String) :
    IO Transfer

end Tyr.Http
