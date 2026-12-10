/-! Native file digests. -/

namespace Tyr.Sha256

/-- The SHA-256 of the file at `path`, as lowercase hex. -/
@[extern "lean_tyr_sha256_of_file"]
opaque ofFile (path : @& String) : IO String

end Tyr.Sha256
