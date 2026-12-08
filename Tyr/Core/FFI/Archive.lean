/-! Native archive extraction. An entry with an absolute name, a `..`
component or a link type fails the extraction, so nothing is written outside
the destination. Modes, owners and times stored in the archive are not
applied: every file gets the permissions the umask gives. -/

namespace Tyr.Archive

/-- Extract the zip archive `archive` into the directory `dest`, created if
missing, dropping the first `strip` components of every entry name. Entries
with nothing left after stripping are skipped. -/
@[extern "lean_tyr_archive_extract_zip"]
opaque extractZip (archive dest : @& String) (strip : @& Nat) : IO Unit

/-- Extract the gzip-compressed tar archive `archive` into the directory
`dest`, created if missing, dropping the first `strip` components of every
entry name. Entries with nothing left after stripping are skipped; the gzip
checksum and length of every member are checked. -/
@[extern "lean_tyr_archive_extract_tar_gz"]
opaque extractTarGz (archive dest : @& String) (strip : @& Nat) : IO Unit

end Tyr.Archive
