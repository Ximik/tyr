namespace Tyr.Path

/-- `path` with a leading `~` or `~/` replaced by `$HOME`. Unchanged when it has
neither or `HOME` is unset; `~user` is not expanded. -/
def expandHome (path : System.FilePath) : IO System.FilePath := do
  let some home ← IO.getEnv "HOME" | return path
  let text := path.toString
  if text == "~" then return home
  else if text.startsWith "~/" then return s!"{home}{text.drop 1}"
  else return path

end Tyr.Path
