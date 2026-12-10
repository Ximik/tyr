
/-! Addresses of the Hugging Face hub. Nothing here opens a file format. -/

namespace Tyr.HuggingFace

/-- The hub's origin. -/
def hub : String := "https://huggingface.co"

/-- The URL of file `name` of the repository `repo` at commit `revision`; a
dataset repository is named `datasets/<owner>/<name>`. The hub answers with
the file itself or with a redirect to its storage. -/
def fileUrl (repo revision name : String) : String :=
  s!"{hub}/{repo}/resolve/{revision}/{name}"

/-- The `Authorization` header that presents `token` to the hub. Gated
repositories refuse requests without one. -/
def authorization (token : String) : String × String :=
  ("Authorization", s!"Bearer {token}")

/-- The token in the environment variable `HF_TOKEN`, where the hub's own
tools look for it. -/
def envToken : IO (Option String) :=
  IO.getEnv "HF_TOKEN"

end Tyr.HuggingFace
