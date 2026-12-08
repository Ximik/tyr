
/-! Addresses of the Hugging Face hub. Nothing here opens a file format. -/

namespace Tyr.HuggingFace

/-- The hub's origin. -/
def hub : String := "https://huggingface.co"

/-- The URL of file `name` of the repository `repo` at commit `revision`; a
dataset repository is named `datasets/<owner>/<name>`. The hub answers with
the file itself or with a redirect to its storage. -/
def fileUrl (repo revision name : String) : String :=
  s!"{hub}/{repo}/resolve/{revision}/{name}"

/-- An `Authorization` header with the token in `HF_TOKEN`, if it is set.
Gated repositories refuse requests without one. -/
def tokenHeaders : IO (Array (String × String)) := do
  match ← IO.getEnv "HF_TOKEN" with
  | some token => pure #[("Authorization", s!"Bearer {token}")]
  | none => pure #[]

end Tyr.HuggingFace
