import LeanTest
import Lean.Data.Json
import Examples.NanoChat.Tasks

open Examples.NanoChat.Tasks

@[test]
def testSmolTalkRejectsBadRoleOrder : IO Unit := do
  let json ← IO.ofExcept (Lean.Json.parse
    "{\"messages\":[{\"role\":\"assistant\",\"content\":\"bad\"},{\"role\":\"user\",\"content\":\"u\"}]}")
  match smolTalkOfRow? json with
  | .ok _ => LeanTest.fail "Expected invalid SmolTalk row to be rejected"
  | .error _ => pure ()
