import Tests.Devices
import Tyr.Core.Typed.Neural
import LeanTest
import Tests.Assertions

open Tyr

namespace Tests.ExactDTypeContracts

-- Missing dtype information must be represented explicitly, never by a default
-- tensor index that allows differently typed values to share the same type.
example : True := by
  fail_if_success
    have _ : StaticSpec := { shape := #[2], device := .CPU }
  trivial

end Tests.ExactDTypeContracts
