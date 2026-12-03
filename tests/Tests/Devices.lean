import Tyr.Core.Torch

namespace Tests

/-- Acquired accelerators for runtime admission tests. Pure metadata tests use
DeviceKind and do not depend on accelerator availability. -/
def acceleratorDevices : IO (Array Tyr.Device) := do
  let mut result := #[]
  if ← Tyr.cuda_is_available then
    result := result.push (← Tyr.Device.cuda 0)
  if ← Tyr.mps_is_available then
    result := result.push (← Tyr.Device.mps)
  pure result

end Tests
