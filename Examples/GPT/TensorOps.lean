import Tyr.Core.Typed.Neural
import Tyr.Core.Typed.Indices
import Tyr.Core.TensorStruct

namespace Examples.GPT

open Tyr

variable {device : Device}

abbrev Activation (s : Shape) := Tensor { shape := s, dtype := .Float32, device := device }
abbrev Tokens (s : Shape) (vocab : Nat) := Indices s vocab device

end Examples.GPT
