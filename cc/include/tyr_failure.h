#pragma once

#include <c10/util/Exception.h>
#include <stdexcept>

// A native check is one of three kinds, and the kind decides what its failure
// becomes: an abort, an error value, or an `IO` error.

namespace tyr {

// A computed value the operation cannot handle: a singular matrix, a
// factorization that does not converge. `tryCall` and `ioCall` turn it into an
// error; anywhere else it aborts.
struct ValueFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Something that reaches an effectful export unchecked: a file, the network, a
// device, another process, state no Lean type carries. Only `ioCall` turns it
// into an error.
struct OutsideFailure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

}  // namespace tyr

// A fact the Lean types establish, or one that holds unless tyr or the machine
// is broken. No wrapper catches its failure: it aborts in every export.
#define TYR_CONTRACT(cond, ...) TORCH_CHECK(cond, __VA_ARGS__)

// A contract on device values: `holds` is a Boolean tensor on the operands'
// device, checked there without a host read. On the CPU a violation aborts at
// once; on CUDA the device asserts and the next synchronization aborts with
// `message`.
#define TYR_CONTRACT_ON_DEVICE(holds, message) ::at::_assert_async(holds, message)

#define TYR_VALUE(cond, ...) \
  do { if (!(cond)) throw ::tyr::ValueFailure(::c10::str(__VA_ARGS__)); } while (0)

#define TYR_OUTSIDE(cond, ...) \
  do { if (!(cond)) throw ::tyr::OutsideFailure(::c10::str(__VA_ARGS__)); } while (0)
