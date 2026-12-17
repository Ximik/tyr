#pragma once
#include <lean/lean.h>
#include <c10/util/Exception.h>
#include <exception>
#include <new>
#include <stdexcept>
#include <string_view>
#include <utility>
#include "tyr_failure.h"

namespace tyr {

// Build errors with the Lean allocator, avoiding a second C++ allocation while
// handling an exception. Lean's allocator retains its ordinary fatal OOM policy.
inline lean_object* errorResult(const char* context, const char* message) noexcept {
  auto* separator = lean_mk_string(": ");
  auto* prefix = lean_string_append(lean_mk_string(context), separator);
  lean_dec(separator);
  auto* detail = lean_mk_string(message);
  auto* text = lean_string_append(prefix, detail);
  lean_dec(detail);
  auto* result = lean_alloc_ctor(0, 1, 0);
  lean_ctor_set(result, 0, text);
  return result;
}

// The export behind a `foo?`: value failures, including libtorch's own
// non-convergence (`c10::LinAlgError`), become `Except.error`. Every other
// exception propagates to Tyr's terminate handler and aborts.
template <typename F>
lean_object* tryCall(const char* context, F&& operation) {
  try {
    auto* payload = std::forward<F>(operation)();
    auto* result = lean_alloc_ctor(1, 1, 0);
    lean_ctor_set(result, 0, payload);
    return result;
  } catch (const ValueFailure& error) {
    return errorResult(context, error.what());
  } catch (const c10::LinAlgError& error) {
    return errorResult(context, error.what_without_backtrace());
  }
}

inline lean_object* ioErrorResult(std::string_view context, std::string_view message) noexcept {
  auto* separator = lean_mk_string(": ");
  auto* prefix = lean_string_append(lean_mk_string_from_bytes(context.data(), context.size()), separator);
  lean_dec(separator);
  auto* detail = lean_mk_string_from_bytes(message.data(), message.size());
  auto* text = lean_string_append(prefix, detail);
  lean_dec(detail);
  return lean_io_result_mk_error(lean_mk_io_user_error(text));
}

// The export behind an `IO` operation: an outside failure and a value failure
// become `IO` errors. Every other exception leaves this `noexcept` function,
// which ends in Tyr's terminate handler and aborts.
template <typename F>
lean_object* ioCall(const char* context, F&& operation) noexcept {
  try {
    return std::forward<F>(operation)();
  } catch (const OutsideFailure& error) {
    return ioErrorResult(context, error.what());
  } catch (const ValueFailure& error) {
    return ioErrorResult(context, error.what());
  }
}

// Runs a call into a library whose refusal is a failure of kind `Failure`: the
// call is where a fact no Lean type carries first becomes known. A missing
// kernel and exhausted memory are not such facts and still abort.
template <typename Failure, typename F>
auto refusalAs(F&& operation) -> decltype(std::forward<F>(operation)()) {
  try {
    return std::forward<F>(operation)();
  } catch (const OutsideFailure&) {
    throw;
  } catch (const ValueFailure&) {
    throw;
  } catch (const c10::NotImplementedError&) {
    throw;
  } catch (const c10::OutOfMemoryError&) {
    throw;
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const c10::Error& error) {
    throw Failure(error.what_without_backtrace());
  } catch (const std::exception& error) {
    throw Failure(error.what());
  }
}

} // namespace tyr
