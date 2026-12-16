#include "tyr_tensor_metadata.h"
#include "generated/tyr_ffi.h"
#include <ATen/Context.h>
#include <lean/lean.h>
#include <torch/torch.h>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" {
void lean_initialize_runtime_module();
lean_object* initialize_Init(uint8_t);
}

namespace {

using LeanObject = std::unique_ptr<lean_object, decltype(&lean_dec)>;

lean_object* cpuDevice() { return lean_box(static_cast<unsigned>(tyr::lean::DeviceKind::CPU)); }
void require(bool condition, const std::string& message) {
  if (!condition) throw std::runtime_error(message);
}

void phase(const std::string& label) {
  std::cout << "[metadata] " << label << std::endl;
}

void requireIoSuccess(lean_object* result, const std::string& context) {
  if (lean_io_result_is_ok(result)) return;
  std::cerr << "Native IO error during " << context << ":\n";
  lean_io_result_show_error(result);
  throw std::runtime_error(context + " returned an IO error");
}

template <typename Action>
void requireError(const std::string& fragment, Action action) {
  try {
    action();
  } catch (const c10::Error& error) {
    require(std::string(error.what()).find(fragment) != std::string::npos,
            "Unexpected native error: " + std::string(error.what()));
    return;
  }
  throw std::runtime_error("Expected native rejection containing: " + fragment);
}

void testDeviceConversion() {
  using tyr::metadata::deviceFromLeanTag;
  using tyr::metadata::leanDeviceTag;
  constexpr auto cuda = static_cast<unsigned>(tyr::lean::DeviceKind::CUDA);
  constexpr auto cpu = static_cast<unsigned>(tyr::lean::DeviceKind::CPU);
  constexpr auto mps = static_cast<unsigned>(tyr::lean::DeviceKind::MPS);
  const auto max_index = static_cast<uint64_t>(std::numeric_limits<c10::DeviceIndex>::max());
  require(deviceFromLeanTag(cpu).is_cpu(), "CPU must decode to CPU");
  require(deviceFromLeanTag(cuda, 0).index() == 0, "CUDA zero must retain its index");
  require(deviceFromLeanTag(cuda, max_index).index() == max_index,
          "Largest representable CUDA index must remain unchanged");
  for (const auto index : {max_index + 1, uint64_t{255}, uint64_t{256},
                          std::numeric_limits<uint64_t>::max()}) {
    requireError("CUDA device index", [=] { (void)deviceFromLeanTag(cuda, index); });
  }
  requireError("Invalid Lean Device constructor tag", [] { (void)deviceFromLeanTag(mps + 1); });
#ifdef __APPLE__
  require(deviceFromLeanTag(mps).is_mps(), "Apple MPS must decode to MPS without CPU fallback");
#else
  requireError("MPS devices are unsupported", [] { (void)deviceFromLeanTag(mps); });
#endif
  require(leanDeviceTag(c10::Device(c10::DeviceType::CPU)) == cpu,
          "Native CPU must encode as CPU");
  require(leanDeviceTag(c10::Device(c10::DeviceType::CUDA, 0)) == cuda,
          "Native CUDA must encode as CUDA");
  require(leanDeviceTag(c10::Device(c10::DeviceType::MPS)) == mps,
          "Native MPS must encode as MPS");
  requireError("Unsupported native tensor device", [] {
    (void)leanDeviceTag(c10::Device(c10::DeviceType::Meta));
  });
  requireError("no concrete index", [] {
    (void)leanDeviceTag(c10::Device(c10::DeviceType::CUDA));
  });
}

void testDtypeRegistry() {
  using namespace tyr::metadata;
  constexpr auto count = static_cast<size_t>(c10::ScalarType::Undefined);
  static_assert(dtypeInfos.size() == count, "Update the complete PyTorch dtype inventory");
  std::array<bool, count> seen{};
  for (unsigned tag = 0; tag < dtypeInfos.size(); ++tag) {
    const auto& info = dtypeInfos[tag];
    const auto ordinal = static_cast<size_t>(info.scalar_type);
    require(ordinal < count && !seen[ordinal], "Duplicate or invalid native dtype mapping");
    seen[ordinal] = true;
    require(scalarTypeFromLeanDTypeTag(tag) == info.scalar_type, "Lean dtype tag decode mismatch");
    require(leanDTypeTag(info.scalar_type) == tag, "Lean dtype tag encode mismatch");
  }
  for (bool present : seen) require(present, "Missing native ScalarType entry");
  require(!scalarTypeFromLeanDTypeTag(tyr::lean::DTypeCount), "Tags past the last constructor are not dtypes");
  const auto complexSize = [](tyr::lean::DType tag) {
    return c10::elementSize(*scalarTypeFromLeanDTypeTag(static_cast<unsigned>(tag)));
  };
  require(complexSize(tyr::lean::DType::Complex32) == 4 &&
          complexSize(tyr::lean::DType::Complex64) == 8 &&
          complexSize(tyr::lean::DType::Complex128) == 16,
          "Complex names count the total bits of both components");
}

// Exercise actual RawTensor load and metadata exports, not just the helper.
// CPU complex tensors need no accelerator and retain exact canonical widths.
torch::Tensor scalarFixture(c10::ScalarType dtype) {
  const auto options = torch::TensorOptions().dtype(dtype);
  if (c10::isComplexType(dtype)) {
    return torch::full({}, c10::Scalar(c10::complex<double>(1.25, -2.5)), options);
  }
  return torch::full({}, 1.25, options);
}

// The fixture's bytes, written raw to a file and read through the SafeTensors
// load export as one exact `Tyr.SafeTensors.Read`.
LeanObject loadThroughRawABI(const std::filesystem::path& directory,
                            c10::ScalarType dtype, const std::string& name) {
  const auto path = directory / (name + ".bin");
  const auto fixture = scalarFixture(dtype).contiguous();
  {
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    file.write(static_cast<const char*>(fixture.data_ptr()), static_cast<std::streamsize>(fixture.nbytes()));
    require(static_cast<bool>(file), "write fixture " + name);
  }
  // `Stored`: file, shape, offset and length are objects; the dtype tag is a scalar field.
  auto* stored = lean_alloc_ctor(0, 4, 1);
  lean_ctor_set(stored, 0, lean_mk_string(path.string().c_str()));
  lean_ctor_set(stored, 1, lean_alloc_array(0, 0));
  lean_ctor_set(stored, 2, lean_box(0));
  lean_ctor_set(stored, 3, lean_usize_to_nat(fixture.nbytes()));
  lean_ctor_set_uint8(stored, 4 * sizeof(void*), static_cast<uint8_t>(tyr::metadata::leanDTypeTag(dtype)));
  // `Read`: the stored record, and the dtype to read it at as a scalar field.
  auto* read = lean_alloc_ctor(0, 1, 1);
  lean_ctor_set(read, 0, stored);
  lean_ctor_set_uint8(read, sizeof(void*), static_cast<uint8_t>(tyr::metadata::leanDTypeTag(dtype)));
  LeanObject records(lean_alloc_array(1, 1), lean_dec);
  lean_array_set_core(records.get(), 0, read);
  LeanObject result(lean_tyr_safetensors_load(records.get(), cpuDevice()), lean_dec);
  requireIoSuccess(result.get(), "RawTensor load " + name);
  auto* raw = lean_array_get_core(lean_io_result_get_value(result.get()), 0);
  lean_inc(raw);
  return LeanObject(raw, lean_dec);
}

unsigned dtypeThroughRawABI(const std::filesystem::path& directory,
                            c10::ScalarType dtype, const std::string& name) {
  auto tensor = loadThroughRawABI(directory, dtype, name);
  auto* raw = tensor.get();
  LeanObject device(lean_torch_get_device_enum(raw), lean_dec);
  require(lean_is_scalar(device.get()) &&
              lean_unbox(device.get()) == static_cast<unsigned>(tyr::lean::DeviceKind::CPU),
          "RawTensor CPU metadata must report CPU");
  return lean_torch_get_dtype_enum(raw);
}

// `Option DType`: `some` holds the boxed constructor tag.
LeanObject dtypeOption(std::optional<unsigned> tag) {
  if (!tag) return LeanObject(lean_box(0), lean_dec);
  auto* option = lean_alloc_ctor(1, 1, 0);
  lean_ctor_set(option, 0, lean_box(*tag));
  return LeanObject(option, lean_dec);
}

unsigned tagOf(tyr::lean::DType dtype) { return static_cast<unsigned>(dtype); }

LeanObject convertThroughRawABI(lean_object* source, lean_object* device,
                               std::optional<unsigned> dtype, const std::string& context) {
  phase("conversion: " + context);
  auto option = dtypeOption(dtype);
  LeanObject result(lean_torch_convert_tensor(lean_alloc_array(0, 0), source,
                                            device, option.get()), lean_dec);
  return result;
}

void requireConverted(const std::filesystem::path& directory, lean_object* raw, c10::ScalarType dtype,
                      c10::DeviceType device, const std::string& context) {
  // Inspect placement before the write below, which copies the tensor to the CPU
  // only to compare its bytes without reaching into a RawTensor handle.
  LeanObject native_device(lean_torch_get_device_enum(raw), lean_dec);
  const auto expected_device = tyr::metadata::leanDeviceTag(c10::Device(device));
  require(lean_is_scalar(native_device.get()) && lean_unbox(native_device.get()) == expected_device,
          context + " returned the wrong device");
  require(lean_torch_get_dtype_enum(raw) == tyr::metadata::leanDTypeTag(dtype),
          context + " reported the wrong dtype");

  // The tensor's bytes, written by the SafeTensors write export after an empty header.
  const auto path = directory / "converted_scalar.safetensors";
  const auto expected = scalarFixture(dtype).contiguous();
  LeanObject path_object(lean_mk_string(path.string().c_str()), lean_dec);
  LeanObject header(lean_mk_string(""), lean_dec);
  LeanObject tensors(lean_alloc_array(1, 1), lean_dec);
  lean_inc(raw);
  lean_array_set_core(tensors.get(), 0, raw);
  LeanObject lengths(lean_alloc_array(1, 1), lean_dec);
  lean_array_set_core(lengths.get(), 0, lean_box_uint64(expected.nbytes()));
  LeanObject saved(lean_torch_safetensors_write(path_object.get(), header.get(), tensors.get(), lengths.get()),
                   lean_dec);
  requireIoSuccess(saved.get(), context + " save for value inspection");
  std::ifstream file(path, std::ios::binary);
  std::vector<char> bytes((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  require(bytes.size() == 8 + expected.nbytes(), context + " wrote the wrong number of bytes");
  require(std::memcmp(bytes.data() + 8, expected.data_ptr(), expected.nbytes()) == 0,
          context + " changed the scalar value");
}

void testCombinedConversion(const std::filesystem::path& directory) {
  auto input = loadThroughRawABI(directory, c10::ScalarType::Float, "convert_float32");
  auto converted = convertThroughRawABI(input.get(), cpuDevice(), tagOf(tyr::lean::DType::Float64), "CPU F32 to F64");
  requireConverted(directory, converted.get(), c10::ScalarType::Double, c10::DeviceType::CPU,
                   "CPU F32 to F64");
  requireConverted(directory, input.get(), c10::ScalarType::Float, c10::DeviceType::CPU,
                   "CPU conversion source");

  // Conversions LibTorch rejects, and a tag past the last constructor.
  for (const unsigned tag : {tagOf(tyr::lean::DType::QInt8), tagOf(tyr::lean::DType::Bits1x8), tyr::lean::DTypeCount}) {
    bool thrown = false;
    try {
      LeanObject result(lean_torch_cast_dtype(input.get(), static_cast<uint8_t>(tag)), lean_dec);
    } catch (const std::exception&) {
      thrown = true;
    }
    require(thrown, "Unsupported cast must throw (aborting from Lean): " + std::to_string(tag));
    auto option = dtypeOption(tag);
    thrown = false;
    try {
      LeanObject moved(lean_torch_convert_tensor(lean_alloc_array(0, 0), input.get(),
                                               cpuDevice(), option.get()), lean_dec);
    } catch (const std::exception&) {
      thrown = true;
    }
    require(thrown, "Unsupported combined cast must throw (aborting from Lean): " + std::to_string(tag));
  }

  // None retains the actual native dtype, including both complex widths.
  for (const auto dtype : {c10::ScalarType::Float, c10::ScalarType::Double,
                           c10::ScalarType::ComplexFloat, c10::ScalarType::ComplexDouble}) {
    const auto name = std::string("retain_") + c10::toString(dtype);
    auto original = loadThroughRawABI(directory, dtype, name);
    auto retained = convertThroughRawABI(original.get(), cpuDevice(), std::nullopt, name);
    requireConverted(directory, retained.get(), dtype, c10::DeviceType::CPU, name);
  }

  auto complex_input = loadThroughRawABI(directory, c10::ScalarType::ComplexFloat, "cast_complex64");
  auto complex_output = convertThroughRawABI(complex_input.get(), cpuDevice(),
                                            tagOf(tyr::lean::DType::Complex128), "Complex64 to Complex128");
  requireConverted(directory, complex_output.get(), c10::ScalarType::ComplexDouble,
                   c10::DeviceType::CPU, "Complex64 to Complex128");
  const auto complex_tag = static_cast<uint8_t>(tyr::lean::DType::Complex128);
  LeanObject cast_complex(lean_torch_cast_dtype(complex_input.get(), complex_tag), lean_dec);
  requireConverted(directory, cast_complex.get(), c10::ScalarType::ComplexDouble,
                   c10::DeviceType::CPU, "Plain Complex64 to Complex128");

  for (const unsigned tag : {tyr::lean::DTypeCount, 255u}) {
    auto option = dtypeOption(tag);
    bool thrown = false;
    try {
      LeanObject result(lean_torch_convert_tensor(lean_alloc_array(0, 0), input.get(),
                                                cpuDevice(), option.get()), lean_dec);
    } catch (const std::exception&) {
      thrown = true;
    }
    require(thrown, "Invalid dtype tag must throw (aborting from Lean): " + std::to_string(tag));
  }
  for (const uint64_t index : {uint64_t{128}, uint64_t{255}, uint64_t{256},
                               std::numeric_limits<uint64_t>::max()}) {
    LeanObject device(lean_alloc_ctor(static_cast<unsigned>(tyr::lean::DeviceKind::CUDA), 1, 0), lean_dec);
    lean_ctor_set(device.get(), 0, lean_uint64_to_nat(index));
    bool thrown = false;
    try {
      LeanObject result(lean_torch_convert_tensor(lean_alloc_array(0, 0), input.get(),
                                                device.get(), lean_box(0)), lean_dec);
    } catch (const std::exception&) {
      thrown = true;
    }
    require(thrown, "Invalid CUDA index must throw before attempting allocation");
  }

  LeanObject availability(lean_torch_mps_is_available(), lean_dec);
  requireIoSuccess(availability.get(), "MPS availability query");
  if (!lean_unbox(lean_io_result_get_value(availability.get()))) {
    std::cout << "SKIP combined MPS conversion checks: MPS is unavailable.\n";
    return;
  }
  require(at::hasMPS(), "Native availability and ATen MPS capability disagree");
  auto mps_input = convertThroughRawABI(input.get(), lean_box(2), std::nullopt, "CPU F32 to MPS");
  requireConverted(directory, mps_input.get(), c10::ScalarType::Float, c10::DeviceType::MPS,
                   "CPU F32 to MPS");
  auto cpu_double = convertThroughRawABI(mps_input.get(), cpuDevice(), tagOf(tyr::lean::DType::Float64), "MPS F32 to CPU F64");
  requireConverted(directory, cpu_double.get(), c10::ScalarType::Double, c10::DeviceType::CPU,
                   "MPS F32 to CPU F64");
  auto mps_float = convertThroughRawABI(cpu_double.get(), lean_box(2), tagOf(tyr::lean::DType::Float32), "CPU F64 to MPS F32");
  requireConverted(directory, mps_float.get(), c10::ScalarType::Float, c10::DeviceType::MPS,
                   "CPU F64 to MPS F32");
  std::cout << "Combined MPS F32/CPU F64 conversion checks passed in both directions.\n";
}

} // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Usage: test_tensor_metadata TEMP_DIRECTORY");
    // Match Lean 4.29's generated runtime-only entry point. These ABI tests
    // need Init's exported IO helpers, but do not use Std or the Lean frontend.
    phase("initialize Lean runtime");
    lean_initialize_runtime_module();
    phase("initialize Init");
    LeanObject initialized(initialize_Init(1), lean_dec);
    requireIoSuccess(initialized.get(), "Init initialization");
    lean_io_mark_end_initialization();
    phase("device conversion checks");
    testDeviceConversion();
    phase("dtype registry checks");
    testDtypeRegistry();
    phase("RawTensor metadata roundtrips");
    const auto f32 = dtypeThroughRawABI(argv[1], c10::ScalarType::Float, "float32");
    const auto c64 = dtypeThroughRawABI(argv[1], c10::ScalarType::ComplexFloat, "complex64");
    const auto c128 = dtypeThroughRawABI(argv[1], c10::ScalarType::ComplexDouble, "complex128");
    require(f32 == static_cast<unsigned>(tyr::lean::DType::Float32), "Float metadata must report Float32");
    require(c64 == static_cast<unsigned>(tyr::lean::DType::Complex64), "ComplexFloat metadata must report Complex64");
    require(c128 == static_cast<unsigned>(tyr::lean::DType::Complex128), "ComplexDouble metadata must report Complex128");
    require(c64 != c128, "Different complex widths must remain distinguishable");
    phase("dtype and device conversions");
    testCombinedConversion(argv[1]);
    std::cout << "Native tensor metadata checks passed (device bounds/platform, Meta rejection, RawTensor dtype and conversion ABI).\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "Native tensor metadata check failed: " << error.what() << '\n';
    return 1;
  }
}
