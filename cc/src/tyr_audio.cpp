#include "tyr_nat.h"
#include "generated/tyr_ffi.h"
#include "tyr_try_result.h"

#include <miniaudio.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <deque>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {

std::mutex g_audio_mu;
std::mutex g_lifecycle_mu;
std::deque<float> g_audio_fifo;
std::unique_ptr<ma_device> g_capture;
std::atomic<bool> g_running{false};
std::atomic<uint64_t> g_fifo_cap{0};

void capture_callback(ma_device* device, void* /*output*/, const void* input, ma_uint32 frames) {
  if (input == nullptr) return;
  const auto* samples = static_cast<const float*>(input);
  const size_t n = static_cast<size_t>(frames) * device->capture.channels;
  const size_t cap = static_cast<size_t>(g_fifo_cap.load(std::memory_order_relaxed));
  std::lock_guard<std::mutex> lock(g_audio_mu);
  g_audio_fifo.insert(g_audio_fifo.end(), samples, samples + n);
  if (g_audio_fifo.size() > cap) {
    g_audio_fifo.erase(g_audio_fifo.begin(),
                       g_audio_fifo.begin() + static_cast<std::ptrdiff_t>(g_audio_fifo.size() - cap));
  }
}

// The caller holds g_lifecycle_mu. Must not hold g_audio_mu: ma_device_uninit
// waits for a running capture_callback, which takes it.
void stop_capture_locked() {
  g_running.store(false, std::memory_order_release);
  if (g_capture) {
    ma_device_uninit(g_capture.get());
    g_capture.reset();
  }
}

// Waits until the FIFO has a sample, capture is stopped, or `block_ms` passes.
void wait_for_samples(uint64_t block_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(block_ms);
  while (true) {
    {
      std::lock_guard<std::mutex> lock(g_audio_mu);
      if (!g_audio_fifo.empty() || !g_running.load(std::memory_order_acquire)) return;
    }
    if (block_ms == 0 || std::chrono::steady_clock::now() >= deadline) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

std::mutex g_output_mu;

struct Tone {
  std::vector<float> samples;
  size_t offset = 0;
  std::atomic<bool> done{false};
};

void playback_callback(ma_device* device, void* output, const void* /*input*/, ma_uint32 frames) {
  auto* tone = static_cast<Tone*>(device->pUserData);
  auto* out = static_cast<float*>(output);
  // Done only on the period after the last sample, so the tone's end has
  // been handed to the backend before the device is torn down.
  if (tone->offset >= tone->samples.size()) {
    std::fill(out, out + frames, 0.0f);
    tone->done.store(true, std::memory_order_release);
    return;
  }
  const size_t n = std::min(static_cast<size_t>(frames), tone->samples.size() - tone->offset);
  std::copy_n(tone->samples.data() + tone->offset, n, out);
  std::fill(out + n, out + frames, 0.0f);
  tone->offset += n;
}

// A sine tone at 0.3 volume with a 5 ms fade at each end against clicks.
// Blocks until it has played.
void play_tone(double freq_hz, uint64_t duration_ms, uint64_t sample_rate) {
  std::lock_guard<std::mutex> lock(g_output_mu);

  const size_t total = std::max<size_t>(1, static_cast<size_t>(sample_rate * duration_ms / 1000));
  const size_t fade = std::min(static_cast<size_t>(sample_rate * 5 / 1000), total / 2);
  Tone tone;
  tone.samples.resize(total);
  const double step = 2.0 * M_PI * freq_hz / static_cast<double>(sample_rate);
  for (size_t i = 0; i < total; ++i) {
    float env = 1.0f;
    if (i < fade) {
      env = static_cast<float>(i) / static_cast<float>(fade);
    } else if (i >= total - fade) {
      env = static_cast<float>(total - 1 - i) / static_cast<float>(fade);
    }
    tone.samples[i] = static_cast<float>(std::sin(step * static_cast<double>(i))) * env * 0.3f;
  }

  ma_device_config config = ma_device_config_init(ma_device_type_playback);
  config.playback.format = ma_format_f32;
  config.playback.channels = 1;
  config.sampleRate = static_cast<ma_uint32>(sample_rate);
  config.dataCallback = playback_callback;
  config.pUserData = &tone;

  ma_device device;
  TYR_OUTSIDE(ma_device_init(nullptr, &config, &device) == MA_SUCCESS, "no playback device");
  if (ma_device_start(&device) != MA_SUCCESS) {
    ma_device_uninit(&device);
    TYR_OUTSIDE(false, "playback device failed to start");
  }
  while (!tone.done.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ma_device_uninit(&device);
}

// A failure on the detached thread has no caller to report to.
void playToneDetached(double freq_hz, uint64_t duration_ms, uint64_t sample_rate) {
  std::thread([=] {
    try {
      play_tone(freq_hz, duration_ms, sample_rate);
    } catch (const tyr::OutsideFailure&) {
    }
  }).detach();
}

void checkTone(uint64_t freq_hz, uint64_t duration_ms, uint64_t sample_rate) {
  TYR_CONTRACT(freq_hz != 0 && duration_ms != 0 && sample_rate != 0,
      "beep: frequency, duration and sample rate must be positive");
  tyr::productTo<uint64_t>(sample_rate, duration_ms, "sample_rate * duration_ms");
}

}  // namespace

extern "C" {

lean_object* lean_tyr_audio_input_start(
    lean_obj_arg sample_rate_obj,
    lean_obj_arg channels_obj,
    lean_obj_arg buffer_ms_obj) {
  return tyr::ioCall("audio_input_start", [&] {
    tyr::OwnedArg sample_rate_owner(sample_rate_obj), channels_owner(channels_obj),
        buffer_ms_owner(buffer_ms_obj);
    const uint64_t sample_rate = tyr::natTo<uint32_t>(sample_rate_obj, "sample_rate");
    const uint64_t channels = tyr::natTo<uint32_t>(channels_obj, "channels");
    const uint64_t buffer_ms = tyr::natTo<uint32_t>(buffer_ms_obj, "buffer_ms");
    TYR_CONTRACT(sample_rate != 0 && channels != 0, "sample_rate/channels must be > 0");

    std::lock_guard<std::mutex> lifecycle_lock(g_lifecycle_mu);
    stop_capture_locked();
    {
      std::lock_guard<std::mutex> lock(g_audio_mu);
      g_audio_fifo.clear();
    }
    // About 30 s of audio; under backpressure the oldest samples are dropped.
    g_fifo_cap.store(
        tyr::productTo<uint64_t>(tyr::productTo<uint64_t>(sample_rate, channels, "sample_rate * channels"),
                                 30, "30 s of samples"),
        std::memory_order_relaxed);

    ma_device_config config = ma_device_config_init(ma_device_type_capture);
    config.capture.format = ma_format_f32;
    config.capture.channels = static_cast<ma_uint32>(channels);
    config.sampleRate = static_cast<ma_uint32>(sample_rate);
    config.periodSizeInMilliseconds = static_cast<ma_uint32>(buffer_ms == 0 ? 100 : buffer_ms);
    config.dataCallback = capture_callback;

    auto device = std::make_unique<ma_device>();
    TYR_OUTSIDE(ma_device_init(nullptr, &config, device.get()) == MA_SUCCESS, "no capture device");
    g_capture = std::move(device);
    g_running.store(true, std::memory_order_release);
    if (ma_device_start(g_capture.get()) != MA_SUCCESS) {
      stop_capture_locked();
      TYR_OUTSIDE(false, "capture device failed to start (check microphone permission)");
    }
    return lean_io_result_mk_ok(lean_box(0));
  });
}

lean_object* lean_tyr_audio_input_read(
    b_lean_obj_arg max_samples_obj,
    lean_obj_arg block_ms_obj) {
    tyr::OwnedArg block_ms_owner(block_ms_obj);
    const uint64_t max_samples = tyr::natTo<uint64_t>(max_samples_obj, "max_samples");
    const uint64_t block_ms = tyr::natTo<int64_t>(block_ms_obj, "block_ms");
    if (max_samples == 0) return lean_io_result_mk_ok(lean_mk_empty_array());
    wait_for_samples(block_ms);
    std::lock_guard<std::mutex> lock(g_audio_mu);
    const size_t n = std::min(static_cast<size_t>(max_samples), g_audio_fifo.size());
    lean_object* out = lean_alloc_array(n, n);
    for (size_t i = 0; i < n; ++i) {
      lean_array_set_core(out, i, lean_box_float(static_cast<double>(g_audio_fifo.front())));
      g_audio_fifo.pop_front();
    }
    return lean_io_result_mk_ok(out);
}

lean_object* lean_tyr_audio_input_read_buffer(
    b_lean_obj_arg max_samples_obj,
    lean_obj_arg block_ms_obj) {
    tyr::OwnedArg block_ms_owner(block_ms_obj);
    const uint64_t max_samples = tyr::natTo<uint64_t>(max_samples_obj, "max_samples");
    const uint64_t block_ms = tyr::natTo<int64_t>(block_ms_obj, "block_ms");
    if (max_samples == 0) return lean_io_result_mk_ok(lean_alloc_sarray(sizeof(double), 0, 0));
    wait_for_samples(block_ms);
    std::lock_guard<std::mutex> lock(g_audio_mu);
    const size_t n = std::min(static_cast<size_t>(max_samples), g_audio_fifo.size());
    lean_object* out = lean_alloc_sarray(sizeof(double), n, n);
    double* dst = lean_float_array_cptr(out);
    for (size_t i = 0; i < n; ++i) {
      dst[i] = static_cast<double>(g_audio_fifo.front());
      g_audio_fifo.pop_front();
    }
    return lean_io_result_mk_ok(out);
}

lean_object* lean_tyr_audio_input_stop() {
    {
      std::lock_guard<std::mutex> lifecycle_lock(g_lifecycle_mu);
      stop_capture_locked();
    }
    std::lock_guard<std::mutex> lock(g_audio_mu);
    g_audio_fifo.clear();
    return lean_io_result_mk_ok(lean_box(0));
}

lean_object* lean_tyr_audio_output_beep(
    b_lean_obj_arg freq_hz_obj,
    lean_obj_arg duration_ms_obj,
    lean_obj_arg sample_rate_obj) {
  return tyr::ioCall("audio_output_beep", [&] {
    tyr::OwnedArg duration_ms_owner(duration_ms_obj), sample_rate_owner(sample_rate_obj);
    const uint64_t freq_hz = tyr::natTo<uint32_t>(freq_hz_obj, "freq_hz");
    const uint64_t duration_ms = tyr::natTo<uint32_t>(duration_ms_obj, "duration_ms");
    const uint64_t sample_rate = tyr::natTo<uint32_t>(sample_rate_obj, "sample_rate");
    checkTone(freq_hz, duration_ms, sample_rate);
    play_tone(static_cast<double>(freq_hz), duration_ms, sample_rate);
    return lean_io_result_mk_ok(lean_box(0));
  });
}

lean_object* lean_tyr_audio_output_beep_async(
    b_lean_obj_arg freq_hz_obj,
    lean_obj_arg duration_ms_obj,
    lean_obj_arg sample_rate_obj) {
    tyr::OwnedArg duration_ms_owner(duration_ms_obj), sample_rate_owner(sample_rate_obj);
    const uint64_t freq_hz = tyr::natTo<uint32_t>(freq_hz_obj, "freq_hz");
    const uint64_t duration_ms = tyr::natTo<uint32_t>(duration_ms_obj, "duration_ms");
    const uint64_t sample_rate = tyr::natTo<uint32_t>(sample_rate_obj, "sample_rate");
    checkTone(freq_hz, duration_ms, sample_rate);
    playToneDetached(static_cast<double>(freq_hz), duration_ms, sample_rate);
    return lean_io_result_mk_ok(lean_box(0));
}

}  // extern "C"
