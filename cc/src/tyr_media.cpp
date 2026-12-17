#include "tyr_nat.h"
#include "generated/tyr_ffi.h"
#include "tyr_tensor.h"
#include "tyr_try_result.h"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/imgutils.h>
#include <libavutil/log.h>
#include <libswscale/swscale.h>
}

#include <algorithm>
#include <cstring>
#include <mutex>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::string av_message(int code) {
  char buffer[AV_ERROR_MAX_STRING_SIZE] = {0};
  av_strerror(code, buffer, sizeof(buffer));
  return buffer;
}

void check(int code, const char* what) {
  if (code < 0) throw tyr::OutsideFailure(std::string(what) + ": " + av_message(code));
}

struct FormatContext {
  AVFormatContext* value = nullptr;
  ~FormatContext() { avformat_close_input(&value); }
};

struct CodecContext {
  AVCodecContext* value = nullptr;
  ~CodecContext() { avcodec_free_context(&value); }
};

struct Packet {
  AVPacket* value = av_packet_alloc();
  ~Packet() { av_packet_free(&value); }
};

struct Frame {
  AVFrame* value = av_frame_alloc();
  ~Frame() { av_frame_free(&value); }
};

struct Scaler {
  SwsContext* value = nullptr;
  ~Scaler() { sws_freeContext(value); }
};

// The file's best video stream; a still image is a stream of one frame.
struct Input {
  FormatContext format;
  int stream = -1;

  explicit Input(const char* path) {
    // FFmpeg would log to the process's stderr; a failure reaches the caller
    // as an IO error from its return code instead.
    static std::once_flag quiet;
    std::call_once(quiet, [] { av_log_set_level(AV_LOG_QUIET); });
    check(avformat_open_input(&format.value, path, nullptr, nullptr), "cannot open");
    check(avformat_find_stream_info(format.value, nullptr), "cannot read stream info");
    stream = av_find_best_stream(format.value, AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    check(stream, "no image or video stream");
  }

  AVStream* video() const { return format.value->streams[stream]; }
};

int sws_colorspace(AVColorSpace space) {
  switch (space) {
    case AVCOL_SPC_BT709: return SWS_CS_ITU709;
    case AVCOL_SPC_FCC: return SWS_CS_FCC;
    case AVCOL_SPC_SMPTE240M: return SWS_CS_SMPTE240M;
    case AVCOL_SPC_BT2020_NCL:
    case AVCOL_SPC_BT2020_CL: return SWS_CS_BT2020;
    default: return SWS_CS_DEFAULT;
  }
}

// JPEG's full-range formats are deprecated in swscale, which warns on them; the
// range is passed separately instead.
AVPixelFormat without_jpeg_range(AVPixelFormat format) {
  switch (format) {
    case AV_PIX_FMT_YUVJ420P: return AV_PIX_FMT_YUV420P;
    case AV_PIX_FMT_YUVJ422P: return AV_PIX_FMT_YUV422P;
    case AV_PIX_FMT_YUVJ444P: return AV_PIX_FMT_YUV444P;
    case AV_PIX_FMT_YUVJ440P: return AV_PIX_FMT_YUV440P;
    case AV_PIX_FMT_YUVJ411P: return AV_PIX_FMT_YUV411P;
    default: return format;
  }
}

// Decodes the frames `copies` selects as RGB24 frames `[frames, height, width, 3]`:
// decoded frame `i` is kept `copies(i)` times, and decoding stops once `done()`
// holds or the stream ends. Returns the frames and how many were decoded.
template <typename Copies, typename Done>
std::pair<torch::Tensor, uint64_t> decode(const char* path, Copies copies, Done done) {
  Input input(path);
  const AVCodecParameters* parameters = input.video()->codecpar;
  const AVCodec* codec = avcodec_find_decoder(parameters->codec_id);
  if (codec == nullptr) {
    throw tyr::OutsideFailure(std::string("no decoder for ") + avcodec_get_name(parameters->codec_id));
  }
  CodecContext decoder;
  decoder.value = avcodec_alloc_context3(codec);
  if (decoder.value == nullptr) throw std::bad_alloc();
  check(avcodec_parameters_to_context(decoder.value, parameters), "cannot configure the decoder");
  decoder.value->thread_count = 0;
  check(avcodec_open2(decoder.value, codec, nullptr), "cannot open the decoder");

  Packet packet;
  Frame frame;
  if (packet.value == nullptr || frame.value == nullptr) throw std::bad_alloc();
  Scaler scaler;
  std::vector<uint8_t> pixels;
  int width = 0;
  int height = 0;
  uint64_t decoded = 0;
  uint64_t kept = 0;

  // Takes every frame the decoder has ready; false at the end of the stream.
  const auto drain = [&] {
    while (!done()) {
      const int status = avcodec_receive_frame(decoder.value, frame.value);
      if (status == AVERROR(EAGAIN)) return true;
      if (status == AVERROR_EOF) return false;
      check(status, "cannot decode");
      const uint64_t count = copies(decoded);
      ++decoded;
      if (count > 0) {
        if (kept == 0) {
          width = frame.value->width;
          height = frame.value->height;
        } else if (frame.value->width != width || frame.value->height != height) {
          throw tyr::OutsideFailure("frames have different sizes");
        }
        const auto decoded_format = static_cast<AVPixelFormat>(frame.value->format);
        const auto format = without_jpeg_range(decoded_format);
        const bool full_range =
            frame.value->color_range == AVCOL_RANGE_JPEG || format != decoded_format;
        scaler.value = sws_getCachedContext(
            scaler.value, width, height, format, width, height, AV_PIX_FMT_RGB24,
            SWS_BILINEAR | SWS_ACCURATE_RND | SWS_FULL_CHR_H_INT, nullptr, nullptr, nullptr);
        if (scaler.value == nullptr) throw tyr::OutsideFailure("no conversion to RGB");
        // Fails for an RGB source, which has no coefficients; nothing to set then.
        sws_setColorspaceDetails(
            scaler.value, sws_getCoefficients(sws_colorspace(frame.value->colorspace)),
            full_range, sws_getCoefficients(SWS_CS_DEFAULT), 1,
            0, 1 << 16, 1 << 16);
        const size_t frame_bytes = static_cast<size_t>(width) * static_cast<size_t>(height) * 3;
        const size_t start = pixels.size();
        pixels.resize(start + count * frame_bytes);
        uint8_t* destination[4] = {pixels.data() + start, nullptr, nullptr, nullptr};
        int destination_stride[4] = {width * 3, 0, 0, 0};
        sws_scale(scaler.value, frame.value->data, frame.value->linesize, 0, height, destination,
                  destination_stride);
        for (uint64_t copy = 1; copy < count; ++copy) {
          std::memcpy(pixels.data() + start + copy * frame_bytes, pixels.data() + start, frame_bytes);
        }
        kept += count;
      }
      av_frame_unref(frame.value);
    }
    return false;
  };

  bool more = true;
  while (more && !done()) {
    const int status = av_read_frame(input.format.value, packet.value);
    if (status == AVERROR_EOF) break;
    check(status, "cannot read");
    if (packet.value->stream_index == input.stream) {
      check(avcodec_send_packet(decoder.value, packet.value), "cannot decode");
      more = drain();
    }
    av_packet_unref(packet.value);
  }
  if (more && !done()) {
    check(avcodec_send_packet(decoder.value, nullptr), "cannot decode");
    drain();
  }
  if (kept == 0) throw tyr::OutsideFailure("no frames");

  auto result = torch::empty({static_cast<int64_t>(kept), height, width, 3}, torch::kUInt8);
  std::memcpy(result.data_ptr<uint8_t>(), pixels.data(), pixels.size());
  return {result, decoded};
}

// Every `stride`-th frame, at most `max_frames` of them (all when none).
torch::Tensor decode_strided(const char* path, uint64_t stride, std::optional<uint64_t> max_frames) {
  uint64_t kept = 0;
  return decode(
      path,
      [&](uint64_t index) -> uint64_t {
        if (index % stride != 0) return 0;
        ++kept;
        return 1;
      },
      [&] { return max_frames && kept >= *max_frames; }).first;
}

// The frames numbered by `indices`, in their order; a number given twice gives
// its frame twice. The stream is decoded once, so the frames are taken in
// increasing number and then put in the order asked for.
torch::Tensor decode_indices(const char* path, const std::vector<uint64_t>& indices) {
  TYR_CONTRACT(!indices.empty(), "no frame numbers");
  std::vector<int64_t> order(indices.size());
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(),
                   [&](int64_t a, int64_t b) { return indices[a] < indices[b]; });
  size_t next = 0;
  auto [frames, decoded] = decode(
      path,
      [&](uint64_t index) -> uint64_t {
        uint64_t count = 0;
        while (next < order.size() && indices[order[next]] == index) {
          ++count;
          ++next;
        }
        return count;
      },
      [&] { return next == order.size(); });
  if (next < order.size()) {
    throw tyr::OutsideFailure("frame " + std::to_string(indices[order[next]]) +
                             " requested of a video with " + std::to_string(decoded) + " frames");
  }
  if (std::is_sorted(order.begin(), order.end())) return frames;
  return torch::empty_like(frames).index_copy_(0, torch::tensor(order), frames);
}

// The number of frames of the video stream: the container's count, else its
// packets counted without decoding them (one frame per packet).
uint64_t frame_count(Input& input) {
  const int64_t recorded = input.video()->nb_frames;
  if (recorded > 0) return static_cast<uint64_t>(recorded);
  Packet packet;
  if (packet.value == nullptr) throw std::bad_alloc();
  uint64_t count = 0;
  for (;;) {
    const int status = av_read_frame(input.format.value, packet.value);
    if (status == AVERROR_EOF) break;
    check(status, "cannot read");
    if (packet.value->stream_index == input.stream) ++count;
    av_packet_unref(packet.value);
  }
  return count;
}

}  // namespace

extern "C" {

lean_object* lean_tyr_media_read_image(b_lean_obj_arg path) {
  return tyr::ioCall("readImage", [&] {
    auto frames = decode_strided(lean_string_cstr(path), 1, 1);
    return lean_io_result_mk_ok(giveTensor(frames[0]));
  });
}

lean_object* lean_tyr_media_read_video(
    b_lean_obj_arg path, b_lean_obj_arg stride_obj, b_lean_obj_arg max_frames_obj) {
  return tyr::ioCall("readVideo", [&] {
    const uint64_t stride = tyr::natTo<uint64_t>(stride_obj, "frameStride");
    TYR_CONTRACT(stride > 0, "frameStride must be positive");
    std::optional<uint64_t> max_frames;
    if (!lean_is_scalar(max_frames_obj)) {
      max_frames = tyr::natTo<uint64_t>(lean_ctor_get(max_frames_obj, 0), "maxFrames");
    }
    return lean_io_result_mk_ok(giveTensor(decode_strided(lean_string_cstr(path), stride, max_frames)));
  });
}

lean_object* lean_tyr_media_read_video_frames(b_lean_obj_arg path, b_lean_obj_arg indices_obj) {
  return tyr::ioCall("readVideoFrames", [&] {
    std::vector<uint64_t> indices(lean_array_size(indices_obj));
    for (size_t i = 0; i < indices.size(); ++i) {
      indices[i] = tyr::natTo<uint64_t>(lean_array_get_core(indices_obj, i), "frame number");
    }
    return lean_io_result_mk_ok(giveTensor(decode_indices(lean_string_cstr(path), indices)));
  });
}

lean_object* lean_tyr_media_read_video_info(b_lean_obj_arg path) {
  return tyr::ioCall("readVideoInfo", [&] {
    Input input(lean_string_cstr(path));
    const AVStream* stream = input.video();
    const AVRational rate = av_guess_frame_rate(input.format.value, input.video(), nullptr);
    const uint64_t count = frame_count(input);
    lean_object* info = lean_alloc_ctor(0, 3, sizeof(double));
    lean_ctor_set(info, 0, lean_uint64_to_nat(static_cast<uint64_t>(stream->codecpar->width)));
    lean_ctor_set(info, 1, lean_uint64_to_nat(static_cast<uint64_t>(stream->codecpar->height)));
    lean_ctor_set(info, 2, lean_uint64_to_nat(count));
    lean_ctor_set_float(info, 3 * sizeof(void*), rate.den == 0 ? 0.0 : av_q2d(rate));
    return lean_io_result_mk_ok(info);
  });
}

}  // extern "C"
