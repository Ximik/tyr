// Extraction of zip and gzip-compressed tar archives (miniz for deflate and
// the zip directory). Every entry name is checked before anything is written:
// absolute names, `..` components and links are refused, so an archive cannot
// write outside the destination directory. Modes, owners and times stored in
// the archive are not applied: every file gets the permissions the umask gives.

#include "miniz.h"

#include <lean/lean.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "tyr_nat.h"
#include "tyr_try_result.h"
#include "generated/tyr_ffi.h"

namespace fs = std::filesystem;

namespace {

constexpr size_t kChunk = 1u << 20;

// `name` below `dest`, without its first `strip` components; none if nothing
// is left after stripping.
std::optional<fs::path> entryPath(const fs::path& dest, const std::string& name, uint64_t strip) {
  if (name.empty() || name.front() == '/' || name.find('\\') != std::string::npos) {
    throw std::runtime_error("archive entry has an unsafe name: '" + name + "'");
  }
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= name.size()) {
    const size_t end = std::min(name.find('/', start), name.size());
    const std::string part = name.substr(start, end - start);
    if (part == "..") throw std::runtime_error("archive entry has an unsafe name: '" + name + "'");
    if (!part.empty() && part != ".") parts.push_back(part);
    start = end + 1;
  }
  if (parts.size() <= strip) return std::nullopt;
  fs::path out = dest;
  for (size_t i = strip; i < parts.size(); i++) out /= parts[i];
  return out;
}

// ---- zip ----

void extractZip(const std::string& archive, const fs::path& dest, uint64_t strip) {
  mz_zip_archive zip;
  std::memset(&zip, 0, sizeof(zip));
  if (!mz_zip_reader_init_file(&zip, archive.c_str(), 0)) {
    throw std::runtime_error("not a readable zip archive: " + archive + " (" +
                             mz_zip_get_error_string(mz_zip_get_last_error(&zip)) + ")");
  }
  std::unique_ptr<mz_zip_archive, mz_bool (*)(mz_zip_archive*)> guard(&zip, mz_zip_reader_end);
  const mz_uint count = mz_zip_reader_get_num_files(&zip);
  for (mz_uint i = 0; i < count; i++) {
    mz_zip_archive_file_stat stat;
    if (!mz_zip_reader_file_stat(&zip, i, &stat)) throw std::runtime_error("corrupt zip directory in " + archive);
    const std::string name = stat.m_filename;
    if (stat.m_is_encrypted || !stat.m_is_supported) {
      throw std::runtime_error("zip entry '" + name + "' is encrypted or uses an unsupported method");
    }
    if (((stat.m_external_attr >> 16) & 0170000) == 0120000) {
      throw std::runtime_error("zip entry '" + name + "' is a link");
    }
    const auto path = entryPath(dest, name, strip);
    if (!path) continue;
    if (stat.m_is_directory) {
      fs::create_directories(*path);
      continue;
    }
    fs::create_directories(path->parent_path());
    if (!mz_zip_reader_extract_to_file(&zip, i, path->c_str(), 0)) {
      throw std::runtime_error("cannot extract zip entry '" + name + "': " +
                               mz_zip_get_error_string(mz_zip_get_last_error(&zip)));
    }
  }
}

// ---- tar ----

uint64_t octal(const unsigned char* field, size_t size, const std::string& what) {
  if (field[0] & 0x80) {  // base-256 (GNU) for values that do not fit the octal field
    uint64_t value = field[0] & 0x7f;
    for (size_t i = 1; i < size; i++) value = (value << 8) | field[i];
    return value;
  }
  uint64_t value = 0;
  size_t i = 0;
  while (i < size && field[i] == ' ') i++;
  for (; i < size && field[i] >= '0' && field[i] <= '7'; i++) value = value * 8 + (field[i] - '0');
  for (; i < size; i++) {
    if (field[i] != 0 && field[i] != ' ') throw std::runtime_error("tar header has a malformed " + what);
  }
  return value;
}

std::string cstring(const unsigned char* field, size_t size) {
  const auto* end = static_cast<const unsigned char*>(std::memchr(field, 0, size));
  return std::string(reinterpret_cast<const char*>(field), end ? end - field : size);
}

// The `path` record of a pax extended header, if there is one.
std::optional<std::string> paxPath(const std::string& data) {
  std::optional<std::string> path;
  size_t pos = 0;
  while (pos < data.size()) {
    const size_t space = data.find(' ', pos);
    if (space == std::string::npos) throw std::runtime_error("malformed pax header");
    const uint64_t length = std::stoull(data.substr(pos, space - pos));
    if (length == 0 || pos + length > data.size()) throw std::runtime_error("malformed pax header");
    const std::string record = data.substr(space + 1, pos + length - space - 2);
    const size_t eq = record.find('=');
    if (eq != std::string::npos && record.substr(0, eq) == "path") path = record.substr(eq + 1);
    pos += length;
  }
  return path;
}

// Consumes the decompressed bytes of a tar archive.
class TarWriter {
 public:
  TarWriter(fs::path dest, uint64_t strip) : dest_(std::move(dest)), strip_(strip) {}

  void feed(const unsigned char* data, size_t size) {
    while (size > 0) {
      if (finished_) return;  // bytes after the end-of-archive blocks are ignored
      if (remaining_ > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(remaining_, size));
        consume(data, n);
        data += n;
        size -= n;
        remaining_ -= n;
        if (remaining_ == 0) finishEntry();
        continue;
      }
      if (padding_ > 0) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(padding_, size));
        data += n;
        size -= n;
        padding_ -= n;
        continue;
      }
      const size_t n = std::min(size, header_.size() - header_fill_);
      std::memcpy(header_.data() + header_fill_, data, n);
      header_fill_ += n;
      data += n;
      size -= n;
      if (header_fill_ == header_.size()) {
        header_fill_ = 0;
        startEntry();
      }
    }
  }

  void finish() const {
    if (remaining_ > 0 || header_fill_ > 0) throw std::runtime_error("tar archive ends inside an entry");
  }

 private:
  enum class Kind { Skip, File, PaxPath, LongName };

  void startEntry() {
    const unsigned char* h = header_.data();
    if (std::all_of(header_.begin(), header_.end(), [](unsigned char c) { return c == 0; })) {
      if (++zero_blocks_ == 2) finished_ = true;
      return;
    }
    zero_blocks_ = 0;
    uint64_t sum = 0;
    for (size_t i = 0; i < header_.size(); i++) sum += (i >= 148 && i < 156) ? ' ' : h[i];
    if (sum != octal(h + 148, 8, "checksum")) throw std::runtime_error("tar header checksum mismatch");
    const uint64_t size = octal(h + 124, 12, "size");
    const char type = static_cast<char>(h[156]);
    std::string name = cstring(h, 100);
    if (std::memcmp(h + 257, "ustar", 5) == 0) {
      const std::string prefix = cstring(h + 345, 155);
      if (!prefix.empty()) name = prefix + "/" + name;
    }
    if (next_name_) {
      name = *next_name_;
      next_name_.reset();
    }
    kind_ = Kind::Skip;
    text_.clear();
    switch (type) {
      case '0': case '\0': case '7': {
        const auto path = entryPath(dest_, name, strip_);
        if (path) {
          fs::create_directories(path->parent_path());
          out_.open(*path, std::ios::binary | std::ios::trunc);
          if (!out_) throw std::runtime_error("cannot write " + path->string());
          path_ = *path;
          kind_ = Kind::File;
        }
        break;
      }
      case '5': {
        const auto path = entryPath(dest_, name, strip_);
        if (path) fs::create_directories(*path);
        break;
      }
      case 'x': kind_ = Kind::PaxPath; break;
      case 'L': kind_ = Kind::LongName; break;
      case 'g': break;  // global pax header: archive comment, nothing to extract
      case '1': case '2':
        throw std::runtime_error("tar entry '" + name + "' is a link");
      default:
        throw std::runtime_error("tar entry '" + name + "' has unsupported type '" + std::string(1, type) + "'");
    }
    remaining_ = size;
    padding_ = (512 - size % 512) % 512;
    if (remaining_ == 0) finishEntry();
  }

  void consume(const unsigned char* data, size_t size) {
    switch (kind_) {
      case Kind::File:
        out_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!out_) throw std::runtime_error("cannot write " + path_.string());
        break;
      case Kind::PaxPath:
      case Kind::LongName:
        text_.append(reinterpret_cast<const char*>(data), size);
        break;
      case Kind::Skip:
        break;
    }
  }

  void finishEntry() {
    switch (kind_) {
      case Kind::File:
        out_.close();
        if (!out_) throw std::runtime_error("cannot write " + path_.string());
        break;
      case Kind::PaxPath:
        if (auto path = paxPath(text_)) next_name_ = *path;
        break;
      case Kind::LongName:
        next_name_ = cstring(reinterpret_cast<const unsigned char*>(text_.data()), text_.size());
        break;
      case Kind::Skip:
        break;
    }
    kind_ = Kind::Skip;
  }

  fs::path dest_;
  uint64_t strip_;
  std::array<unsigned char, 512> header_{};
  size_t header_fill_ = 0;
  uint64_t remaining_ = 0;
  uint64_t padding_ = 0;
  int zero_blocks_ = 0;
  bool finished_ = false;
  Kind kind_ = Kind::Skip;
  std::ofstream out_;
  fs::path path_;
  std::string text_;
  std::optional<std::string> next_name_;
};

// ---- gzip ----

class Input {
 public:
  explicit Input(const std::string& path) : file_(std::fopen(path.c_str(), "rb"), std::fclose), path_(path) {
    if (!file_) throw std::runtime_error("cannot open " + path);
  }
  // Refills the buffer when it is empty; false at end of file.
  bool fill() {
    if (pos_ < size_) return true;
    size_ = std::fread(buffer_.data(), 1, buffer_.size(), file_.get());
    pos_ = 0;
    if (size_ == 0 && std::ferror(file_.get())) throw std::runtime_error("cannot read " + path_);
    return size_ > 0;
  }
  unsigned char byte() {
    if (!fill()) throw std::runtime_error("gzip stream of " + path_ + " is truncated");
    return buffer_[pos_++];
  }
  uint32_t le32() {
    uint32_t v = 0;
    for (int i = 0; i < 4; i++) v |= static_cast<uint32_t>(byte()) << (8 * i);
    return v;
  }
  unsigned char* data() { return buffer_.data() + pos_; }
  size_t available() const { return size_ - pos_; }
  void advance(size_t n) { pos_ += n; }
  const std::string& path() const { return path_; }

 private:
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> file_;
  std::string path_;
  std::vector<unsigned char> buffer_ = std::vector<unsigned char>(kChunk);
  size_t pos_ = 0;
  size_t size_ = 0;
};

void skipGzipHeader(Input& in) {
  if (in.byte() != 0x1f || in.byte() != 0x8b) throw std::runtime_error(in.path() + " is not gzip data");
  if (in.byte() != 8) throw std::runtime_error(in.path() + " uses an unsupported gzip method");
  const unsigned char flags = in.byte();
  for (int i = 0; i < 6; i++) in.byte();  // mtime, extra flags, OS
  if (flags & 4) {
    const unsigned length = in.byte() | (in.byte() << 8);
    for (unsigned i = 0; i < length; i++) in.byte();
  }
  if (flags & 8) while (in.byte() != 0) {}
  if (flags & 16) while (in.byte() != 0) {}
  if (flags & 2) { in.byte(); in.byte(); }
}

// Inflates one gzip member into `sink` and checks its CRC-32 and length.
void inflateMember(Input& in, TarWriter& sink) {
  skipGzipHeader(in);
  mz_stream stream;
  std::memset(&stream, 0, sizeof(stream));
  if (mz_inflateInit2(&stream, -MZ_DEFAULT_WINDOW_BITS) != MZ_OK) throw std::runtime_error("inflate init failed");
  std::unique_ptr<mz_stream, int (*)(mz_streamp)> guard(&stream, mz_inflateEnd);
  std::vector<unsigned char> out(kChunk);
  mz_ulong crc = mz_crc32(MZ_CRC32_INIT, nullptr, 0);
  uint64_t total = 0;
  for (;;) {
    if (!in.fill()) throw std::runtime_error("gzip stream of " + in.path() + " is truncated");
    stream.next_in = in.data();
    stream.avail_in = static_cast<unsigned>(std::min<size_t>(in.available(), UINT32_MAX));
    stream.next_out = out.data();
    stream.avail_out = static_cast<unsigned>(out.size());
    const unsigned before = stream.avail_in;
    const int status = mz_inflate(&stream, MZ_NO_FLUSH);
    in.advance(before - stream.avail_in);
    const size_t produced = out.size() - stream.avail_out;
    crc = mz_crc32(crc, out.data(), produced);
    total += produced;
    sink.feed(out.data(), produced);
    if (status == MZ_STREAM_END) break;
    if ((status != MZ_OK && status != MZ_BUF_ERROR) || (produced == 0 && before == stream.avail_in)) {
      throw std::runtime_error("corrupt deflate data in " + in.path());
    }
  }
  if (in.le32() != static_cast<uint32_t>(crc)) throw std::runtime_error("gzip CRC mismatch in " + in.path());
  if (in.le32() != static_cast<uint32_t>(total)) throw std::runtime_error("gzip length mismatch in " + in.path());
}

void extractTarGz(const std::string& archive, const fs::path& dest, uint64_t strip) {
  Input in(archive);
  TarWriter tar(dest, strip);
  do inflateMember(in, tar); while (in.fill());
  tar.finish();
}

void prepare(const fs::path& dest) {
  fs::create_directories(dest);
}

}  // namespace

extern "C" {

lean_object* lean_tyr_archive_extract_zip(b_lean_obj_arg archive, b_lean_obj_arg dest, b_lean_obj_arg strip) {
  return tyr::ioCall("Archive.extractZip", [&] {
    const uint64_t components = tyr::natTo<uint64_t>(strip, "strip");
    prepare(lean_string_cstr(dest));
    extractZip(lean_string_cstr(archive), lean_string_cstr(dest), components);
    return lean_io_result_mk_ok(lean_box(0));
  });
}

lean_object* lean_tyr_archive_extract_tar_gz(b_lean_obj_arg archive, b_lean_obj_arg dest, b_lean_obj_arg strip) {
  return tyr::ioCall("Archive.extractTarGz", [&] {
    const uint64_t components = tyr::natTo<uint64_t>(strip, "strip");
    prepare(lean_string_cstr(dest));
    extractTarGz(lean_string_cstr(archive), lean_string_cstr(dest), components);
    return lean_io_result_mk_ok(lean_box(0));
  });
}

}  // extern "C"
