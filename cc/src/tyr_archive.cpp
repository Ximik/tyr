// Extraction of zip and gzip-compressed tar archives (zlib for deflate, its
// minizip for the zip directory). Every entry name is checked before anything
// is written: absolute names, `..` components and links are refused, so an
// archive cannot write outside the destination directory. Modes, owners and
// times stored in the archive are not applied: every file gets the permissions
// the umask gives.

#include <unzip.h>
#include <zlib.h>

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

void createDirectories(const fs::path& path) {
  std::error_code error;
  fs::create_directories(path, error);
  if (error) throw tyr::OutsideFailure("cannot create " + path.string() + ": " + error.message());
}

// `name` below `dest`; none if it names `dest` itself.
std::optional<fs::path> entryPath(const fs::path& dest, const std::string& name) {
  if (name.empty() || name.front() == '/' || name.find('\\') != std::string::npos) {
    throw tyr::OutsideFailure("archive entry has an unsafe name: '" + name + "'");
  }
  std::vector<std::string> parts;
  size_t start = 0;
  while (start <= name.size()) {
    const size_t end = std::min(name.find('/', start), name.size());
    const std::string part = name.substr(start, end - start);
    if (part == "..") throw tyr::OutsideFailure("archive entry has an unsafe name: '" + name + "'");
    if (!part.empty() && part != ".") parts.push_back(part);
    start = end + 1;
  }
  if (parts.empty()) return std::nullopt;
  fs::path out = dest;
  for (const auto& part : parts) out /= part;
  return out;
}

// ---- zip ----

// A zip entry's name: its `size_filename` bytes, which need not end with a NUL.
std::string zipEntryName(unzFile zip, const unz_file_info64& info) {
  std::string name(info.size_filename, '\0');
  unz_file_info64 again;
  if (unzGetCurrentFileInfo64(zip, &again, name.data(), name.size(), nullptr, 0, nullptr, 0) != UNZ_OK) {
    throw tyr::OutsideFailure("corrupt zip directory");
  }
  return name;
}

void extractZip(const std::string& archive, const fs::path& dest) {
  std::unique_ptr<void, int (*)(unzFile)> zip(unzOpen64(archive.c_str()), unzClose);
  if (!zip) throw tyr::OutsideFailure("not a readable zip archive: " + archive);
  int status = unzGoToFirstFile(zip.get());
  for (; status == UNZ_OK; status = unzGoToNextFile(zip.get())) {
    unz_file_info64 info;
    if (unzGetCurrentFileInfo64(zip.get(), &info, nullptr, 0, nullptr, 0, nullptr, 0) != UNZ_OK) {
      throw tyr::OutsideFailure("corrupt zip directory in " + archive);
    }
    const std::string name = zipEntryName(zip.get(), info);
    // Bit 0 of the general-purpose flags marks encryption; 0 is stored, 8 deflate.
    if ((info.flag & 1) || (info.compression_method != 0 && info.compression_method != Z_DEFLATED)) {
      throw tyr::OutsideFailure("zip entry '" + name + "' is encrypted or uses an unsupported method");
    }
    if (((info.external_fa >> 16) & 0170000) == 0120000) {
      throw tyr::OutsideFailure("zip entry '" + name + "' is a link");
    }
    const auto path = entryPath(dest, name);
    if (!path) continue;
    // A directory entry ends with '/' or carries the MS-DOS directory attribute.
    if (name.back() == '/' || (info.external_fa & 0x10)) {
      createDirectories(*path);
      continue;
    }
    createDirectories(path->parent_path());
    if (unzOpenCurrentFile(zip.get()) != UNZ_OK) {
      throw tyr::OutsideFailure("cannot extract zip entry '" + name + "'");
    }
    std::ofstream out(*path, std::ios::binary | std::ios::trunc);
    if (!out) throw tyr::OutsideFailure("cannot write " + path->string());
    std::vector<char> buffer(kChunk);
    int read;
    while ((read = unzReadCurrentFile(zip.get(), buffer.data(), static_cast<unsigned>(buffer.size()))) > 0) {
      out.write(buffer.data(), read);
      if (!out) throw tyr::OutsideFailure("cannot write " + path->string());
    }
    // Closing the entry checks its CRC-32 once it has been read to the end.
    const int closed = unzCloseCurrentFile(zip.get());
    if (read < 0 || closed != UNZ_OK) {
      throw tyr::OutsideFailure("cannot extract zip entry '" + name + "': corrupt data");
    }
    out.close();
    if (!out) throw tyr::OutsideFailure("cannot write " + path->string());
  }
  if (status != UNZ_END_OF_LIST_OF_FILE) throw tyr::OutsideFailure("corrupt zip directory in " + archive);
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
    if (field[i] != 0 && field[i] != ' ') throw tyr::OutsideFailure("tar header has a malformed " + what);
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
    if (space == std::string::npos) throw tyr::OutsideFailure("malformed pax header");
    uint64_t length = 0;
    try {
      length = std::stoull(data.substr(pos, space - pos));
    } catch (const std::logic_error&) {
      // `stoull` rejects a record length that is not a number or does not fit.
      throw tyr::OutsideFailure("malformed pax header");
    }
    if (length == 0 || pos + length > data.size()) throw tyr::OutsideFailure("malformed pax header");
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
  explicit TarWriter(fs::path dest) : dest_(std::move(dest)) {}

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
    if (remaining_ > 0 || header_fill_ > 0) throw tyr::OutsideFailure("tar archive ends inside an entry");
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
    if (sum != octal(h + 148, 8, "checksum")) throw tyr::OutsideFailure("tar header checksum mismatch");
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
        const auto path = entryPath(dest_, name);
        if (path) {
          createDirectories(path->parent_path());
          out_.open(*path, std::ios::binary | std::ios::trunc);
          if (!out_) throw tyr::OutsideFailure("cannot write " + path->string());
          path_ = *path;
          kind_ = Kind::File;
        }
        break;
      }
      case '5': {
        const auto path = entryPath(dest_, name);
        if (path) createDirectories(*path);
        break;
      }
      case 'x': kind_ = Kind::PaxPath; break;
      case 'L': kind_ = Kind::LongName; break;
      case 'g': break;  // global pax header: archive comment, nothing to extract
      case '1': case '2':
        throw tyr::OutsideFailure("tar entry '" + name + "' is a link");
      default:
        throw tyr::OutsideFailure("tar entry '" + name + "' has unsupported type '" + std::string(1, type) + "'");
    }
    remaining_ = size;
    padding_ = (512 - size % 512) % 512;
    if (remaining_ == 0) finishEntry();
  }

  void consume(const unsigned char* data, size_t size) {
    switch (kind_) {
      case Kind::File:
        out_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!out_) throw tyr::OutsideFailure("cannot write " + path_.string());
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
        if (!out_) throw tyr::OutsideFailure("cannot write " + path_.string());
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
    if (!file_) throw tyr::OutsideFailure("cannot open " + path);
  }
  // Refills the buffer when it is empty; false at end of file.
  bool fill() {
    if (pos_ < size_) return true;
    size_ = std::fread(buffer_.data(), 1, buffer_.size(), file_.get());
    pos_ = 0;
    if (size_ == 0 && std::ferror(file_.get())) throw tyr::OutsideFailure("cannot read " + path_);
    return size_ > 0;
  }
  unsigned char byte() {
    if (!fill()) throw tyr::OutsideFailure("gzip stream of " + path_ + " is truncated");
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
  if (in.byte() != 0x1f || in.byte() != 0x8b) throw tyr::OutsideFailure(in.path() + " is not gzip data");
  if (in.byte() != 8) throw tyr::OutsideFailure(in.path() + " uses an unsupported gzip method");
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
  z_stream stream;
  std::memset(&stream, 0, sizeof(stream));
  // Negative window bits: raw deflate, the gzip header having been read above.
  TYR_CONTRACT(inflateInit2(&stream, -MAX_WBITS) == Z_OK, "inflate init failed");
  std::unique_ptr<z_stream, int (*)(z_streamp)> guard(&stream, inflateEnd);
  std::vector<unsigned char> out(kChunk);
  uLong crc = crc32(0L, Z_NULL, 0);
  uint64_t total = 0;
  for (;;) {
    if (!in.fill()) throw tyr::OutsideFailure("gzip stream of " + in.path() + " is truncated");
    stream.next_in = in.data();
    stream.avail_in = static_cast<unsigned>(std::min<size_t>(in.available(), UINT32_MAX));
    stream.next_out = out.data();
    stream.avail_out = static_cast<unsigned>(out.size());
    const unsigned before = stream.avail_in;
    const int status = inflate(&stream, Z_NO_FLUSH);
    in.advance(before - stream.avail_in);
    const size_t produced = out.size() - stream.avail_out;
    crc = crc32(crc, out.data(), static_cast<uInt>(produced));
    total += produced;
    sink.feed(out.data(), produced);
    if (status == Z_STREAM_END) break;
    if ((status != Z_OK && status != Z_BUF_ERROR) || (produced == 0 && before == stream.avail_in)) {
      throw tyr::OutsideFailure("corrupt deflate data in " + in.path());
    }
  }
  if (in.le32() != static_cast<uint32_t>(crc)) throw tyr::OutsideFailure("gzip CRC mismatch in " + in.path());
  if (in.le32() != static_cast<uint32_t>(total)) throw tyr::OutsideFailure("gzip length mismatch in " + in.path());
}

void extractTarGz(const std::string& archive, const fs::path& dest) {
  Input in(archive);
  TarWriter tar(dest);
  do inflateMember(in, tar); while (in.fill());
  tar.finish();
}

}  // namespace

extern "C" {

lean_object* lean_tyr_archive_extract_zip(b_lean_obj_arg archive, b_lean_obj_arg dest) {
  return tyr::ioCall("Archive.extractZip", [&] {
    createDirectories(lean_string_cstr(dest));
    extractZip(lean_string_cstr(archive), lean_string_cstr(dest));
    return lean_io_result_mk_ok(lean_box(0));
  });
}

lean_object* lean_tyr_archive_extract_tar_gz(b_lean_obj_arg archive, b_lean_obj_arg dest) {
  return tyr::ioCall("Archive.extractTarGz", [&] {
    createDirectories(lean_string_cstr(dest));
    extractTarGz(lean_string_cstr(archive), lean_string_cstr(dest));
    return lean_io_result_mk_ok(lean_box(0));
  });
}

}  // extern "C"
