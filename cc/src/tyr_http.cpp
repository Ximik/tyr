// HTTP requests (cpp-httplib over Mbed TLS) and SHA-256 of files.
//
// Every request opens its own connection and follows no redirect: the caller
// decides where a redirect may go and which headers travel with it. Server
// certificates are checked against the root certificates compiled into the
// library (tyr_ca_bundle.cpp, generated from certifi's cacert.pem), never
// against the system's.

#define CPPHTTPLIB_MBEDTLS_SUPPORT
#include <httplib.h>

#include <mbedtls/sha256.h>

#include <lean/lean.h>

#include <algorithm>
#include <cctype>
#include <cstring>
#include <filesystem>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "tyr_try_result.h"
#include "generated/tyr_ffi.h"

namespace tyr {
extern const char kCaBundle[];
extern const std::size_t kCaBundleSize;
}

namespace {

constexpr time_t kConnectTimeoutSeconds = 30;
constexpr time_t kReadTimeoutSeconds = 60;
// A response read into memory is a listing or an error page; anything larger
// is a file and goes through download.
constexpr std::size_t kMaxMemoryBody = 64u << 20;
constexpr std::size_t kMaxErrorBody = 64u << 10;
constexpr std::size_t kFileBuffer = 1u << 20;

struct Url {
  std::string origin;  // scheme://host[:port]
  std::string target;  // path and query, starting with '/'
};

Url parseUrl(const std::string& url) {
  const auto scheme_end = url.find("://");
  if (scheme_end == std::string::npos) throw std::runtime_error("not an absolute URL: " + url);
  const std::string scheme = url.substr(0, scheme_end);
  if (scheme != "https" && scheme != "http") throw std::runtime_error("unsupported URL scheme: " + url);
  const auto host_start = scheme_end + 3;
  const auto path_start = url.find('/', host_start);
  Url out;
  out.origin = url.substr(0, path_start);
  out.target = path_start == std::string::npos ? "/" : url.substr(path_start);
  if (out.origin.size() == host_start) throw std::runtime_error("URL has no host: " + url);
  return out;
}

std::unique_ptr<httplib::Client> makeClient(const Url& url) {
  auto client = std::make_unique<httplib::Client>(url.origin);
  if (!client->is_valid()) throw std::runtime_error("cannot create a client for " + url.origin);
  client->set_follow_location(false);
  client->set_connection_timeout(kConnectTimeoutSeconds, 0);
  client->set_read_timeout(kReadTimeoutSeconds, 0);
  client->enable_server_certificate_verification(true);
  client->enable_server_hostname_verification(true);
  client->load_ca_cert_store(tyr::kCaBundle, tyr::kCaBundleSize);
  return client;
}

httplib::Headers headersOf(b_lean_obj_arg pairs) {
  httplib::Headers out;
  const size_t n = lean_array_size(pairs);
  for (size_t i = 0; i < n; i++) {
    lean_object* pair = lean_array_get_core(pairs, i);
    out.emplace(lean_string_cstr(lean_ctor_get(pair, 0)), lean_string_cstr(lean_ctor_get(pair, 1)));
  }
  return out;
}

lean_object* mkString(const std::string& s) { return lean_mk_string_from_bytes(s.data(), s.size()); }

lean_object* leanHeaders(const httplib::Headers& headers) {
  lean_object* arr = lean_mk_empty_array();
  for (const auto& [name, value] : headers) {
    std::string lower = name;
    for (auto& c : lower) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    lean_object* pair = lean_alloc_ctor(0, 2, 0);
    lean_ctor_set(pair, 0, mkString(lower));
    lean_ctor_set(pair, 1, mkString(value));
    arr = lean_array_push(arr, pair);
  }
  return arr;
}

lean_object* mkByteArray(const std::string& bytes) {
  lean_object* arr = lean_alloc_sarray(1, bytes.size(), bytes.size());
  if (!bytes.empty()) std::memcpy(lean_sarray_cptr(arr), bytes.data(), bytes.size());
  return arr;
}

std::string failure(const httplib::Result& result, const std::string& url) {
  return "request to " + url + " failed: " + httplib::to_string(result.error());
}

class Sha256 {
 public:
  Sha256() {
    mbedtls_sha256_init(&ctx_);
    if (mbedtls_sha256_starts(&ctx_, 0) != 0) throw std::runtime_error("sha256 start failed");
  }
  ~Sha256() { mbedtls_sha256_free(&ctx_); }
  Sha256(const Sha256&) = delete;
  Sha256& operator=(const Sha256&) = delete;
  void update(const char* data, size_t size) {
    if (mbedtls_sha256_update(&ctx_, reinterpret_cast<const unsigned char*>(data), size) != 0) {
      throw std::runtime_error("sha256 update failed");
    }
  }
  std::string hex() {
    unsigned char digest[32];
    if (mbedtls_sha256_finish(&ctx_, digest) != 0) throw std::runtime_error("sha256 finish failed");
    static const char* digits = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 32; i++) {
      out[2 * i] = digits[digest[i] >> 4];
      out[2 * i + 1] = digits[digest[i] & 15];
    }
    return out;
  }

 private:
  mbedtls_sha256_context ctx_;
};

struct File {
  std::FILE* handle = nullptr;
  File(const std::string& path, const char* mode) : handle(std::fopen(path.c_str(), mode)) {
    if (!handle) throw std::runtime_error("cannot open " + path);
  }
  ~File() {
    if (handle) std::fclose(handle);
  }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  void close(const std::string& path) {
    const int rc = std::fclose(handle);
    handle = nullptr;
    if (rc != 0) throw std::runtime_error("cannot write " + path);
  }
};

// Bytes of `path`, hashed into `sha`; 0 if the file does not exist.
uint64_t hashExisting(const std::string& path, Sha256& sha) {
  std::FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) return 0;
  std::unique_ptr<std::FILE, int (*)(std::FILE*)> guard(f, std::fclose);
  std::string buffer(kFileBuffer, '\0');
  uint64_t total = 0;
  for (;;) {
    const size_t n = std::fread(buffer.data(), 1, buffer.size(), f);
    if (n > 0) {
      sha.update(buffer.data(), n);
      total += n;
    }
    if (n < buffer.size()) {
      if (std::ferror(f)) throw std::runtime_error("cannot read " + path);
      return total;
    }
  }
}

uint64_t existingSize(const std::string& path) {
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  return ec ? 0 : static_cast<uint64_t>(size);
}

// The first byte position of a `Content-Range: bytes first-last/total` value.
bool rangeStart(const std::string& value, uint64_t& first) {
  if (value.rfind("bytes ", 0) != 0) return false;
  const auto dash = value.find('-', 6);
  if (dash == std::string::npos || dash == 6) return false;
  first = 0;
  for (size_t i = 6; i < dash; i++) {
    if (!std::isdigit(static_cast<unsigned char>(value[i]))) return false;
    first = first * 10 + static_cast<uint64_t>(value[i] - '0');
  }
  return true;
}

}  // namespace

extern "C" {

lean_object* lean_tyr_http_fetch_once(b_lean_obj_arg url_obj, b_lean_obj_arg headers_obj) {
  return tyr::ioCall("Http.fetchOnce", [&] {
    const std::string url(lean_string_cstr(url_obj));
    const Url parsed = parseUrl(url);
    auto client = makeClient(parsed);
    std::string body;
    bool too_large = false;
    auto result = client->Get(
        parsed.target, headersOf(headers_obj),
        [&](const char* data, size_t size) {
          if (body.size() + size > kMaxMemoryBody) {
            too_large = true;
            return false;
          }
          body.append(data, size);
          return true;
        });
    if (too_large) throw std::runtime_error("response from " + url + " exceeds " + std::to_string(kMaxMemoryBody) + " bytes");
    if (!result) throw std::runtime_error(failure(result, url));
    lean_object* response = lean_alloc_ctor(0, 3, 0);
    lean_ctor_set(response, 0, lean_usize_to_nat(static_cast<size_t>(result->status)));
    lean_ctor_set(response, 1, leanHeaders(result->headers));
    lean_ctor_set(response, 2, mkByteArray(body));
    return lean_io_result_mk_ok(response);
  });
}

lean_object* lean_tyr_http_download_once(b_lean_obj_arg url_obj, b_lean_obj_arg headers_obj,
                                         b_lean_obj_arg path_obj) {
  return tyr::ioCall("Http.downloadOnce", [&] {
    const std::string url(lean_string_cstr(url_obj));
    const std::string path(lean_string_cstr(path_obj));
    const Url parsed = parseUrl(url);
    auto client = makeClient(parsed);
    httplib::Headers headers = headersOf(headers_obj);
    const uint64_t existing = existingSize(path);
    if (existing > 0) headers.emplace("Range", "bytes=" + std::to_string(existing) + "-");

    enum class Mode { Error, Replace, Append } mode = Mode::Error;
    int status = 0;
    httplib::Headers response_headers;
    std::string error_body;
    std::string layout_error;
    std::unique_ptr<File> file;
    std::unique_ptr<Sha256> sha;
    uint64_t written = existing;

    auto result = client->Get(
        parsed.target, headers,
        [&](const httplib::Response& response) {
          status = response.status;
          response_headers = response.headers;
          if (status == 200) {
            mode = Mode::Replace;
            sha = std::make_unique<Sha256>();
            file = std::make_unique<File>(path, "wb");
            written = 0;
          } else if (status == 206) {
            uint64_t first = 0;
            if (existing == 0 || !rangeStart(response.get_header_value("Content-Range"), first) ||
                first != existing) {
              layout_error = "206 response from " + url + " does not continue at byte " +
                             std::to_string(existing) + " (Content-Range: " +
                             response.get_header_value("Content-Range") + ")";
              return false;
            }
            mode = Mode::Append;
            sha = std::make_unique<Sha256>();
            if (hashExisting(path, *sha) != existing) {
              layout_error = path + " changed during the download";
              return false;
            }
            file = std::make_unique<File>(path, "ab");
          }
          return true;
        },
        [&](const char* data, size_t size) {
          if (mode == Mode::Error) {
            if (error_body.size() < kMaxErrorBody) {
              error_body.append(data, std::min(size, kMaxErrorBody - error_body.size()));
            }
            return true;
          }
          if (std::fwrite(data, 1, size, file->handle) != size) {
            layout_error = "cannot write " + path;
            return false;
          }
          sha->update(data, size);
          written += size;
          return true;
        });
    if (!layout_error.empty()) throw std::runtime_error(layout_error);
    if (file) file->close(path);
    if (!result) throw std::runtime_error(failure(result, url));
    std::string digest;
    if (mode != Mode::Error) {
      const auto length = result->get_header_value_u64("Content-Length", 0);
      if (result->has_header("Content-Length") && written - (mode == Mode::Append ? existing : 0) != length) {
        throw std::runtime_error("response from " + url + " ended after " + std::to_string(written) +
                                 " bytes of " + path);
      }
      digest = sha->hex();
    }
    lean_object* transfer = lean_alloc_ctor(0, 5, 0);
    lean_ctor_set(transfer, 0, lean_usize_to_nat(static_cast<size_t>(status)));
    lean_ctor_set(transfer, 1, leanHeaders(response_headers));
    lean_ctor_set(transfer, 2, mkByteArray(error_body));
    lean_ctor_set(transfer, 3, lean_uint64_to_nat(mode == Mode::Error ? existing : written));
    lean_ctor_set(transfer, 4, mkString(digest));
    return lean_io_result_mk_ok(transfer);
  });
}

lean_object* lean_tyr_sha256_of_file(b_lean_obj_arg path_obj) {
  return tyr::ioCall("Sha256.ofFile", [&] {
    const std::string path(lean_string_cstr(path_obj));
    if (!std::filesystem::is_regular_file(path)) throw std::runtime_error("not a file: " + path);
    Sha256 sha;
    hashExisting(path, sha);
    return lean_io_result_mk_ok(mkString(sha.hex()));
  });
}

}  // extern "C"
