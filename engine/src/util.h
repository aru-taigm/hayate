// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Small helpers: errors, files, JSON, threads, hashing, half floats.
#pragma once
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <immintrin.h>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64; typedef int64_t i64;

template <class... A> std::string fmt(const char *f, A... a) { char b[4096]; snprintf(b, sizeof b, f, a...); return b; }
struct Error : std::runtime_error { using std::runtime_error::runtime_error; };
template <class... A> [[noreturn]] void fail(const char *f, A... a) { throw Error(fmt(f, a...)); }
inline double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <class... A> void logf_(const char *f, A... a) { static std::mutex m; std::lock_guard<std::mutex> l(m); printf(f, a...); printf("\n"); fflush(stdout); }
#define LOG(...) logf_(__VA_ARGS__)

inline std::wstring widen(const std::string &s) { int n = MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), 0, 0); std::wstring w(n, 0); MultiByteToWideChar(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n); return w; }
inline std::string narrow(const std::wstring &s) { int n = WideCharToMultiByte(CP_UTF8, 0, s.c_str(), (int)s.size(), 0, 0, 0, 0); std::string w(n, 0); WideCharToMultiByte(CP_UTF8, 0, s.c_str(), (int)s.size(), w.data(), n, 0, 0); return w; }

template <class F> void parallel(i64 n, i64 grain, F f) {   // f(begin, end)
  if (n <= grain) { if (n > 0) f(i64(0), n); return; }
  int nt = (int)std::min<i64>(std::thread::hardware_concurrency(), (n + grain - 1) / grain); std::atomic<i64> next{0}; std::vector<std::thread> t; std::exception_ptr err; std::mutex em;
  auto work = [&] { try { for (;;) { i64 a = next.fetch_add(grain); if (a >= n) break; f(a, std::min(n, a + grain)); } } catch (...) { std::lock_guard<std::mutex> l(em); err = std::current_exception(); next = n; } };
  for (int i = 1; i < nt; i++) t.emplace_back(work); work(); for (auto &x : t) x.join(); if (err) std::rethrow_exception(err);
}

struct MappedFile {
  HANDLE f = INVALID_HANDLE_VALUE, m = 0; const u8 *p = nullptr; u64 size = 0;
  explicit MappedFile(const std::string &path) {
    f = CreateFileW(widen(path).c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE | FILE_SHARE_WRITE, 0, OPEN_EXISTING, FILE_FLAG_SEQUENTIAL_SCAN, 0);
    if (f == INVALID_HANDLE_VALUE) fail("cannot open %s (error %lu)", path.c_str(), GetLastError());
    LARGE_INTEGER s; GetFileSizeEx(f, &s); size = s.QuadPart; if (!size) return;
    m = CreateFileMappingW(f, 0, PAGE_READONLY, 0, 0, 0); if (!m) fail("cannot map %s", path.c_str()); p = (const u8 *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0); if (!p) fail("cannot map view of %s", path.c_str());
  }
  ~MappedFile() { if (p) UnmapViewOfFile(p); if (m) CloseHandle(m); if (f != INVALID_HANDLE_VALUE) CloseHandle(f); }
  MappedFile(const MappedFile &) = delete;
};
inline bool exists(const std::string &p) { return GetFileAttributesW(widen(p).c_str()) != INVALID_FILE_ATTRIBUTES; }
inline void make_dirs(const std::string &p) { std::wstring w = widen(p); for (size_t i = 3; i <= w.size(); i++) if (i == w.size() || w[i] == L'/' || w[i] == L'\\') CreateDirectoryW(w.substr(0, i).c_str(), 0); }
inline std::string read_text(const std::string &p) { MappedFile m(p); return std::string((const char *)m.p, m.size); }
inline void write_file(const std::string &path, const void *d, size_t n) {   // atomic: temporary name, then rename
  std::wstring w = widen(path), t = w + L".tmp"; HANDLE h = CreateFileW(t.c_str(), GENERIC_WRITE, 0, 0, CREATE_ALWAYS, 0, 0); if (h == INVALID_HANDLE_VALUE) fail("cannot write %s", path.c_str());
  const u8 *q = (const u8 *)d; while (n) { DWORD k = (DWORD)std::min<size_t>(n, 1 << 28), g = 0; if (!WriteFile(h, q, k, &g, 0) || g != k) { CloseHandle(h); fail("write error on %s (disk full?)", path.c_str()); } q += k; n -= k; }
  CloseHandle(h); if (!MoveFileExW(t.c_str(), w.c_str(), MOVEFILE_REPLACE_EXISTING)) fail("cannot rename to %s", path.c_str());
}
inline u64 hash64(const void *d, size_t n, u64 h = 0xcbf29ce484222325ull) {
  const u8 *p = (const u8 *)d; while (n >= 8) { u64 v; memcpy(&v, p, 8); h = (h ^ v) * 0x9E3779B185EBCA87ull; h ^= h >> 29; p += 8; n -= 8; } while (n--) h = (h ^ *p++) * 0x100000001b3ull; return h ^ (h >> 32);
}

struct Json {   // read only DOM
  enum T { Null, Bool, Num, Str, Arr, Obj } t = Null; double n = 0; bool b = false; std::string s; std::vector<Json> a; std::vector<std::pair<std::string, Json>> o;
  const Json *find(const char *k) const { for (auto &x : o) if (x.first == k) return &x.second; return nullptr; }
  bool has(const char *k) const { auto *f = find(k); return f && f->t != Null; }
  const Json &operator[](const std::string &k) const { return (*this)[k.c_str()]; }
  const Json &operator[](const char *k) const { auto *f = find(k); if (!f) fail("json: key '%s' is missing", k); return *f; }
  template <class I> requires std::is_integral_v<I> const Json &operator[](I k) const { size_t i = (size_t)k; if (i >= a.size()) fail("json: index %zu out of range (%zu)", i, a.size()); return a[i]; }
  double num() const { if (t == Bool) return b; if (t != Num) fail("json: number expected"); return n; }
  float f() const { return (float)num(); } int i() const { return (int)num(); } u32 u() const { return (u32)num(); } u64 u64_() const { return (u64)num(); }
  bool boolean() const { return t == Bool ? b : t == Num ? n != 0 : false; }
  const std::string &str() const { if (t != Str) fail("json: string expected"); return s; }
  double get(const char *k, double d) const { return has(k) ? (*this)[k].num() : d; }
  std::string gets(const char *k, const char *d) const { return has(k) ? (*this)[k].str() : d; }
  bool getb(const char *k, bool d) const { return has(k) ? (*this)[k].boolean() : d; }
  size_t size() const { return a.size(); }
};
struct JsonParser {
  const char *p, *e;
  void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) p++; }
  bool lit(const char *w) { size_t n = strlen(w); if ((size_t)(e - p) >= n && !memcmp(p, w, n)) { p += n; return true; } return false; }
  void string(std::string &r) {
    if (*p != '"') fail("json: string expected"); p++;
    while (p < e && *p != '"') {
      if (*p == '\\') { p++; char c = *p++; switch (c) { case 'n': r += '\n'; break; case 't': r += '\t'; break; case 'r': r += '\r'; break; case 'b': r += '\b'; break; case 'f': r += '\f'; break;
        case 'u': { u32 c1 = strtoul(std::string(p, 4).c_str(), 0, 16); p += 4; if (c1 >= 0xd800 && c1 < 0xdc00 && p[0] == '\\' && p[1] == 'u') { u32 c2 = strtoul(std::string(p + 2, 4).c_str(), 0, 16); p += 6; c1 = 0x10000 + ((c1 - 0xd800) << 10) + (c2 - 0xdc00); }
          if (c1 < 0x80) r += (char)c1; else if (c1 < 0x800) { r += (char)(0xc0 | c1 >> 6); r += (char)(0x80 | (c1 & 63)); } else if (c1 < 0x10000) { r += (char)(0xe0 | c1 >> 12); r += (char)(0x80 | ((c1 >> 6) & 63)); r += (char)(0x80 | (c1 & 63)); }
          else { r += (char)(0xf0 | c1 >> 18); r += (char)(0x80 | ((c1 >> 12) & 63)); r += (char)(0x80 | ((c1 >> 6) & 63)); r += (char)(0x80 | (c1 & 63)); } break; }
        default: r += c; } }
      else r += *p++;
    }
    if (p >= e) fail("json: unterminated string"); p++;
  }
  void value(Json &j) {
    ws(); if (p >= e) fail("json: unexpected end");
    if (*p == '{') { j.t = Json::Obj; p++; ws(); if (*p == '}') { p++; return; } for (;;) { ws(); j.o.emplace_back(); string(j.o.back().first); ws(); if (*p++ != ':') fail("json: ':' expected"); value(j.o.back().second); ws(); char c = *p++; if (c == '}') return; if (c != ',') fail("json: ',' expected"); } }
    if (*p == '[') { j.t = Json::Arr; p++; ws(); if (*p == ']') { p++; return; } for (;;) { j.a.emplace_back(); value(j.a.back()); ws(); char c = *p++; if (c == ']') return; if (c != ',') fail("json: ',' expected"); } }
    if (*p == '"') { j.t = Json::Str; string(j.s); return; }
    if (lit("true")) { j.t = Json::Bool; j.b = true; return; } if (lit("false")) { j.t = Json::Bool; return; } if (lit("null")) return;
    j.t = Json::Num; if (lit("NaN")) { j.n = NAN; return; } if (lit("Infinity")) { j.n = INFINITY; return; } if (lit("-Infinity")) { j.n = -INFINITY; return; }
    char *q; j.n = strtod(p, &q); if (q == p) fail("json: unexpected character '%c'", *p); p = q;
  }
};
inline Json parse_json(const std::string &path) { std::string s = read_text(path); JsonParser q{s.data(), s.data() + s.size()}; Json j; try { q.value(j); } catch (Error &e) { fail("%s: %s", path.c_str(), e.what()); } return j; }
