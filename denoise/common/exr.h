// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Smallest useful OpenEXR writer: RGB half, uncompressed scan lines. Input is half RGBA (pixel stride 4).
#pragma once
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include <stdexcept>
inline void write_exr_half(const std::string& path, const uint16_t* rgba, int w, int h) {
  std::vector<uint8_t> o; auto p = [&](const void* d, size_t n) { o.insert(o.end(), (const uint8_t*)d, (const uint8_t*)d + n); }; auto i32 = [&](int v) { p(&v, 4); }; auto f32 = [&](float v) { p(&v, 4); }; auto s = [&](const char* t) { p(t, strlen(t) + 1); };
  auto at = [&](const char* n, const char* t, int sz) { s(n); s(t); i32(sz); };
  i32(20000630); i32(2); at("channels", "chlist", 3 * 18 + 1); for (const char* c : {"B", "G", "R"}) { s(c); i32(1); i32(0); i32(1); i32(1); } o.push_back(0);
  at("compression", "compression", 1); o.push_back(0); for (const char* n : {"dataWindow", "displayWindow"}) { at(n, "box2i", 16); i32(0); i32(0); i32(w - 1); i32(h - 1); }
  at("lineOrder", "lineOrder", 1); o.push_back(0); at("pixelAspectRatio", "float", 4); f32(1); at("screenWindowCenter", "v2f", 8); f32(0); f32(0); at("screenWindowWidth", "float", 4); f32(1); o.push_back(0);
  uint64_t line = 8 + (uint64_t)w * 6, base = o.size() + 8ull * h; for (int y = 0; y < h; ++y) { uint64_t q = base + y * line; p(&q, 8); }
  std::vector<uint16_t> row(size_t(w) * 3); std::string tmp = path + ".tmp"; FILE* f = nullptr; if (fopen_s(&f, tmp.c_str(), "wb") || !f) throw std::runtime_error("cannot write " + tmp); size_t ok = fwrite(o.data(), 1, o.size(), f) == o.size();
  for (int y = 0; y < h; ++y) { int hd[2] = {y, w * 6}; for (int c = 0; c < 3; ++c) for (int x = 0; x < w; ++x) row[size_t(c) * w + x] = rgba[(size_t(y) * w + x) * 4 + (2 - c)]; ok &= fwrite(hd, 8, 1, f) == 1; ok &= fwrite(row.data(), 6, w, f) == (size_t)w; }
  if (fclose(f) || !ok) throw std::runtime_error("write error " + tmp); remove(path.c_str()); if (rename(tmp.c_str(), path.c_str())) throw std::runtime_error("cannot rename " + tmp);
}
