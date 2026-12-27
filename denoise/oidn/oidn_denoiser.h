// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// OIDN 2.x wrapper: loads Blender's OpenImageDenoise.dll, one device, any number of prepared filters. Buffers are OIDN device memory or imported D3D12 shared buffers (zero copy).
#pragma once
#include "oidn_api.h"
#include <string>
#include <vector>
namespace hydn {
class Oidn {
 public:
  struct Image { oidn_c::Buffer buf = nullptr; size_t offset = 0, stride = 8; int format = oidn_c::FORMAT_HALF3; explicit operator bool() const { return buf != nullptr; } };      // stride: bytes per pixel, rows are tight
  Oidn() = default; Oidn(const Oidn&) = delete; ~Oidn();
  // luid: adapter LUID of the D3D12 device, or null for the first CUDA device. type: oidn_c::DEVICE_CUDA or DEVICE_CPU. Throws on any problem, there is no silent CPU fallback.
  void init(const void* luid = nullptr, int type = oidn_c::DEVICE_CUDA, const std::string& dll_dir = R"(C:\Program Files\Blender Foundation\Blender 5.2\blender.shared)");
  oidn_c::Buffer import_d3d12(HANDLE shared, size_t size);                      // committed resource created with D3D12_HEAP_FLAG_SHARED; size = allocation size
  oidn_c::Buffer alloc(size_t size);
  void write(oidn_c::Buffer b, size_t off, size_t n, const void* p); void read(oidn_c::Buffer b, size_t off, size_t n, void* p);
  // Beauty filter (hdr). albedo/normal optional; clean_aux when they were prefiltered. quality: "high" | "balanced" | "fast".
  int add_color(int w, int h, Image color, Image albedo, Image normal, Image out, bool clean_aux, const char* quality = "high");
  // Prefilter of one feature image like Cycles' ACCURATE mode. which = "albedo" | "normal". out may equal in.
  int add_aux(int w, int h, const char* which, Image in, Image out, const char* quality = "high");
  void run(int id) { run_async(id); sync(); }
  void run_async(int id); void sync(); void check(const char* where);
  std::string info() const { return info_; }
 private:
  int filter(int w, int h, const char* quality); void image(oidn_c::Filter f, const char* n, Image i, int w, int h);
  oidn_c::Api a_; oidn_c::Device d_ = nullptr; std::vector<oidn_c::Filter> f_; std::vector<oidn_c::Buffer> b_; std::string info_;
};
}
