// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#include "oidn_denoiser.h"
#include <cstring>
#include <stdexcept>
using namespace oidn_c;
namespace hydn {
static void die(const std::string& s) { throw std::runtime_error("OIDN: " + s); }
void Oidn::init(const void* luid, int type, const std::string& dir) {
  std::string p = dir + "\\OpenImageDenoise.dll"; a_.dll = LoadLibraryExA(p.c_str(), nullptr, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS); if (!a_.dll) die("cannot load " + p + ", error " + std::to_string(GetLastError()));
#define X(r, n, args) a_.n = reinterpret_cast<r(*) args>(GetProcAddress(a_.dll, "oidn" #n)); if (!a_.n) die("missing function oidn" #n);
  OIDN_FN(X)
#undef X
  if (luid && type == DEVICE_CUDA) {
    int n = a_.GetNumPhysicalDevices(), hit = -1; for (int i = 0; i < n; ++i) if (a_.GetPhysicalDeviceInt(i, "type") == DEVICE_CUDA) hit = i;
    if (hit < 0) die("no CUDA device among " + std::to_string(n) + " physical devices"); d_ = a_.NewDeviceByLUID(luid);
  } else d_ = a_.NewDevice(type);
  if (!d_) { const char* m = nullptr; a_.GetDeviceError(nullptr, &m); die(std::string("cannot create device: ") + (m ? m : "?")); }
  a_.CommitDevice(d_); check("commit device"); int t = a_.GetDeviceInt(d_, "type"), v = a_.GetDeviceInt(d_, "version"); if (t != type) die("got device type " + std::to_string(t) + " instead of " + std::to_string(type));
  info_ = "OIDN " + std::to_string(v / 10000) + "." + std::to_string(v / 100 % 100) + "." + std::to_string(v % 100) + (t == DEVICE_CUDA ? " CUDA" : t == DEVICE_CPU ? " CPU" : " other"); int n = a_.GetNumPhysicalDevices(); info_ += "; physical devices:"; for (int i = 0; i < n; ++i) { const char* s = a_.GetPhysicalDeviceString(i, "name"); info_ += std::string(" [") + (s ? s : "?") + "]"; }
  info_ += "; external memory mask " + std::to_string(a_.GetDeviceInt(d_, "externalMemoryTypes")); check("query device");
}
void Oidn::check(const char* where) { const char* m = nullptr; if (int e = a_.GetDeviceError(d_, &m)) die(std::string(where) + ": error " + std::to_string(e) + " " + (m ? m : "")); }
Oidn::~Oidn() { if (!d_) return; for (auto f : f_) a_.ReleaseFilter(f); for (auto b : b_) a_.ReleaseBuffer(b); a_.ReleaseDevice(d_); }
Buffer Oidn::import_d3d12(HANDLE h, size_t size) {
  if (!(a_.GetDeviceInt(d_, "externalMemoryTypes") & EXT_D3D12_RESOURCE)) die("device cannot import D3D12 resources"); Buffer b = a_.NewSharedBufferFromWin32Handle(d_, EXT_D3D12_RESOURCE, h, nullptr, size); check("import D3D12 buffer"); if (!b) die("import D3D12 buffer returned null"); b_.push_back(b); return b;
}
Buffer Oidn::alloc(size_t n) { Buffer b = a_.NewBuffer(d_, n); check("new buffer"); if (!b) die("new buffer returned null"); b_.push_back(b); return b; }
void Oidn::write(Buffer b, size_t o, size_t n, const void* p) { a_.WriteBuffer(b, o, n, p); check("write buffer"); }
void Oidn::read(Buffer b, size_t o, size_t n, void* p) { a_.ReadBuffer(b, o, n, p); check("read buffer"); }
void Oidn::image(Filter f, const char* n, Image i, int w, int h) { a_.SetFilterImage(f, n, i.buf, i.format, w, h, i.offset, i.stride, i.stride * w); check(n); }
int Oidn::filter(int, int, const char* q) {
  int k = !strcmp(q, "high") ? QUALITY_HIGH : !strcmp(q, "balanced") ? QUALITY_BALANCED : !strcmp(q, "fast") ? QUALITY_FAST : (die(std::string("unknown quality ") + q), 0); Filter f = a_.NewFilter(d_, "RT"); check("new filter"); if (!f) die("no RT filter"); a_.SetFilterInt(f, "quality", k); f_.push_back(f); return int(f_.size()) - 1;
}
int Oidn::add_color(int w, int h, Image c, Image al, Image n, Image o, bool clean, const char* q) {
  int id = filter(w, h, q); Filter f = f_[id]; image(f, "color", c, w, h); if (al) image(f, "albedo", al, w, h); if (n) { if (!al) die("normal needs albedo"); image(f, "normal", n, w, h); } image(f, "output", o, w, h); a_.SetFilterBool(f, "hdr", true); if (al && clean) a_.SetFilterBool(f, "cleanAux", true); a_.CommitFilter(f); check("commit colour filter"); return id;
}
int Oidn::add_aux(int w, int h, const char* n, Image i, Image o, const char* q) {
  if (strcmp(n, "albedo") && strcmp(n, "normal")) die(std::string("unknown feature ") + n); int id = filter(w, h, q); Filter f = f_[id]; image(f, n, i, w, h); image(f, "output", o, w, h); a_.CommitFilter(f); check("commit feature filter"); return id;
}
void Oidn::run_async(int id) { a_.ExecuteFilterAsync(f_.at(id)); check("execute"); }
void Oidn::sync() { a_.SyncDevice(d_); check("sync"); }
}
