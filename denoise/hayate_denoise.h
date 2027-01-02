// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Hayate denoiser, public in-process API. Link denoise/bin/hayate_denoise.lib + d3d12.lib dxgi.lib; the temporal_*.cso files of denoise/bin must be in `shader_dir`.
// Only this header is needed; it pulls in d3d12.h and std headers and puts everything into namespace hydn. /MD, C++20.
//
//   hydn::Denoiser dn;                                                      // once per output size
//   dn.init(device, queue, w, h, hydn::Settings{}, shader_dir);             // throws std::runtime_error with a clear text on any problem (no silent fallback)
//   for each frame:  render -> resolve -> submit the command list(s) to `queue`, then
//       hydn::Frame f;  f.frame = n;  f.cam = ...;  f.color_a = out.va() + layer_offset; ...
//       dn.push(f, sink);                                                   // blocks until its GPU work is done; the input buffers may be overwritten as soon as it returns
//   at the end:  dn.finish(sink);                                           // delivers the frames that still wait for later neighbours
//   sink = [&](const hydn::Result& r) { r.frame; r.read(ptr) or copy r.color on your own list; }
//
// Latency: a frame comes out Settings::latency() pushes later, frames always come out in order, each exactly once. One sequence = rising frame numbers without gaps. A gap (or a jump back, or cut = true) ends the sequence:
// the old one is finished first through the same sink, then a new one starts. The first and the last frames of a sequence use a one sided window (more weight on their own samples, more spatial filtering); a single frame alone is
// plain OIDN on its own samples. So frame lists like 40,345,740 just work.
// Motion: give dprev/dnext at every frame. At sequence ends they are not read. If the engine did not know the neighbour (dprev = dnext = 0 on something that moves) the surface tests throw the wrong samples away, that is all.
//
// Input layers = Contract 3, plain linear buffers, w*h entries, rows top to bottom, no padding, as resolve.hlsl writes them. They must be buffers created with ALLOW_UNORDERED_ACCESS on the same device; each address 16 byte aligned
// (root UAV rule: 4). State: whatever a buffer decays to after ExecuteCommandLists (COMMON), the denoiser records on `queue` and buffers get promoted by themselves. Do not hold a mapped or open list on them.
// Threads: call from one thread. The denoiser owns its command list, fence and heaps; it never changes your descriptor heaps or root signatures. `queue` may be DIRECT or COMPUTE.
// Memory: vram_bytes() after init (D3D12 buffers) + what OIDN takes in CUDA (see docs/notes-denoise.md for measured values).
#pragma once
#include <d3d12.h>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>
namespace hydn {
struct Camera { float w2p[16]; float pos[3]; float coc[3]; uint32_t kind = 0; float lens[8] = {}; float place[4] = {}; };                 // Contract 3 "cam", at the shutter centre: world -> pixel (row major), position, {aperture_radius_m, focus_distance_m, pixels per unit tangent}.
// kind, lens: as in engine/shaders/lens.hlsli. 1 (orthographic): third row of w2p = depth, last one 0 0 0 1. From 2 on (panoramas): w2p = world -> camera, place = {size of a pixel, left edge, the same downwards} in the units of the lens
struct Settings {
  enum Mode { TEMPORAL, OIDN_ONLY } mode = TEMPORAL;                          // OIDN_ONLY = what Cycles does: feature prefilter + OIDN high on the single frame
  int window = -1;                                                            // frames used on each side; -1 = tuned default
  std::vector<std::pair<std::string, float>> set;                             // expert parameters by name (TemporalParams in temporal/temporal.h), unknown names throw
  std::string oidn_dir = R"(C:\Program Files\Blender Foundation\Blender 5.2\blender.shared)";      // where OpenImageDenoise.dll (2.3 or later, CUDA) lies
  // Optional work memory of the caller, used only inside push() and finish() (its content is lost): addresses of UAV buffers with room for w*h*32 (acc, accf) and w*h*16 bytes (st, tmp, tmpf). All or none.
  struct Scratch { D3D12_GPU_VIRTUAL_ADDRESS acc = 0, accf = 0, st = 0, tmp = 0, tmpf = 0; } scratch;
  int latency() const;
};
struct Frame {
  int frame = 0; bool cut = false; Camera cam{}; float spp_a = 1, spp_b = 1;                         // samples in the two halves
  D3D12_GPU_VIRTUAL_ADDRESS color_a = 0, color_b = 0;                                                // f16x4 scene linear mean of the even / odd samples
  D3D12_GPU_VIRTUAL_ADDRESS albedo = 0, normal = 0;                                                  // f16x4 denoising features (world normal), mean of all samples
  D3D12_GPU_VIRTUAL_ADDRESS position = 0, object = 0;                                                // f32x3 world position, u32 object (0xffffffff = sky) of the majority surface
  D3D12_GPU_VIRTUAL_ADDRESS dprev = 0, dnext = 0;                                                    // f16x4 world displacement of that point to frame-1 / frame+1
};
struct Result {
  int frame; int w, h; ID3D12Resource* color;                                                       // f16x4 (rgb scene linear, w = effective number of frames averaged), COMMON state, valid during the call only
  std::function<void(uint16_t* half4)> read;                                                        // copies w*h*4 halfs to the CPU (blocks)
};
using Sink = std::function<void(const Result&)>;
// What the denoiser keeps of the newest frame, to see where noise is left: buffers of w*h entries in state COMMON, unchanged until the next push(). place: f32x3 position, u32 object. light: f16x8 both halves / (albedo + .02), samples of the pixel, sd of the raw noise.
// guide: f16x4 light of the frame denoised alone, sd of its error. clean: f16x8 denoised albedo and normal
struct Kept { int frame; Camera cam; ID3D12Resource *place, *light, *guide, *clean; };
class Denoiser {
 public:
  Denoiser(); ~Denoiser(); Denoiser(const Denoiser&) = delete; Denoiser& operator=(const Denoiser&) = delete;
  void init(ID3D12Device5* dev, ID3D12CommandQueue* queue, int w, int h, const Settings& s, const std::string& shader_dir);
  void push(const Frame& f, const Sink& out);
  void finish(const Sink& out);
  bool kept(Kept& k) const;                                                                         // false: there is none (nothing pushed since the sequence began, or OIDN_ONLY)
  uint64_t vram_bytes() const; std::string info() const;                                            // info: OIDN version and device
  uint32_t bad_pixels() const;                                                                      // input pixels that were NaN or Inf so far (treated as black sky): report it, it is an engine bug
  double oidn_ms() const;                                                                           // time spent in OIDN so far
 private:
  struct Impl; std::unique_ptr<Impl> i_;
};
}
