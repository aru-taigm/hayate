// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Spatio-temporal denoiser for offline animation. Frame n is built from the raw samples of frames n-K .. n+K (past AND future), then OIDN, then a short temporal average of the denoised illumination.
//   push(): pack, demodulate by albedo; OIDN prefilters albedo and normal; OIDN denoises the two sample halves separately -> "guide" (what the light looks like in this frame) and |A-B|/2 = the guide's own error.
//   accumulate: for every neighbour frame the first hit is moved by its world displacement and projected with that frame's camera; a sample counts only if object/position/normal/albedo match and the guides of the
//   two frames agree within their error. So moving shadows and view dependent light are taken from the current frame only. Texture always comes from the current frame's albedo.
//   finish: OIDN on accumulated illumination * current albedo, then the same reprojection over n-K2 .. n+K2 on the denoised illumination (removes the slow boiling OIDN leaves).
#pragma once
#include "../common/gpu.h"
#include "../oidn/oidn_denoiser.h"
#include "../hayate_denoise.h"
#include <functional>
#include <map>
namespace hydn {
using FrameInput = Frame;                                                                    // layers of Contract 3, see ../hayate_denoise.h
struct TemporalParams {
  int K = 4, K2 = 2, K3 = 0; std::string quality = "high", guide_quality = "balanced"; float eps = .02f, fall = 4.f, d0 = 0.f, rel = .03f, abs = .002f, pos_tol = 2.f, nrm_k = 1.f, alb_k = 3.f, p_rel = .04f, p_abs = .003f, sig_f = .5f, p_fall = 1.f, p_d0 = 0.f, cubic = .6f, p_cubic = .6f, r_sig = .6f, r_fall = 1.f, r_d0 = 1.f, r_rel = .03f, r_abs = .002f, mix_k = 3.f, inner = 1.f;
  int geo_mode = 2, patch = 3, p_patch = 1, r_patch = 1, feat = 2, whiten = 1, demod_clean = 1, wmode = 1, count = 1; bool final_oidn = true;
  void set(const std::string& name, float v);                                                // throws on unknown names
};
class Temporal {
 public:
  using Sink = std::function<void(int frame, const Buf& half4_color)>;                          // called from push()/finish(); w = effective number of accumulated frames; buffer is valid only during the call
  void init(Gpu* g, int w, int h, const TemporalParams& p, const std::string& shader_dir, const std::string& oidn_dir = "", const Settings::Scratch& scratch = {});
  void push(const FrameInput& in, const Sink& out);                                            // frames in rising order without gaps
  void finish(const Sink& out);                                                                // end of the sequence: delivers the rest
  void plain_oidn(const FrameInput& in, const Sink& out);                                      // no temporal part: same as Cycles' denoise of this frame
  Sink on_accum;                                                                              // optional: accumulated but not spatially denoised colour, w = effective number of frames per pixel
  bool kept(Kept& k) const { if (!any_) return false; const Slot& s = ring_[size_t(last_ % int(ring_.size()))]; if (s.frame != last_) return false; k = {last_, s.cam, s.geo.r.Get(), s.ill.r.Get(), s.guide.r.Get(), s.clean.r.Get()}; return true; }
  uint32_t bad_pixels = 0; double oidn_ms = 0; std::string info() const { return oidn_.info(); } uint64_t vram() const { return vram_; }
 private:
  struct Slot { int frame = -1; Camera cam; float share_b; Buf geo, ill, aux, clean, guide, e, e2; bool has_e = false, has_e2 = false; };
  struct CB; void fill(CB& c, const Slot& n, const Slot* m, int dir, int k); void accumulate(int f, int K, bool second); void resolve(int f); void refine(int f); void post(int f, const Sink& s); void run(bool end, const Sink& s); Slot& slot(int f); void pack(const FrameInput& in, Slot& s); void oidn(std::initializer_list<int> ids);
  Gpu* g_ = nullptr; Oidn oidn_; TemporalParams p_; int w_ = 0, h_ = 0, first_ = 0, last_ = 0, next_e_ = 0, next_r_ = 0, next_out_ = 0; bool any_ = false; uint64_t n_ = 0, base_ = 0, vram_ = 0; std::vector<Slot> ring_; std::vector<Buf> epool_; struct Work { Buf b; D3D12_GPU_VIRTUAL_ADDRESS a = 0; D3D12_GPU_VIRTUAL_ADDRESS va() const { return a ? a : b.va(); } } st_, acc_, tmp_, accf_, tmpf_; Buf ws_, out_, cnt_, zero_; std::map<std::string, ComPtr<ID3D12PipelineState>> pso_; int f_al_, f_nr_, f_a_, f_b_, f_plain_, f_final_;
};
}
