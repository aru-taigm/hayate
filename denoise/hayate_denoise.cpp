// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#include "hayate_denoise.h"
#include "temporal/temporal.h"
namespace hydn {
static TemporalParams params(const Settings& s) { TemporalParams p; if (s.window >= 0) p.K = s.window; for (auto& [n, v] : s.set) p.set(n, v); if (s.mode == Settings::OIDN_ONLY) p.K = p.K2 = p.K3 = 0; return p; }
int Settings::latency() const { auto p = params(*this); return p.K + p.K3 + p.K2; }
struct Denoiser::Impl { Gpu g; Temporal t; Settings s; int w = 0, h = 0, last = 0; bool any = false;
  Temporal::Sink wrap(const Sink& o) { return [this, &o](int f, const Buf& b) { Result r{f, w, h, b.r.Get(), [&](uint16_t* p) { g.read(b, 0, p, uint64_t(w) * h * 8); }}; o(r); }; } };
Denoiser::Denoiser() = default; Denoiser::~Denoiser() = default;
void Denoiser::init(ID3D12Device5* d, ID3D12CommandQueue* q, int w, int h, const Settings& s, const std::string& dir) {
  if (!d || !q) fail("denoiser: device and queue are needed"); if (w < 16 || h < 16) fail("denoiser: image too small"); i_ = std::make_unique<Impl>(); i_->s = s; i_->w = w; i_->h = h; i_->g.attach(d, q); std::string p = dir; if (!p.empty() && p.back() != '/' && p.back() != '\\') p += '\\'; i_->t.init(&i_->g, w, h, params(s), p, s.oidn_dir, s.scratch);
}
void Denoiser::push(const Frame& f, const Sink& out) {
  if (!i_) fail("denoiser: init() first"); for (auto a : {f.color_a, f.color_b, f.albedo, f.normal, f.position, f.object, f.dprev, f.dnext}) if (!a) fail("denoiser: a layer of the frame is missing");
  auto s = i_->wrap(out); if (i_->s.mode == Settings::OIDN_ONLY) { i_->t.plain_oidn(f, s); return; } if (i_->any && (f.cut || f.frame != i_->last + 1)) finish(out); i_->any = true; i_->last = f.frame; i_->t.push(f, s);
}
void Denoiser::finish(const Sink& out) { if (!i_ || !i_->any) return; i_->t.finish(i_->wrap(out)); i_->any = false; }
bool Denoiser::kept(Kept& k) const { return i_ && i_->any && i_->t.kept(k); }
uint64_t Denoiser::vram_bytes() const { return i_ ? i_->t.vram() : 0; } std::string Denoiser::info() const { return i_ ? i_->t.info() : ""; } uint32_t Denoiser::bad_pixels() const { return i_ ? i_->t.bad_pixels : 0; } double Denoiser::oidn_ms() const { return i_ ? i_->t.oidn_ms : 0; }
}
