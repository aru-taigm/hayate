// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#include "temporal.h"
#include <chrono>
#include <cmath>
namespace hydn {
struct Temporal::CB {
  uint32_t W, H; int32_t Dir; uint32_t Flags; float PN[16], PM[16], R[12]; float Fpx, Ap, FdN, FdM; float Eps, Fall, D0, Rel; float Abs, PosTol, NrmK, AlbK; float PRel, PAbs, SigF, Cubic; uint32_t GeoMode, Patch, Base, FrameK, Whiten, WMode, Feat; float MixK, Inner; uint32_t KindN, KindM, pad; float LensN[8], LensM[8], PlaceN[4], PlaceM[4];
};
void TemporalParams::set(const std::string& n, float v) {
  std::map<std::string, float*> f{{"eps", &eps}, {"fall", &fall}, {"d0", &d0}, {"rel", &rel}, {"abs", &abs}, {"mix_k", &mix_k}, {"inner", &inner}, {"pos_tol", &pos_tol}, {"nrm_k", &nrm_k}, {"alb_k", &alb_k}, {"p_rel", &p_rel}, {"p_abs", &p_abs}, {"sig_f", &sig_f}, {"p_fall", &p_fall}, {"p_d0", &p_d0}, {"cubic", &cubic}, {"r_sig", &r_sig}, {"r_fall", &r_fall}, {"r_d0", &r_d0}, {"r_rel", &r_rel}, {"r_abs", &r_abs}, {"p_cubic", &p_cubic}}; std::map<std::string, int*> i{{"K", &K}, {"K2", &K2}, {"K3", &K3}, {"r_patch", &r_patch}, {"geo_mode", &geo_mode}, {"demod_clean", &demod_clean}, {"wmode", &wmode}, {"feat", &feat}, {"whiten", &whiten}, {"count", &count}, {"patch", &patch}, {"p_patch", &p_patch}};
  if (f.count(n)) *f[n] = v; else if (i.count(n)) *i[n] = int(v); else if (n == "final_oidn") final_oidn = v != 0; else fail("unknown denoiser parameter " + n);
}
static void inv3(const float* m, float* o) {                                                   // inverse of the 3x3 part made of rows 0, 1, 3 of w2p: pixel (x, y, 1) -> world direction
  double a = m[0], b = m[1], c = m[2], d = m[4], e = m[5], f = m[6], g = m[12], h = m[13], i = m[14], D = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g); if (std::abs(D) < 1e-30) fail("singular camera matrix");
  double r[9] = {e * i - f * h, c * h - b * i, b * f - c * e, f * g - d * i, a * i - c * g, c * d - a * f, d * h - e * g, b * g - a * h, a * e - b * d}; for (int y = 0; y < 3; ++y) { for (int x = 0; x < 3; ++x) o[y * 4 + x] = float(r[y * 3 + x] / D); o[y * 4 + 3] = 0; }
}
static void rot(const Camera& cam, float* o) {                                                   // world -> camera rotation (x right, y up, z towards the viewer, as Cycles' denoising normal)
  auto dot = [](const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }; const float *m = cam.w2p, *F = m + (cam.kind == 0 ? 12 : cam.kind == 1 ? 8 : cam.kind == 4 ? 4 : 0), *X = m + (cam.kind < 2 || cam.kind == 4 ? 0 : 4), *Y = m + (cam.kind < 2 ? 4 : 8); const int sf = cam.kind == 4 ? -1 : 1, sx = cam.kind < 2 || cam.kind == 4 ? 1 : -1, sy = cam.kind < 2 ? -1 : 1;
  double f[3] = {sf * F[0], sf * F[1], sf * F[2]}, r[3] = {sx * X[0], sx * X[1], sx * X[2]}, u[3] = {sy * Y[0], sy * Y[1], sy * Y[2]}; double l = std::sqrt(dot(f, f)); for (auto& v : f) v /= l;
  double k = dot(r, f); for (int i = 0; i < 3; ++i) r[i] -= k * f[i]; l = std::sqrt(dot(r, r)); for (auto& v : r) v /= l; k = dot(u, f); double q = dot(u, r); for (int i = 0; i < 3; ++i) u[i] -= k * f[i] + q * r[i]; l = std::sqrt(dot(u, u)); for (auto& v : u) v /= l;
  for (int i = 0; i < 3; ++i) { o[i] = float(r[i]); o[4 + i] = float(u[i]); o[8 + i] = float(-f[i]); } o[3] = o[7] = o[11] = 0;
}
void Temporal::init(Gpu* g, int w, int h, const TemporalParams& p, const std::string& dir, const std::string& od, const Settings::Scratch& sc) {
  g_ = g; w_ = w; h_ = h; p_ = p; n_ = uint64_t(w) * h; base_ = (n_ * 8 + 255) & ~255ull; if (p.K < 0 || p.K2 < 0 || p.K > 16 || p.K2 > 8) fail("window size out of range");
  if (base_ * 7 > 0xffffffffull || n_ * 32 > 0xffffffffull) fail("image too large for 32 bit buffer offsets");
  for (const char* s : {"pack", "guide", "begin", "warp", "gather", "post", "resolve", "illum"}) { auto c = slurp(dir + "temporal2_" + s + ".cso"); pso_[s] = g->pso(c.data(), c.size()); }
  auto B = [&](uint64_t s, bool sh = false) { Buf b = g->buffer(s, D3D12_HEAP_TYPE_DEFAULT, sh); vram_ += s; return b; };
  ring_.resize(std::max(2 * p.K + 1, p.K + (p.K3 ? 2 * p.K3 : 0) + (p.K2 ? p.K2 + std::max(p.K2, p.K3) : 0) + 1)); for (auto& s : ring_) { s.geo = B(n_ * 16); s.ill = B(n_ * 16); s.aux = B(n_ * 24); s.clean = B(n_ * 16); s.guide = B(n_ * 8); if (p.K3) s.e = B(n_ * 8), s.e2 = B(n_ * 8); }
  if (!p.K3) { epool_.resize(2 * p.K2 + 1); for (auto& e : epool_) e = B(n_ * 8); }      // results are needed by the post stage only: n - 2 K2 .. n
  ws_ = B(base_ * 7, true); auto Wk = [&](Work& k, D3D12_GPU_VIRTUAL_ADDRESS a, uint64_t s) { if (sc.acc) k.a = a; else k.b = B(s); }; if (sc.acc && !(sc.accf && sc.st && sc.tmp && sc.tmpf)) fail("denoiser: scratch needs all addresses"); Wk(st_, sc.st, n_ * 16); Wk(acc_, sc.acc, n_ * 32); Wk(tmp_, sc.tmp, n_ * 16); if (p.feat) Wk(accf_, sc.accf, n_ * 32), Wk(tmpf_, sc.tmpf, n_ * 16); else accf_ = tmpf_ = tmp_; out_ = B(n_ * 8); cnt_ = B(256); zero_ = g->buffer(256, D3D12_HEAP_TYPE_UPLOAD); void* z; hr(zero_.r->Map(0, nullptr, &z), "Map"); memset(z, 0, 256); zero_.r->Unmap(0, nullptr);
  if (od.empty()) oidn_.init(&g->luid); else oidn_.init(&g->luid, oidn_c::DEVICE_CUDA, od); auto b = oidn_.import_d3d12(ws_.shared, ws_.size); auto I = [&](int k) { return Oidn::Image{b, base_ * k, 8, oidn_c::FORMAT_HALF3}; };
  f_al_ = oidn_.add_aux(w, h, "albedo", I(2), I(2), "high"); f_nr_ = oidn_.add_aux(w, h, "normal", I(3), I(3), "high"); f_a_ = oidn_.add_color(w, h, I(0), I(2), I(3), I(5), true, p.guide_quality.c_str()); f_b_ = oidn_.add_color(w, h, I(1), I(2), I(3), I(6), true, p.guide_quality.c_str());
  f_final_ = oidn_.add_color(w, h, I(0), I(2), I(3), I(5), true, p.quality.c_str()); f_plain_ = oidn_.add_color(w, h, I(4), I(2), I(3), I(5), true, p.quality.c_str());
}
void Temporal::oidn(std::initializer_list<int> ids) { g_->flush(); auto t = std::chrono::steady_clock::now(); for (int i : ids) oidn_.run_async(i); oidn_.sync(); oidn_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); }
Temporal::Slot& Temporal::slot(int f) { Slot& s = ring_[size_t(f % int(ring_.size()))]; if (s.frame != f) fail("frame " + std::to_string(f) + " is not in the window"); return s; }
void Temporal::fill(CB& c, const Slot& n, const Slot* m, int dir, int k) {
  c = {}; c.W = w_; c.H = h_; c.Dir = dir; memcpy(c.PN, n.cam.w2p, 64); memcpy(c.PM, (m ? m : &n)->cam.w2p, 64); if (!n.cam.kind) inv3(n.cam.w2p, c.R); auto lens = [](const Camera& q, uint32_t& k, float* l, float* p) { k = q.kind; memcpy(l, q.lens, 32); memcpy(p, q.place, 16); }; lens(n.cam, c.KindN, c.LensN, c.PlaceN); lens((m ? m : &n)->cam, c.KindM, c.LensM, c.PlaceM); c.Fpx = n.cam.coc[2]; c.Ap = n.cam.coc[0]; c.FdN = n.cam.coc[1]; c.FdM = (m ? m : &n)->cam.coc[1];
  c.Eps = p_.eps; c.Fall = p_.fall; c.D0 = p_.d0; c.Rel = p_.rel; c.Abs = p_.abs; c.PosTol = p_.pos_tol; c.NrmK = p_.nrm_k; c.AlbK = p_.alb_k; c.PRel = p_.p_rel; c.PAbs = p_.p_abs; c.SigF = p_.sig_f; c.Cubic = p_.cubic; c.GeoMode = p_.geo_mode; c.Patch = p_.patch; c.Whiten = p_.whiten; c.WMode = p_.wmode; c.Feat = p_.feat; c.MixK = p_.mix_k; c.Inner = p_.inner; c.Base = uint32_t(base_); c.FrameK = k; c.Flags = 1 | (p_.demod_clean ? 4 : 0) | (p_.count ? 8 : 0);
}
void Temporal::pack(const FrameInput& in, Slot& s) {
  s.frame = in.frame; s.cam = in.cam; if (!(in.spp_a > 0) || !(in.spp_b > 0)) fail("both sample halves need at least one sample"); s.share_b = in.spp_b / (in.spp_a + in.spp_b); s.has_e = s.has_e2 = false; CB c; fill(c, s, nullptr, 1, 0); rot(in.cam, c.R); c.Rel = s.share_b; auto* l = g_->begin(); l->CopyBufferRegion(cnt_.r.Get(), 0, zero_.r.Get(), 0, 256); g_->trans(cnt_.r.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  g_->dispatch(pso_["pack"].Get(), &c, sizeof c, {in.color_a, in.color_b, in.albedo, in.normal, in.position, in.object, in.dprev, in.dnext, s.geo.va(), s.ill.va(), s.aux.va(), ws_.va(), cnt_.va()}, (w_ + 7) / 8, (h_ + 7) / 8, "pack"); uint32_t k; g_->read(cnt_, 0, &k, 4); bad_pixels += k;
}
void Temporal::plain_oidn(const FrameInput& in, const Sink& out) {
  pack(in, ring_[0]); oidn({f_al_, f_nr_, f_plain_}); auto* l = g_->begin(); l->CopyBufferRegion(out_.r.Get(), 0, ws_.r.Get(), 5 * base_, n_ * 8); g_->flush(); out(in.frame, out_);
}
void Temporal::push(const FrameInput& in, const Sink& out) {
  if (!any_) { any_ = true; first_ = next_e_ = next_r_ = next_out_ = in.frame; } else if (in.frame != last_ + 1) fail("frames must be pushed in order, got " + std::to_string(in.frame) + " after " + std::to_string(last_)); if (in.frame < 0) fail("negative frame number");
  last_ = in.frame; Slot& s = ring_[size_t(in.frame % int(ring_.size()))]; pack(in, s); oidn({f_al_, f_nr_, f_a_, f_b_}); CB c; fill(c, s, nullptr, 1, 0); c.Rel = s.share_b; g_->dispatch(pso_["guide"].Get(), &c, sizeof c, {ws_.va(), s.guide.va(), s.clean.va(), s.ill.va()}, (w_ + 7) / 8, (h_ + 7) / 8, "guide"); run(false, out);
}
void Temporal::finish(const Sink& out) { if (any_) run(true, out); any_ = false; }
void Temporal::run(bool end, const Sink& out) {
  if (!p_.K3) { while (next_e_ <= last_ && (end || next_e_ + p_.K <= last_)) { resolve(next_e_++); while (next_out_ + p_.K2 < next_e_) post(next_out_++, out); } while (end && next_out_ < next_e_) post(next_out_++, out); return; }
  while (next_e_ <= last_ && (end || next_e_ + p_.K <= last_)) resolve(next_e_++);
  int& done = p_.K3 ? next_r_ : next_e_;
  if (p_.K3) while (next_r_ < next_e_ && (end || next_r_ + p_.K3 < next_e_)) refine(next_r_++);
  while (next_out_ < done && (end || next_out_ + p_.K2 < done)) post(next_out_++, out);
}
void Temporal::accumulate(int f, int K, bool second) {                                       // second: the test uses the first result of both frames instead of the single frame guides
  Slot& n = slot(f); uint32_t gx = (w_ + 7) / 8, gy = (h_ + 7) / 8; CB c; fill(c, n, nullptr, 1, 0); g_->dispatch(pso_["begin"].Get(), &c, sizeof c, {n.ill.va(), acc_.va(), n.aux.va(), accf_.va()}, gx, gy, "begin");
  for (int dir : {1, -1}) for (int k = 1; k <= K; ++k) {
    int m = f + dir * k; if (m < first_ || m > last_) break; Slot& s = slot(m); if (second && !s.has_e) fail("internal: frame not resolved yet"); fill(c, n, &s, dir, k); if (second) { c.Patch = p_.r_patch; c.Fall = p_.r_fall; c.D0 = p_.r_d0; c.Rel = p_.r_rel; c.Abs = p_.r_abs; }
    g_->dispatch(pso_["warp"].Get(), &c, sizeof c, {n.geo.va(), n.aux.va(), (second ? n.e : n.guide).va(), s.geo.va(), s.aux.va(), (second ? s.e : s.guide).va(), s.ill.va(), st_.va(), tmp_.va(), n.ill.va(), tmpf_.va(), n.clean.va()}, gx, gy, "warp"); g_->dispatch(pso_["gather"].Get(), &c, sizeof c, {tmp_.va(), acc_.va(), tmpf_.va(), accf_.va()}, gx, gy, "gather");
  }
  fill(c, n, nullptr, 1, 0); c.Rel = n.share_b; if (p_.feat) rot(n.cam, c.R); g_->dispatch(pso_["resolve"].Get(), &c, sizeof c, {acc_.va(), n.aux.va(), n.clean.va(), ws_.va(), n.e.va(), out_.va(), accf_.va()}, gx, gy, "resolve");
  if (on_accum && second == (p_.K3 > 0)) { g_->flush(); on_accum(f, out_); }
  if (p_.final_oidn && p_.feat) oidn({f_al_, f_nr_, f_final_}); else if (p_.final_oidn) oidn({f_final_}); else { g_->flush(); g_->begin()->CopyBufferRegion(ws_.r.Get(), 5 * base_, out_.r.Get(), 0, n_ * 8); g_->flush(); }
  c.SigF = p_.r_sig; g_->dispatch(pso_["illum"].Get(), &c, sizeof c, {ws_.va(), n.clean.va(), (second ? n.e2 : n.e).va(), n.guide.va()}, gx, gy, "illum");
}
void Temporal::resolve(int f) { if (!p_.K3) slot(f).e = epool_[size_t(f % int(epool_.size()))]; accumulate(f, p_.K, false); slot(f).has_e = true; }
void Temporal::refine(int f) { accumulate(f, p_.K3, true); slot(f).has_e2 = true; }
void Temporal::post(int f, const Sink& out) {
  bool r = p_.K3 > 0; int done = r ? next_r_ : next_e_; auto E = [r](Slot& s) { return (r ? s.e2 : s.e).va(); }; Slot& n = slot(f); uint32_t gx = (w_ + 7) / 8, gy = (h_ + 7) / 8; CB c; fill(c, n, nullptr, 1, 0); c.Flags = 2; c.Feat = 0; g_->dispatch(pso_["begin"].Get(), &c, sizeof c, {E(n), acc_.va(), tmp_.va(), tmp_.va()}, gx, gy, "begin");
  for (int dir : {1, -1}) for (int k = 1; k <= p_.K2; ++k) { int m = f + dir * k; if (m < first_ || m >= done) break; Slot& s = slot(m); if (!(r ? s.has_e2 : s.has_e)) fail("internal: frame not resolved yet"); fill(c, n, &s, dir, k); c.Fall = p_.p_fall; c.D0 = p_.p_d0; c.Cubic = p_.p_cubic; c.Patch = p_.p_patch; c.Flags |= 2; c.Feat = 0; g_->dispatch(pso_["post"].Get(), &c, sizeof c, {n.geo.va(), n.aux.va(), E(n), s.geo.va(), s.aux.va(), E(s), s.ill.va(), st_.va(), tmp_.va()}, gx, gy, "post"); g_->dispatch(pso_["gather"].Get(), &c, sizeof c, {tmp_.va(), acc_.va(), tmp_.va(), tmp_.va()}, gx, gy, "gather"); }
  fill(c, n, nullptr, 1, 0); c.Flags = 2; c.Feat = 0; g_->dispatch(pso_["resolve"].Get(), &c, sizeof c, {acc_.va(), n.aux.va(), n.clean.va(), ws_.va(), out_.va(), out_.va(), tmp_.va()}, gx, gy, "resolve"); g_->flush(); out(f, out_);
}
}
