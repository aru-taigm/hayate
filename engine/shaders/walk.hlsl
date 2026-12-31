// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Subsurface scattering: follows a path below the surface of one object until it comes out again (HY_SSS, only in packages that need it).
// The point where it comes out goes back to the queue as a finished hit (PF_SSS), its material then shades it as a diffuse surface.
/* Ported from Cycles kernel/integrator/subsurface_random_walk.h, subsurface_disk.h, kernel/closure/bssrdf.h, volume.h, volume_util.h
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0 */
#include "engine.hlsli"
#if HY_VOLUME
#include HY_VOLUME_FILE
#include "vol.hlsli"
#endif
#define MAX_BOUNCES 256
#define SIMILARITY 9            // from here on isotropic scattering with adapted coefficients
#define SOBOL_BOUNCES 3         // later ones take plain random numbers
RaytracingAccelerationStructure mesh_tlas(uint mesh) { return ResourceDescriptorHeap[NonUniformResourceIndex(H_LOCAL + mesh)]; }
static float3x4 g_o2w, g_w2o; static uint g_obj;
struct Near { float t; uint prim; float2 b; };
// Nearest triangle of the object, all of them count as opaque. Rays are traced in the space of the object, t stays the same.
bool near_hit(float3 P, float3 D, float tmin, float tmax, uint skip, out Near h) {
  h = (Near)0; RayDesc r; r.Origin = hy_transform_point(g_w2o, P); r.Direction = hy_transform_dir(g_w2o, D); r.TMin = tmin; r.TMax = tmax;
  RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(mesh_tlas(g_obj), skip != ST_NONE ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_FORCE_OPAQUE, 0xff, r);
  float2 mb = 0;
  while (q.Proceed()) {
#if HY_MOTION
    if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
      float t; float2 b; uint k = q.CandidatePrimitiveIndex();
      if (k != skip && motion_candidate(g_obj, k, r.Origin, r.Direction, tmin, q.CommittedStatus() == COMMITTED_NOTHING ? tmax : q.CommittedRayT(), t, b)) { mb = b; q.CommitProceduralPrimitiveHit(t); }
      continue;
    }
#endif
    if (q.CandidatePrimitiveIndex() != skip) q.CommitNonOpaqueTriangleHit();
  }
  if (q.CommittedStatus() == COMMITTED_NOTHING) return false;
  h.t = q.CommittedRayT(); h.prim = q.CommittedPrimitiveIndex(); h.b = q.CommittedStatus() == COMMITTED_TRIANGLE_HIT ? q.CommittedTriangleBarycentrics() : mb; return true;
}
static uint g_lcg;
float lcg() { g_lcg = g_lcg * 1103515245u + 12345u; return u2f(hash_hp(g_lcg)); }
float r1(uint i, uint k) { return i < SOBOL_BOUNCES ? rng1(i * 8u + k) : lcg(); }
float2 r2(uint i, uint k) { if (i < SOBOL_BOUNCES) return rng2(i * 8u + k); float a = lcg(); return float2(a, lcg()); }
float3 around(float3 D, float c, float u) { float3 T, B; hy_make_orthonormals(D, T, B); float s = sqrt(max(1.0f - c * c, 0.0f)), phi = HY_2PI * u; return T * (s * cos(phi)) + B * (s * sin(phi)) + D * c; }
float hg(float c, float g) { if (abs(g) < 1e-3f) return 0.5f * HY_1_2PI; float f = 1.0f + g * (g - 2.0f * c); return (1.0f - g * g) / (2.0f * HY_2PI * f * sqrt(max(f, 0.0f))); }
float3 hg_sample(float3 D, float g, float2 u, out float pdf) {
  float c = 1.0f - 2.0f * u.x; if (abs(g) >= 1e-3f) { float k = (1.0f - g * g) / (1.0f - g * c); c = (1.0f + g * g - k * k) / (2.0f * g); }
  pdf = hg(c, g); return around(D, c, u.y);
}
float3 div0(float3 a, float3 b) { return select(b != 0.0f, a / select(b != 0.0f, b, 1.0f), 0.0f); }
void remap_legacy(float albedo, float d, float g, out float sigma_t, out float alpha) {
  const float g2 = g * g, g3 = g2 * g, g4 = g3 * g, g5 = g4 * g, g6 = g5 * g, g7 = g6 * g;
  const float A = 1.8260523782f + -1.28451056436f * g + -1.79904629312f * g2 + 9.19393289202f * g3 + -22.8215585862f * g4 + 32.0234874259f * g5 + -23.6264803333f * g6 + 7.21067002658f * g7;
  const float B = 4.98511194385f + 0.127355959438f * exp(31.1491581433f * g + -201.847017512f * g2 + 841.576016723f * g3 + -2018.09288505f * g4 + 2731.71560286f * g5 + -1935.41424244f * g6 + 559.009054474f * g7);
  const float C = 1.09686102424f + -0.394704063468f * g + 1.05258115941f * g2 + -8.83963712726f * g3 + 28.8643230661f * g4 + -46.8802913581f * g5 + 38.5402837518f * g6 + -12.7181042538f * g7;
  const float D = 0.496310210422f + 0.360146581622f * g + -2.15139309747f * g2 + 17.8896899217f * g3 + -55.2984010333f * g4 + 82.065982243f * g5 + -58.5106008578f * g6 + 15.8478295021f * g7;
  const float E = 4.23190299701f + 0.00310603949088f * exp(76.7316253952f * g + -594.356773233f * g2 + 2448.8834203f * g3 + -5576.68528998f * g4 + 7116.60171912f * g5 + -4763.54467887f * g6 + 1303.5318055f * g7);
  const float F_ = 2.40602999408f + -2.51814844609f * g + 9.18494908356f * g2 + -79.2191708682f * g3 + 259.082868209f * g4 + -403.613804597f * g5 + 302.85712436f * g6 + -87.4370473567f * g7;
  const float blend = pow(albedo, 0.25f);
  alpha = clamp((1.0f - blend) * A * pow(atan(B * albedo), C) + blend * D * pow(atan(E * albedo), F_), 0.0f, 0.999999f);
  sigma_t = 1.0f / max(d, 1e-16f) / (1.0f - g);
}
// Van de Hulst, from "A Hitchhiker's Guide to Multiple Scattering" by Eugene d'Eon, v0.3.2 Eq (53.7)
void remap(float3 color, float3 radius, float g, out float3 sigma_t, out float3 alpha) {
  float3 s = 4.20863f * color - sqrt(9.59217f + 41.6808f * color + 17.7126f * color * color) + 4.09712f; s *= s;
  alpha = clamp(div0(1.0f - s, 1.0f - g * s), 0.0f, 0.999999f); sigma_t = 1.0f / max(radius, 1e-16f);
}
float phase_dwivedi(float v, float lg, float c) { return 1.0f / ((v - c) * lg); }
float3 walk_pdf(float3 sigma_t, float t, bool hit) { float3 T = exp(-sigma_t * t); return hit ? T : sigma_t * T; }

bool random_walk(float3 P0, float3 D, SssRec s, uint prim, inout float3 thr, out float3 P, out float3 Dout, out Near h) {
  float g0 = s.aniso; bool hulst = !(s.flags & SSS_LEGACY) || g0 < 0.0f; float3 st0, alpha; P = P0; Dout = D; h = (Near)0;
  if (hulst) remap(s.albedo, s.radius, g0, st0, alpha); else [unroll] for (uint i = 0; i < 3; i++) remap_legacy(s.albedo[i], s.radius[i], g0, st0[i], alpha[i]);
  // The closure weight holds the albedo already, the walk brings it in again. Low values of alpha are raised to keep the phase function finite.
  thr = div0(thr, s.albedo); { float3 low = select(alpha < 0.2f, alpha / 0.2f, 1.0f); thr *= low; alpha = max(alpha, 0.2f); }
  const float3 ss0 = st0 * alpha, ss1 = ss0 * (1.0f - g0), st1 = st0 - ss0 + ss1; const float al = max3(alpha);
  const float len = 1.0f / sqrt(1.0f - pow(al, 2.44294f - 0.0215813f * al + 0.578637f / al)); if (len == 1.0f) return false;
  const float lg = log((len + 1.0f) / (len - 1.0f)), guide0 = 1.0f - max(0.5f, pow(abs(g0), 0.125f));
  bool opposite = false; float opp = 0.0f;
  for (uint i = 0; i < MAX_BOUNCES; i++) {
    const bool sim = i > SIMILARITY; const float g = sim ? 0.0f : g0, guide = sim ? 0.75f : guide0; const float3 sigma_t = sim ? st1 : st0, sigma_s = sim ? ss1 : ss0;
    float3 cp = abs(thr * alpha); { float sum = sum3(cp); cp = 1.0f - sum < 1.0f ? cp / sum : 1.0f / 3.0f; }
    const float rc = r1(i, 0); float st = rc < cp.x ? sigma_t.x : rc < cp.x + cp.y ? sigma_t.y : sigma_t.z; const float rt = r1(i, 1);
    float back = 0.0f, ff = 0.0f, bf = 0.0f, fs = 1.0f, bs = 1.0f;
    if (i > 0) {
      const bool guided = r1(i, 2) < guide; bool backward = false;
      if (opposite) { const float x = clamp(dot(P - P0, -s.N), 0.0f, opp); back = 1.0f / (1.0f + exp((opp - 2.0f * x) / len)); backward = r1(i, 3) < back; }
      const float2 u = r2(i, 4); float c, pdf;
      if (guided) { c = len - (len + 1.0f) * exp(-u.x * lg); if (backward) c = -c; float3 n = around(s.N, c, u.y); pdf = hg(dot(D, n), g); D = n; }
      else { D = hg_sample(D, g, u, pdf); c = dot(D, s.N); }
      ff = HY_1_2PI * phase_dwivedi(len, lg, c) / pdf; bf = HY_1_2PI * phase_dwivedi(len, lg, -c) / pdf; fs = 1.0f - c / len; bs = 1.0f + c / len;
      if (guided) st *= backward ? bs : fs;
    }
    float t = -log(1.0f - rt) / st;
    // the first ray also looks for an opposite side nearby
    bool hit = near_hit(P, D, 0.0f, i == 0 ? max(t, 10.0f / min(sigma_t.x, min(sigma_t.y, sigma_t.z))) : t, i == 0 ? prim : ST_NONE, h);
    if (i == 0 && hit) { opposite = true; opp = dot(P + h.t * D - P0, -s.N); hit = h.t < t; }
    if (hit) t = h.t;
    P += t * D;
    const float3 T = exp(-sigma_t * t); float3 pdf = hit ? T : sigma_t * T;
    if (i > 0) {
      float3 gp = walk_pdf(fs * sigma_t, t, hit) * ff; if (opposite) gp = lerp(gp, walk_pdf(bs * sigma_t, t, hit) * bf, back);
      pdf = lerp(pdf, gp, guide);
    }
    thr *= (hit ? T : sigma_s * T) / dot(cp, pdf);
    if (hit) { Dout = D; return true; }
    if (!(max3(thr) >= 1e-6f)) return false;
  }
  return false;
}

/* Christensen-Burley: probe rays through a disk around the point */
#define BURLEY_TRUNCATE 16.0f
#define BURLEY_CDF 0.9963790093708328f
float burley(float d, float r) { if (!(r > 0.0f) || r >= BURLEY_TRUNCATE * d) return 0.0f; float a = exp(-r / (3.0f * d)); return (a * a * a + a) / (4.0f * d) * (1.0f / BURLEY_CDF); }
float burley_root(float xi) {
  float r = xi <= 0.9f ? exp(xi * xi * 2.4f) - 1.0f : 15.0f;
  for (int i = 0; i < 10; i++) { float a = exp(-r / 3.0f), b = a * a * a, f = 1.0f - 0.25f * b - 0.75f * a - xi, f_ = 0.25f * b + 0.25f * a; if (abs(f) < 1e-6f || f_ == 0.0f) break; r = max(r - f / f_, 0.0f); }
  return r;
}
float3 tri_ng(uint prim) { load_tri(g_obj, prim); float3 a, b, c; tri_verts(g_mesh.pos, a, b, c); return normalize(hy_transform_dir_transposed(g_w2o, normalize(cross(b - a, c - a)))); }
bool disk(float3 P0, SssRec s, inout float3 thr, out float3 P, out float3 Dout, out Near h) {
  P = P0; Dout = -s.N; h = (Near)0; float2 u = rng2(0); float3 N = s.N, T, B, pick; hy_make_orthonormals(N, T, B); float3 k;
  if (u.y < 0.5f) { pick = float3(0.5f, 0.25f, 0.25f); u.y *= 2.0f; }
  else if (u.y < 0.75f) { k = N; N = T; T = k; pick = float3(0.25f, 0.5f, 0.25f); u.y = (u.y - 0.5f) * 4.0f; }
  else { k = N; N = B; B = k; pick = float3(0.25f, 0.25f, 0.5f); u.y = (u.y - 0.75f) * 4.0f; }
  const float nc = sum3(select(s.radius > 0.0f, 1.0f, 0.0f)); float x = u.x * nc, d = 0.0f, o = 0.0f;
  [unroll] for (uint i = 0; i < 3; i++) if (s.radius[i] > 0.0f && d == 0.0f) { if (x < o + 1.0f) { d = s.radius[i]; x -= o; } else o += 1.0f; }
  if (d == 0.0f) { d = max3(s.radius); x = 1.0f; } if (!(d > 0.0f)) return false;
  const float Rm = BURLEY_TRUNCATE * d, r = burley_root(saturate(x) * BURLEY_CDF) * d, high = sqrt(max(Rm * Rm - r * r, 0.0f)), phi = HY_2PI * u.y;
  const float3 O = P0 + N * high + T * (r * cos(phi)) + B * (r * sin(phi)); const float pd = (burley(s.radius.x, r) + burley(s.radius.y, r) + burley(s.radius.z, r)) / nc; if (!(pd > 0.0f)) return false;
  // One of the hits, in proportion to its weight. Cycles looks at four of them at most, chosen at random.
  float tm = 0.0f, sum = 0.0f, best = 0.0f; float3 w = 0, Ng = 0; Near q; g_lcg = hash_hp(g_seed ^ hash_hp(g_sample * 64u + g_dim));
  for (uint n = 0; n < 32 && near_hit(O, -N, tm, 2.0f * high, ST_NONE, q); n++) {
    float3 g = tri_ng(q.prim); if (s.flags & SSS_BACK) g = -g;
    const float a = pick.x * abs(dot(N, g)), b = pick.y * abs(dot(T, g)), c = pick.z * abs(dot(B, g)), rr = length(O - N * q.t - P0);
    const float3 e = float3(burley(s.radius.x, rr), burley(s.radius.y, rr), burley(s.radius.z, rr)) / pd * (a / max(a * a + b * b + c * c, 1e-20f)); const float m = avg3(e);
    sum += m; if (m > 0.0f && lcg() * sum < m) { w = e; best = m; h = q; Ng = g; }
    tm = next_t(q.t);
  }
  if (!(best > 0.0f)) return false;
  thr *= w * (sum / best); P = O - N * h.t; Dout = Ng; h.t = 1.0f; return true;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], wq = ResourceDescriptorHeap[U_WALKQ], key = ResourceDescriptorHeap[U_KEY]; if (id.x >= cnt[CNT_WALK]) return;
  uint slot = wq[id.x]; RWStructuredBuffer<SssRec> sb = ResourceDescriptorHeap[U_SSS]; SssRec s = sb[slot];
  RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY]; RWStructuredBuffer<PathRec> pb = ResourceDescriptorHeap[U_PATH]; RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_HIT]; PathRec p = pb[slot]; HitRec h = hb[slot];
  motion_time(slot, p.sample - 1); StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; InstRec I = ib[h.inst]; g_obj = I.mesh; g_o2w = m34(I.o2w); g_w2o = m34(I.w2o);
#if HY_MOTION
  motion_transform(h.inst, g_o2w, g_w2o);
#endif
  rng_setup(slot, p.sample - 1); g_seed = hash_hp(g_seed ^ 0xdeadbeefu); g_dim = ((p.b0 & 255u) + (p.b1 & 255u) + 1u) << 16; g_lcg = hash_hp(g_seed ^ hash_hp(g_sample * 64u + g_dim));
  float3 P, D; Near n; bool ok = s.flags & SSS_DISK ? disk(ray[slot * 2].xyz, s, p.thr, P, D, n) : random_walk(ray[slot * 2].xyz, ray[slot * 2 + 1].xyz, s, h.prim, p.thr, P, D, n);
  if (!ok || !all(isfinite(p.thr))) { key[slot] = KEY_DEAD; return; }
#if HY_VOLUME
#if HY_CATCHER
  vx_off = (F.flags & FF_CATCH_PASS) != 0;
#endif
  { // volumes that begin or end between the two points: integrator_volume_stack_update_for_subsurface()
    const float3 O = ray[slot * 2].xyz, E = P + D * n.t - O; const float l = length(E); float t0 = 0.0f; VStack st = vs_load(slot);
    for (uint k = 0; k < 4096u && l > 0.0f; k++) { const float end = vx_find(O, E / l, t0, l, 127u); for (uint i = 0; i < vx_n; i++) vs_cross(st, vx_e[i]); if (!vx_more) break; t0 = vx_next(end); }
    vs_store(slot, st);
  }
#endif
  // as if a ray came from outside to the point where the path leaves the object
  ray[slot * 2] = float4(P + D * n.t, 0.0f); ray[slot * 2 + 1] = float4(-D, HY_FLT_MAX);
  h.t = n.t; h.prim = n.prim; h.u = n.b.x; h.v = n.b.y; hb[slot] = h; pb[slot].thr = p.thr; key[slot] = KEY_LIVE;
}
