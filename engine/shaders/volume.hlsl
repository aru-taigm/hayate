// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// What happens to a path on the way to the hit that trace.hlsl found: absorption, emission, light scattered towards it, scattering.
// Where the volumes are the same everywhere between two boundaries, everything but the scattered light is exact; for those that vary in space see vol.hlsli.
/* Rules for bounces, termination and phase functions follow Cycles kernel/integrator/shade_volume.h
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0 */
#include "engine.hlsli"
#include HY_VOLUME_FILE
#include "vol.hlsli"
float3 lamp_through(float t);
#define HY_LAMP_ATTEN(t) lamp_through(t)
#include "lamps.hlsli"
#include "film.hlsli"
#define DIM_VOL (1u << 21)

static VStack g_st; static VRay g_vr; static float g_t0, g_t1;     // the segment and the volumes at its start
struct Part { float t0, t1; float3 T; VStack s; };                 // a piece with constant coefficients, T: transmittance up to it
#if HY_VARY
#define VOL_EVENTS 8.0f        // points looked at in a thin volume, on average
static float3 g_O, g_D;
// Transmittance to t (random), with the extinction that the grids give there and the optical depth up to it (vt_mean, vt_tau), and the volumes there
float3 vol_to(float t, out VStack s) {
  s = g_st; float3 T = 1.0f; float t0 = g_t0; vt_tau = 0.0f; vt_mean = 0.0f;
  for (uint i = 0; i <= vx_n; i++) {
    const float t1 = min(i < vx_n ? vx_t[i] : g_t1, t);
    if (t1 > t0 && s.e[0] != VS_NONE) { vol_open(s, g_vr, g_O, g_D); T *= vol_track(s, g_vr, g_O, g_D, t0, t1); }
    if (i == vx_n || vx_t[i] > t) break;
    vs_cross(s, vx_e[i]); t0 = max(t0, t1);
  }
  return T;
}
float3 lamp_through(float t) { VStack s; return vol_to(t, s); }
// What the grids say about the segment: length where something varies, optical depth, length weighted with the light that gets there, where light can be scattered
struct Scan { float len, tau, reach, ta, tb; bool vary; };
Scan vol_scan() {
  Scan r; r.len = r.tau = r.reach = r.tb = 0.0f; r.ta = -1.0f; r.vary = false; VStack s = g_st; float t0 = g_t0;
  for (uint i = 0; i <= vx_n; i++) {
    const float t1 = i < vx_n ? vx_t[i] : g_t1;
    if (t1 > t0 && s.e[0] != VS_NONE) {
      vol_open(s, g_vr, g_O, g_D); const float even = avg3(vg_even.sigma_t); const bool es = any(vg_even.sigma_s > 0.0f); float t = t0; if (vg_n) r.vary = true;
      for (uint k = 0; k < 4096u && t < t1; k++) {
        VCell c; c.c = 0; c.b = 0; c.t1 = t1; if (vg_n) c = vol_cell(t, t1);
        const float d = vol_span(t, c.t1), m = even + avg3(c.c);
        if (c.b > 0.0f) r.len += d;
        if (es || (c.b > 0.0f && (vg_flags & VG_SCATTERS))) { if (r.ta < 0.0f) r.ta = t; r.tb = c.t1; r.reach += exp(-r.tau) * vol_length(m.xxx, d).x; }
        r.tau += m * d; t = c.t1;
      }
    }
    if (i < vx_n) vs_cross(s, vx_e[i]);
    t0 = max(t0, t1);
  }
  return r;
}
#endif
Part part_at(float t) {
  Part p; p.s = g_st; p.T = 1.0f; p.t0 = g_t0; p.t1 = g_t1;
  for (uint i = 0; i < vx_n; i++) {
    if (vx_t[i] > t) { p.t1 = vx_t[i]; break; }
    if (vx_t[i] > p.t0 && p.s.e[0] != VS_NONE) { HyCoef v; vol_eval(p.s, g_vr, 0, VE_EVEN, v); p.T *= exp(-v.sigma_t * vol_span(p.t0, vx_t[i])); }
    p.t0 = max(p.t0, vx_t[i]); vs_cross(p.s, vx_e[i]);
  }
  return p;
}
#if !HY_VARY
float3 lamp_through(float t) { Part p = part_at(t); if (p.s.e[0] == VS_NONE) return p.T; HyCoef v; vol_eval(p.s, g_vr, 0, VE_EVEN, v); return p.T * exp(-v.sigma_t * vol_span(p.t0, t)); }
#endif
// density of a distance x in a piece: exponential falloff of one of the channels, cut off at its end
template<typename V> float3 channel_weights(float3 thr, float3 T, V v, float3 g) { float3 w = thr * T * v.sigma_s * g; return w / sum3(w); }
template<typename V> float dist_pdf(float3 cw, V v, float3 g, float x) { return dot(cw, exp(-v.sigma_t * x) / g); }

void vote(uint slot, float3 O, float3 D, bool hit, HitRec h) {     // position and object of a pixel: what is behind the volume, as aov_hit() and miss.hlsl do it
  RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV]; AovRec a = aov[slot]; const uint o = hit ? h.inst : 0xffffffffu; const float3 X = hit ? O + D * h.t : D;
  if (a.obj == o && a.votes + uint(a.n) > 0) { a.votes++; a.n += 1; a.pos += X; }
  else if (a.votes == 0) { a.obj = o; a.votes = 1; a.n = 1; a.pos = X; a.inst = o; if (hit) { a.prim = h.prim; a.u = h.u; a.v = h.v; } }
  else a.votes--;
  aov[slot] = a;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], q = ResourceDescriptorHeap[U_QUEUE], key = ResourceDescriptorHeap[U_KEY], hist = ResourceDescriptorHeap[U_HIST];
#if ENTRY == 1
  const uint at = queue_index(id); if (at >= cnt[CNT_VOLQ]) return;
  RWStructuredBuffer<uint> vq = ResourceDescriptorHeap[U_VOLQ]; const uint slot = vq[at];
#else
  if (id.x >= cnt[CNT_ACTIVE]) return;
  const uint slot = q[id.x] & ~QUEUE_STOP;
#endif
  RWStructuredBuffer<PathRec> pb = ResourceDescriptorHeap[U_PATH]; PathRec p = pb[slot]; uint fl = p.b1 >> 16;
  if (fl & PF_SSS) return;      // counted by trace.hlsl
  RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY]; RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_HIT]; RWStructuredBuffer<VolRec> vb = ResourceDescriptorHeap[U_VREC];
  const uint m = key[slot], k = p.sample - 1; const bool hit = m != F.nmat; const HitRec h = hb[slot]; VolRec vr = vb[slot];
  const float3 O = ray[slot * 2].xyz, D = ray[slot * 2 + 1].xyz; const uint bounce = p.b0 & 255u, trb = p.b1 & 255u, vis = (p.b1 >> 8) & 255u, part = vr.state >> 8;
  self_load(slot); g_t0 = ray[slot * 2].w; g_st = vs_load(slot); g_vr.vis = vis; g_vr.flags = fl; g_vr.b0 = p.b0; g_vr.transparent = trb;
  motion_time(slot, k); rng_setup(slot, k); g_dim = (bounce + trb + 1u) * DIM_BOUNCE + part * (1u << 22);

  // Russian roulette before anything is absorbed; shade_template.hlsl takes the decision from here
  float prob = 1.0f; bool stop = (fl & PF_TERM_NEXT) != 0;
  if (part > 0) { prob = vr.prob; stop = prob < 0.0f; if (stop) prob = 1.0f; }      // one decision for all parts of a ray
  else {
    prob = rr_prob(fl, (fl & PF_TRANSPARENT) ? trb : bounce, p.thr);
    if (!stop && prob < 1.0f && rng1(DIM_TERMINATE) >= prob) stop = true;
  }
  g_dim += DIM_VOL;
#if HY_VARY
  g_O = O; g_D = D; vt_seed(slot, g_sample, g_dim ^ g_seed);
#endif
#if HY_CATCHER
  vx_off = (F.flags & FF_CATCH_PASS) && (fl & PF_CATCHER);
#endif
  g_t1 = vx_find(O, D, g_t0, hit ? h.t : ray_end(ray[slot * 2 + 1].w), vis); const bool more = vx_more, inside = vx_n > 0 || g_st.e[0] != VS_NONE;
#if ENTRY == 0
  if (inside) { vol_queue(slot); return; }
#endif

  // Lamps do not block; those on a part that comes later are found then
  if (F.nlamp) {
    float3 L = lamps_on_segment(O, D, g_t0, g_t1, vis, (fl & PF_REFLECT) != 0, p.mis_pdf, (fl & PF_MIS_SKIP) != 0, ray[slot * 2 + 1].w);
    if (any(L != 0.0f)) film_add(slot, k, film_clamp(p.thr * L, int(bounce) - 1), fl);
  }

  bool scattered = false;
#if ENTRY == 1
  [branch] if (inside) {
    const bool straight = stop || (fl & (PF_TERM_NEXT | PF_TERM_AFTER_TR));      // no scattering any more
    // One walk along the segment: transmittance, emission, and a piece in proportion to the light it scatters
    VStack s = g_st; float3 T = 1.0f, Le = 0.0f; float W = 0.0f, wsel = 0.0f, u = rng1(0), t0 = g_t0, ta = -1.0f, tb = 0.0f, reach = 0.0f; Part sel = (Part)0;
#if HY_VARY
    const Scan sc = vol_scan(); const bool vary = sc.vary; const float few = VOL_EVENTS / max(sc.len, 1e-20f), norm = 1.0f / max(sc.tau < 1e-3f ? sc.tau : 1.0f - exp(-sc.tau), 1e-30f);
    bool sel_pt = false; float sel_t = 0.0f, sel_m = 0.0f, sel_tau = 0.0f, tau = 0.0f; float3 sel_c = 0.0f;      // the choice: a point instead of a piece
#else
    const bool vary = false;
#endif
    for (uint i = 0; i <= vx_n; i++) {
      const float t1 = i < vx_n ? vx_t[i] : g_t1;
#if HY_VARY
      [branch] if (vary && t1 > t0 && s.e[0] != VS_NONE) {
        vol_open(s, g_vr, O, D); const float3 et = vg_even.sigma_t, es = vg_even.sigma_s, ee = vg_even.emission; const bool any_e = any(et > 0.0f) || any(ee != 0.0f); float t = t0, left = vt_step();
        for (uint n = 0; n < 8192u && t < t1; n++) {
          VCell c; c.c = 0; c.b = 0; c.t1 = t1; if (vg_n) c = vol_cell(t, t1);
          const float3 m = c.c + et; const float ma = avg3(m);
          if (!(c.b > 0.0f)) {      // only the volumes that are the same everywhere
            if (any_e) {
              const float d = vol_span(t, c.t1); const float3 g = vol_length(et, d); const float w = avg3(abs(p.thr * T * es * g));
              if (any(ee != 0.0f)) Le += T * ee * g;
              if (w > 0.0f && !straight) { W += w; if (vt_rand() * W < w) { sel.t0 = t; sel.t1 = c.t1; sel.T = T; sel.s = s; wsel = w; sel_pt = false; sel_tau = tau; } }
              T *= exp(-et * d); tau += ma * d;
            }
            t = c.t1;
          }
          else {
            const bool emits = (vg_flags & VG_EMITS) || any(ee != 0.0f); float mu = c.b; if (!straight) mu = max(mu, max(max3(m), few)); else if (emits) mu = max(mu, few);
            for (uint j = 0; j < 4096u && left < mu * (c.t1 - t); j++) {
              const float d = left / mu; t += d; left = vt_step(); T *= exp(-m * d); tau += ma * d;
              const HyCoef v = vol_vary(g_vr, O + D * t); const float3 ss = v.sigma_s + es; const float w = avg3(abs(p.thr * T * ss)) / mu;
              Le += T * (v.emission + ee) / mu;
              if (w > 0.0f && !straight) { W += w; if (vt_rand() * W < w) { sel.t0 = t0; sel.t1 = t1; sel.s = s; wsel = w; sel_pt = true; sel_t = t; sel_c = T * ss / mu; sel_m = ma; sel_tau = tau; } }
              T *= max(1.0f - (v.sigma_t - c.c) / mu, 0.0f);
            }
            const float d = max(c.t1 - t, 0.0f); left -= mu * d; if (left < 0.0f) left = vt_step(); T *= exp(-m * d); tau += ma * d; t = c.t1;
          }
          const float mt = max3(abs(T)); if (mt < 1e-3f) { if (!(mt > 0.0f) || vt_rand() < 0.5f) { T = 0.0f; break; } T *= 2.0f; }
        }
      }
      else
#endif
      if (t1 > t0 && s.e[0] != VS_NONE) {
        HyCoef v; vol_eval(s, g_vr, 0, VE_EVEN, v); const float d = vol_span(t0, t1); const float3 g = vol_length(v.sigma_t, d); const float w = avg3(max(p.thr * T * v.sigma_s * g, 0.0f));
        if (any(v.emission != 0.0f)) Le += T * v.emission * g;
        if (w > 0.0f && !straight) {
          W += w; const float c = w / W; if (ta < 0.0f) ta = t0; tb = t1; reach += avg3(T * g);
          if (u < c) { sel.t0 = t0; sel.t1 = t1; sel.T = T; sel.s = s; wsel = w; u /= c; } else u = (u - c) / (1.0f - c);
          u = min(u, 0.99999994f);
        }
        T *= exp(-v.sigma_t * d);
      }
      if (i < vx_n) vs_cross(s, vx_e[i]);
      t0 = max(t0, t1);
    }
    if (any(Le != 0.0f)) film_add(slot, k, film_clamp(p.thr * Le, int(bounce) - 1), fl);

#if HY_VARY
    if (vary && !straight) { ta = sc.ta; tb = sc.tb; reach = sc.reach; }
    [branch] if (W > 0.0f || (vary && !straight && ta >= 0.0f && F.nlamp)) {
      HyVolume v; hy_volume_init(v); float tx = g_t0, pd = 0.0f; float3 X = O, beta = 0.0f;
      if (vary) {
        if (W > 0.0f && sel_pt) { tx = sel_t; X = O + D * tx; vol_eval(sel.s, g_vr, X, VE_EVEN | VE_VARY, v); beta = p.thr * sel_c * (W / wsel); pd = sel_m * exp(-sel_tau) * norm; }
        else if (W > 0.0f) {
          vol_eval(sel.s, g_vr, 0, VE_EVEN, v); const float len = vol_span(sel.t0, sel.t1); const float3 g = vol_length(v.sigma_t, len), aw = abs(p.thr * sel.T) * v.sigma_s * g, cw = aw / sum3(aw);
          const float2 ux = rng2(1); const uint ch = ux.x < cw.x ? 0u : ux.x < cw.x + cw.y || !(cw.z > 0.0f) ? 1u : 2u; const float sg = v.sigma_t[ch], y = ux.y * sg * g[ch], x = min(abs(y) < 0.02f ? ux.y * g[ch] * (1.0f + y * (0.5f + y * (1.0f / 3.0f + y * 0.25f))) : -log(1.0f - y) / sg, len);
          tx = sel.t0 + x; X = O + D * tx; beta = p.thr * sel.T * exp(-v.sigma_t * x) * v.sigma_s / (wsel / W * dist_pdf(cw, v, g, x)); const float ma = avg3(v.sigma_t); pd = ma * exp(-(sel_tau + ma * x)) * norm;
        }
        else { sel.t0 = ta; sel.t1 = tb; sel.s = g_st; }
      }
      else {
      vol_eval(sel.s, g_vr, 0, VE_EVEN, v); const float len = vol_span(sel.t0, sel.t1); const float3 g = vol_length(v.sigma_t, len), cw = channel_weights(p.thr, sel.T, v, g); const float pp = wsel / W;
      const float2 ux = rng2(1); float uc = ux.x; uint ch = 0; if (uc >= cw.x) { uc -= cw.x; ch = 1; if (uc >= cw.y) { uc -= cw.y; ch = 2; if (!(cw.z > 0.0f)) ch = cw.y > 0.0f ? 1 : 0; } }
      const float sg = v.sigma_t[ch], y = ux.y * sg * g[ch], x = min(abs(y) < 0.02f ? ux.y * g[ch] * (1.0f + y * (0.5f + y * (1.0f / 3.0f + y * 0.25f))) : -log(1.0f - y) / sg, len);
      pd = pp * dist_pdf(cw, v, g, x); tx = sel.t0 + x; X = O + D * tx; beta = p.thr * sel.T * exp(-v.sigma_t * x) * v.sigma_s / pd;
      }
#else
    [branch] if (W > 0.0f) {
      // A point in the chosen piece
      HyVolume v; vol_eval(sel.s, g_vr, 0, VE_EVEN, v); const float len = vol_span(sel.t0, sel.t1); const float3 g = vol_length(v.sigma_t, len), cw = channel_weights(p.thr, sel.T, v, g); const float pp = wsel / W;
      const float2 ux = rng2(1); float uc = ux.x; uint ch = 0; if (uc >= cw.x) { uc -= cw.x; ch = 1; if (uc >= cw.y) { uc -= cw.y; ch = 2; if (!(cw.z > 0.0f)) ch = cw.y > 0.0f ? 1 : 0; } }
      const float sg = v.sigma_t[ch], y = ux.y * sg * g[ch], x = min(abs(y) < 0.02f ? ux.y * g[ch] * (1.0f + y * (0.5f + y * (1.0f / 3.0f + y * 0.25f))) : -log(1.0f - y) / sg, len);
      const float pd = pp * dist_pdf(cw, v, g, x), tx = sel.t0 + x; const float3 X = O + D * tx, beta = p.thr * sel.T * exp(-v.sigma_t * x) * v.sigma_s / pd;
#endif

      // Light at that point: one candidate for the map, one for the sun, one lamp with a point of its own; one of them gets the shadow ray
      const float3 ul = rng3(2); float3 Le_ = 0, Ls = 0, Ll = 0, De = 0, Ds = 0, Dl = 0, Pl = 0, Xl = X; float tl = HY_FLT_MAX; bool lamp_shadow = true; VStack sl = sel.s;
      float emis = F.env_mis; uint q8 = 255u; if (F.light_flags & 16u) { q8 = uint(env_pick_segment(O + D * sel.t0, D, vol_span(sel.t0, sel.t1)) * 255.0f + 0.5f); emis *= q8 / 255.0f; }     // as shade_template.hlsl
      if (F.light_flags & 1u) { float pe; float2 euv; De = env_sample(ul.xy, pe, euv); if (pe > 0.0f) { const float f = hy_phase_eval(v, dot(D, De)); Le_ = beta * env_radiance_uv(euv) * (f * power_heuristic(pe * emis, f) / pe); } }
      if (F.light_flags & 2u) { Ds = sun_sample(ul.xy); const float f = hy_phase_eval(v, dot(D, Ds)); Ls = beta * sun_radiance(Ds) * (f * power_heuristic(sun_mis(q8 / 255.0f), f) / F.sun_pdf); }
      if (F.nlamp) {
        // choice of the lamp: roughly what it can send into the whole segment
        float wl = 0.0f, chosen = 0.0f, ulamp = rng1(3); int pick = -1; const float far_ = min(tb, ta + 8.0f * reach);
        for (uint i = 0; i < F.nlamp; i++) {
          LampRec l = lamp_get(i); float w;
          if (lamp_type(l) == LAMP_SUN) w = l.weight * reach;
          else { const float de = dot(l.co - O, D), di = max(length(O + D * de - l.co), max(lamp_type(l) == LAMP_AREA ? 0.5f * max(l.len_u, l.len_v) : l.radius, 1e-4f)); w = l.weight * (atan2_p(far_ - de, di) - atan2_p(ta - de, di)) / di; }
          if (!(w > 0.0f) || !(l.flags & LF_VOLUME)) continue;
          wl += w; const float c = w / wl; if (ulamp < c) { pick = int(i); chosen = w; ulamp /= c; } else ulamp = (ulamp - c) / (1.0f - c);
          ulamp = min(ulamp, 0.99999994f);
        }
        if (pick >= 0) {
          LampRec l = lamp_get(uint(pick)); const float pick_p = chosen / wl; float3 f3 = beta; HyVolume vl = v;
          if (lamp_type(l) != LAMP_SUN) {     // half of the points in proportion to the angle seen from the lamp, half as above
            const float de = dot(l.co - O, D), di = max(length(O + D * de - l.co), 1e-6f), a0 = atan2_p(ta - de, di), a1 = atan2_p(tb - de, di); const bool wide = a1 - a0 > 1e-3f; float t = tx, pq = pd; bool ok = true;
            if (ulamp < 0.5f) {
              const float r = min(ulamp * 2.0f, 0.99999994f); t = clamp(wide ? de + di * tan(lerp(a0, a1, r)) : lerp(ta, tb, r), ta, tb);
#if HY_VARY
              if (vary) { const float3 Tt = vol_to(t, sl); vol_eval(sl, g_vr, O + D * t, VE_EVEN | VE_VARY, vl); ok = any(vl.sigma_s > 0.0f) && any(Tt != 0.0f); if (ok) { pq = vt_mean * exp(-vt_tau) * norm; f3 = p.thr * Tt * vl.sigma_s; } }
              else {
#endif
              Part c = part_at(t); sl = c.s; vol_eval(c.s, g_vr, 0, VE_EVEN, vl); const float3 gl = vol_length(vl.sigma_t, vol_span(c.t0, c.t1)); const float wc = avg3(max(p.thr * c.T * vl.sigma_s * gl, 0.0f)); ok = wc > 0.0f;
              if (ok) { pq = wc / W * dist_pdf(channel_weights(p.thr, c.T, vl, gl), vl, gl, t - c.t0); f3 = p.thr * c.T * exp(-vl.sigma_t * (t - c.t0)) * vl.sigma_s; }
#if HY_VARY
              }
#endif
            }
            else f3 = beta * pd;
            const float pa = wide ? di / ((a1 - a0) * (di * di + (t - de) * (t - de))) : 1.0f / (tb - ta); f3 = ok ? f3 / (0.5f * (pa + pq)) : 0.0f; Xl = O + D * t;
          }
          float3 E; float pl;
          if (max3(f3) > 0.0f && bounce <= l.max_bounces && lamp_sample(l, Xl, rng2(4), Pl, Dl, tl, E, pl) && pl > 0.0f) {
            const float f = hy_phase_eval(vl, dot(D, Dl)); float mis = 1.0f;
            if (lamp_mis(l)) { const float ws = lamp_weight_sum(Xl); mis = power_heuristic(ws > 0.0f ? pl * lamp_weight(l, Xl) / ws : 0.0f, f); }      // as lamps_on_segment() weights a scattered ray from here
            Ll = f3 * E * (f * mis / (pl * pick_p)); lamp_shadow = (l.flags & LF_SHADOW) != 0;
          }
        }
      }
      const float ip = 1.0f / prob; Le_ = select(isnan(Le_), 0.0f, Le_ * ip); Ls = select(isnan(Ls), 0.0f, Ls * ip); Ll = select(isnan(Ll), 0.0f, Ll * ip);      // as in shade_template.hlsl: no max(), chosen by size
      const float ae = sum3(abs(Le_)), as_ = sum3(abs(Ls)), al = sum3(abs(Ll)), at = ae + as_ + al;
#if HY_CATCHER
      if (at > 0.0f && isfinite(at) && !(F.flags & FF_CATCH_PASS)) {
#else
      if (at > 0.0f && isfinite(at)) {
#endif
        const bool sun = ul.z * at < as_, lamp = !sun && ul.z * at < as_ + al; const float3 L = sun ? Ls * (at / as_) : lamp ? Ll * (at / al) : Le_ * (at / ae);
        const float keep = F.light_threshold_inv > 0.0f ? min(max3(abs(L)) * F.light_threshold_inv, 1.0f) : 1.0f;
        if ((sun || lamp || ae > 0.0f) && (keep >= 1.0f || rng1(5) < keep)) {
          ShadowRec sr; sr.P = lamp ? Xl : X; sr.tmin = 0.0f; sr.D = sun ? Ds : lamp ? Dl : De; sr.L = L / keep; sr.tbounce = trb | bounce << 16 | 128u << 24; sr.pad = asuint(lamp ? tl : HY_FLT_MAX);
#if HY_CATCHER
          if (fl & PF_CATCHER) sr.tbounce |= SHADOW_CATCHER;
#endif
          if (lamp && !lamp_shadow) film_add(slot, k, film_clamp(sr.L, int(bounce)), fl);
          else {
            RWStructuredBuffer<ShadowRec> sb = ResourceDescriptorHeap[U_SHADOW]; sb[F.nslots + slot] = sr; if (!lamp) sl = sel.s; vs_store(2u * F.nslots + slot, sl);
            RWStructuredBuffer<uint> sq = ResourceDescriptorHeap[U_SQUEUE]; uint i; InterlockedAdd(cnt[CNT_SHADOW], 1u, i); sq[i] = F.nslots + slot;
          }
        }
      }

      // Scatter, or go on to the end of the segment
      const float pass = avg3(abs(p.thr * T)), ps = W > 0.0f ? W / (W + pass) : 0.0f;
      if (rng1(6) < ps) {
        scattered = true; float rough; const float3 wi = hy_phase_sample(v, D, rng2(7), rough); const float f = hy_phase_eval(v, dot(D, wi));
        const float3 alb = v.sigma_s / max(v.sigma_t, 1e-30f);
        if (F.flags & FF_AOV) {
          if (!(fl & PF_AOV_DONE)) { vote(slot, O, D, hit, h); fl |= PF_AOV_DONE; }
          if (fl & PF_FEATURES) { RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV]; aov[slot].albedo += unpack_f11(p.fthr) * saturate(alb); fl &= ~PF_FEATURES; }
        }
        p.thr = beta / (ps * prob); p.dP += tx * p.dD; p.dD = max(p.dD, F.widen_scale * rough); p.mis_pdf = f; p.min_pdf = min(p.min_pdf, f); p.goal = (p.goal & 0xffffffu) | (q8 << 24);
        fl &= ~(PF_REFLECT | PF_SINGULAR | PF_TRANSPARENT | PF_MIS_SKIP); const uint b = bounce + 1u, n = (vr.state & 255u) + 1u; if (b >= F.max_bounce || n >= F.max_volume) fl |= PF_TERM_AFTER_TR;
#if HY_ALPHA
        fl |= PF_AWAY;
#endif
        p.b0 = (p.b0 & ~255u) | b; p.b1 = trb | (HY_VIS_VOLUME_SCATTER << 8) | (fl << 16); vr.state = min(n, 255u); g_st = sel.s;
        { RWStructuredBuffer<uint2> sf = ResourceDescriptorHeap[U_SELF]; sf[slot] = uint2(ST_NONE, 0); }
        ray[slot * 2] = float4(X, 0.0f); ray[slot * 2 + 1] = float4(wi, HY_FLT_MAX);
        if (!(f > 0.0f)) p.thr = 0;
      }
      else T /= 1.0f - ps;
    }
    if (!scattered) { p.thr *= T; g_st = s; }
    vs_store(slot, g_st);
  }
#endif
  uint to = m; bool on = true;     // on: the hit is shaded in this iteration
  if (!all(isfinite(p.thr))) { InterlockedAdd(cnt[CNT_BAD], 1u); p.thr = 0; }
  if (inside && !(max3(abs(p.thr)) > 0.0f)) { to = KEY_DEAD; on = false; if ((F.flags & FF_AOV) && !(fl & PF_AOV_DONE)) vote(slot, O, D, hit, h); }
#if HY_CATCHER
  else if (scattered && (F.flags & FF_CATCH_PASS)) { to = KEY_DEAD; on = false; }      // it can not see a shadow catcher any more
#endif
  else if (scattered) { to = KEY_LIVE; on = false; }
  else if (more) { ray[slot * 2].w = vx_next(g_t1); vr.state += 256u; to = KEY_LIVE; on = false; }     // another part of the same ray
  else {
#if HY_ALPHA
    if ((fl & PF_AWAY) || !(fl & PF_TERM_NEXT))      // a holdout still counts at the limit for transparent surfaces
#endif
    if (stop && hit && !(fl & PF_FEATURES) && !(mat_flags(m) & MF_EMISSIVE)) { to = KEY_DEAD; on = false; }
    vr.state &= 255u;
  }
  vr.prob = stop ? -1.0f : prob; vb[slot] = vr; if (inside || more) pb[slot] = p;
  uint at_ = to;
  if (on) {
    StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST];
    const bool direct = hit && F.cache_buckets && (mat_flags(m) & MF_CACHE) && rd(H_INSTKEY, h.inst) == 0;
    if (direct) { to |= KEY_DIRECT; at_ = 2u * F.nmat + 2u + m; }
  }
  key[slot] = to;
  if (on) count_key(hist, 0, at_);
}
