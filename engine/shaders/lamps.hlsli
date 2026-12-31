// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Point, spot, area and sun lamps: choice, sampling, intersection, pdfs. Ported from Cycles kernel/light/{common,point,spot,area,sun}.h.
#ifndef HY_LAMPS_HLSLI
#define HY_LAMPS_HLSLI
#include "light.hlsli"

LampRec lamp_get(uint i) { StructuredBuffer<LampRec> b = ResourceDescriptorHeap[H_LAMPS]; return b[i]; }
uint lamp_type(LampRec l) { return l.flags & LF_TYPE; }
// without an extent (or with MIS off) a lamp can only be reached by next event estimation
bool lamp_mis(LampRec l) { return (l.flags & LF_MIS) && (lamp_type(l) == LAMP_AREA || l.radius > 0.0f); }
bool lamp_visible(uint f, uint vis, bool reflect_) {
#if HY_CATCHER
  if ((F.flags & FF_CATCH_PASS) && !(f & LF_CATCHER)) return false;
#endif
#if HY_VOLUME
  if ((vis & HY_VIS_VOLUME_SCATTER) && !(f & LF_VOLUME)) return false;
#endif
  return !(((vis & HY_VIS_DIFFUSE) && !(f & LF_DIFFUSE)) || ((vis & HY_VIS_GLOSSY) && reflect_ && !(f & LF_GLOSSY)) ||
           ((vis & HY_VIS_TRANSMIT) && !(f & LF_TRANSMIT)) || ((vis & HY_VIS_CAMERA) && !(f & LF_CAMERA)));
}

/* Choice weight. It depends only on the lamp and the position, so that a ray that hits a lamp can compute the same number.
 * Zero only where the lamp cannot contribute. */
float lamp_weight(LampRec l, float3 P) {
  uint type = lamp_type(l); if (type == LAMP_SUN) return l.weight;
  float3 d = P - l.co; float d2 = dot(d, d), r = l.radius;
  if (type == LAMP_AREA) {
    float h = dot(d, l.dir); if (!(h > 0.0f)) return 0.0f;
    r = 0.5f * max(l.len_u, l.len_v);
    if (l.p1 > 0.0f) {   // spread: the lamp only reaches this far to the sides
      float reach = h * l.p0 * 1.001f + 1e-5f;
      if (abs(dot(d, l.ax)) > 0.5f * l.len_u + reach || abs(dot(d, l.ay)) > 0.5f * l.len_v + reach) return 0.0f;
    }
  }
  else if (type == LAMP_SPOT && d2 > r * r) {
    float dist = sqrt(d2), a = atan2_p(length(cross(d / dist, l.dir)), dot(d / dist, l.dir));
    if (a > l.p2 + asin_p(min(r / dist, 1.0f)) + 1e-3f) return 0.0f;
  }
  return l.weight / max(max(d2, r * r), 1e-12f);
}
float lamp_weight_sum(float3 P) { float s = 0; for (uint i = 0; i < F.nlamp; i++) s += lamp_weight(lamp_get(i), P); return s; }
// One lamp in proportion to the weights; u is rescaled after every decision.
int lamp_pick(float3 P, float u, out float prob) {
  float sum = 0, chosen = 0; int pick = -1; prob = 0;
  for (uint i = 0; i < F.nlamp; i++) {
    float w = lamp_weight(lamp_get(i), P); if (!(w > 0.0f)) continue;
    sum += w; float p = w / sum;
    if (u < p) { pick = int(i); chosen = w; u /= p; } else u = (u - p) / (1.0f - p);
    u = min(u, 0.99999994f);
  }
  if (pick >= 0) prob = chosen / sum;
  return pick;
}

float one_minus_cos_from_sin_sq(float s) { return s > 0.0004f ? 1.0f - sqrt(max(1.0f - s, 0.0f)) : 0.5f * s; }
float3 cone_sample(float3 axis, float omc, float2 u) {
  float c = 1.0f - u.x * omc, s = sqrt(max(u.x * omc * (2.0f - u.x * omc), 0.0f)), p = HY_2PI * u.y;
  float3 a, b; hy_make_orthonormals(axis, a, b);
  return normalize(a * (cos(p) * s) + b * (sin(p) * s) + axis * c);
}
float2 disk_sample(float2 u) { float r = sqrt(u.x), p = HY_2PI * u.y; return r * float2(cos(p), sin(p)); }
bool ray_sphere(float3 O, float3 D, float tmin, float tmax, float3 C, float r, out float t) {
  float3 d = C - O; float d2 = dot(d, d), tp = dot(d, D); t = 0;
  if (d2 > r * r && tp < 0.0f) return false;
  float3 q = d - tp * D; float q2 = dot(q, q); if (q2 > r * r) return false;
  float h = sqrt(r * r - q2); t = tp + (d2 > r * r ? -h : h);
  return t > tmin && t < tmax;
}
// spot_light_attenuation(); d is the direction from the lamp to the lit point
float spot_attenuation(LampRec l, float3 d) {
  float3 v = float3(dot(l.ax, d), dot(l.ay, d), dot(l.az, d));
  float f = saturate((-v.z / max(length(v), 1e-30f) - l.p0) * l.p1);
  return f * f * (3.0f - 2.0f * f);
}

/* ---- area lamps: p0 tan of half the spread, p1 spread normalisation (0: all directions), p2 1 / area of the lamp */
struct AreaShape { float3 co; float lu, lv; bool rect; };
// area_light_spread_clamp_light(): only the part that reaches P within the spread
bool area_clamp(LampRec l, float3 P, inout AreaShape s) {
  float t = dot(l.dir, P - s.co), r = t * l.p0; float3 q = P - t * l.dir - s.co;
  float su = dot(l.ax, q), sv = dot(l.ay, q);
  if (!(r > 0.0f)) return true;
  float u0 = max(su - r, -0.5f * s.lu), u1 = min(su + r, 0.5f * s.lu), v0 = max(sv - r, -0.5f * s.lv), v1 = min(sv + r, 0.5f * s.lv);
  if (u0 >= u1 || v0 >= v1) return false;
  if (s.rect || (u1 - u0) * (v1 - v0) < min(0.25f * HY_PI * s.lu * s.lv, HY_PI * r * r)) {
    s.co += l.ax * (0.5f * (u0 + u1)) + l.ay * (0.5f * (v0 + v1)); s.lu = u1 - u0; s.lv = v1 - v0; s.rect = true;
  }
  return true;
}
// area_light_rect_sample(): uniform in solid angle (Urena et al.), returns the pdf
float area_rect(float3 P, inout float3 Lp, float3 x, float lu, float3 y, float lv, float2 u, bool sample_coord) {
  float3 z = cross(x, y), dir = Lp - P; float z0 = dot(dir, z); if (z0 > 0.0f) { z = -z; z0 = -z0; }
  float xc = dot(dir, x), yc = dot(dir, y), x0 = xc - 0.5f * lu, x1 = xc + 0.5f * lu, y0 = yc - 0.5f * lv, y1 = yc + 0.5f * lv;
  float4 nz = float4(-y0, x1, y1, -x0); nz /= sqrt(nz * nz + z0 * z0);
  float g0 = asin_p(clamp(-nz.x * nz.y, -1.0f, 1.0f)), g1 = asin_p(clamp(-nz.y * nz.z, -1.0f, 1.0f)), g2 = asin_p(clamp(-nz.z * nz.w, -1.0f, 1.0f)), g3 = asin_p(clamp(-nz.w * nz.x, -1.0f, 1.0f));
  float S = -(g0 + g1 + g2 + g3);
  if (sample_coord) {
    float b0 = nz.x, b1 = nz.z, au = u.x * S + g2 + g3, sn = sin(au), fu = sn != 0.0f ? (cos(au) * b0 + b1) / sn : 0.0f;
    float cu = clamp((fu >= 0.0f ? 1.0f : -1.0f) / sqrt(fu * fu + b0 * b0), -1.0f, 1.0f);
    float xu = clamp(-(cu * z0) / max(sqrt(max(1.0f - cu * cu, 0.0f)), 1e-7f), x0, x1);
    float d2 = xu * xu + z0 * z0, h0 = y0 / sqrt(d2 + y0 * y0), h1 = y1 / sqrt(d2 + y1 * y1), hv = h0 + u.y * (h1 - h0), hv2 = hv * hv;
    float yv = hv2 < 1.0f - 1e-6f ? hv * sqrt(d2 / (1.0f - hv2)) : y1;
    Lp = P + xu * x + yv * y + z0 * z;
  }
  if (S < 1e-5f || min(min(nz.x * nz.x, nz.y * nz.y), min(nz.z * nz.z, nz.w * nz.w)) > 0.99999f) { float t = length(dir); return z0 * lu * lv != 0.0f ? -t * t * t / (z0 * lu * lv) : 0.0f; }
  return 1.0f / S;
}
float area_spread_attenuation(LampRec l, float3 D) {
  float c = -dot(D, l.dir); float tn = length(cross(D, l.dir)) / max(c, 1e-20f);
  return max((l.p0 - tn) * l.p1, 0.0f);
}

/* A point on the lamp as seen from P. E is the radiance towards P times the factors of the lamp, pdf in solid angle
 * (both relative to a unit distance for lamps without extent). t is the distance, HY_FLT_MAX for a sun. */
bool lamp_sample(LampRec l, float3 P, float2 u, out float3 Lp, out float3 D, out float t, out float3 E, out float pdf) {
  uint type = lamp_type(l); Lp = 0; D = float3(0, 0, 1); t = HY_FLT_MAX; E = l.strength; pdf = 1.0f;
  if (type == LAMP_SUN) {
    if (l.radius > 0.0f) { D = cone_sample(-l.dir, l.p0, u); pdf = 1.0f / (HY_2PI * l.p0); } else D = -l.dir;
    return true;
  }
  if (type == LAMP_AREA) {
    if (dot(l.co - P, l.dir) > 0.0f) return false;
    AreaShape s; s.co = l.co; s.lu = l.len_u; s.lv = l.len_v; s.rect = !(l.flags & LF_ELLIPSE);
    if (l.p1 > 0.0f && !area_clamp(l, P, s)) return false;
    Lp = s.co;
    if (s.rect) pdf = area_rect(P, Lp, l.ax, s.lu, l.ay, s.lv, u, true);
    else { float2 q = disk_sample(u) * 0.5f; Lp += l.ax * (s.lu * q.x) + l.ay * (s.lv * q.y); pdf = 4.0f / (HY_PI * s.lu * s.lv); }
    float3 d = Lp - P; t = length(d); D = d / t;
    if (l.p1 > 0.0f) {
      E *= area_spread_attenuation(l, D);
      float3 q = Lp - l.co; float a = dot(q, l.ax), b = dot(q, l.ay), eu = (0.5f + 1e-7f) * l.len_u + 1e-6f, ev = (0.5f + 1e-7f) * l.len_v + 1e-6f;
      if ((l.flags & LF_ELLIPSE) ? (a / eu) * (a / eu) + (b / ev) * (b / ev) > 1.0f : abs(a) > eu || abs(b) > ev) return false;
    }
    if (!s.rect) { float c = -dot(l.dir, D); pdf *= c > 0.0f ? t * t / c : 0.0f; }
    return pdf > 0.0f && max3(abs(E)) > 0.0f;
  }
  float3 n = P - l.co; float d2 = dot(n, n), d = sqrt(d2), r2 = l.radius * l.radius; n /= d;
  if ((l.flags & LF_SPHERE) && l.radius > 0.0f) {
    float cos_theta;
    if (d2 > r2) {
      float omc = one_minus_cos_from_sin_sq(r2 / d2);
      if (type == LAMP_SPOT && omc >= l.p3) {   // the cone of the spot is narrower than the lamp
        D = cone_sample(-l.dir, l.p3, u); pdf = 1.0f / (HY_2PI * l.p3);
        if (!ray_sphere(P, D, 0.0f, HY_FLT_MAX, l.co, l.radius, t)) return false;
      }
      else { D = cone_sample(-n, omc, u); pdf = 1.0f / (HY_2PI * omc); cos_theta = -dot(D, n); t = d * cos_theta - sqrt(max(r2 - d2 + d2 * cos_theta * cos_theta, 0.0f)); }
      if (type == LAMP_SPOT) E *= spot_attenuation(l, -D);
    }
    else {   // inside the sphere. Cycles samples around the surface normal here; all directions give the same mean
      D = cone_sample(float3(0, 0, 1), 2.0f, u); pdf = 0.25f / HY_PI; cos_theta = -dot(D, n); t = d * cos_theta + sqrt(max(r2 - d2 + d2 * cos_theta * cos_theta, 0.0f));
    }
    Lp = l.co + normalize(P + D * t - l.co) * l.radius;
    return max3(abs(E)) > 0.0f;
  }
  Lp = l.co;
  if (l.radius > 0.0f) { float3 a, b; hy_make_orthonormals(n, a, b); float2 q = disk_sample(u) * l.radius; Lp += a * q.x + b * q.y; }
  float3 v = Lp - P; t = length(v); D = v / t;
  if (type == LAMP_SPOT) E *= spot_attenuation(l, -D);
  float c = dot(n, D); c = -c;
  pdf = (l.radius > 0.0f ? 1.0f / (r2 * HY_PI) : 1.0f) * (c > 0.0f ? t * t / c : 0.0f);
  return pdf > 0.0f && max3(abs(E)) > 0.0f;
}

// Lamps with an extent met by a ray (not the sun, see lamp_sun_hit).
bool lamp_intersect(LampRec l, float3 O, float3 D, float tmin, float tmax, out float t) {
  uint type = lamp_type(l); t = 0;
  if (type == LAMP_SUN) return false;
  if (type == LAMP_AREA) {
    float c = dot(D, l.dir); if (c >= 0.0f) return false;
    t = dot(l.co - O, l.dir) / c; if (!(t > tmin && t < tmax)) return false;
    float3 q = O + D * t - l.co; float a = dot(q, l.ax) / l.len_u, b = dot(q, l.ay) / l.len_v;
    return (l.flags & LF_ELLIPSE) ? a * a + b * b <= 0.25f : abs(a) <= 0.5f && abs(b) <= 0.5f;
  }
  if (l.radius == 0.0f) return false;
  if (type == LAMP_SPOT && dot(D, O - l.co) >= 0.0f) return false;
  if (l.flags & LF_SPHERE) return ray_sphere(O, D, tmin, tmax, l.co, l.radius, t);
  float3 n = normalize(O - l.co); float c = dot(D, n); if (c == 0.0f) return false;
  t = dot(l.co - O, n) / c; if (!(t > tmin && t < tmax)) return false;
  float3 q = O + D * t - l.co; return dot(q, q) <= l.radius * l.radius;
}
// *_light_eval_from_intersection()
void lamp_eval(LampRec l, float3 O, float3 D, float t, out float3 E, out float pdf) {
  uint type = lamp_type(l); E = l.strength; pdf = 0;
  if (type == LAMP_AREA) {
    AreaShape s; s.co = l.co; s.lu = l.len_u; s.lv = l.len_v; s.rect = !(l.flags & LF_ELLIPSE);
    if (l.p1 > 0.0f && !area_clamp(l, O, s)) { E = 0; return; }
    float3 Lp = s.co;
    if (s.rect) pdf = area_rect(O, Lp, l.ax, s.lu, l.ay, s.lv, 0, false);
    else { float c = -dot(l.dir, D); pdf = 4.0f / (HY_PI * s.lu * s.lv) * (c > 0.0f ? t * t / c : 0.0f); }
    if (l.p1 > 0.0f) E *= area_spread_attenuation(l, D);
    return;
  }
  float3 n = O - l.co; float d2 = dot(n, n), r2 = l.radius * l.radius; n = normalize(n);
  if (l.flags & LF_SPHERE) {
    if (d2 > r2) { float omc = one_minus_cos_from_sin_sq(r2 / d2); if (type == LAMP_SPOT) omc = min(omc, l.p3); pdf = 1.0f / (HY_2PI * omc); }
    else pdf = 0.25f / HY_PI;
  }
  else { float c = -dot(n, D); pdf = 1.0f / (r2 * HY_PI) * (c > 0.0f ? t * t / c : 0.0f); }
  if (type == LAMP_SPOT && (!(l.flags & LF_SPHERE) || d2 > r2)) E *= spot_attenuation(l, -D);
}
/* Cycles picks one light from a tree. At its root the lamps are one branch, suns and the map the other, where they are leaves side by side.
 * Ported from kernel/light/tree.h, light_tree_importance(): largest and smallest possible contribution. */
float2 tree_importance(float3 N, bool through, float3 to, float cu, float3 axis, float to_, float te, float dmax, float dmin, float energy) {
  float su = sqrt(max(1.0f - cu * cu, 0.0f)), ci = dot(to, N); if (through) ci = abs(ci);
  float si = sqrt(max(1.0f - ci * ci, 0.0f)), near_i = ci >= cu ? 1.0f : ci * cu + si * su; if (!through && near_i < 0.0f) return 0;
  float far_i = max(ci * cu - si * su, 0.0f), ct = clamp(-dot(axis, to), -1.0f, 1.0f), st = sqrt(max(1.0f - ct * ct, 0.0f));
  if (all(axis == -to)) { ct = 1.0f; st = 0.0f; }
  float cm = ct * cu + st * su, co = cos(to_), so = sin(to_), near_o;
  if (ct >= cu || cm >= co) near_o = 1.0f;
  else if (to_ + te > HY_PI || cm > cos(to_ + te)) near_o = cm * co + sqrt(max(1.0f - cm * cm, 0.0f)) * so;
  else return 0;
  float2 r = float2(abs(near_i * energy * near_o) / (dmin * dmin), 0.0f), cp = ct * cu - st * su;
  if (!(te - to_ < 0.0f || ct < 0.0f || cu < 0.0f || cp.x < cos(te - to_))) r.y = abs(far_i * energy * (cp.x * co - sqrt(max(1.0f - cp.x * cp.x, 0.0f)) * so)) / (dmax * dmax);
  return r;
}
// light_tree_emitter_importance() of a lamp
float2 lamp_importance(LampRec l, float3 P, float3 N, bool through) {
  uint type = lamp_type(l); if (type == LAMP_SUN) { float cu = cos(l.radius); return tree_importance(N, through, -l.dir, cu, l.dir, 0.0f, l.radius, 1.0f / cu, 1.0f, l.weight); }
  float3 to = l.co - P; float d = max(length(to), 1e-12f), cu, dmax = d, dmin = d, e = l.weight; to /= d;
  if (type == LAMP_AREA) {
    cu = 1.0f; float3 u = l.ax * l.len_u, v = l.ay * l.len_v;
    for (uint i = 0; i < 4; i++) { float3 k = l.co - P + ((i & 1u) - 0.5f) * u + 0.5f * (float(i & 2u) - 1.0f) * v; float n = max(length(k), 1e-12f); cu = min(cu, dot(to, k / n)); dmax = max(dmax, n); }
    if (!through && !(dot(l.dir, to) < 0.0f && dot(N, l.co - P) + abs(dot(N, u)) + abs(dot(N, v)) > 0.0f)) return 0;
    return tree_importance(N, through, to, cu, l.dir, 0.0f, atan2_p(l.p0, 1.0f), dmax, dmin, e);
  }
  if (l.flags & LF_SPHERE) { if (d > l.radius) { float s = l.radius / d; cu = sqrt(max(1.0f - s * s, 0.0f)); dmax = d / cu; } else { cu = -1.0f; dmax = dmin = l.radius * 0.70710678f; } }
  else { dmax = sqrt(l.radius * l.radius + d * d); cu = d / dmax; }
  if (type == LAMP_POINT) return tree_importance(N, through, to, cu, -to, 0.0f, HY_PI * 0.5f, dmax, dmin, e);
  float a = max(acos(clamp(-dot(l.dir, to), -1.0f, 1.0f)) - acos(clamp(cu, -1.0f, 1.0f)), 0.0f), x = saturate((cos(a) - cos(l.p2)) * l.p1);
  return tree_importance(N, through, to, cu, l.dir, 0.0f, l.p2, dmax, dmin, e * x * x * (3.0f - 2.0f * x));
}
// Probability that light_tree_sample() ends at the map (which < 0) or at a lamp. through: some closure transmits light.
// The branch of the lamps at a place is taken for one node that holds all of them, and the meshes that glow; Cycles splits larger numbers further.
struct Tree { float3 P, N; bool through, locals; float2 all_, lo; float far_, smax, smin; uint n, nl; };      // sums over all lamps for one place; all_ and nl only with locals
Tree tree_at(float3 P, float3 N, bool through, bool locals) {
  Tree t; t.P = P; t.N = N; t.through = through; t.locals = locals; t.all_ = 0; t.lo = 0; t.far_ = t.smax = F.env_energy; t.smin = 0; t.n = F.env_energy > 0.0f ? 1 : 0; t.nl = 0;
  if (F.light_flags & 64u) return t;
  for (uint i = 0; i < F.nlamp; i++) {
    LampRec l = lamp_get(i); bool sun = lamp_type(l) == LAMP_SUN; if (!sun && F.lt_count != 1 && !locals) continue;
    float2 w = lamp_importance(l, P, N, through);
    if (sun) { t.far_ += l.weight; t.smax += w.x; t.smin += w.y; t.n += w.x > 0.0f; } else { t.lo = w; t.all_ += w; t.nl += w.x > 0.0f; }
  }
  if (F.lt_count > 1) {   // light_tree_node_importance()
    t.lo = 0; float3 mid = 0.5f * (F.lt_min + F.lt_max), e = F.lt_max - mid, to = mid - P; float r2 = dot(e, e), d2 = dot(to, to), d = sqrt(d2);
    if (through || dot(N, to) + dot(abs(N), abs(e)) > 0.0f) { float cu = d2 <= r2 ? -1.0f : sqrt(max(1.0f - r2 / d2, 0.0f)), m = max(0.5f * sqrt(r2), d); t.lo = tree_importance(N, through, to / max(d, 1e-12f), cu, F.lt_axis, F.lt_o, F.lt_e, m, m, F.lt_energy); }
  }
  return t;
}
float tree_prob(Tree t, int which) {
  if (F.light_flags & 64u) return (F.light_flags & 128u ? 0.5f : 1.0f) / float(F.nlamp + (F.light_flags & 1u));      // no light tree: all alike, half of the time a triangle that glows
  bool local = false; float2 own = float2(F.env_energy, 0.0f); if (which >= 0) { LampRec l = lamp_get(which); local = lamp_type(l) != LAMP_SUN; own = lamp_importance(l, t.P, t.N, t.through); }
  if (!(own.x > 0.0f)) return 0.0f;
  float left = 0.5f * (t.lo.x / max(t.lo.x + t.far_, 1e-30f) + (t.lo.y > 0.0f || !(t.far_ > 0.0f) ? 1.0f : 0.5f * (t.lo.x > 0.0f ? 1.0f : 0.0f)));
  if (local) return left * 0.5f * (own.x / t.all_.x + (t.all_.y > 0.0f ? own.y / t.all_.y : 1.0f / t.nl));
  return (1.0f - left) * 0.5f * (own.x / t.smax + (t.smin > 0.0f ? own.y / t.smin : 1.0f / t.n));
}
float tree_pick(int which, float3 P, float3 N, bool through) { return tree_prob(tree_at(P, N, through, which >= 0 && lamp_type(lamp_get(which)) != LAMP_SUN), which); }
float env_pick(float3 P, float3 N, bool through) { return tree_pick(-1, P, N, through); }
/* If objects are hidden from shadow rays only, a scattered ray may be stopped where the shadow ray is not. Then the picture depends on the MIS weights,
 * so on how Cycles picks its lights (light_flags & 16). The ray carries what tree_pick() needs, the normal it left from, in place of its endless length: a negative whole number. */
float lamp_tag(float3 N, bool through) {
  float2 e = N.xy / (abs(N.x) + abs(N.y) + abs(N.z)); if (N.z < 0.0f) e = (1.0f - abs(e.yx)) * float2(e.x >= 0.0f ? 1.0f : -1.0f, e.y >= 0.0f ? 1.0f : -1.0f);
  uint2 k = uint2((e * 0.5f + 0.5f) * 2047.0f + 0.5f); return -1.0f - float(k.x | (k.y << 11) | (through ? 1u << 22 : 0u));
}
bool lamp_untag(float tag, out float3 N, out bool through) {
  N = 0; through = false; if (!(tag < 0.0f) || !(F.light_flags & 16u)) return false;
  uint k = uint(-1.0f - tag); N = oct_decode(float2(k & 2047u, (k >> 11) & 2047u) / 2047.0f * 2.0f - 1.0f); through = (k >> 22) != 0; return true;
}
/* What the lamps add to a ray segment, weighted against next event estimation. */
float3 lamps_on_segment(float3 O, float3 D, float tmin, float tmax, uint vis, bool reflect_, float mis_pdf, bool skip, float tag) {
  float3 sum = 0, N; float wsum = -1.0f; bool through; const bool cycles = lamp_untag(tag, N, through);
  for (uint i = 0; i < F.nlamp; i++) {
    LampRec l = lamp_get(i);
    if (!((vis & HY_VIS_CAMERA) ? true : lamp_mis(l)) || !lamp_visible(l.flags, vis, reflect_)) continue;
    float t; if (!lamp_intersect(l, O, D, tmin, tmax, t)) continue;
    float3 E; float pdf; lamp_eval(l, O, D, t, E, pdf);
    if (!(max3(abs(E)) > 0.0f)) continue;
    if (!skip) {
      if (cycles) pdf *= lamp_weight(l, O) > 0.0f ? tree_pick(int(i), O, N, through) : 0.0f;
      else { if (wsum < 0.0f) wsum = lamp_weight_sum(O); pdf *= wsum > 0.0f ? lamp_weight(l, O) / wsum : 0.0f; }
      E *= power_heuristic(mis_pdf, pdf);
    }
#ifdef HY_LAMP_ATTEN
    E *= HY_LAMP_ATTEN(t);
#endif
    sum += E;
  }
  return sum;
}
// Sun lamps behind everything.
float3 lamps_in_sky(float3 O, float3 D, uint vis, bool reflect_, float mis_pdf, bool skip, float tag) {
  float3 sum = 0, N; float wsum = -1.0f; bool through; const bool cycles = lamp_untag(tag, N, through);
  for (uint i = 0; i < F.nlamp; i++) {
    LampRec l = lamp_get(i);
    if (lamp_type(l) != LAMP_SUN || !(l.radius > 0.0f) || !((vis & HY_VIS_CAMERA) ? true : lamp_mis(l)) || !lamp_visible(l.flags, vis, reflect_)) continue;
    if (2.0f * asin_p(min(0.5f * length(D + l.dir), 1.0f)) > l.radius) continue;
    float w = 1.0f;
    if (!skip) {
      if (cycles) w = l.weight > 0.0f ? tree_pick(int(i), O, N, through) : 0.0f; else { if (wsum < 0.0f) wsum = lamp_weight_sum(O); w = wsum > 0.0f ? l.weight / wsum : 0.0f; }
      w = power_heuristic(mis_pdf, w / (HY_2PI * l.p0));
    }
    sum += l.strength * w;
  }
  return sum;
}

#if HY_VOLUME
// compute_v(): the direction from co to the segment that is closest to the axis of the light
float3 tree_v(float3 co, float3 P, float3 D, float3 axis, float t) {
  const float3 u0 = P - co, v0 = normalize(u0), v1 = normalize(u0 + D * min(t, 1e12f)); float3 o1 = v1 - v0 * dot(v0, v1); const float n = length(o1); o1 = n > 1e-12f ? o1 / n : 0.0f;
  const float a = dot(v0, axis), b = dot(o1, axis), il = 1.0f / sqrt(max(a * a + b * b, 1e-30f)), c = a * il;
  return b < 0.0f || dot(v0, v1) > c ? (a > dot(v1, axis) ? v0 : v1) : c * v0 + b * il * o1;
}
// The same for a volume along P + D * [0, t]: what a light can send into the whole segment
float env_pick_segment(float3 P, float3 D, float t) {
  if (!(F.env_energy > 0.0f)) return 0.0f;
  const bool endless = t > 1e24f; const float ts = endless ? 1.0f : t; float lo = 0.0f, far_ = F.env_energy, smax = F.env_energy; uint n = 1;
  for (uint i = 0; i < F.nlamp; i++) { LampRec l = lamp_get(i); if (lamp_type(l) == LAMP_SUN) { far_ += l.weight; smax += l.weight; n++; } }
  if (F.lt_count > 0) {
    float3 co = 0.5f * (F.lt_min + F.lt_max), axis = F.lt_axis; float to = F.lt_o, te = F.lt_e, e = F.lt_energy, cu, d; LampRec l = (LampRec)0;
    if (F.lt_count == 1) { for (uint i = 0; i < F.nlamp; i++) { LampRec q = lamp_get(i); if (lamp_type(q) != LAMP_SUN) l = q; } co = l.co; }
    const float tc = dot(co - P, D), di = max(length(co - P - D * tc), 1e-12f); const float3 Pc = P + D * clamp(tc, 0.0f, t); const float dc = length(co - Pc);
    const float th = endless ? atan2_p(tc, di) + HY_PI * 0.5f : atan2_p(tc, di) + atan2_p(t - tc, di);
    if (F.lt_count > 1) { const float3 x = F.lt_max - co; const float r2 = dot(x, x); cu = dc * dc <= r2 ? -1.0f : sqrt(max(1.0f - r2 / (dc * dc), 0.0f)); d = max(0.5f * sqrt(r2), di); }
    else {
      const uint type = lamp_type(l); d = max(dc, 1e-12f); to = 0.0f; e = l.weight; axis = l.dir; cu = 1.0f; te = HY_PI * 0.5f;
      if (type == LAMP_POINT) axis = normalize(P - co);
      else if (type == LAMP_AREA) { te = atan2_p(l.p0, 1.0f); for (uint i = 0; i < 4; i++) cu = min(cu, dot((co - Pc) / d, normalize(co - Pc + ((i & 1u) - 0.5f) * l.ax * l.len_u + 0.5f * (float(i & 2u) - 1.0f) * l.ay * l.len_v))); }
      else { te = l.p2; cu = l.flags & LF_SPHERE ? (d > l.radius ? sqrt(max(1.0f - l.radius * l.radius / (d * d), 0.0f)) : -1.0f) : d / sqrt(l.radius * l.radius + d * d); }
    }
    const float3 v = -tree_v(co, P, D, axis, t); lo = tree_importance(v, true, v, cu, axis, to, te, d, d, e * th * d).x;
  }
  const float left = lo > 0.0f ? 0.5f * (lo / (lo + far_ * ts) + 0.5f) : 0.0f;
  return (1.0f - left) * 0.5f * (F.env_energy / smax + 1.0f / n);
}
#endif
#endif
