/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Hayate authors
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Volume shaders: coefficients of a point inside a volume and the phase functions.
 * Ported from the Cycles 5.2 kernel: svm/closure.h, closure/volume.h, closure/volume_util.h. */
#ifndef HAYATE_VOLUME_HLSLI
#define HAYATE_VOLUME_HLSLI

#define HY_PHASE_HG       1u
#define HY_PHASE_RAYLEIGH 2u
#define HY_PHASE_DRAINE   3u
#define HY_PHASE_FF       4u   /* Fournier-Forand */
#define HY_MAX_PHASES     8u   /* MAX_VOLUME_CLOSURE */

struct HyPhase { uint type; float w; float a, b, c; };   /* w: sample weight. a, b, c: HG g; Draine g, alpha; Fournier-Forand IOR, v, coefficient */
struct HyVolume { float3 sigma_t, sigma_s, emission; uint n; HyPhase ph[HY_MAX_PHASES]; };
struct HyCoef { float3 sigma_t, sigma_s, emission; };    /* the same without the phase functions, for points where nothing is scattered: that array is slow on a GPU. Functions with V take both */

void hy_volume_init(out HyVolume v)
{
  v = (HyVolume)0;
}
void hy_volume_init(out HyCoef v) { v = (HyCoef)0; }

void hy_vol_phase(inout HyCoef v, uint type, float3 weight, float a, float b, float c)
{
  weight = max(weight, 0.0f);
  if ((weight.x + weight.y + weight.z) * (1.0f / 3.0f) > 0.0f) v.sigma_s += weight;
}
/* closures with the same phase function are merged, as in volume_shader_merge_closures() */
void hy_vol_phase(inout HyVolume v, uint type, float3 weight, float a, float b, float c)
{
  weight = max(weight, 0.0f);
  const float w = (weight.x + weight.y + weight.z) * (1.0f / 3.0f);
  if (!(w > 0.0f)) return;
  v.sigma_s += weight;
  for (uint i = 0; i < v.n; i++) {
    if (v.ph[i].type == type && v.ph[i].a == a && v.ph[i].b == b && v.ph[i].c == c) { v.ph[i].w += w; return; }
  }
  if (v.n >= HY_MAX_PHASES) return;
  HyPhase p; p.type = type; p.w = w; p.a = a; p.b = b; p.c = c;
  v.ph[v.n++] = p;
}

float hy_clamp_g(float g) { return clamp(g, -0.999f, 0.999f); }
template<typename V> void hy_vol_hg(inout V v, float3 w, float g) { hy_vol_phase(v, HY_PHASE_HG, w, hy_clamp_g(g), 0.0f, 0.0f); }
template<typename V> void hy_vol_rayleigh(inout V v, float3 w) { hy_vol_phase(v, HY_PHASE_RAYLEIGH, w, 0.0f, 0.0f, 0.0f); }
template<typename V> void hy_vol_draine(inout V v, float3 w, float g, float alpha) { hy_vol_phase(v, HY_PHASE_DRAINE, w, hy_clamp_g(g), alpha, 0.0f); }

float hy_ff_delta(float n, float s2) { return 4.0f * s2 / (3.0f * (n - 1.0f) * (n - 1.0f)); }
template<typename V> void hy_vol_ff(inout V v, float3 w, float ior, float B)
{
  B = min(abs(B), 0.5f - 1e-3f); ior = max(ior, 1.0f + 1e-3f);   /* no delta function */
  const float d90 = hy_ff_delta(ior, 0.5f), d180 = hy_ff_delta(ior, 1.0f), e = -log(2.0f * B * (d90 - 1.0f) + 1.0f) / log(d90);
  hy_vol_phase(v, HY_PHASE_FF, w, ior, e, (pow(d180, -e) - 1.0f) / (d180 - 1.0f));
}
/* water droplets: mixture of Henyey-Greenstein and Draine, phase_mie_fitted_parameters() */
template<typename V> void hy_vol_mie(inout V v, float3 weight, float d)
{
  float g, gd, alpha, w;
  d = max(d, 0.0f);
  if (d <= 0.1f) {
    g = 13.8f * d * d; gd = 1.1456f * d * sin(9.29044f * d); alpha = 250.0f; w = 0.252977f - 312.983f * pow(max(d, 1e-30f), 4.3f);
  }
  else if (d < 1.5f) {
    const float l = log(d);
    g = 0.862f - 0.143f * l * l;
    const float a = (l - 0.238604f) * (l + 1.00667f), b = 0.507522f - 0.15677f * l, c = 1.19692f * cos(a / b) + 1.37932f * l + 0.0625835f;
    gd = 0.379685f * cos(c) + 0.344213f; alpha = 250.0f; w = 0.146209f * cos(3.38707f * l + 2.11193f) + 0.316072f + 0.0778917f * l;
  }
  else if (d < 5.0f) {
    const float l = log(d);
    g = 0.0604931f * log(l) + 0.940256f; gd = 0.500411f - (0.081287f / (-2.0f * l + tan(l) + 1.27551f)); alpha = 7.30354f * l + 6.31675f;
    w = 0.026914f * (l - cos(5.68947f * (log(l) - 0.0292149f))) + 0.3764f;
  }
  else {
    g = exp(-0.0990567f / (d - 1.67154f)); gd = exp(-2.20679f / (d + 3.91029f) - 0.428934f); alpha = exp(3.62489f - 8.29288f / (d + 5.52825f));
    w = exp(-0.599085f / (d - 0.641583f) - 0.665888f);
  }
  hy_vol_hg(v, weight * (1.0f - w), g);
  hy_vol_draine(v, weight * w, gd, alpha);
}

/* ---- nodes: svm_node_closure_volume(), svm_node_principled_volume(), svm_node_volume_coefficients() */
float3 hy_vol_absorption_weight(float3 color) { return 1.0f - color; }
template<typename V> void hy_vol_principled(inout V v, float weight, float density, float3 color, float3 absorption_color, float g)
{
  density = weight * max(density, 0.0f);
  if (!(density > 0.0f)) return;
  hy_vol_hg(v, color * density, g);
  const float3 absorption = max(1.0f - color, 0.0f) * max(1.0f - sqrt(max(absorption_color, 0.0f)), 0.0f);
  v.sigma_t += (color + absorption) * density;
}
float3 hy_vol_glow(float blackbody, float T, float3 tint)
{
  T = max(T, 0.0f);
  const float T2 = T * T, k = 5.670373e-8f * 1e-6f / HY_PI * lerp(1.0f, T2 * T2, blackbody);
  return (blackbody > 0.0f && k > 0.0f) ? tint * (k * hy_blackbody(T)) : float3(0.0f, 0.0f, 0.0f);
}

/* ---- phase functions */
float hy_inv_cbrt(float x) { return pow(x, -1.0f / 3.0f); }
float hy_phase_hg(float mu, float g)
{
  if (abs(g) < 1e-3f) return 0.25f / HY_PI;
  const float f = 1.0f + g * (g - 2.0f * mu);
  return (1.0f - g * g) / (4.0f * HY_PI * f * sqrt(max(f, 0.0f)));
}
float hy_phase_rayleigh(float mu) { return (0.1875f / HY_PI) * (1.0f + mu * mu); }
float hy_phase_draine(float mu, float g, float al)
{
  if (abs(g) < 1e-3f && al > 0.999f) return hy_phase_rayleigh(mu);
  if (abs(al) < 1e-3f) return hy_phase_hg(mu, g);
  const float g2 = g * g, f = 1.0f + g2 - 2.0f * g * mu;
  return ((1.0f - g2) * (1.0f + al * mu * mu)) / ((1.0f + (al * (1.0f + 2.0f * g2)) * (1.0f / 3.0f)) * 4.0f * HY_PI * f * sqrt(f));
}
float hy_phase_ff_impl(float mu, float d, float dv, float v, float s2, float k)
{
  const float m = 1.0f - d, mv = 1.0f - dv;
  float p;
  if (abs(m) < 1e-3f) {
    p = v * ((v - 1.0f) - (v + 1.0f) / s2) * (1.0f / (8.0f * HY_PI));
    p += v * (v + 1.0f) * m * (2.0f * (v - 1.0f) - (2.0f * v + 1.0f) / s2) * (1.0f / (24.0f * HY_PI));
  }
  else p = (v * m - mv + (d * mv - v * m) / s2) / (4.0f * HY_PI * m * m * dv);
  return p + k * (3.0f * mu * mu - 1.0f);
}
float hy_phase_ff(float mu, HyPhase p)
{
  if (abs(mu) >= 1.0f) return 0.0f;
  const float s2 = 0.5f * (1.0f - mu), d = hy_ff_delta(p.a, s2);
  return hy_phase_ff_impl(mu, d, pow(d, p.b), p.b, s2, p.c / (16.0f * HY_PI));
}
float hy_phase_value(HyPhase p, float mu)
{
  if (p.type == HY_PHASE_HG) return hy_phase_hg(mu, p.a);
  if (p.type == HY_PHASE_RAYLEIGH) return hy_phase_rayleigh(mu);
  if (p.type == HY_PHASE_DRAINE) return hy_phase_draine(mu, p.a, p.b);
  return hy_phase_ff(mu, p);
}
/* value = pdf of the mixture. mu: cosine between the ray before and after */
float hy_phase_eval(HyVolume v, float mu)
{
  float s = 0.0f, w = 0.0f;
  for (uint i = 0; i < v.n; i++) { s += v.ph[i].w * hy_phase_value(v.ph[i], mu); w += v.ph[i].w; }
  return w > 0.0f ? s / w : 0.0f;
}
float hy_phase_hg_cos(float g, float u)
{
  float mu = 1.0f - 2.0f * u;
  if (abs(g) >= 1e-3f) { const float k = (1.0f - g * g) / (1.0f - g * mu); mu = (1.0f + g * g - k * k) / (2.0f * g); }
  return mu;
}
float hy_phase_draine_cos(float g, float al, float u)
{
  if (abs(g) < 1e-3f && al > 0.999f) { const float a = 2.0f - 4.0f * u, i = -hy_inv_cbrt(sqrt(1.0f + a * a) + a); return 1.0f / i - i; }
  if (abs(al) < 1e-3f) return hy_phase_hg_cos(g, u);
  if (abs(g) < 1e-2f) {
    const float ia = 1.0f / al, b2 = (3.0f + al) * ia * (0.5f - u), i = -hy_inv_cbrt(b2 + sqrt(b2 * b2 + ia * ia * ia));
    return 1.0f / i - i / al;
  }
  const float g2 = g * g, g3 = g * g2, g4 = g2 * g2, g6 = g2 * g4, q = (1.0f + g2) * (1.0f + g2);
  const float T1a = al * (g4 - 1.0f), T1a3 = T1a * T1a * T1a;
  const float T2 = -1296.0f * (g2 - 1.0f) * (al - al * g2) * T1a * (4.0f * g2 + al * q);
  const float T9 = 2.0f + g2 + g3 * (1.0f + 2.0f * g2) * (2.0f * u - 1.0f);
  const float T3 = 3.0f * g2 * (1.0f + g * (2.0f * u - 1.0f)) + al * T9;
  const float T4a = 432.0f * T1a3 + T2 + 432.0f * (al * (1.0f - g2)) * T3 * T3;
  const float T10 = al * (2.0f * g4 - g2 - g6), T4b = 144.0f * T10, T4b3 = T4b * T4b * T4b;
  const float T4 = T4a + sqrt(-4.0f * T4b3 + T4a * T4a), i4 = hy_inv_cbrt(T4), T8 = 48.0f * 1.2599210498948732f * T10;
  const float T6 = (2.0f * T1a + T8 * i4 + 1.0f / (3.0f * 1.2599210498948732f * i4)) / (al * (1.0f - g2));
  const float T5 = 6.0f * (1.0f + g2) + T6, T7 = 6.0f * (1.0f + g2) - (8.0f * T3) / (al * (g2 - 1.0f) * sqrt(T5)) - T6, r = sqrt(T7) - sqrt(T5);
  return (1.0f + g2 - 0.25f * r * r) / (2.0f * g);
}
float hy_phase_ff_cos(HyPhase p, float u)
{
  const float n = p.a, v = p.b, ck = p.c * 0.125f, pk = p.c / (16.0f * HY_PI);
  float mu = 0.64278760968f;
  for (uint it = 0; it < 20; it++) {
    const float s2 = 0.5f * (1.0f - mu), d = hy_ff_delta(n, s2), dv = pow(d, v), m = 1.0f - d, mv = 1.0f - dv;
    float cdf;
    if (abs(m) < 1e-3f) cdf = 1.0f + v * (1.0f - s2) * (1.0f - 0.5f * (v + 1.0f) * m);
    else cdf = (1.0f - dv * d - mv * s2) / (m * dv);
    cdf += ck * mu * (1.0f - mu * mu);
    float x = mu + (0.5f / HY_PI) * (cdf - u) / hy_phase_ff_impl(mu, d, dv, v, s2, pk);
    if (x >= 1.0f) x = max(lerp(mu, 1.0f, 0.5f), 0.99f);
    if (abs(mu - x) < 1e-6f || x == 1.0f) return x;
    mu = x;
  }
  return mu;
}
/* D: direction of the ray. Returns the new direction; rough: 1 - |mean cosine|, widens the ray */
float3 hy_phase_sample(HyVolume v, float3 D, float2 u, out float rough)
{
  uint k = 0; float sum = 0.0f;
  for (uint i = 0; i < v.n; i++) {
    sum += v.ph[i].w; const float t = v.ph[i].w / sum;
    if (u.x < t) { k = i; u.x /= t; } else u.x = (u.x - t) / (1.0f - t);
    u.x = min(u.x, 0.99999994f);
  }
  const HyPhase p = v.ph[k]; float mu;
  if (p.type == HY_PHASE_HG) mu = hy_phase_hg_cos(p.a, u.x);
  else if (p.type == HY_PHASE_RAYLEIGH) mu = hy_phase_draine_cos(0.0f, 1.0f, u.x);
  else if (p.type == HY_PHASE_DRAINE) mu = hy_phase_draine_cos(p.a, p.b, u.x);
  else mu = hy_phase_ff_cos(p, u.x);
  rough = p.type == HY_PHASE_RAYLEIGH ? 1.0f : p.type == HY_PHASE_FF ? 0.0f : 1.0f - abs(p.a);   /* volume_phase_get_g() */
  mu = clamp(mu, -1.0f, 1.0f);
  const float s = sqrt(max(1.0f - mu * mu, 0.0f)), phi = HY_2PI * u.y;
  float3 a, b; hy_make_orthonormals(D, a, b);
  return normalize(a * (cos(phi) * s) + b * (sin(phi) * s) + D * mu);
}
#endif
