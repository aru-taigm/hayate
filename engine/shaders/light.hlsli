// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Environment map and sun disc: evaluation, sampling, pdfs.
#ifndef HY_LIGHT_HLSLI
#define HY_LIGHT_HLSLI
// The built-in inverse functions are only good to about 1e-4 rad, too coarse for a 0.27 degree sun and the horizon.
// These use the single precision Cephes polynomials (error about 1e-7).
float asin_p(float x) {
  float a = abs(x); bool big = a > 0.5f; float z = big ? 0.5f * (1.0f - a) : a * a, y = big ? sqrt(max(z, 0.0f)) : a;
  y += y * z * ((((4.2163199048e-2f * z + 2.4181311049e-2f) * z + 4.5470025998e-2f) * z + 7.4953002686e-2f) * z + 1.6666752422e-1f);
  y = big ? 0.5f * HY_PI - 2.0f * y : y; return x < 0.0f ? -y : y;
}
float atan2_p(float y, float x) {
  float a = abs(x), b = abs(y), mx = max(a, b), mn = min(a, b); if (mx == 0.0f) return 0.0f; float t = mn / mx, o = 0.0f;
  if (t > 0.41421356f) { t = (t - 1.0f) / (t + 1.0f); o = 0.25f * HY_PI; }
  float z = t * t; float r = o + t + t * z * (((8.05374449538e-2f * z - 1.38776856032e-1f) * z + 1.99777106478e-1f) * z - 3.33329491539e-1f);
  if (b > a) r = 0.5f * HY_PI - r; if (x < 0.0f) r = HY_PI - r; return y < 0.0f ? -r : r;
}
float2 dir_to_equirect(float3 d) {
  if (d.x == 0.0f && d.y == 0.0f) return float2(0.5f, d.z > 0.0f ? 1.0f : 0.0f);
  return float2((atan2_p(d.y, d.x) - HY_PI) / (-HY_2PI), 0.5f + asin_p(clamp(d.z, -1.0f, 1.0f)) / HY_PI);
}
float3 equirect_to_dir(float2 uv) {
  float phi = -HY_2PI * uv.x + HY_PI, theta = HY_PI * (1.0f - uv.y), st = sin(theta);
  return float3(st * cos(phi), st * sin(phi), cos(theta));
}
float3 env_radiance(float3 d) {
  if (F.light_flags & 4u) {
    float el = asin_p(clamp(d.z, -1.0f, 1.0f));
    if (el > F.hor_min && el < F.hor_max) { Texture2D<float4> h = ResourceDescriptorHeap[H_ENVHOR]; return h.SampleLevel(S_env, float2(dir_to_equirect(d).x, (el - F.hor_min) / (F.hor_max - F.hor_min)), 0).rgb; }
  }
  Texture2D<float4> t = ResourceDescriptorHeap[H_ENV];
  return t.SampleLevel(S_env, dir_to_equirect(d), 0).rgb;
}
float3 env_radiance_uv(float2 uv) {      // env_radiance(equirect_to_dir(uv)) without the way back
  if (F.light_flags & 4u) {
    float el = HY_PI * (uv.y - 0.5f);
    if (el > F.hor_min && el < F.hor_max) { Texture2D<float4> h = ResourceDescriptorHeap[H_ENVHOR]; return h.SampleLevel(S_env, float2(uv.x, (el - F.hor_min) / (F.hor_max - F.hor_min)), 0).rgb; }
  }
  Texture2D<float4> t = ResourceDescriptorHeap[H_ENV]; return t.SampleLevel(S_env, uv, 0).rgb;
}
// Sun disc as svm/sky.h: vertical gradient and limb darkening. d must be inside the cone.
float3 sun_disc(float3 d, float3 bottom, float3 top) {
  float ang = 2.0f * asin_p(min(0.5f * length(d - F.sun_dir), 1.0f));
  if (ang >= F.sun_radius) return 0;
  float elev = asin_p(clamp(d.z, -1.0f, 1.0f));
  if (elev <= F.sun_horizon) return 0;
  float sun_elev = asin_p(clamp(F.sun_dir.z, -1.0f, 1.0f));
  float y = saturate((elev - sun_elev) / (2.0f * F.sun_radius) + 0.5f), q = ang / F.sun_radius;
  return lerp(bottom, top, y) * (1.0f - F.sun_limb * (1.0f - sqrt(max(1.0f - q * q, 0.0f))));
}
float3 sun_radiance(float3 d) { return sun_disc(d, F.sun_bottom, F.sun_top); }
bool in_sun(float3 d) { return (F.light_flags & 2u) && 2.0f * asin_p(min(0.5f * length(d - F.sun_dir), 1.0f)) < F.sun_radius; }
float3 sun_sample(float2 u) {   // uniform in the cone
  float c = 1.0f - u.x * F.sun_one_minus_cos, s = sqrt(max(u.x * F.sun_one_minus_cos * (2.0f - u.x * F.sun_one_minus_cos), 0.0f)), p = HY_2PI * u.y;
  float3 a, b; hy_make_orthonormals(F.sun_dir, a, b);
  return normalize(a * (cos(p) * s) + b * (sin(p) * s) + F.sun_dir * c);
}
// Kinds of rays in the order of KINDS in hayate_world.py
uint sky_kind(uint vis, uint fl) {
  if (vis & HY_VIS_CAMERA) return 1u;
#if HY_VOLUME
  if (vis & HY_VIS_VOLUME_SCATTER) return 8u;
#endif
  if (vis & HY_VIS_DIFFUSE) return fl & PF_REFLECT ? 2u : 3u;
  return (fl & PF_REFLECT ? 4u : 6u) + (fl & PF_SINGULAR ? 1u : 0u);
}
float3 sky_map(SkyRec s, float3 d) {
  if (s.hor) { float el = asin_p(clamp(d.z, -1.0f, 1.0f)); if (el > F.hor_min && el < F.hor_max) { Texture2D<float4> h = ResourceDescriptorHeap[s.hor]; return h.SampleLevel(S_env, float2(dir_to_equirect(d).x, (el - F.hor_min) / (F.hor_max - F.hor_min)), 0).rgb; } }
  if (!s.tex) return 0; Texture2D<float4> t = ResourceDescriptorHeap[s.tex]; return t.SampleLevel(S_env, dir_to_equirect(d), 0).rgb;
}
#if HY_CATCHER
// All that a camera ray sees of the world
float3 sky_seen(float3 D) {
  if (F.light_flags & 32u) { StructuredBuffer<SkyRec> sk = ResourceDescriptorHeap[H_WORLDS]; const SkyRec r = sk[1]; return sky_map(r, D) + (in_sun(D) ? sun_disc(D, r.sun_bottom, r.sun_top) : 0.0f); }
  return (F.light_flags & 1u ? env_radiance(D) : 0.0f) + (in_sun(D) ? sun_radiance(D) : 0.0f);
}
#endif
// CDF layout: marginal[h+1], then h rows of conditional[w+1]; densities are the differences
float env_pdf(float3 d) {
  StructuredBuffer<float> c = ResourceDescriptorHeap[H_ENVCDF];
  float2 uv = dir_to_equirect(d); uint x = min(uint(uv.x * F.env_w), F.env_w - 1), y = min(uint(uv.y * F.env_h), F.env_h - 1);
  uint r = F.env_h + 1 + y * (F.env_w + 1);
  float p = (c[y + 1] - c[y]) * (c[r + x + 1] - c[r + x]) * F.env_w * F.env_h;
  float st = sin(HY_PI * (1.0f - uv.y));
  return st > 0.0f ? p / (2.0f * HY_PI * HY_PI * st) : 0.0f;
}
uint cdf_find(StructuredBuffer<float> c, uint base, uint n, float u) {   // the guide table narrows the range, see load_world()
  uint g = (F.env_h + 1) + F.env_h * (F.env_w + 1) + base + min(uint(u * n), n - 1u);
  uint lo = asuint(c[g]), hi = min(asuint(c[g + 1u]) + 1u, n);   // c[lo] <= u < c[hi]
  while (hi - lo > 1) { uint m = (lo + hi) >> 1; if (c[base + m] <= u) lo = m; else hi = m; }
  return lo;
}
float3 env_sample(float2 u, out float pdf, out float2 uv) {
  StructuredBuffer<float> c = ResourceDescriptorHeap[H_ENVCDF];
  uint y = cdf_find(c, 0, F.env_h, u.y); float my = c[y], dy = c[y + 1] - my;
  uint r = F.env_h + 1 + y * (F.env_w + 1);
  uint x = cdf_find(c, r, F.env_w, u.x); float mx = c[r + x], dx = c[r + x + 1] - mx;
  uv = float2((x + (dx > 0 ? (u.x - mx) / dx : 0.5f)) / F.env_w, (y + (dy > 0 ? (u.y - my) / dy : 0.5f)) / F.env_h);
  float st = sin(HY_PI * (1.0f - uv.y));
  pdf = st > 0.0f ? dy * dx * F.env_w * F.env_h / (2.0f * HY_PI * HY_PI * st) : 0.0f;
  return equirect_to_dir(uv);
}
#endif
