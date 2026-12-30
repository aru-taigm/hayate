/* SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved.
 * SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Hayate authors
 *
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause
 *
 * BSDF closures, ported from the Cycles 5.2 kernel (kernel/closure, kernel/svm/closure.h,
 * kernel/integrator/surface_shader.h, kernel/film/denoising_passes.h).
 *
 * The material owns HY_MAX_CLOSURES slots with a static type each (HY_CL_TYPES), so all loops
 * unroll. The transparent closure is kept apart (Surface.transparency) but takes part in the
 * closure pick and in the MIS pdf exactly like in Cycles. */
#ifndef HAYATE_CLOSURES_HLSLI
#define HAYATE_CLOSURES_HLSLI

#include "hayate_common.hlsli"
#include "nodes.hlsli"
#include "ggx_tables.hlsli"

#define HY_CLOSURE_WEIGHT_CUTOFF 1e-5f

#if HY_SLOTS > 0
#  if !HY_SSS
static const uint hy_cl_types[HY_SLOTS] = {HY_CL_TYPES};
#  elif HY_MAX_CLOSURES > 0
static const uint hy_cl_types[HY_SLOTS] = {HY_CL_TYPES, HY_CL_DIFFUSE};
#  else
static const uint hy_cl_types[HY_SLOTS] = {HY_CL_DIFFUSE};
#  endif
#endif

bool hy_cl_is_ggx(uint type) { return type >= HY_CL_GGX && type < HY_CL_BSSRDF_BURLEY; } /* any microfacet lobe */
bool hy_cl_is_beckmann(uint type) { return (type & HY_CL_BECKMANN) != 0u; }
uint hy_cl_base(uint type) { return type & (HY_CL_BECKMANN - 1u); }
/* Sheen lies in this range, as in Cycles (bump shadowing, lamp visibility). */
/* Microfacet lobes that light goes through. */
bool hy_cl_transmits(uint type) { return hy_cl_base(type) >= HY_CL_GGX_GLASS && hy_cl_base(type) <= HY_CL_GGX_THIN; }
bool hy_cl_is_diffuse(uint type) { return (type >= HY_CL_DIFFUSE && type <= HY_CL_TRANSLUCENT) || type == HY_CL_ROUGH_TRANSLUCENT; }
bool hy_cl_is_bssrdf(uint type) { return type >= HY_CL_BSSRDF_BURLEY && type <= HY_CL_BSSRDF_LEGACY; }

/* ---- closure/bsdf_util.h -------------------------------------------------- */

float hy_sqr(float x) { return x * x; }
float hy_F0_from_ior(float ior) { return hy_sqr((ior - 1.0f) / (ior + 1.0f)); }
float hy_ior_from_F0(float f0)
{
  const float s = sqrt(clamp(f0, 0.0f, 0.99f));
  return (1.0f + s) / (1.0f - s);
}
float hy_fresnel_dielectric(float cos_theta_i, float eta)
{
  const float t2 = eta * eta - (1.0f - cos_theta_i * cos_theta_i);
  if (t2 <= 0.0f) {
    return 1.0f;
  }
  cos_theta_i = abs(cos_theta_i);
  const float cos_theta_t = -sqrt(max(t2, 0.0f)) / eta;
  const float r_s = (cos_theta_i + eta * cos_theta_t) / (cos_theta_i - eta * cos_theta_t);
  const float r_p = (cos_theta_t + eta * cos_theta_i) / (eta * cos_theta_i - cos_theta_t);
  return 0.5f * (r_s * r_s + r_p * r_p);
}
float hy_fresnel_dielectric_Fss(float eta)
{
  if (eta < 1.0f) {
    return 0.997118f + eta * (0.1014f - eta * (0.965241f + eta * 0.130607f));
  }
  return (eta - 1.0f) / (4.08567f + 1.00071f * eta);
}
float3 hy_fresnel_f82(float cosi, float3 F0, float3 B)
{
  const float s = saturate(1.0f - cosi);
  const float s5 = hy_sqr(hy_sqr(s)) * s;
  return saturate(hy_mix(F0, (float3)1.0f, s5) - B * cosi * s5 * s);
}
float3 hy_fresnel_f82tint_B(float3 F0, float3 tint)
{
  const float f = 6.0f / 7.0f;
  const float f5 = (f * f) * (f * f) * f;
  return hy_mix(F0, (float3)1.0f, f5) * (7.0f / (f5 * f)) * (1.0f - tint);
}
float3 hy_safe_divide_color(float3 a, float3 b)
{
  return float3(b.x != 0.0f ? a.x / b.x : 0.0f, b.y != 0.0f ? a.y / b.y : 0.0f, b.z != 0.0f ? a.z / b.z : 0.0f);
}
float3 hy_layering_weight(float3 layer_albedo, float3 weight)
{
  return weight * saturate(1.0f - hy_max3(hy_safe_divide_color(layer_albedo, weight)));
}

/* Rotates N towards Ng so that the mirror direction stays above the surface. */
float3 hy_ensure_valid_specular_reflection(float3 Ng, float3 I, float3 N)
{
  const float3 R = 2.0f * dot(N, I) * N - I;
  const float Iz = dot(I, Ng);
  const float threshold = min(0.9f * Iz, 0.01f);
  if (dot(Ng, R) >= threshold) {
    return N;
  }
  const float3 X = hy_safe_normalize_fallback(N - dot(N, Ng) * Ng, N);
  const float Ix = dot(I, X);
  const float a = hy_sqr(Ix) + hy_sqr(Iz);
  const float b = 2.0f * (a + Iz * threshold);
  const float c = hy_sqr(threshold + Iz);
  const float d = sqrt(max(hy_sqr(b) - 4.0f * a * c, 0.0f));
  const float Nz2 = (Ix < 0.0f) ? 0.25f * (b + d) / a : 0.25f * (b - d) / a;
  return sqrt(max(1.0f - Nz2, 0.0f)) * X + sqrt(max(Nz2, 0.0f)) * Ng;
}
#ifndef HY_BUMP_MAP_CORRECTION
#  define HY_BUMP_MAP_CORRECTION 1
#endif
float3 hy_maybe_valid_N(ShadeCtx c, float3 N)
{
#if HY_HAIR
  if (hy_on_curve(c)) {
    return N;
  }
#endif
#if HY_BUMP_MAP_CORRECTION
  if (all(c.Ng == N)) {
    return N;
  }
  return hy_ensure_valid_specular_reflection(c.Ng, c.I, N);
#else
  return N;
#endif
}

/* ---- sample/mapping.h ------------------------------------------------------- */

float2 hy_sample_uniform_disk(float2 u)
{
  const float a = 2.0f * u.x - 1.0f;
  const float b = 2.0f * u.y - 1.0f;
  if (a == 0.0f && b == 0.0f) {
    return (float2)0.0f;
  }
  float r, phi;
  if (a * a > b * b) {
    r = a;
    phi = HY_PI_4 * (b / a);
  }
  else {
    r = b;
    phi = HY_PI_2 - HY_PI_4 * (a / b);
  }
  float s, co;
  sincos(phi, s, co);
  return r * float2(co, s);
}
float3 hy_sample_cos_hemisphere(float3 N, float2 u, out float pdf)
{
  const float2 d = hy_sample_uniform_disk(u);
  const float costheta = sqrt(max(1.0f - dot(d, d), 0.0f));
  float3 T, B;
  hy_make_orthonormals(N, T, B);
  pdf = costheta * HY_1_PI;
  return d.x * T + d.y * B + costheta * N;
}

/* ---- util/lookup_table.h ------------------------------------------------------- */

float hy_ggx_E(float rough, float mu)
{
  const float2 p = saturate(float2(rough, mu)) * 31.0f;
  const uint2 i = min((uint2)p, 31u);
  const uint2 n = min(i + 1u, 31u);
  const float2 t = p - (float2)i;
  const float a = hy_mix(hy_ggx_E_table[i.y * 32u + i.x], hy_ggx_E_table[i.y * 32u + n.x], t.x);
  const float b = hy_mix(hy_ggx_E_table[n.y * 32u + i.x], hy_ggx_E_table[n.y * 32u + n.x], t.x);
  return hy_mix(a, b, t.y);
}
float hy_ggx_Eavg(float rough)
{
  const float p = saturate(rough) * 31.0f;
  const uint i = min((uint)p, 31u);
  return hy_mix(hy_ggx_Eavg_table[i], hy_ggx_Eavg_table[min(i + 1u, 31u)], p - (float)i);
}
/* 16 x 16 slice (rough, cosNI) of one of the generalized Schlick tables. */
#define HY_SCHLICK_SLICE(NAME, TABLE) \
  float NAME(float rough, float mu) \
  { \
    const float2 p = saturate(float2(rough, mu)) * 15.0f; \
    const uint2 i = min((uint2)p, 15u); \
    const uint2 n = min(i + 1u, 15u); \
    const float2 t = p - (float2)i; \
    const float a = hy_mix(TABLE[i.y * 16u + i.x], TABLE[i.y * 16u + n.x], t.x); \
    const float b = hy_mix(TABLE[n.y * 16u + i.x], TABLE[n.y * 16u + n.x], t.x); \
    return hy_mix(a, b, t.y); \
  }
/* The same with the table behind a function (shared shaders: the table is material data). */
#define HY_SCHLICK_SLICE_F(NAME, FETCH) \
  float NAME(float rough, float mu) \
  { \
    const float2 p = saturate(float2(rough, mu)) * 15.0f; \
    const uint2 i = min((uint2)p, 15u); \
    const uint2 n = min(i + 1u, 15u); \
    const float2 t = p - (float2)i; \
    const float a = hy_mix(FETCH(i.y * 16u + i.x), FETCH(i.y * 16u + n.x), t.x); \
    const float b = hy_mix(FETCH(n.y * 16u + i.x), FETCH(n.y * 16u + n.x), t.x); \
    return hy_mix(a, b, t.y); \
  }
/* z = 0.5, the slice used by F82. */
HY_SCHLICK_SLICE(hy_schlick_s_f82, hy_schlick_f82_table)
/* Slices of ggx_gen_schlick_ior_s at the constant IORs of this material (generated). */
#ifdef HY_SCHLICK_DECL
HY_SCHLICK_DECL
#endif
#ifdef HY_NEED_SCHLICK_IOR_3D
/* ggx_gen_schlick_ior_s for a varying IOR. */
float hy_schlick_ior_s(float rough, float mu, float ior)
{
  const float z = saturate(sqrt(abs((ior - 1.0f) / (ior + 1.0f)))) * 15.0f;
  const uint k = min((uint)z, 15u);
  const float2 p = saturate(float2(rough, mu)) * 15.0f;
  const uint2 i = min((uint2)p, 15u);
  const uint2 n = min(i + 1u, 15u);
  const float2 t = p - (float2)i;
  float r[2];
  [unroll] for (uint q = 0; q < 2; q++) {
    const uint o = min(k + q, 15u) * 256u;
    const float a = hy_mix(hy_schlick_ior_table[o + i.y * 16u + i.x], hy_schlick_ior_table[o + i.y * 16u + n.x], t.x);
    const float b = hy_mix(hy_schlick_ior_table[o + n.y * 16u + i.x], hy_schlick_ior_table[o + n.y * 16u + n.x], t.x);
    r[q] = hy_mix(a, b, t.y);
  }
  return hy_mix(r[0], r[1], z - (float)k);
}
#endif

/* ---- closure/alloc.h --------------------------------------------------------------- */

void hy_closure_init(out Closure cl)
{
  cl.weight = 0.0f;
  cl.sample_weight = 0.0f;
  cl.N = 0.0f;
  cl.alpha = 1.0f;
  cl.ior = 1.0f;
  cl.energy_scale = 1.0f;
  cl.f0 = 0.0f;
  cl.fb = 0.0f;
#ifdef HY_ANISOTROPIC
  cl.T = 0.0f;
  cl.alpha_y = 0.0f;
#endif
#ifdef HY_GLASS
  cl.tint = 0.0f;
  cl.ior_front = 1.0f;
#endif
#ifdef HY_HAIR_BSDF
  cl.hair = 0.0f;
#endif
}
/* bsdf_alloc(): false when the closure is dropped. */
bool hy_bsdf_alloc(inout Closure cl, float3 weight)
{
  weight = max(weight, 0.0f);
  const float sw = hy_average(weight);
  if (!(sw >= HY_CLOSURE_WEIGHT_CUTOFF)) {
    return false;
  }
  cl.weight = weight;
  cl.sample_weight = sw;
  return true;
}
void hy_surface_init(out Surface s)
{
  s.emission = 0.0f;
  s.transparency = 0.0f;
  s.transparency_sample_weight = 0.0f;
#ifdef HY_HOLDOUT
  s.holdout = 0.0f;
#endif
#if HY_SLOTS > 0
  [unroll] for (uint i = 0; i < HY_SLOTS; i++) {
    hy_closure_init(s.cl[i]);
  }
#endif
  s.albedo = 0.0f;
  s.specular_albedo = 0.0f;
  s.normal = 0.0f;
  s.feature_roughness = 0.0f;
  s.feature_weight = 0.0f;
  s.opaque_albedo_sum = 0.0f;
}
void hy_add_transparent(inout Surface s, float3 weight)
{
  const float sw = abs(hy_average(weight));
  if (sw >= HY_CLOSURE_WEIGHT_CUTOFF) {
    s.transparency += weight;
    s.transparency_sample_weight += sw;
  }
}

/* ---- closure/bsdf_oren_nayar.h ----------------------------------------------------------- */

float hy_oren_nayar_G(float cosTheta)
{
  if (cosTheta < 1e-6f) {
    return (HY_PI_2 - 2.0f / 3.0f) - cosTheta;
  }
  const float sinTheta = sqrt(max(1.0f - cosTheta * cosTheta, 0.0f));
  const float theta = acos(clamp(cosTheta, -1.0f, 1.0f));
  return sinTheta * (theta - 2.0f / 3.0f - sinTheta * cosTheta) +
         2.0f / 3.0f * (sinTheta / cosTheta) * (1.0f - hy_sqr(sinTheta) * sinTheta);
}
float3 hy_oren_nayar_intensity(Closure cl, float3 v, float3 l)
{
  const float a = cl.fb.x, b = cl.fb.y;
  const float nl = max(dot(cl.N, l), 0.0f);
  if (b <= 0.0f) {
    return (float3)(nl * HY_1_PI);
  }
  const float nv = max(dot(cl.N, v), 0.0f);
  float t = dot(l, v) - nl * nv;
  if (t > 0.0f) {
    t /= max(nl, nv) + 1.175494351e-38f;
  }
  const float El = a * HY_PI + b * hy_oren_nayar_G(nl);
  return nl * ((a + b * t) + cl.f0 * (1.0f - El));
}

/* ---- closure/bsdf_microfacet.h -------------------------------------------------------------- */

void hy_preserve_energy(inout Closure cl, float E, float E_avg, float3 Fss)
{
  const float missing = (1.0f - E) / E;
  cl.energy_scale = 1.0f + missing;
  if (any(Fss != 1.0f)) {
    const float3 Fms = Fss * E_avg / (1.0f - Fss * (1.0f - E_avg));
    const float3 darkening = (1.0f + Fms * missing) / cl.energy_scale;
    cl.weight *= darkening;
    cl.sample_weight *= hy_average(darkening);
  }
}
void hy_ggx_preserve_energy(inout Closure cl, float3 I, float rough, float3 Fss)
{
  hy_preserve_energy(cl, hy_ggx_E(rough, dot(I, cl.N)), hy_ggx_Eavg(rough), Fss);
}
float hy_ggx_lambda(float alpha2, float cos_N)
{
  return 0.5f * (sqrt(1.0f + alpha2 * max(1.0f / hy_sqr(cos_N) - 1.0f, 0.0f)) - 1.0f);
}
float hy_microfacet_lambda(uint type, float sqr_alpha_tan_n)
{
  if (!hy_cl_is_beckmann(type)) {
    return 0.5f * (sqrt(1.0f + sqr_alpha_tan_n) - 1.0f);
  }
  if (sqr_alpha_tan_n < 0.39f) {
    return 0.0f;
  }
  const float a = rsqrt(sqr_alpha_tan_n);
  return ((0.396f * a - 1.259f) * a + 1.0f) / ((2.181f * a + 3.535f) * a);
}
float hy_ggx_D(float alpha2, float cos_NH)
{
  const float c2 = min(hy_sqr(cos_NH), 1.0f);
  return alpha2 / (HY_PI * hy_sqr((1.0f - c2) + alpha2 * c2));
}
bool hy_cl_is_aniso(Closure cl)
{
#ifdef HY_ANISOTROPIC
  return cl.alpha_y > 0.0f && cl.alpha_y != cl.alpha;
#else
  return false;
#endif
}
float2 hy_cl_alpha(Closure cl)
{
#ifdef HY_ANISOTROPIC
  if (hy_cl_is_aniso(cl)) {
    return float2(cl.alpha, cl.alpha_y);
  }
#endif
  return float2(cl.alpha, cl.alpha);
}
float hy_cl_alpha2(Closure cl)
{
  const float2 a = hy_cl_alpha(cl);
  return a.x * a.y;
}
/* The roughness that the albedo tables are read with. */
float hy_cl_rough(Closure cl) { return sqrt(hy_cl_is_aniso(cl) ? sqrt(hy_cl_alpha2(cl)) : cl.alpha); }
bool hy_ggx_is_specular(float alpha2) { return alpha2 <= 2e-10f; }

/* fresnel_conductor(): unpolarized reflectance of a complex IOR n + ik, one channel per component. */
float3 hy_fresnel_conductor(float cosi, float3 n, float3 k)
{
  const float3 two_nk = 2.0f * n * k;
  const float3 t1 = n * n - k * k - (1.0f - cosi * cosi);
  const float3 t2 = sqrt(t1 * t1 + two_nk * two_nk);
  const float3 u2 = max(0.5f * (t2 + t1), 0.0f), v2 = max(0.5f * (t2 - t1), 0.0f);
  const float3 u = sqrt(u2), v = sqrt(v2);
  const float3 s0 = (cosi - u) * (cosi - u) + v2, s1 = (cosi + u) * (cosi + u) + v2;
  const float3 t3 = (n * n - k * k) * cosi, t4 = two_nk * cosi;
  const float3 p0 = (t3 - u) * (t3 - u) + (t4 - v) * (t4 - v), p1 = (t3 + u) * (t3 + u) + (t4 + v) * (t4 + v);
  return 0.5f * (hy_safe_divide_color(s0, s1) + hy_safe_divide_color(p0, p1));
}
float3 hy_microfacet_fresnel(uint type, Closure cl, float cos_theta)
{
  type = hy_cl_base(type);
  if (type == HY_CL_GGX_CONDUCTOR) {
    return hy_fresnel_conductor(cos_theta, cl.f0, cl.fb);
  }
  if (type == HY_CL_GGX) {
    const float F0 = hy_F0_from_ior(cl.ior);
    const float s = saturate((hy_fresnel_dielectric(cos_theta, cl.ior) - F0) / (1.0f - F0));
    return hy_mix(cl.f0, (float3)1.0f, s);
  }
  if (type == HY_CL_GGX_F82) {
    return hy_fresnel_f82(cos_theta, cl.f0, cl.fb);
  }
  return (float3)1.0f;
}
float3 hy_ggx_sample_vndf(float3 wi, float2 alpha, float2 u)
{
  const float3 wi_ = normalize(float3(alpha.x * wi.x, alpha.y * wi.y, wi.z));
  const float lensq = wi_.x * wi_.x + wi_.y * wi_.y;
  float3 T1 = float3(1.0f, 0.0f, 0.0f);
  float3 T2 = float3(0.0f, 1.0f, 0.0f);
  if (lensq > 1e-7f) {
    T1 = float3(-wi_.y, wi_.x, 0.0f) * rsqrt(lensq);
    T2 = cross(wi_, T1);
  }
  float2 t = hy_sample_uniform_disk(u);
  t.y = hy_mix(sqrt(max(1.0f - t.x * t.x, 0.0f)), t.y, 0.5f * (1.0f + wi_.z));
  const float3 H_ = t.x * T1 + t.y * T2 + sqrt(max(1.0f - dot(t, t), 0.0f)) * wi_;
  return normalize(float3(alpha.x * H_.x, alpha.y * H_.y, max(0.0f, H_.z)));
}

/* The frame in which alpha.x and alpha.y apply. */
void hy_microfacet_frame(Closure cl, out float3 X, out float3 Y)
{
#ifdef HY_ANISOTROPIC
  if (hy_cl_is_aniso(cl)) {
    Y = normalize(cross(cl.N, cl.T));
    X = cross(Y, cl.N);
    return;
  }
#endif
  hy_make_orthonormals(cl.N, X, Y);
}
void hy_microfacet_terms(uint type, Closure cl, float3 H, float3 I, float3 O, float cos_NH, float cos_NI, float cos_NO,
                         out float D, out float lambdaI, out float lambdaO)
{
#ifdef HY_ANISOTROPIC
  if (hy_cl_is_aniso(cl)) {
    float3 X, Y;
    hy_microfacet_frame(cl, X, Y);
    const float2 a = hy_cl_alpha(cl);
    const float3 h = float3(dot(X, H) / a.x, dot(Y, H) / a.y, cos_NH);
    D = hy_cl_is_beckmann(type) ? exp(-(hy_sqr(h.x) + hy_sqr(h.y)) / hy_sqr(h.z)) / (HY_PI * a.x * a.y * hy_sqr(hy_sqr(h.z))) :
                                  HY_1_PI / (a.x * a.y * hy_sqr(dot(h, h)));
    lambdaI = hy_microfacet_lambda(type, (hy_sqr(a.x * dot(X, I)) + hy_sqr(a.y * dot(Y, I))) / hy_sqr(cos_NI));
    lambdaO = hy_microfacet_lambda(type, (hy_sqr(a.x * dot(X, O)) + hy_sqr(a.y * dot(Y, O))) / hy_sqr(cos_NO));
    return;
  }
#endif
  const float alpha2 = cl.alpha * cl.alpha;
  if (hy_cl_is_beckmann(type)) {
    const float c2 = min(hy_sqr(cos_NH), 1.0f);
    D = 1.0f / (exp((1.0f - c2) / (c2 * alpha2)) * HY_PI * alpha2 * hy_sqr(c2));
    lambdaI = hy_microfacet_lambda(type, alpha2 * max(1.0f / hy_sqr(cos_NI) - 1.0f, 0.0f));
    lambdaO = hy_microfacet_lambda(type, alpha2 * max(1.0f / hy_sqr(cos_NO) - 1.0f, 0.0f));
    return;
  }
  D = hy_ggx_D(alpha2, cos_NH);
  lambdaI = hy_ggx_lambda(alpha2, cos_NI);
  lambdaO = hy_ggx_lambda(alpha2, cos_NO);
}

/* microfacet_beckmann_sample_vndf() with fast_erff() and fast_ierff() of util/math_fast.h. */
float hy_erf(float x)
{
  const float a = abs(x);
  if (a >= 12.3f) {
    return sign(x);
  }
  float r = 1.0f + a * (0.0705230784f + a * (0.0422820123f + a * (0.0092705272f + a * (0.0001520143f + a * (0.0002765672f + a * 0.0000430638f)))));
  r *= r;
  r *= r;
  r *= r;
  r *= r;
  return (x < 0.0f) ? -(1.0f - 1.0f / r) : 1.0f - 1.0f / r;
}
float hy_ierf(float x)
{
  const float a = min(abs(x), 0.99999994f);
  float w = -log((1.0f - a) * (1.0f + a));
  float p;
  if (w < 5.0f) {
    w -= 2.5f;
    p = 2.81022636e-08f;
    p = p * w + 3.43273939e-07f;
    p = p * w - 3.5233877e-06f;
    p = p * w - 4.39150654e-06f;
    p = p * w + 0.00021858087f;
    p = p * w - 0.00125372503f;
    p = p * w - 0.00417768164f;
    p = p * w + 0.246640727f;
    p = p * w + 1.50140941f;
  }
  else {
    w = sqrt(w) - 3.0f;
    p = -0.000200214257f;
    p = p * w + 0.000100950558f;
    p = p * w + 0.00134934322f;
    p = p * w - 0.00367342844f;
    p = p * w + 0.00573950773f;
    p = p * w - 0.0076224613f;
    p = p * w + 0.00943887047f;
    p = p * w + 1.00167406f;
    p = p * w + 2.83297682f;
  }
  return p * x;
}
float3 hy_beckmann_sample_vndf(float3 wi, float2 alpha, float2 u)
{
  const float3 wi_ = normalize(float3(alpha.x * wi.x, alpha.y * wi.y, wi.z));
  float2 slope;
  float2 phi_i = float2(1.0f, 0.0f);
  if (wi_.z >= 0.99999f) {
    float s, co;
    sincos(HY_2PI * u.y, s, co);
    slope = sqrt(-log(max(u.x, 1e-20f))) * float2(co, s);
  }
  else {
    const float cos_i = wi_.z;
    const float sin_i = sqrt(max(1.0f - cos_i * cos_i, 0.0f));
    const float tan_i = sin_i / cos_i;
    const float cot_i = 1.0f / tan_i;
    const float erf_a = hy_erf(cot_i);
    const float exp_a2 = exp(-cot_i * cot_i);
    phi_i = wi_.xy / sin_i;
    const float K = tan_i * 0.56418958354f;
    const float y_approx = u.x * (1.0f + erf_a + K * (1.0f - erf_a * erf_a));
    const float y_exact = u.x * (1.0f + erf_a + K * exp_a2);
    const float b = (K > 0.0f) ? (0.5f - sqrt(K * (K - y_approx + 1.0f) + 0.25f)) / K : y_approx - 1.0f;
    float inv_erf = hy_ierf(b);
    float2 begin = float2(-1.0f, -y_exact);
    float2 end = float2(erf_a, 1.0f + erf_a + K * exp_a2 - y_exact);
    float2 cur = float2(b, 1.0f + b + K * exp(-hy_sqr(inv_erf)) - y_exact);
    for (int it = 0; it < 3 && abs(cur.y) > 1e-6f; it++) {
      if (sign(begin.y) == sign(cur.y)) {
        begin = cur;
      }
      else {
        end.x = cur.x;
      }
      const float newton = cur.x - cur.y / (1.0f - inv_erf * tan_i);
      cur.x = (newton >= begin.x && newton <= end.x) ? newton : 0.5f * (begin.x + end.x);
      inv_erf = hy_ierf(cur.x);
      cur.y = 1.0f + cur.x + K * exp(-hy_sqr(inv_erf)) - y_exact;
    }
    slope = float2(inv_erf, hy_ierf(2.0f * u.y - 1.0f));
  }
  slope = float2(phi_i.x * slope.x - phi_i.y * slope.y, phi_i.y * slope.x + phi_i.x * slope.y) * alpha;
  return normalize(float3(-slope.x, -slope.y, 1.0f));
}

/* ---- Closure setup (svm/closure.h) -------------------------------------------------------------- */

/* Without caustics, glossy lobes are dropped after a diffuse bounce. */
bool hy_reflective_caustics(ShadeCtx c)
{
#if HY_CAUSTICS_REFLECTIVE
  return true;
#else
  return (c.vis & HY_VIS_DIFFUSE) == 0u;
#endif
}
void hy_setup_diffuse(inout Closure cl, float3 weight, float3 N)
{
  if (hy_bsdf_alloc(cl, weight)) {
    cl.N = N;
  }
}
void hy_setup_oren_nayar(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float roughness, float3 color)
{
  if (hy_bsdf_alloc(cl, weight)) {
    cl.N = N;
    cl.alpha = roughness;
    const float sigma = saturate(roughness);
    const float a = 1.0f / (HY_PI + sigma * (HY_PI_2 - 2.0f / 3.0f));
    const float b = sigma * a;
    const float3 albedo = saturate(color);
    const float Eavg = a * HY_PI + ((HY_2PI - 5.6f) / 3.0f) * b;
    const float3 Ems = HY_1_PI * albedo * albedo * (Eavg / (1.0f - Eavg)) / (1.0f - albedo * (1.0f - Eavg));
    const float Ev = a * HY_PI + b * hy_oren_nayar_G(max(dot(N, c.I), 0.0f));
    cl.f0 = Ems * (1.0f - Ev);
    /* A roughness of (almost) zero is a plain diffuse closure: b = 0. */
    cl.fb = float3(a, (roughness < 1e-5f) ? 0.0f : b, 0.0f);
  }
}
/* bsdf_thin_subsurface_setup() with a rough surface, the part that goes through */
void hy_setup_rough_translucent(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float roughness, float3 color)
{
  hy_setup_oren_nayar(cl, c, weight, N, roughness, color);
  cl.N = -N;
}
/* ---- closure/bssrdf.h ------------------------------------------------------- */
float hy_dipole_alpha(float rd, float fourthirdA)
{
  if (rd < 1e-4f) {
    return 0.0f;
  }
  if (rd >= 0.995f) {
    return 0.999999f;
  }
  float x0 = 0.0f, x1 = 1.0f, xmid = 0.0f;
  for (int i = 0; i < 12; i++) {
    xmid = 0.5f * (x0 + x1);
    const float s = sqrt(3.0f * (1.0f - xmid));
    if (0.5f * xmid * (1.0f + exp(-fourthirdA * s)) * exp(-s) < rd) {
      x0 = xmid;
    }
    else {
      x1 = xmid;
    }
  }
  return xmid;
}
/* bssrdf_setup(). Fields of the closure: f0 radius, fb albedo, energy_scale anisotropy.
 * Returns the weight of the channels with a radius of zero, they are plain diffuse. */
float3 hy_setup_bssrdf(uint type, inout Closure cl, ShadeCtx c, float3 weight, float3 N, float3 radius, float3 albedo, float alpha, float ior, float anisotropy)
{
  if (!(abs(hy_average(weight)) >= HY_CLOSURE_WEIGHT_CUTOFF)) {
    return (float3)0.0f;
  }
  /* Burley only at the first diffuse surface of a path. */
  const bool3 off = (type == HY_CL_BSSRDF_BURLEY && (c.diffuse_bounce > 0 || (c.vis & HY_VIS_DIFFUSE))) ? (bool3)true : radius < 1e-8f;
  if (all(off)) {
    return weight;
  }
  const float3 w = select(off, 0.0f, weight);
  radius = select(off, 0.0f, radius);
  cl.weight = w;
  cl.sample_weight = abs(hy_average(w)) * (3.0f - dot(select(off, 1.0f, 0.0f), (float3)1.0f));
  cl.N = N;
  cl.fb = albedo;
  cl.ior = clamp(ior, 1.01f, 3.8f);
  cl.alpha = (type == HY_CL_BSSRDF_SKIN) ? 1.0f : alpha;
  cl.energy_scale = clamp(anisotropy, -0.99f, (type == HY_CL_BSSRDF_WALK) ? 0.99f : 0.9f);
  if (type == HY_CL_BSSRDF_BURLEY || type == HY_CL_BSSRDF_LEGACY) {
    radius *= 0.25f * HY_1_PI;
  }
  if (type == HY_CL_BSSRDF_SKIN) {
    const float inv_eta = 1.0f / cl.ior;
    const float F_dr = inv_eta * (-1.440f * inv_eta + 0.710f) + 0.668f + 0.0636f * cl.ior;
    const float A = (4.0f / 3.0f) * (1.0f + F_dr) / (1.0f - F_dr);
    radius *= sqrt(3.0f * (1.0f - float3(hy_dipole_alpha(albedo.x, A), hy_dipole_alpha(albedo.y, A), hy_dipole_alpha(albedo.z, A))));
  }
  cl.f0 = radius;
  return select(off, weight, 0.0f);
}
/* Principled metallic lobe. f0 = min(base color, 1), tint = min(specular tint, 1). */
void hy_setup_f82(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float rough, float3 f0, float3 tint, bool multi)
{
  if (hy_bsdf_alloc(cl, weight)) {
    cl.N = N;
    cl.alpha = rough * rough;
    cl.f0 = f0;
    cl.fb = all(tint == 1.0f) ? (float3)0.0f : hy_fresnel_f82tint_B(f0, tint);
    cl.sample_weight *= hy_average(hy_mix(f0, (float3)1.0f, hy_schlick_s_f82(rough, dot(c.I, N))));
    if (multi) {
      hy_ggx_preserve_energy(cl, c.I, rough, hy_mix(f0, (float3)1.0f, 1.0f / 21.0f) - cl.fb * (1.0f / 126.0f));
    }
  }
}
/* Principled dielectric lobe. s_albedo: ggx_gen_schlick_ior_s lookup for eta.
 * Returns the weight left for the layers below. */
float3 hy_setup_schlick(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float rough, float eta, float3 f0,
                        float s_albedo, bool multi)
{
  if (!hy_bsdf_alloc(cl, weight)) {
    return weight;
  }
  cl.N = N;
  cl.alpha = rough * rough;
  cl.ior = eta;
  cl.f0 = saturate(f0);
  const float3 albedo = hy_mix(cl.f0, (float3)1.0f, s_albedo);
  cl.sample_weight *= hy_average(albedo);
  if (multi) {
    const float F0 = hy_F0_from_ior(eta);
    const float s = saturate((hy_fresnel_dielectric_Fss(eta) - F0) / (1.0f - F0));
    hy_ggx_preserve_energy(cl, c.I, rough, hy_mix(cl.f0, (float3)1.0f, s));
  }
  return hy_layering_weight(cl.weight * albedo, weight);
}
/* IOR and F0 of the dielectric lobe after "Specular IOR Level". */
float hy_principled_f0(float ior, float level)
{
  const float f0 = hy_F0_from_ior(ior);
  return (level != 0.5f) ? f0 * 2.0f * level : f0;
}
float hy_principled_eta(float ior, float level)
{
  if (level == 0.5f) {
    return ior;
  }
  const float eta = hy_ior_from_F0(hy_principled_f0(ior, level));
  return (ior < 1.0f) ? 1.0f / eta : eta;
}
/* Metallic BSDF, physical conductor. */
void hy_setup_conductor(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float rough, float3 n, float3 k, bool multi)
{
  if (hy_bsdf_alloc(cl, weight)) {
    cl.N = N;
    cl.alpha = rough * rough;
    cl.f0 = n;
    cl.fb = k;
    cl.sample_weight *= hy_average(hy_fresnel_conductor(dot(c.I, N), n, k));
    if (multi) {
      /* Fss from the F82 model fitted to the values at 0 and 82 degrees. */
      const float3 F0 = hy_fresnel_conductor(1.0f, n, k);
      const float f = 6.0f / 7.0f;
      const float f5 = (f * f) * (f * f) * f;
      const float3 B = (7.0f / (f5 * f)) * (hy_mix(F0, (float3)1.0f, f5) - hy_fresnel_conductor(1.0f / 7.0f, n, k));
      hy_ggx_preserve_energy(cl, c.I, rough, saturate(hy_mix(F0, (float3)1.0f, 1.0f / 21.0f) - B * (1.0f / 126.0f)));
    }
  }
}
/* Glossy BSDF. color: already multiplied into the weight, only used for the energy term. */
void hy_setup_glossy(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float rough, float3 color, bool multi)
{
  if (hy_bsdf_alloc(cl, weight)) {
    cl.N = N;
    cl.alpha = rough * rough;
    if (multi) {
      hy_ggx_preserve_energy(cl, c.I, rough, max(color, 0.0f));
    }
  }
}

#ifdef HY_GLASS
/* ---- Glass (closure/bsdf_microfacet.h) -------------------------------------------------------------------- */

bool hy_refractive_caustics(ShadeCtx c)
{
#if HY_CAUSTICS_REFRACTIVE
  return true;
#else
  return (c.vis & HY_VIS_DIFFUSE) == 0u;
#endif
}
/* Albedo of a white glass and its average, from slices of the tables ggx_glass_E and ggx_glass_inv_E at one IOR. */
#define HY_GLASS_SLICE(NAME, T, TA, TI, TIA) \
  HY_SCHLICK_SLICE(NAME##_f, T) \
  HY_SCHLICK_SLICE(NAME##_b, TI) \
  float2 NAME(float rough, float mu, bool inverse) \
  { \
    const float p = saturate(rough) * 15.0f; \
    const uint i = min((uint)p, 15u); \
    const uint n = min(i + 1u, 15u); \
    return inverse ? float2(NAME##_b(rough, mu), hy_mix(TIA[i], TIA[n], p - (float)i)) : \
                     float2(NAME##_f(rough, mu), hy_mix(TA[i], TA[n], p - (float)i)); \
  }
#ifdef HY_GLASS_DECL
HY_GLASS_DECL
#endif
/* Glass BSDF and the transmission of the Principled BSDF. f0: at normal incidence. tint_r, tint_t: colour of the reflected and
 * of the refracted light. s_albedo: ggx_gen_schlick_ior_s lookup for ior. E: albedo and average albedo when multi. */
void hy_setup_glass(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float rough, float ior, float3 f0, float3 tint_r,
                    float3 tint_t, float s_albedo, bool multi, float2 E)
{
  if (!hy_reflective_caustics(c)) {
    tint_r = 0.0f;
  }
  if (!hy_refractive_caustics(c)) {
    tint_t = 0.0f;
  }
  if (!(hy_reflective_caustics(c) || hy_refractive_caustics(c)) || !hy_bsdf_alloc(cl, weight)) {
    return;
  }
  cl.N = N;
  cl.alpha = rough * rough;
  cl.ior_front = ior;
  cl.ior = c.backfacing ? 1.0f / ior : ior;
  cl.f0 = saturate(f0);
  cl.tint = tint_r;
  cl.fb = tint_t;
  const float3 F = hy_mix(cl.f0, (float3)1.0f, s_albedo);
  cl.sample_weight *= hy_average(F * tint_r + (1.0f - F) * tint_t);
  if (multi) {
    float3 Fss = tint_t;
    if (all(tint_t == 0.0f)) {
      const float F0 = hy_F0_from_ior(cl.ior);
      const float s = saturate((hy_fresnel_dielectric_Fss(cl.ior) - F0) / (1.0f - F0));
      Fss = tint_r * hy_mix(cl.f0, (float3)1.0f, s);
    }
    hy_preserve_energy(cl, E.x, E.y, Fss);
  }
}
void hy_setup_refraction(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float rough, float ior)
{
  if (hy_refractive_caustics(c) && hy_bsdf_alloc(cl, weight)) {
    cl.N = N;
    cl.alpha = saturate(rough * rough);
    cl.ior_front = ior;
    cl.ior = c.backfacing ? 1.0f / ior : ior;
  }
}

/* A thin sheet of glass: light bounces between its two faces, bsdf_thin_glass_fresnel(). transmitted: which of the two sums. */
float3 hy_thin_fresnel(ShadeCtx c, float3 N, float ior, float3 spec_tint, float3 tint, bool transmitted)
{
  const float cos_i = dot(N, c.I);
  const float F0 = hy_F0_from_ior(ior);
  const float s = saturate((hy_fresnel_dielectric(cos_i, ior) - F0) / (1.0f - F0));
  const float3 F = hy_mix(F0 * spec_tint, (float3)1.0f, s);
  const float3 r = hy_reflective_caustics(c) ? F : (float3)0.0f;
  const float3 t = hy_refractive_caustics(c) ? 1.0f - F : (float3)0.0f;
  const float t2 = ior * ior - (1.0f - cos_i * cos_i);
  const float3 a = (t2 > 0.0f) ? pow(max(tint, 0.0f), ior / sqrt(t2)) : (float3)0.0f;
  const float3 T = hy_safe_divide_color(a * t * t, 1.0f - (r * a) * (r * a));
  return transmitted ? T : r + T * r * a;
}
/* bsdf_thin_glass_transmission_roughness(), alpha in and out */
float hy_thin_alpha(float alpha, float ior)
{
  return saturate(alpha * sqrt(max(3.4f * (ior - 1.0f) * hy_sqr(ior - 0.5f) / (ior * ior * ior), 0.0f)));
}
/* A smooth sheet does not bend light: for all but camera rays it is transparent instead of a closure. */
bool hy_thin_clear(ShadeCtx c, float alpha) { return (c.vis & HY_VIS_CAMERA) == 0u && hy_ggx_is_specular(alpha * alpha); }
float3 hy_thin_transparency(ShadeCtx c, float3 weight, float3 N, float rough, float ior, float3 spec_tint, float3 tint)
{
  return hy_thin_clear(c, hy_thin_alpha(rough * rough, ior)) ? weight * hy_thin_fresnel(c, N, ior, spec_tint, tint, true) : (float3)0.0f;
}
void hy_setup_thin(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float rough, float ior, float3 spec_tint, float3 tint)
{
  const float alpha = hy_thin_alpha(rough * rough, ior);
  if (!hy_thin_clear(c, alpha) && hy_bsdf_alloc(cl, weight * hy_thin_fresnel(c, N, ior, spec_tint, tint, true))) {
    cl.N = -N;
    cl.alpha = alpha;
    const float r = sqrt(alpha);
    hy_preserve_energy(cl, hy_ggx_E(r, dot(c.I, N)), hy_ggx_Eavg(r), (float3)1.0f);
  }
}

/* microfacet_fresnel() of the lobes above. cos_t: negative cosine of the refracted ray. */
void hy_glass_fresnel(uint type, Closure cl, float cos_i, out float cos_t, out float3 R, out float3 T)
{
  type = hy_cl_base(type);
  cos_t = 0.0f;
  if (type == HY_CL_GGX_THIN) {
    R = 1.0f;
    T = 0.0f;
    return;
  }
  const float t2 = cl.ior * cl.ior - (1.0f - cos_i * cos_i);
  if (t2 > 0.0f) {
    cos_t = -sqrt(t2) / cl.ior;
  }
  const float F = hy_fresnel_dielectric(cos_i, cl.ior);
  if (type == HY_CL_GGX_REFRACT) {
    R = 0.0f;
    T = (F == 1.0f) ? 0.0f : 1.0f;
    return;
  }
  const float F0 = hy_F0_from_ior(cl.ior);
  const float s = (F0 < 1.0f) ? saturate((F - F0) / (1.0f - F0)) : 0.0f;
  const float3 f = hy_mix(cl.f0, (float3)1.0f, s);
  R = f * cl.tint;
  T = (1.0f - f) * cl.fb;
}
/* Cycles also evaluates pairs of directions that no facet refracts into each other. Only its light sampling ever finds them. */
static bool hy_no_facet;          /* set by hy_glass_eval() */
static float3 hy_lone;            /* set by bsdf_eval(): the part of f_cos that hy_glass_sample() cannot produce */
float3 hy_glass_eval(uint type, Closure cl, ShadeCtx c, float3 wo, out float pdf)
{
  hy_no_facet = false;
  pdf = 0.0f;
  const bool thin = hy_cl_base(type) == HY_CL_GGX_THIN;
  const float3 I = thin ? c.I - 2.0f * dot(c.I, cl.N) * cl.N : c.I;     /* mirrored to the far side of the sheet */
  const float cos_NI = dot(cl.N, I), cos_NO = dot(cl.N, wo);
  const bool refr = cos_NO < 0.0f;
  if (cos_NI <= 0.0f || hy_ggx_is_specular(cl.alpha * cl.alpha) || (thin && refr) || (hy_cl_base(type) == HY_CL_GGX_REFRACT && !refr)) {
    return (float3)0.0f;
  }
  float3 H = refr ? -(cl.ior * wo + I) : I + wo;
  const float len = length(H), inv_len = (len != 0.0f) ? 1.0f / len : 0.0f;
  H *= inv_len;
  const float cos_HI = dot(H, I);
  hy_no_facet = refr && (cos_HI * dot(H, wo) >= 0.0f || cos_HI * dot(H, cl.N) <= 0.0f);     /* H points inwards when ior < 1 */
  float cos_t;
  float3 R, T;
  hy_glass_fresnel(type, cl, cos_HI, cos_t, R, T);
  const float sum = hy_average(R + T);
  if (!(sum > 0.0f)) {
    return (float3)0.0f;
  }
  float D, lambdaI, lambdaO;
  hy_microfacet_terms(type, cl, H, I, wo, dot(cl.N, H), cos_NI, cos_NO, D, lambdaI, lambdaO);
  const float common = D / cos_NI * (refr ? hy_sqr(cl.ior * inv_len) * abs(cos_HI * dot(H, wo)) : 0.25f);
  const float pr = hy_average(R) / sum;
  pdf = common * (refr ? 1.0f - pr : pr) / (1.0f + lambdaI);
  return (refr ? T : R) * (common * cl.energy_scale / (1.0f + lambdaO + lambdaI));
}
/* u.z chooses between reflection and refraction. */
bool hy_glass_sample(uint type, Closure cl, ShadeCtx c, float3 u, out float3 wo, out float3 f, out float pdf, out uint label)
{
  const bool thin = hy_cl_base(type) == HY_CL_GGX_THIN;
  bool singular = hy_ggx_is_specular(cl.alpha * cl.alpha);
  wo = -c.I;
  f = 1e6f * cl.energy_scale;
  pdf = 1e6f;
  label = HY_LABEL_TRANSMIT | HY_LABEL_SINGULAR;
  if (thin && singular) {
    return true;
  }
  const float3 I = thin ? c.I - 2.0f * dot(c.I, cl.N) * cl.N : c.I;
  const float cos_NI = dot(cl.N, I);
  if (cos_NI <= 0.0f) {
    return false;
  }
  float3 H = cl.N, local_H = float3(0.0f, 0.0f, 1.0f);
  if (!singular) {
    float3 X, Y;
    hy_make_orthonormals(cl.N, X, Y);
    const float3 local_I = float3(dot(X, I), dot(Y, I), cos_NI);
    local_H = hy_cl_is_beckmann(type) ? hy_beckmann_sample_vndf(local_I, (float2)cl.alpha, u.xy) : hy_ggx_sample_vndf(local_I, (float2)cl.alpha, u.xy);
    H = local_H.x * X + local_H.y * Y + local_H.z * cl.N;
  }
  const float cos_HI = dot(H, I);
  float cos_HO;
  float3 R, T;
  hy_glass_fresnel(type, cl, cos_HI, cos_HO, R, T);
  const float sum = hy_average(R + T);
  if (!(sum > 0.0f)) {
    return false;
  }
  const float pr = hy_average(R) / sum, inv_ior = 1.0f / cl.ior;
  const bool refr = u.z >= pr;
  wo = refr ? (inv_ior * cos_HI + cos_HO) * H - inv_ior * I : 2.0f * cos_HI * H - I;
  const float cos_NO = dot(cl.N, wo), cos_NgO = thin ? -dot(HY_SAMPLE_NG(c, cl.N), wo) : dot(HY_SAMPLE_NG(c, cl.N), wo);
  if ((cos_NgO < 0.0f) != refr || (cos_NO < 0.0f) != refr) {
    return false;
  }
  singular = singular || (refr && abs(cl.ior - 1.0f) < 1e-4f);
  f = refr ? T : R;
  pdf = refr ? 1.0f - pr : pr;
  if (singular) {
    f *= 1e6f;
    pdf *= 1e6f;
  }
  else {
    float D, lambdaI, lambdaO;
    hy_microfacet_terms(type, cl, H, I, wo, local_H.z, cos_NI, cos_NO, D, lambdaI, lambdaO);
    const float common = D / cos_NI * (refr ? abs(cos_HI * cos_HO) / hy_sqr(cos_HO + cos_HI * inv_ior) : 0.25f);
    pdf *= common / (1.0f + lambdaI);
    f *= common / (1.0f + lambdaI + lambdaO);
  }
  f *= cl.energy_scale;
  label = (refr || thin ? HY_LABEL_TRANSMIT : HY_LABEL_REFLECT) | (singular ? HY_LABEL_SINGULAR : HY_LABEL_GLOSSY);
  return true;
}
#endif

/* ---- Layers of the Principled BSDF (svm/closure.h principled_bsdf_emission) ------------------------------- */

/* Coat: a GGX dielectric over the base. s_albedo: ggx_gen_schlick_ior_s lookup for eta. Returns the weight below it. */
float3 hy_setup_coat(inout Closure cl, ShadeCtx c, float coat, float3 weight, float3 N, float rough, float eta, float s_albedo)
{
  /* eta = 1 reflects nothing. */
  if (!(eta > 1.0f) || !hy_bsdf_alloc(cl, coat * weight)) {
    return weight;
  }
  cl.N = N;
  cl.alpha = rough * rough;
  cl.ior = eta;
  cl.f0 = (float3)hy_F0_from_ior(eta);
  const float3 albedo = hy_mix(cl.f0, (float3)1.0f, s_albedo);
  cl.sample_weight *= hy_average(albedo);
  hy_ggx_preserve_energy(cl, c.I, rough, (float3)hy_fresnel_dielectric_Fss(eta));
  return hy_layering_weight(cl.weight * albedo, weight);
}
/* The weight below the coat: what it reflects and what its tint absorbs are gone. Also attenuates emission. */
float3 hy_under_coat(ShadeCtx c, float3 weight, float coat, float rough, float eta, float s_albedo, float3 tint, float3 N)
{
  if (!(coat > HY_CLOSURE_WEIGHT_CUTOFF)) {
    return weight;
  }
  if (hy_reflective_caustics(c)) {
    Closure cl;
    hy_closure_init(cl);
    weight = hy_setup_coat(cl, c, coat, weight, N, rough, eta, s_albedo);
  }
  if (any(tint != 1.0f)) {
    const float cosNI = dot(c.I, N);
    const float cosNT = sqrt(1.0f - hy_sqr(1.0f / eta) * (1.0f - hy_sqr(cosNI)));
    weight *= hy_mix((float3)1.0f, pow(tint, 1.0f / cosNT), coat);
  }
  return weight;
}

#ifdef HY_SHEEN
/* ---- closure/bsdf_sheen.h -------------------------------------------------------------- */

float hy_sheen_ltc(uint table, float rough, float mu)
{
  const float2 p = saturate(float2(mu, rough)) * 31.0f;
  const uint2 i = min((uint2)p, 31u);
  const uint2 n = min(i + 1u, 31u);
  const float2 t = p - (float2)i;
  const uint o = table * 1024u;
  const float a = hy_mix(hy_sheen_ltc_table[o + i.y * 32u + i.x], hy_sheen_ltc_table[o + i.y * 32u + n.x], t.x);
  const float b = hy_mix(hy_sheen_ltc_table[o + n.y * 32u + i.x], hy_sheen_ltc_table[o + n.y * 32u + n.x], t.x);
  return hy_mix(a, b, t.y);
}
/* cl.fb.xy: the transform. */
void hy_setup_sheen(inout Closure cl, ShadeCtx c, float3 weight, float3 N, float roughness)
{
  if (!hy_bsdf_alloc(cl, weight)) {
    return;
  }
  cl.N = N;
  const float rough = clamp(roughness, 1e-3f, 1.0f);
  const float mu = dot(N, c.I);
  const float a = hy_sheen_ltc(0u, rough, mu);
  const float albedo = hy_sheen_ltc(2u, rough, mu);
  if (abs(a) < 1e-5f || albedo < 1e-5f) {
    cl.weight = 0.0f;
    cl.sample_weight = 0.0f;
    return;
  }
  cl.weight *= albedo;
  cl.sample_weight *= albedo;
  cl.fb = float3(a, hy_sheen_ltc(1u, rough, mu), 0.0f);
}
/* The weight below the Principled sheen. */
float3 hy_under_sheen(ShadeCtx c, float3 weight, float sheen, float3 tint, float rough, float3 N)
{
  if (!(sheen > HY_CLOSURE_WEIGHT_CUTOFF)) {
    return weight;
  }
  Closure cl;
  hy_closure_init(cl);
  hy_setup_sheen(cl, c, sheen * tint * weight, N, rough);
  return (cl.sample_weight > 0.0f) ? hy_layering_weight(cl.weight, weight) : weight;
}
/* make_orthonormals_safe_tangent(N, wi) */
void hy_sheen_frame(float3 N, float3 I, out float3 T, out float3 B)
{
  B = cross(N, I);
  const float len = length(B);
  if (len > 0.0f) {
    B /= len;
    T = cross(B, N);
  }
  else {
    hy_make_orthonormals(N, T, B);
  }
}
float hy_sheen_value(Closure cl, float3 local_O)
{
  const float a = cl.fb.x, b = cl.fb.y;
  const float len_sq = hy_sqr(a * local_O.x + b * local_O.z) + hy_sqr(a * local_O.y) + hy_sqr(local_O.z);
  return HY_1_PI * max(local_O.z, 0.0f) * hy_sqr(a / len_sq);
}
float hy_sheen_eval(Closure cl, float3 I, float3 wo)
{
  float3 T, B;
  hy_sheen_frame(cl.N, I, T, B);
  return hy_sheen_value(cl, float3(dot(wo, T), dot(wo, B), dot(wo, cl.N)));
}
float3 hy_sheen_sample(Closure cl, float3 I, float2 u, out float pdf)
{
  float3 T, B;
  hy_sheen_frame(cl.N, I, T, B);
  const float2 d = hy_sample_uniform_disk(u);
  const float z = sqrt(max(1.0f - dot(d, d), 0.0f));
  const float3 l = normalize(float3(d.x - z * cl.fb.y, d.y, z * cl.fb.x));
  pdf = hy_sheen_value(cl, l);
  return l.x * T + l.y * B + l.z * cl.N;
}
#endif

#ifdef HY_ANISOTROPIC
/* ---- Anisotropy (svm/closure.h, geom/primitive.h primitive_tangent) ------------------------- */

/* The unlinked Tangent input: around the Z axis of the generated coordinates. */
float3 hy_default_tangent(ShadeCtx c, float3 generated)
{
#if HY_HAIR
  if (c.kind != 0u) {
    return hy_safe_normalize(c.dPdu);
  }
#endif
  const float3 t = float3(0.5f - generated.y, generated.x - 0.5f, 0.0f);
  const float3 T = hy_safe_normalize_fallback(hy_transform_dir_transposed(c.w2o, t), t);
  return cross(c.N, hy_safe_normalize_fallback(cross(T, c.N), float3(0.0f, 0.0f, 0.0f)));
}
/* alpha of the Principled and Metallic parameterisation, then of the Glossy one. */
float2 hy_aniso_alpha(float rough, float anisotropy)
{
  const float aspect = sqrt(1.0f - saturate(anisotropy) * 0.9f);
  return saturate(float2(rough * rough / aspect, rough * rough * aspect));
}
float2 hy_glossy_alpha(float rough, float anisotropy)
{
  const float r = rough * rough;
  const float a = clamp(anisotropy, -0.99f, 0.99f);
  if (abs(a) <= 1e-4f) {
    return float2(r, r);
  }
  return saturate((a < 0.0f) ? float2(r / (1.0f + a), r * (1.0f + a)) : float2(r * (1.0f - a), r / (1.0f - a)));
}
/* The setup functions take one roughness: the one with the same alpha.x * alpha.y. */
float hy_mean_rough(float2 alpha) { return sqrt(sqrt(alpha.x * alpha.y)); }
void hy_set_aniso(inout Closure cl, float2 alpha, float3 T, float3 axis, float rotation)
{
  cl.alpha = alpha.x;
  cl.alpha_y = alpha.y;
  cl.T = (rotation != 0.0f) ? hy_rotate_around_axis(T, axis, rotation * HY_2PI) : T;
}
#endif

#ifdef HY_HAIR_BSDF
#include "hair.hlsli"
#endif

/* ---- closure/bsdf.h: evaluation -------------------------------------------------------------------- */

/* bump_shadowing_term() */
float hy_bump_shadowing(uint type, ShadeCtx c, float3 N, float3 wo, bool is_eval)
{
  if (all(N == c.N)) {
    return 1.0f;
  }
#if HY_HAIR
  if (hy_on_curve(c)) {
    return 1.0f;
  }
#endif
  const float cosNsI = dot(c.N, wo);
  const float cosNsN = dot(c.N, N);
  const bool is_diffuse = hy_cl_is_diffuse(type);
  if (cosNsI * cosNsN * dot(N, wo) < 0.0f && (is_eval || is_diffuse)) {
    return 0.0f;
  }
#if HY_BUMP_MAP_CORRECTION
  if (is_diffuse) {
    const float cos_i = abs(cosNsI);
    const float cos_d = abs(cosNsN);
    if (cos_d >= 1.0f || cos_i >= 1.0f) {
      return 1.0f;
    }
    if (cos_i < 1e-6f) {
      return 0.0f;
    }
    const float alpha2 = saturate(0.125f * (1.0f / hy_sqr(cos_d) - 1.0f));
    return 1.0f / (1.0f + hy_ggx_lambda(alpha2, cos_i));
  }
#endif
  return 1.0f;
}
/* One closure without its weight. */
float3 hy_closure_eval(uint type, Closure cl, ShadeCtx c, float3 wo, out float pdf)
{
  pdf = 0.0f;
  float3 f = 0.0f;
  if (hy_cl_is_bssrdf(type)) {
    return f;
  }
  const float bump = hy_bump_shadowing(type, c, cl.N, wo, true);
  if (bump == 0.0f) {
    return f;
  }
#ifdef HY_HAIR_BSDF
  if (hy_cl_is_hair(type)) {
    f = hy_hair_eval(type, cl, c, wo, pdf);
    return f * bump;
  }
#endif
  if (type == HY_CL_DIFFUSE) {
    pdf = max(dot(cl.N, wo), 0.0f) * HY_1_PI;
    f = (float3)pdf;
  }
  else if (type == HY_CL_TRANSLUCENT) {
    pdf = max(-dot(cl.N, wo), 0.0f) * HY_1_PI;
    f = (float3)pdf;
  }
#ifdef HY_SHEEN
  else if (type == HY_CL_SHEEN) {
    pdf = hy_sheen_eval(cl, c.I, wo);
    f = (float3)pdf;
  }
#endif
  else if (type == HY_CL_OREN_NAYAR) {
    const float cosNO = dot(cl.N, wo);
    if (cosNO > 0.0f) {
      pdf = cosNO * HY_1_PI;
      f = hy_oren_nayar_intensity(cl, c.I, wo);
    }
  }
  else if (type == HY_CL_ROUGH_TRANSLUCENT) {
    const float cosNO = dot(cl.N, wo);
    if (cosNO > 0.0f) {
      pdf = cosNO * HY_1_PI;
      f = hy_oren_nayar_intensity(cl, reflect(c.I, cl.N), wo);
    }
  }
#ifdef HY_GLASS
  else if (hy_cl_transmits(type)) {
    f = hy_glass_eval(type, cl, c, wo, pdf);
  }
#endif
  else if (hy_cl_is_ggx(type)) {
    const float cos_NI = dot(cl.N, c.I);
    const float cos_NO = dot(cl.N, wo);
    if (cos_NI > 0.0f && cos_NO >= 0.0f && !hy_ggx_is_specular(hy_cl_alpha2(cl))) {
      float3 H = c.I + wo;
      const float len = length(H);
      H = (len != 0.0f) ? H / len : (float3)0.0f;
      const float3 F = hy_microfacet_fresnel(type, cl, dot(H, c.I));
      if (any(F != 0.0f)) {
        float D, lambdaI, lambdaO;
        hy_microfacet_terms(type, cl, H, c.I, wo, dot(cl.N, H), cos_NI, cos_NO, D, lambdaI, lambdaO);
        const float common = D / cos_NI * 0.25f;
        pdf = common / (1.0f + lambdaI);
        f = F * (common * cl.energy_scale / (1.0f + lambdaO + lambdaI));
      }
    }
  }
  return f * bump;
}
#if HY_SSS
/* subsurface_entry_bounce() */
bool hy_sss_entry(uint type, Closure cl, float3 I, float2 u, out float3 wo)
{
  float pdf;
  wo = -cl.N;
  if (type == HY_CL_BSSRDF_SKIN) {
    if (u.x < 0.5f) {
      wo = hy_sample_cos_hemisphere(-cl.N, float2(u.x * 2.0f, u.y), pdf);
      return true;
    }
    u.x = 2.0f * (u.x - 0.5f);
  }
  const float cos_NI = dot(cl.N, I);
  if (cos_NI <= 0.0f) {
    return false;
  }
  float3 X, Y;
  hy_make_orthonormals(cl.N, X, Y);
  const float neta = 1.0f / cl.ior;
  const float3 local_H = hy_ggx_sample_vndf(float3(dot(X, I), dot(Y, I), cos_NI), (float2)cl.alpha, u);
  const float3 H = X * local_H.x + Y * local_H.y + cl.N * local_H.z;
  const float cos_HI = dot(H, I);
  const float dnp = max(sqrt(max(1.0f - neta * neta * (1.0f - cos_HI * cos_HI), 0.0f)), 1e-7f);
  wo = -(neta * I) + (neta * cos_HI - dnp) * H;
  return true;
}
/* subsurface_shader_data_setup(): the material of the exit point only gives its normal. */
void hy_sss_exit(inout Surface s, ShadeCtx c)
{
  float3 N = c.N;
#ifdef HY_SSS_BUMP /* the closures hold a normal that is made to fit the view, Cycles only looks at it with bump */
  float3 sum = 0.0f;
  [unroll] for (uint i = 0; i < HY_SLOTS; i++) {
    if (hy_cl_is_bssrdf(hy_cl_types[i])) {
      sum += s.cl[i].N * abs(hy_average(s.cl[i].weight));
    }
  }
  if (any(sum != 0.0f)) {
    N = normalize(sum);
  }
#endif
  hy_surface_init(s);
  hy_setup_diffuse(s.cl[HY_SLOTS - 1], (float3)1.0f, N);
}
static Closure hy_sss;
static uint hy_sss_type;
#endif
float hy_closure_rough_sq(uint type, Closure cl) { return hy_cl_is_ggx(type) ? hy_cl_alpha2(cl) : 1.0f; }

/* surface_shader_bsdf_eval(): sum of all lobes times cos, one-sample MIS pdf. */
void bsdf_eval(Surface s, ShadeCtx c, float3 wi, out float3 f_cos, out float pdf, out float avg_rough_sq)
{
  f_cos = 0.0f;
  float sum_pdf = 0.0f, sum_rough = 0.0f;
  float sum_weight = s.transparency_sample_weight;
#ifdef HY_GLASS
  hy_lone = 0.0f;
#endif
#if HY_SLOTS > 0
  [unroll] for (uint i = 0; i < HY_SLOTS; i++) {
    const uint type = hy_cl_types[i];
    const float sw = s.cl[i].sample_weight;
    if (sw > 0.0f) {
      float p;
      const float3 f = hy_closure_eval(type, s.cl[i], c, wi, p);
      if (p != 0.0f) {
        f_cos += f * s.cl[i].weight;
#ifdef HY_GLASS
        if (hy_cl_transmits(type) && hy_no_facet) {
          hy_lone += f * s.cl[i].weight;
        }
#endif
        sum_pdf += p * sw;
        sum_rough += p * sw * hy_closure_rough_sq(type, s.cl[i]);
      }
      sum_weight += sw;
    }
  }
#endif
  avg_rough_sq = (sum_pdf > 0.0f) ? sum_rough / sum_pdf : 0.0f;
  pdf = (sum_weight > 0.0f) ? sum_pdf / sum_weight : 0.0f;
}

/* surface_shader_bsdf_sample_closure() with surface_shader_bsdf_bssrdf_pick().
 * u.xy: direction, u.z: closure pick. */
#if HY_ALPHA
static float hy_sampled_rough;   /* bsdf_get_specular_roughness_squared() of the closure that was sampled */
#endif
bool bsdf_sample(Surface s, ShadeCtx c, float3 u, out float3 wi, out float3 f_cos, out float pdf, out uint label,
                 out float avg_rough_sq)
{
  wi = -c.I;
  f_cos = 0.0f;
  pdf = 0.0f;
  label = HY_LABEL_NONE;
  avg_rough_sq = 0.0f;

  float sum = s.transparency_sample_weight;
#if HY_SLOTS > 0
  uint i;
  [unroll] for (i = 0; i < HY_SLOTS; i++) {
    sum += s.cl[i].sample_weight;
  }
#endif
  if (!(sum > 0.0f)) {
    return false;
  }

  /* Pick. The transparent closure comes last (its position does not change the estimator). */
  const float r = u.z * sum;
  int sampled = -1;
  float sampled_weight = s.transparency_sample_weight;
  float p = 0.0f;
  float3 f = 0.0f;
  float sampled_rough = 0.0f;
#if HY_SLOTS > 0
  Closure cl;
  hy_closure_init(cl);
  uint type = HY_CL_NONE;
  float partial = 0.0f;
#if defined(HY_GLASS) || defined(HY_HAIR_BSDF)
  float u_lobe = 0.0f;   /* what is left of u.z inside the chosen closure */
#endif
  [unroll] for (i = 0; i < HY_SLOTS; i++) {
    const float next = partial + s.cl[i].sample_weight;
    /* The last test covers r == sum by rounding. */
    if (sampled < 0 && s.cl[i].sample_weight > 0.0f && (r < next || (s.transparency_sample_weight == 0.0f && next >= sum))) {
      sampled = (int)i;
      type = hy_cl_types[i];
      cl = s.cl[i];
#if defined(HY_GLASS) || defined(HY_HAIR_BSDF)
      u_lobe = saturate((r - partial) / s.cl[i].sample_weight);
#endif
    }
    partial = next;
  }
  if (sampled >= 0) {
    sampled_weight = cl.sample_weight;
    float bump = 1.0f;
#if HY_SSS
    if (hy_cl_is_bssrdf(type)) {
      hy_sss = cl;
      hy_sss_type = type;
      f_cos = cl.weight * (sum / sampled_weight);
      pdf = 1.0f;
      label = HY_LABEL_SUBSURFACE;
      return true;
    }
#endif
#ifdef HY_HAIR_BSDF
    if (hy_cl_is_hair(type)) {
      if (!hy_hair_sample(type, cl, c, float3(u.xy, u_lobe), wi, f, p, label, sampled_rough)) {
        return false;
      }
    }
    else
#endif
#ifdef HY_GLASS
    if (hy_cl_transmits(type)) {
      if (!hy_glass_sample(type, cl, c, float3(u.xy, u_lobe), wi, f, p, label)) {
        return false;
      }
      sampled_rough = cl.alpha * cl.alpha;
    }
    else
#endif
    if (hy_cl_is_ggx(type)) {
      const float cos_NI = dot(cl.N, c.I);
      if (cos_NI <= 0.0f) {
        return false;
      }
      const bool singular = hy_ggx_is_specular(hy_cl_alpha2(cl));
      float3 H = cl.N;
      float3 local_H = float3(0.0f, 0.0f, 1.0f);
      if (!singular) {
        float3 X, Y;
        hy_microfacet_frame(cl, X, Y);
        const float3 local_I = float3(dot(X, c.I), dot(Y, c.I), cos_NI);
        local_H = hy_cl_is_beckmann(type) ? hy_beckmann_sample_vndf(local_I, hy_cl_alpha(cl), u.xy) : hy_ggx_sample_vndf(local_I, hy_cl_alpha(cl), u.xy);
        H = local_H.x * X + local_H.y * Y + local_H.z * cl.N;
      }
      const float cos_HI = dot(H, c.I);
      const float3 F = hy_microfacet_fresnel(type, cl, cos_HI);
      wi = 2.0f * cos_HI * H - c.I;
      const float cos_NO = dot(cl.N, wi);
      if (all(F == 0.0f) || dot(HY_SAMPLE_NG(c, cl.N), wi) < 0.0f || cos_NO < 0.0f) {
        return false;
      }
      if (singular) {
        p = 1e6f;
        f = F * (1e6f * cl.energy_scale);
        label = HY_LABEL_REFLECT | HY_LABEL_SINGULAR;
      }
      else {
        float D, lambdaI, lambdaO;
        hy_microfacet_terms(type, cl, H, c.I, wi, local_H.z, cos_NI, cos_NO, D, lambdaI, lambdaO);
        const float common = D / cos_NI * 0.25f;
        p = common / (1.0f + lambdaI);
        f = F * (common * cl.energy_scale / (1.0f + lambdaI + lambdaO));
        label = HY_LABEL_REFLECT | HY_LABEL_GLOSSY;
      }
      bump = hy_bump_shadowing(HY_CL_GGX, c, cl.N, wi, false);
      sampled_rough = hy_cl_alpha2(cl);
    }
#ifdef HY_SHEEN
    else if (type == HY_CL_SHEEN) {
      wi = hy_sheen_sample(cl, c.I, u.xy, p);
      if (!(dot(HY_SAMPLE_NG(c, cl.N), wi) > 0.0f)) {
        return false;
      }
      f = (float3)p;
      label = HY_LABEL_DIFFUSE | HY_LABEL_REFLECT;
      bump = hy_bump_shadowing(HY_CL_DIFFUSE, c, cl.N, wi, false);
      sampled_rough = 1.0f;
    }
#endif
    else {
      const bool rough_through = (type == HY_CL_ROUGH_TRANSLUCENT);
      const bool transmit = (type == HY_CL_TRANSLUCENT) || rough_through;
      wi = hy_sample_cos_hemisphere(type == HY_CL_TRANSLUCENT ? -cl.N : cl.N, u.xy, p);
      const float cos_NgO = dot(HY_SAMPLE_NG(c, cl.N), wi);
      if (transmit ? !(cos_NgO < 0.0f) : !(cos_NgO > 0.0f)) {
        return false;
      }
      f = (type == HY_CL_OREN_NAYAR) ? hy_oren_nayar_intensity(cl, c.I, wi) : rough_through ? hy_oren_nayar_intensity(cl, reflect(c.I, cl.N), wi) : (float3)p;
      label = HY_LABEL_DIFFUSE | (transmit ? HY_LABEL_TRANSMIT : HY_LABEL_REFLECT);
      if (!transmit) {
        bump = hy_bump_shadowing(HY_CL_DIFFUSE, c, cl.N, wi, false);
      }
      sampled_rough = 1.0f;
    }
    f *= bump * cl.weight;
  }
  else
#endif
  {
    p = 1e6f;
    f = 1e6f * s.transparency;
    label = HY_LABEL_TRANSMIT | HY_LABEL_TRANSPARENT;
  }
  if (p == 0.0f) {
    return false;
  }

#if HY_ALPHA
  hy_sampled_rough = sampled_rough;
#endif

  /* _surface_shader_bsdf_eval_mis(): the other closures. */
  float sum_pdf = p * sampled_weight;
  float sum_rough = sum_pdf * sampled_rough;
#if HY_SLOTS > 0
  [unroll] for (i = 0; i < HY_SLOTS; i++) {
    const float sw = s.cl[i].sample_weight;
    if ((int)i != sampled && sw > 0.0f) {
      const uint t = hy_cl_types[i];
      float q;
      const float3 e = hy_closure_eval(t, s.cl[i], c, wi, q);
      if (q != 0.0f) {
        f += e * s.cl[i].weight;
        sum_pdf += q * sw;
        sum_rough += q * sw * hy_closure_rough_sq(t, s.cl[i]);
      }
    }
  }
#endif
  f_cos = f;
  pdf = sum_pdf / sum;
  avg_rough_sq = (sum_pdf > 0.0f) ? sum_rough / sum_pdf : 0.0f;
  return true;
}

/* ---- End of material_eval() ------------------------------------------------------------------------------ */

/* bsdf_albedo() without the weight */
float3 hy_closure_albedo(uint type, Closure cl, ShadeCtx c)
{
#ifdef HY_HAIR_BSDF
  if (hy_cl_is_hair(type)) {
    return hy_hair_albedo(type, cl, c);
  }
#endif
#ifdef HY_GLASS
#ifdef HY_SCHLICK_ALBEDO
  if (hy_cl_base(type) == HY_CL_GGX_GLASS) {
    const float3 F = hy_mix(cl.f0, (float3)1.0f, HY_SCHLICK_ALBEDO(hy_cl_rough(cl), dot(c.I, cl.N), cl.ior_front));
    return F * cl.tint + (1.0f - F) * cl.fb;
  }
#endif
  if (hy_cl_base(type) == HY_CL_GGX_REFRACT) {
    return (float3)(hy_fresnel_dielectric(dot(c.I, cl.N), cl.ior) == 1.0f ? 0.0f : 1.0f);
  }
#endif
#ifdef HY_SCHLICK_ALBEDO
  if (type == HY_CL_GGX) {
    return hy_mix(cl.f0, (float3)1.0f, HY_SCHLICK_ALBEDO(hy_cl_rough(cl), dot(c.I, cl.N), cl.ior));
  }
#endif
  if (hy_cl_base(type) == HY_CL_GGX_CONDUCTOR) {
    return hy_fresnel_conductor(dot(c.I, cl.N), cl.f0, cl.fb);
  }
  if (hy_cl_base(type) == HY_CL_GGX_F82) {
    return hy_mix(cl.f0, (float3)1.0f, hy_schlick_s_f82(hy_cl_rough(cl), dot(c.I, cl.N)));
  }
  return (float3)1.0f;
}
/* surface_shader_prepare_closures() (filter glossy) and film_write_denoising_features_surface(). */
void hy_surface_finish(inout Surface s, ShadeCtx c)
{
#if HY_SLOTS > 0
  uint i;
  if (HY_FILTER_GLOSSY > 0.0f) {
    const float blur_pdf = HY_FILTER_GLOSSY * c.min_ray_pdf;
    if (blur_pdf < 1.0f) {
      const float blur_roughness = sqrt(1.0f - blur_pdf) * 0.5f;
      [unroll] for (i = 0; i < HY_SLOTS; i++) {
        if (hy_cl_is_ggx(hy_cl_types[i])) {
          s.cl[i].alpha = max(blur_roughness, s.cl[i].alpha);
#ifdef HY_ANISOTROPIC
          if (s.cl[i].alpha_y > 0.0f) {
            s.cl[i].alpha_y = max(blur_roughness, s.cl[i].alpha_y);
          }
#endif
        }
#ifdef HY_HAIR_BSDF
        if (hy_cl_is_hair(hy_cl_types[i])) {
          hy_hair_blur(hy_cl_types[i], s.cl[i], blur_roughness);
        }
#endif
      }
    }
  }
  if (c.path_flags & HY_PATH_WANT_FEATURES) {
    float sum_weight = 0.0f, sum_nonspecular = 0.0f, rough_sum = 0.0f;
    [unroll] for (i = 0; i < HY_SLOTS; i++) {
      const uint type = hy_cl_types[i];
      if (s.cl[i].sample_weight > 0.0f) {
        const float3 albedo = s.cl[i].weight * hy_closure_albedo(type, s.cl[i], c);
        const float w = hy_average(albedo);
#ifdef HY_HAIR_BSDF
        s.normal += (hy_cl_is_hair(type) ? hy_hair_feature_normal(type, s.cl[i], c) : s.cl[i].N) * w;
#else
        s.normal += s.cl[i].N * w;
#endif
        const float rough = !hy_cl_is_ggx(type) ? 1.0f : hy_cl_is_aniso(s.cl[i]) ? sqrt(hy_cl_alpha2(s.cl[i])) : s.cl[i].alpha;
        const float dw = hy_smoothstep(0.0f, 0.15f, rough);
        s.albedo += albedo * dw;
        s.specular_albedo += albedo * (1.0f - dw);
        rough_sum += sqrt(rough) * w;
        sum_weight += w;
        sum_nonspecular += w * dw;
      }
    }
    const float total = sum_weight + hy_average(s.transparency);
    if (sum_weight > 0.0f) {
      s.normal *= (total > 0.0f) ? 1.0f / total : 1.0f / sum_weight; /* normal * opaque fraction */
      s.feature_roughness = rough_sum / sum_weight;
      s.feature_weight = hy_smoothstep(0.0f, 0.5f, sum_nonspecular / sum_weight);
    }
    s.opaque_albedo_sum = sum_weight;
  }
#endif
}

#endif /* HAYATE_CLOSURES_HLSLI */
