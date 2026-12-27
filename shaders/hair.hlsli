/* SPDX-FileCopyrightText: 2018-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Hayate authors
 *
 * SPDX-License-Identifier: Apache-2.0
 *
 * Hair closures, ported from the Cycles 5.2 kernel (closure/bsdf_hair.h, bsdf_principled_hair_chiang.h,
 * bsdf_principled_hair_huang.h). Included by closures.hlsli with HY_HAIR_BSDF.
 *
 * The closures keep their parameters in the common fields of Closure; local frames are derived again from c.dPdu.
 *   reflection, transmission: N, f0 = tangent, alpha = roughness1, ior = roughness2, energy_scale = offset
 *   Chiang: N = Y, f0 = sigma, alpha = v, energy_scale = s, ior = eta, fb = (m0 roughness, tilt, h)
 *   Huang:  N = frame X, f0 = sigma, alpha = roughness, ior = eta, energy_scale = h, fb = (tilt, aspect ratio, pixel coverage),
 *           hair = (R, TT, TRT, offset into hy_huang_table) */
#ifndef HAYATE_HAIR_HLSLI
#define HAYATE_HAIR_HLSLI

#if !HY_HAIR
#  error "Hair closures need HY_HAIR (the curve fields of ShadeCtx)"
#endif
#ifndef HY_RGB_TO_Y
#  define HY_RGB_TO_Y float3(0.2126390f, 0.7151687f, 0.0721923f)
#endif

/* ---- util/math_base.h, util/math_fast.h -------------------------------------------------------------- */

float hy_safe_sqrt(float x) { return sqrt(max(x, 0.0f)); }
float hy_cos_from_sin(float s) { return hy_safe_sqrt(1.0f - s * s); }
float hy_safe_asin(float x) { return asin(clamp(x, -1.0f, 1.0f)); }
/* fast_acosf() and fast_atan2f(y, 1): their error shows in the hair densities. */
float hy_fast_acos(float x)
{
  const float f = abs(x);
  const float m = (f < 1.0f) ? f : 1.0f;
  const float a = sqrt(1.0f - m) * (1.5707963267f + m * (-0.213300989f + m * (0.077980478f + m * -0.02164095f)));
  return x < 0.0f ? HY_PI - a : a;
}
float hy_fast_atan(float y)
{
  const float b = abs(y);
  const float k = (b > 1.0f) ? 1.0f / b : b;
  const float t = k * k;
  float r = k * (0.43157974f * t + 1.0f) / ((0.05831938f * t + 0.76443945f) * t + 1.0f);
  if (b > 1.0f) {
    r = HY_PI_2 - r;
  }
  return y < 0.0f ? -r : r;
}

/* ---- closure/bsdf_hair.h -------------------------------------------------------------------------- */

void hy_setup_hair(inout Closure cl, ShadeCtx c, float3 weight, float roughness1, float roughness2, float offset, float3 T, bool has_tangent)
{
  if (!hy_bsdf_alloc(cl, weight)) {
    return;
  }
  cl.N = hy_maybe_valid_N(c, c.N);
  offset = -offset;
  if (!has_tangent) {
    if (hy_on_curve(c)) {
      T = c.dPdu;
    }
    else {
      T = c.dPdv;
      offset = 0.0f;
    }
  }
  cl.f0 = normalize(T);
  cl.alpha = clamp(roughness1, 0.001f, 1.0f);
  cl.ior = clamp(roughness2, 0.001f, 1.0f);
  cl.energy_scale = offset;
}

float3 hy_hair_rt_eval(uint type, Closure cl, float3 wi, float3 wo, out float pdf)
{
  pdf = 0.0f;
  const bool reflection = (type == HY_CL_HAIR_REFLECT);
  const float cos_N = dot(cl.N, wo);
  if (reflection ? cos_N < 0.0f : cos_N >= 0.0f) {
    return 0.0f;
  }
  const float offset = cl.energy_scale, roughness1 = cl.alpha, roughness2 = cl.ior;
  const float3 Tg = cl.f0;
  const float Iz = dot(Tg, wi);
  const float3 locy = normalize(wi - Tg * Iz);
  const float theta_r = HY_PI_2 - hy_fast_acos(Iz);
  const float wo_z = dot(Tg, wo);
  const float3 wo_y = normalize(wo - Tg * wo_z);
  const float theta_i = HY_PI_2 - hy_fast_acos(wo_z);
  const float cosphi_i = dot(wo_y, locy);
  if (HY_PI_2 - abs(theta_i) < 0.001f || (reflection && cosphi_i < 0.0f)) {
    return 0.0f;
  }
  const float roughness1_inv = 1.0f / roughness1;
  const float a = hy_fast_atan(((HY_PI_2 + theta_r) * 0.5f - offset) * roughness1_inv);
  const float b = hy_fast_atan(((-HY_PI_2 + theta_r) * 0.5f - offset) * roughness1_inv);
  const float t = (theta_i + theta_r) * 0.5f - offset;
  const float theta_pdf = roughness1 / (2.0f * (t * t + roughness1 * roughness1) * (a - b) * cos(theta_i));
  float phi_pdf;
  if (reflection) {
    float phi_i = hy_fast_acos(cosphi_i) / roughness2;
    phi_i = abs(phi_i) < HY_PI ? phi_i : HY_PI;
    phi_pdf = cos(phi_i * 0.5f) * 0.25f / roughness2;
  }
  else {
    const float c_TT = 2.0f * hy_fast_atan(HY_PI_2 / roughness2);
    const float p = HY_PI - abs(hy_fast_acos(cosphi_i));
    phi_pdf = roughness2 / (c_TT * (p * p + roughness2 * roughness2));
  }
  pdf = phi_pdf * theta_pdf;
  return (float3)pdf;
}

void hy_hair_rt_sample(uint type, Closure cl, float3 wi, float2 rnd, out float3 wo, out float3 f, out float pdf, out uint label)
{
  const bool reflection = (type == HY_CL_HAIR_REFLECT);
  const float offset = cl.energy_scale, roughness1 = cl.alpha, roughness2 = cl.ior;
  const float3 Tg = cl.f0;
  const float Iz = dot(Tg, wi);
  const float3 locy = normalize(wi - Tg * Iz);
  const float3 locx = cross(locy, Tg);
  const float theta_r = HY_PI_2 - hy_fast_acos(Iz);
  const float roughness1_inv = 1.0f / roughness1;
  const float a = hy_fast_atan(((HY_PI_2 + theta_r) * 0.5f - offset) * roughness1_inv);
  const float b = hy_fast_atan(((-HY_PI_2 + theta_r) * 0.5f - offset) * roughness1_inv);
  const float t = roughness1 * tan(rnd.x * (a - b) + b);
  const float theta_i = 2.0f * (t + offset) - theta_r;
  const float costheta_i = cos(theta_i), sintheta_i = sin(theta_i);
  float phi, phi_pdf;
  if (reflection) {
    phi = 2.0f * hy_safe_asin(1.0f - 2.0f * rnd.y) * roughness2;
    phi_pdf = cos(phi * 0.5f) * 0.25f / roughness2;
  }
  else {
    const float c_TT = 2.0f * hy_fast_atan(HY_PI_2 / roughness2);
    const float p = roughness2 * tan(c_TT * (rnd.y - 0.5f));
    phi = p + HY_PI;
    phi_pdf = roughness2 / (c_TT * (p * p + roughness2 * roughness2));
  }
  const float theta_pdf = roughness1 / (2.0f * (t * t + roughness1 * roughness1) * (a - b) * costheta_i);
  wo = (cos(phi) * costheta_i) * locy - (sin(phi) * costheta_i) * locx + sintheta_i * Tg;
  pdf = abs(phi_pdf * theta_pdf);
  if (HY_PI_2 - abs(theta_i) < 0.001f) {
    pdf = 0.0f;
  }
  f = (float3)pdf;
  label = (reflection ? HY_LABEL_REFLECT : HY_LABEL_TRANSMIT) | HY_LABEL_GLOSSY;
}

/* ---- Principled hair: parameterisation (svm/closure.h, closure/bsdf_util.h) ------------------------- */

float hy_hair_roughness_scale(float x) { return (((((0.245f * x) + 5.574f) * x - 10.73f) * x + 2.532f) * x - 0.215f) * x + 5.969f; }
/* Random factors: [-randomization/2, +randomization/2] around 1. */
float hy_hair_random_factor(float random, float randomization) { return 1.0f + 2.0f * (random - 0.5f) * randomization; }
float3 hy_hair_sigma_color(float3 color, float radial_roughness)
{
  const float3 s = log(max(color, 0.0f)) / hy_hair_roughness_scale(radial_roughness);
  return s * s;
}
float3 hy_hair_sigma_melanin(float melanin, float redness, float random_color, float random, float3 tint, float radial_roughness)
{
  melanin *= hy_hair_random_factor(random, clamp(random_color, 0.0f, 1.0f));
  melanin = -log(max(1.0f - melanin, 0.0001f));
  const float eumelanin = melanin * (1.0f - redness), pheomelanin = melanin * redness;
  return eumelanin * float3(0.506f, 0.841f, 1.653f) + pheomelanin * float3(0.343f, 0.733f, 1.924f) + hy_hair_sigma_color(tint, radial_roughness);
}

/* ---- closure/bsdf_principled_hair_chiang.h -------------------------------------------------------- */

float hy_hair_pow20(float x) { float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4; return x8 * x8 * x4; }
float hy_hair_pow22(float x) { float x2 = x * x, x4 = x2 * x2, x8 = x4 * x4; return x8 * x8 * x4 * x2; }
float hy_hair_variance(float v) { const float r = 0.726f * v + 0.812f * (v * v) + 3.700f * hy_hair_pow20(v); return r * r; }

void hy_setup_hair_chiang(inout Closure cl, ShadeCtx c, float3 weight, float3 sigma, float roughness, float radial_roughness, float coat,
                          float offset, float ior)
{
  if (!hy_bsdf_alloc(cl, weight)) {
    return;
  }
  const float v = clamp(roughness, 0.001f, 1.0f);
  const float s = clamp(radial_roughness, 0.001f, 1.0f);
  const float m0 = clamp((1.0f - clamp(coat, 0.0f, 1.0f)) * v, 0.001f, 1.0f);

  const float3 X = hy_safe_normalize(c.dPdu);
  const float3 Y = hy_safe_normalize(cross(X, c.I));
  const float3 Z = hy_safe_normalize(cross(X, Y));

  cl.N = Y;
  cl.f0 = sigma;
  cl.alpha = hy_hair_variance(v);
  cl.energy_scale = (0.265f * s + 1.194f * (s * s) + 5.372f * hy_hair_pow22(s)) * 0.6266570686577501f; /* sqrt(pi / 8) */
  cl.ior = ior;
  cl.fb = float3(hy_hair_variance(m0), -offset, c.kind == 1u ? -c.curve_v : dot(cross(c.Ng, X), Z));
}

float hy_hair_wrap_angle(float a) { return (a + HY_PI) - HY_2PI * floor((a + HY_PI) / HY_2PI) - HY_PI; }
float hy_hair_logistic(float x, float s)
{
  const float v = exp(-abs(x) / s);
  return v / (s * ((1.0f + v) * (1.0f + v)));
}
float hy_hair_logistic_cdf(float x, float s)
{
  const float arg = -x / s;
  return arg > 88.0f ? 0.0f : 1.0f / (1.0f + exp(arg));
}
float hy_hair_bessel_I0(float x)
{
  x = x * x;
  float val = 1.0f + 0.25f * x;
  float pow_x_2i = x * x;
  float i_fac_2 = 1.0f, pow_4_i = 16.0f;
  for (int i = 2; i < 10; i++) {
    i_fac_2 *= (float)(i * i);
    const float newval = val + pow_x_2i / (pow_4_i * i_fac_2);
    if (val == newval) {
      return val;
    }
    val = newval;
    pow_x_2i *= x;
    pow_4_i *= 4.0f;
  }
  return val;
}
float hy_hair_log_bessel_I0(float x)
{
  if (x > 12.0f) {
    return x + 0.5f * (1.0f / (8.0f * x) - 1.8378770664093455f - log(x));
  }
  return log(hy_hair_bessel_I0(x));
}
/* Longitudinal scattering function Mp. */
float hy_hair_M(float sin_theta_i, float cos_theta_i, float sin_theta_o, float cos_theta_o, float v)
{
  const float inv_v = 1.0f / v;
  const float cos_arg = cos_theta_i * cos_theta_o * inv_v;
  const float sin_arg = sin_theta_i * sin_theta_o * inv_v;
  if (v <= 0.1f) {
    return exp(hy_hair_log_bessel_I0(cos_arg) - sin_arg - inv_v + 0.6931f + log(0.5f * inv_v));
  }
  return (exp(-sin_arg) * hy_hair_bessel_I0(cos_arg)) / (sinh(inv_v) * 2.0f * v);
}
/* Azimuthal scattering function Np: trimmed logistic around the direction of the p-th bounce. */
float hy_hair_N(float phi, int p, float s, float gamma_o, float gamma_t)
{
  const float x = hy_hair_wrap_angle(phi - (2.0f * (float)p * gamma_t - 2.0f * gamma_o + (float)p * HY_PI));
  return hy_safe_divide(hy_hair_logistic(x, s), 1.0f - 2.0f * hy_hair_logistic_cdf(-HY_PI, s));
}

/* What eval and sample share: the angles of the viewing side and the attenuation of R, TT, TRT, TRRT+. */
struct HyChiang {
  float3 X, Z;
  float sin_theta_o, cos_theta_o, phi_o, gamma_o, gamma_t;
  float3 Ap[4];
  float energy[4];
  float angles[6];
};
void hy_chiang_prepare(Closure cl, ShadeCtx c, out HyChiang h)
{
  const float3 Y = cl.N;
  h.X = hy_safe_normalize(c.dPdu);
  h.Z = hy_safe_normalize(cross(h.X, Y));
  const float3 local_O = float3(dot(c.I, h.X), dot(c.I, Y), dot(c.I, h.Z));
  const float sin_theta_o = local_O.x, cos_theta_o = hy_cos_from_sin(sin_theta_o);
  h.sin_theta_o = sin_theta_o;
  h.cos_theta_o = cos_theta_o;
  h.phi_o = atan2(local_O.z, local_O.y);

  const float eta = cl.ior;
  const float cos_theta_t = hy_cos_from_sin(sin_theta_o / eta);
  const float sin_gamma_o = cl.fb.z, cos_gamma_o = hy_cos_from_sin(sin_gamma_o);
  h.gamma_o = hy_safe_asin(sin_gamma_o);
  const float sin_gamma_t = sin_gamma_o * cos_theta_o / sqrt(eta * eta - sin_theta_o * sin_theta_o);
  const float cos_gamma_t = hy_cos_from_sin(sin_gamma_t);
  h.gamma_t = hy_safe_asin(sin_gamma_t);

  const float3 T = exp(-cl.f0 * (2.0f * cos_gamma_t / cos_theta_t));
  const float f = hy_fresnel_dielectric_cos(cos_theta_o * cos_gamma_o, eta);
  h.Ap[0] = (float3)f;
  h.energy[0] = f;
  float3 col = (1.0f - f) * (1.0f - f) * T;
  h.Ap[1] = col;
  h.energy[1] = dot(col, HY_RGB_TO_Y);
  col *= T * f;
  h.Ap[2] = col;
  h.energy[2] = dot(col, HY_RGB_TO_Y);
  col *= hy_safe_divide(T * f, 1.0f - T * f);
  h.Ap[3] = col;
  h.energy[3] = dot(col, HY_RGB_TO_Y);
  const float fac = hy_safe_divide(1.0f, h.energy[0] + h.energy[1] + h.energy[2] + h.energy[3]);
  h.energy[0] *= fac;
  h.energy[1] *= fac;
  h.energy[2] *= fac;
  h.energy[3] *= fac;

  /* Scale tilt of each bounce. */
  const float sin_1alpha = sin(cl.fb.y), cos_1alpha = hy_cos_from_sin(sin_1alpha);
  const float sin_2alpha = 2.0f * sin_1alpha * cos_1alpha, cos_2alpha = cos_1alpha * cos_1alpha - sin_1alpha * sin_1alpha;
  const float sin_4alpha = 2.0f * sin_2alpha * cos_2alpha, cos_4alpha = cos_2alpha * cos_2alpha - sin_2alpha * sin_2alpha;
  h.angles[0] = sin_theta_o * cos_2alpha - cos_theta_o * sin_2alpha;
  h.angles[1] = abs(cos_theta_o * cos_2alpha + sin_theta_o * sin_2alpha);
  h.angles[2] = sin_theta_o * cos_1alpha + cos_theta_o * sin_1alpha;
  h.angles[3] = abs(cos_theta_o * cos_1alpha - sin_theta_o * sin_1alpha);
  h.angles[4] = sin_theta_o * cos_4alpha + cos_theta_o * sin_4alpha;
  h.angles[5] = abs(cos_theta_o * cos_4alpha - sin_theta_o * sin_4alpha);
}
/* Sum over the lobes for one light direction. */
float3 hy_chiang_sum(Closure cl, HyChiang h, float sin_theta_i, float cos_theta_i, float phi, out float pdf)
{
  const float v = cl.alpha, s = cl.energy_scale;
  float3 F = 0.0f;
  float energy = 0.0f;
  [unroll] for (int i = 0; i < 3; i++) {
    const float Mp = hy_hair_M(sin_theta_i, cos_theta_i, h.angles[2 * i], h.angles[2 * i + 1], (i == 0) ? cl.fb.x : (i == 1) ? 0.25f * v : 4.0f * v);
    const float Np = hy_hair_N(phi, i, s, h.gamma_o, h.gamma_t);
    F += h.Ap[i] * Mp * Np;
    energy += h.energy[i] * Mp * Np;
  }
  const float Mp = hy_hair_M(sin_theta_i, cos_theta_i, h.sin_theta_o, h.cos_theta_o, 4.0f * v);
  F += h.Ap[3] * Mp * HY_1_2PI;
  energy += h.energy[3] * Mp * HY_1_2PI;
  pdf = energy;
  return F;
}

float3 hy_chiang_eval(Closure cl, ShadeCtx c, float3 wo, out float pdf)
{
  HyChiang h;
  hy_chiang_prepare(cl, c, h);
  const float3 local_I = float3(dot(wo, h.X), dot(wo, cl.N), dot(wo, h.Z));
  return hy_chiang_sum(cl, h, local_I.x, hy_cos_from_sin(local_I.x), atan2(local_I.z, local_I.y) - h.phi_o, pdf);
}

void hy_chiang_sample(Closure cl, ShadeCtx c, float3 rnd, out float3 wo, out float3 f, out float pdf, out uint label)
{
  HyChiang h;
  hy_chiang_prepare(cl, c, h);
  int p = 0;
  for (; p < 3; p++) {
    if (rnd.z < h.energy[p]) {
      break;
    }
    rnd.z -= h.energy[p];
  }
  rnd.z /= h.energy[p];

  float v = cl.alpha;
  if (p == 1) {
    v *= 0.25f;
  }
  if (p >= 2) {
    v *= 4.0f;
  }
  float sin_tilted = h.sin_theta_o, cos_tilted = h.cos_theta_o;
  if (p < 3) {
    sin_tilted = h.angles[2 * p];
    cos_tilted = h.angles[2 * p + 1];
  }
  rnd.z = max(rnd.z, 1e-5f);
  const float fac = 1.0f + v * log(rnd.z + (1.0f - rnd.z) * exp(-2.0f / v));
  const float sin_theta_i = -fac * sin_tilted + hy_safe_sqrt(1.0f - fac * fac) * cos(HY_2PI * rnd.y) * cos_tilted;
  const float cos_theta_i = hy_cos_from_sin(sin_theta_i);

  float phi;
  if (p < 3) {
    const float s = cl.energy_scale;
    const float cdf = hy_hair_logistic_cdf(-HY_PI, s);
    const float x = -s * log(1.0f / (rnd.x * (1.0f - 2.0f * cdf) + cdf) - 1.0f);
    phi = 2.0f * (float)p * h.gamma_t - 2.0f * h.gamma_o + (float)p * HY_PI + clamp(x, -HY_PI, HY_PI);
  }
  else {
    phi = HY_2PI * rnd.x;
  }
  f = hy_chiang_sum(cl, h, sin_theta_i, cos_theta_i, phi, pdf);
  const float phi_i = h.phi_o + phi;
  const float sin_i = hy_safe_sqrt(1.0f - sin_theta_i * sin_theta_i);
  wo = cl.N * (sin_i * cos(phi_i)) + h.Z * (sin_i * sin(phi_i)) + h.X * sin_theta_i;
  label = HY_LABEL_GLOSSY | (p == 0 ? HY_LABEL_REFLECT : HY_LABEL_TRANSMIT);
}

/* ---- closure/bsdf_principled_hair_huang.h ------------------------------------------------------------ */

#ifdef HY_HUANG_DECL
/* Per constant IOR 512 floats: 16 x 16 (mu, roughness) of ggx_glass_E, then of ggx_glass_inv_E, both at the z of that IOR. */
HY_HUANG_DECL

/* true: the ray passes beside the elliptical section, the caller adds cl.weight as a transparent closure instead. (The closure and
 * the surface cannot both be inout arguments: HLSL copies them back one after the other.) */
bool hy_setup_hair_huang(inout Closure cl, ShadeCtx c, float3 weight, float3 sigma, float roughness, float tilt, float ior, float aspect,
                         float3 lobes, uint table)
{
  if (lobes.x <= 0.0f && lobes.y <= 0.0f && lobes.z <= 0.0f) {
    return false;
  }
  if (!hy_bsdf_alloc(cl, weight)) {
    return false;
  }
  const bool curve = hy_on_curve(c);
  float pixel_coverage = 1.0f;
  if ((c.vis & HY_VIS_CAMERA) != 0u && curve) {
    pixel_coverage = 0.5f * c.dP / c.curve_radius;
  }
  const float3 Y = hy_safe_normalize(c.dPdu);
  const float3 X = hy_safe_normalize(cross(c.dPdu, c.I));
  const float h = c.kind == 1u ? -c.curve_v : -dot(X, c.N);

  float3 N = X, Z;
  if (aspect != 1.0f && curve) {
    N = hy_safe_normalize(cross(c.dPdu, hy_safe_normalize(cross(c.curve_normal, c.dPdu))));
    if (aspect > 1.0f) {
      aspect = 1.0f / aspect;
      const float3 minor_axis = hy_safe_normalize(cross(c.dPdu, N));
      N = hy_safe_normalize(cross(minor_axis, c.dPdu));
    }
  }
  if (all(N == 0.0f) || any(!isfinite(N))) {
    hy_make_orthonormals(Y, Z, N);
  }
  else {
    Z = hy_safe_normalize(cross(N, c.dPdu));
  }

  const float3 I = float3(dot(c.I, N), dot(c.I, Y), dot(c.I, Z));
  const float e2 = 1.0f - aspect * aspect;
  const float radius = e2 == 0.0f ? 1.0f : sqrt(1.0f - e2 * (I.x * I.x) / (I.x * I.x + I.z * I.z));
  if (abs(h) >= radius) {
    cl.sample_weight = 0.0f;
    return true;
  }

  cl.N = N;
  cl.f0 = sigma;
  cl.alpha = clamp(roughness, 0.001f, 1.0f);
  cl.ior = ior;
  cl.energy_scale = h;
  cl.fb = float3(-tilt, aspect, pixel_coverage);
  cl.hair = float4(max(lobes, 0.0f), (float)table);
  return false;
}

/* sample/lcg.h */
float hy_lcg(inout uint state)
{
  state = 1103515245u * state + 12345u;
  return (float)state * (1.0f / 4294967295.0f);
}
/* The random numbers of the integration: Cycles has its own state in the shader data, here the point and the two
 * directions seed it. Another noise, the same mean. */
uint hy_huang_seed(ShadeCtx c, float3 v)
{
  return hy_hash4(asuint(c.P.x), asuint(c.P.y), asuint(c.P.z), hy_hash4(asuint(v.x), asuint(v.y), asuint(v.z), hy_hash4(asuint(c.I.x), asuint(c.I.y), asuint(c.I.z), c.rng ^ 0xb4bc3953u)));
}

/* Coordinate system of the paper: y along the hair, phi around it, b = aspect ratio. */
float hy_huang_cos_theta(float3 w) { return hy_safe_sqrt(w.x * w.x + w.z * w.z); }
float hy_huang_dir_phi(float3 w) { return atan2(w.x, w.z); }
float hy_huang_to_phi(float gamma, float b) { return b == 1.0f ? gamma : atan2(b * sin(gamma), cos(gamma)); }
float hy_huang_to_gamma(float phi, float b) { return b == 1.0f ? phi : atan2(sin(phi), b * cos(phi)); }
float hy_huang_phi_to_h(float phi, float b, float3 wi)
{
  if (b == 1.0f) {
    return -sin(phi);
  }
  const float gamma = hy_huang_to_gamma(phi, b);
  const float2 sc = float2(wi.x, wi.z) / hy_huang_cos_theta(wi);
  return -sc.y * sin(gamma) + b * sc.x * cos(gamma);
}
float hy_huang_h_to_gamma(float h, float b, float3 wi) { return b == 1.0f ? -asin(h) : atan2(wi.z, -b * wi.x) - acos(-h); }
float hy_huang_d_gamma_d_h(float2 sincos_phi_i, float gamma, float b)
{
  if (b == 1.0f) {
    return hy_safe_divide(1.0f, cos(gamma));
  }
  return hy_safe_divide(1.0f, sincos_phi_i.y * cos(gamma) + b * sincos_phi_i.x * sin(gamma));
}
float2 hy_huang_to_point(float gamma, float b) { return float2(sin(gamma), b * cos(gamma)); }
float3 hy_huang_sphg_dir(float theta, float gamma, float b)
{
  const float st = sin(theta), ct = cos(theta), sg = sin(gamma), cg = cos(gamma);
  float sp = sg, cp = cg;
  if (b != 1.0f && abs(cg) >= 1e-6f) {
    const float tan_phi = b * (sg / cg);
    cp = hy_sign(cg) * (1.0f / sqrt(tan_phi * tan_phi + 1.0f));
    sp = cp * tan_phi;
  }
  return float3(sp * ct, st, cp * ct);
}
float hy_huang_arc_length(float e2, float gamma)
{
  const float s = sin(gamma);
  return e2 == 0.0f ? 1.0f : sqrt(1.0f - e2 * (s * s));
}
float hy_huang_lookup(uint base, float rough, float mu)
{
  const float x = saturate(rough) * 15.0f, y = saturate(mu) * 15.0f;
  const uint i = min((uint)x, 15u), j = min((uint)y, 15u);
  const uint i1 = min(i + 1u, 15u), j1 = min(j + 1u, 15u);
  const float fx = x - (float)i, fy = y - (float)j;
  return lerp(lerp(hy_huang_table[base + j * 16u + i], hy_huang_table[base + j * 16u + i1], fx),
              lerp(hy_huang_table[base + j1 * 16u + i], hy_huang_table[base + j1 * 16u + i1], fx), fy);
}
/* Albedo correction, treat as glass. `rough` has the square root applied. */
float hy_huang_energy_scale(Closure cl, float mu, float rough, float ior)
{
  return 1.0f / hy_huang_lookup((uint)cl.hair.w + (ior < 1.0f ? 256u : 0u), rough, mu);
}
/* fresnel_dielectric() with the cosine of the refracted ray (0 on total internal reflection, where nothing uses it). */
float hy_huang_fresnel(float cos_i, float eta, out float cos_t)
{
  const float t2 = eta * eta - (1.0f - cos_i * cos_i);
  cos_t = 0.0f;
  if (t2 <= 0.0f) {
    return 1.0f;
  }
  cos_i = abs(cos_i);
  cos_t = -hy_safe_sqrt(t2) / eta;
  const float r_s = (cos_i + eta * cos_t) / (cos_i - eta * cos_t);
  const float r_p = (cos_t + eta * cos_i) / (eta * cos_i - cos_t);
  return 0.5f * (r_s * r_s + r_p * r_p);
}
float3 hy_huang_refract(float3 I, float3 N, float cos_t, float inv_eta) { return (inv_eta * dot(N, I) + cos_t) * N - inv_eta * I; }
float3 hy_huang_sample_wh(float roughness, float3 wi, float3 wm, float2 rnd)
{
  float3 s, t;
  hy_make_orthonormals(wm, s, t);
  const float3 wh = hy_ggx_sample_vndf(float3(dot(wi, s), dot(wi, t), dot(wi, wm)), (float2)roughness, rnd);
  return s * wh.x + t * wh.y + wm * wh.z;
}
bool hy_huang_visible(float3 v, float3 m, float3 h) { return dot(v, h) > 0.0f && dot(v, m) > 0.0f; }
bool hy_huang_visible2(float3 wi, float3 wo, float3 m, float3 h) { return hy_huang_visible(wi, m, h) && hy_huang_visible(wo, m, h); }
float hy_huang_Go(float alpha2, float cos_NI, float cos_NO)
{
  const float lambdaI = hy_ggx_lambda(alpha2, cos_NI), lambdaO = hy_ggx_lambda(alpha2, cos_NO);
  return (1.0f + lambdaI) / (1.0f + lambdaI + lambdaO);
}
float hy_huang_G(float alpha2, float cos_NI, float cos_NO) { return 1.0f / (1.0f + hy_ggx_lambda(alpha2, cos_NI) + hy_ggx_lambda(alpha2, cos_NO)); }

float3 hy_huang_eval_r(Closure cl, float2 range, float3 wi, float3 wo)
{
  if (cl.hair.x <= 0.0f) {
    return 0.0f;
  }
  const float b = cl.fb.y, tilt = cl.fb.x, eta = cl.ior, roughness = cl.alpha, roughness2 = roughness * roughness;
  const float3 wh = normalize(wi + wo);
  const float2 sincos_phi_i = float2(wi.x, wi.z) / hy_huang_cos_theta(wi);
  float res = roughness * 0.7f;
  const float h_range = range.y - range.x;
  const uint intervals = 2u * (uint)ceil(h_range / res * 0.5f);
  res = h_range / (float)intervals;

  float integral = 0.0f;
  [loop] for (uint i = 0; i <= intervals; i++) {
    const float h = range.x + (float)i * res;
    const float gamma_m = hy_huang_h_to_gamma(h, b, wi);
    const float3 wm = hy_huang_sphg_dir(tilt, gamma_m, b);
    if (hy_huang_visible2(wi, wo, float3(wm.x, 0.0f, wm.z), wh)) {
      const float weight = ((i == 0u || i == intervals) ? 0.5f : (float)(i % 2u + 1u)) * hy_huang_d_gamma_d_h(sincos_phi_i, gamma_m, b);
      const float cos_mi = dot(wm, wi);
      integral += weight * hy_ggx_D(roughness2, dot(wm, wh)) * hy_huang_G(roughness2, cos_mi, dot(wm, wo)) *
                  hy_huang_arc_length(1.0f - b * b, gamma_m) * hy_huang_energy_scale(cl, cos_mi, sqrt(roughness), eta);
    }
  }
  integral *= (2.0f / 3.0f * res);
  return (float3)(cl.hair.x * 0.25f * hy_fresnel_dielectric_cos(dot(wi, wh), eta) * integral);
}

/* The bounces after TRT, summed as a geometric series. */
float3 hy_huang_eval_trrt(float T, float R, float3 A)
{
  const float T_avg = max(1.0f - R, 1e-5f);
  return T * (R * R) * T_avg * A * A * A / (1.0f - A * (1.0f - T_avg));
}

float3 hy_huang_eval_residual(Closure cl, float2 range, float3 wi, float3 wo, uint rng)
{
  if (cl.hair.y <= 0.0f && cl.hair.z <= 0.0f) {
    return 0.0f;
  }
  const float b = cl.fb.y, tilt = cl.fb.x, eta = cl.ior, inv_eta = 1.0f / eta, e2 = 1.0f - b * b;
  const float3 mu_a = cl.f0;
  const float roughness = cl.alpha, roughness2 = roughness * roughness, sqrt_roughness = sqrt(roughness);
  const float2 sincos_phi_i = float2(wi.x, wi.z) / hy_huang_cos_theta(wi);
  float res = roughness * 0.8f;
  const float h_range = range.y - range.x;
  const uint intervals = 2u * (uint)ceil(h_range / res * 0.5f);
  res = h_range / (float)intervals;

  float3 S_tt = 0.0f, S_trt = 0.0f, S_trrt = 0.0f;
  [loop] for (uint i = 0; i <= intervals; i++) {
    const float h = range.x + (float)i * res;
    const float gamma_mi = hy_huang_h_to_gamma(h, b, wi);
    const float3 wmi = hy_huang_sphg_dir(tilt, gamma_mi, b);
    const float3 wmi_ = hy_huang_sphg_dir(0.0f, gamma_mi, b);

    float2 sample1;
    sample1.x = hy_lcg(rng);
    sample1.y = hy_lcg(rng);
    const float3 wh1 = hy_huang_sample_wh(roughness, wi, wmi, sample1);
    const float cos_hi1 = dot(wi, wh1);
    if (!(cos_hi1 > 0.0f)) {
      continue;
    }
    const float cos_mi1 = dot(wi, wmi);
    float cos_theta_t1;
    const float T1 = 1.0f - hy_huang_fresnel(cos_hi1, eta, cos_theta_t1);
    const float scale1 = hy_huang_energy_scale(cl, cos_mi1, sqrt_roughness, eta);

    /* Refraction at the first interface. */
    const float3 wt = hy_huang_refract(wi, wh1, cos_theta_t1, inv_eta);
    const float phi_t = hy_huang_dir_phi(wt);
    const float gamma_mt = 2.0f * hy_huang_to_phi(phi_t, b) - gamma_mi;
    const float3 wmt = hy_huang_sphg_dir(-tilt, gamma_mt, b);
    const float3 wmt_ = hy_huang_sphg_dir(0.0f, gamma_mt, b);

    const float cos_mo1 = dot(-wt, wmi);
    const float cos_mi2 = dot(-wt, wmt);
    const float G1o = hy_huang_Go(roughness2, cos_mi1, cos_mo1);
    if (!hy_huang_visible2(wi, -wt, wmi, wh1) || !hy_huang_visible2(wi, -wt, wmi_, wh1)) {
      continue;
    }
    const float weight = ((i == 0u || i == intervals) ? 0.5f : (float)(i % 2u + 1u)) * hy_huang_d_gamma_d_h(sincos_phi_i, gamma_mi, b);
    const float3 A_t = exp(mu_a / hy_huang_cos_theta(wt) *
                           (b == 1.0f ? 2.0f * cos(gamma_mi - phi_t) : -length(hy_huang_to_point(gamma_mi, b) - hy_huang_to_point(gamma_mt + HY_PI, b))));
    const float scale2 = hy_huang_energy_scale(cl, cos_mi2, sqrt_roughness, inv_eta);

    /* TT */
    if (cl.hair.y > 0.0f) {
      if (dot(wo, wt) >= inv_eta - 1e-5f) { /* Total internal reflection otherwise. */
        float3 wh2 = -wt + inv_eta * wo;
        const float rcp_norm_wh2 = 1.0f / length(wh2);
        wh2 *= rcp_norm_wh2;
        const float cos_mh2 = dot(wmt, wh2);
        if (cos_mh2 >= 0.0f) {
          const float cos_hi2 = dot(-wt, wh2);
          const float cos_ho2 = dot(-wo, wh2);
          const float cos_mo2 = dot(-wo, wmt);
          const float T2 = (1.0f - hy_fresnel_dielectric_cos(cos_hi2, inv_eta)) * scale2;
          const float3 result = weight * T1 * scale1 * T2 * hy_ggx_D(roughness2, cos_mh2) * G1o * hy_huang_G(roughness2, cos_mi2, cos_mo2) * A_t /
                                cos_mo1 * cos_mi1 * cos_hi2 * cos_ho2 * (rcp_norm_wh2 * rcp_norm_wh2);
          if (all(isfinite(result))) {
            S_tt += cl.hair.y * result * hy_huang_arc_length(e2, gamma_mt);
          }
        }
      }
    }

    /* TRT and beyond. */
    if (cl.hair.z > 0.0f) {
      float2 sample2;
      sample2.x = hy_lcg(rng);
      sample2.y = hy_lcg(rng);
      const float3 wh2 = hy_huang_sample_wh(roughness, -wt, wmt, sample2);
      const float cos_hi2 = dot(-wt, wh2);
      if (!(cos_hi2 > 0.0f)) {
        continue;
      }
      const float R2 = hy_fresnel_dielectric_cos(cos_hi2, inv_eta);
      const float3 wtr = -reflect(wt, wh2);
      if (dot(-wtr, wo) < inv_eta - 1e-5f) {
        /* Total internal reflection. */
        S_trrt += weight * hy_huang_eval_trrt(T1, R2, A_t);
        continue;
      }
      if (!hy_huang_visible2(-wt, -wtr, wmt, wh2) || !hy_huang_visible2(-wt, -wtr, wmt_, wh2)) {
        continue;
      }
      const float phi_tr = hy_huang_dir_phi(wtr);
      const float gamma_mtr = gamma_mi - 2.0f * (hy_huang_to_phi(phi_t, b) - hy_huang_to_phi(phi_tr, b)) + HY_PI;
      const float3 wmtr = hy_huang_sphg_dir(-tilt, gamma_mtr, b);
      const float3 wmtr_ = hy_huang_sphg_dir(0.0f, gamma_mtr, b);

      float3 wh3 = wtr + inv_eta * wo;
      const float rcp_norm_wh3 = 1.0f / length(wh3);
      wh3 *= rcp_norm_wh3;
      const float cos_mh3 = dot(wmtr, wh3);
      if (cos_mh3 < 0.0f || !hy_huang_visible2(wtr, -wo, wmtr, wh3) || !hy_huang_visible2(wtr, -wo, wmtr_, wh3)) {
        S_trrt += weight * hy_huang_eval_trrt(T1, R2, A_t);
        continue;
      }
      const float cos_hi3 = dot(wh3, wtr);
      const float cos_ho3 = dot(wh3, -wo);
      const float cos_mi3 = dot(wmtr, wtr);
      const float T3 = (1.0f - hy_fresnel_dielectric_cos(cos_hi3, inv_eta)) * hy_huang_energy_scale(cl, cos_mi3, sqrt_roughness, inv_eta);
      const float D3 = hy_ggx_D(roughness2, cos_mh3);
      const float3 A_tr = exp(mu_a / hy_huang_cos_theta(wtr) *
                              -(b == 1.0f ? 2.0f * abs(cos(phi_tr - gamma_mt)) : length(hy_huang_to_point(gamma_mtr, b) - hy_huang_to_point(gamma_mt, b))));
      const float cos_mo2 = dot(wmt, -wtr);
      const float G2o = hy_huang_Go(roughness2, cos_mi2, cos_mo2);
      const float G3 = hy_huang_G(roughness2, cos_mi3, dot(wmtr, -wo));
      const float3 result = weight * T1 * scale1 * R2 * scale2 * T3 * D3 * G1o * G2o * G3 * A_t * A_tr / (cos_mo1 * cos_mo2) *
                            cos_mi1 * cos_mi2 * cos_hi3 * cos_ho3 * (rcp_norm_wh3 * rcp_norm_wh3);
      if (all(isfinite(result))) {
        S_trt += cl.hair.z * result * hy_huang_arc_length(e2, gamma_mtr);
      }
      S_trrt += weight * hy_huang_eval_trrt(T1, R2, A_t);
    }
  }

  const float M = hy_hair_M(wi.y, hy_huang_cos_theta(wi), wo.y, hy_huang_cos_theta(wo), 4.0f * roughness);
  return ((S_tt + S_trt) * (inv_eta * inv_eta) + S_trrt * M * HY_1_2PI * (2.0f * HY_1_PI)) * (2.0f / 3.0f * res);
}

/* The frame of the closure and the incoming direction in it. */
float3 hy_huang_frame(Closure cl, ShadeCtx c, out float3 Y, out float3 Z)
{
  Y = hy_safe_normalize(c.dPdu);
  Z = hy_safe_normalize(cross(cl.N, c.dPdu));
  return float3(dot(c.I, cl.N), dot(c.I, Y), dot(c.I, Z));
}
float hy_huang_radius(Closure cl, float3 wi)
{
  const float e2 = 1.0f - cl.fb.y * cl.fb.y;
  return e2 == 0.0f ? 1.0f : sqrt(1.0f - e2 * (wi.x * wi.x) / (wi.x * wi.x + wi.z * wi.z));
}

float3 hy_huang_eval(Closure cl, ShadeCtx c, float3 wo, out float pdf)
{
  float3 Y, Z;
  const float3 wi = hy_huang_frame(cl, c, Y, Z);
  const float3 local_O = float3(dot(wo, cl.N), dot(wo, Y), dot(wo, Z));
  /* TODO of Cycles: better estimation of the pdf. */
  pdf = 1.0f;

  const float tan_tilt = tan(cl.fb.x);
  if (tan_tilt * (local_O.y / hy_huang_cos_theta(local_O)) < -1.0f) {
    return 0.0f;
  }
  const float limit = max(-tan_tilt * (wi.y / hy_huang_cos_theta(wi)), 0.0f);
  if (!(limit <= 1.0f)) {
    return 0.0f;
  }
  const float half_span = acos(limit);
  const float r = hy_huang_radius(cl, wi), b = cl.fb.y;
  const float phi_i = b == 1.0f ? 0.0f : hy_huang_dir_phi(wi);
  float2 h = float2(hy_huang_phi_to_h(phi_i + half_span, b, wi), hy_huang_phi_to_h(phi_i - half_span, b, wi)); /* (min, max) */
  float dh = 2.0f;
  if (r > cl.fb.z) { /* Near field: only what the pixel sees of the hair. */
    const float half_pixel = cl.fb.z, center = cl.energy_scale;
    const float2 near = float2(max(-r, center - half_pixel), min(r, center + half_pixel));
    dh = (near.y - near.x) / r;
    h = float2(max(h.x, near.x), min(h.y, near.y));
  }
  h /= r;
  h = float2(max(h.x, -0.999f), min(h.y, 0.999f));
  if (!(h.x < h.y)) {
    return 0.0f;
  }
  const float projected_area = hy_huang_cos_theta(wi) * dh;
  return (hy_huang_eval_r(cl, h, wi, local_O) + hy_huang_eval_residual(cl, h, wi, local_O, hy_huang_seed(c, wo))) / projected_area;
}

/* false: the sample is rejected. */
bool hy_huang_sample(Closure cl, ShadeCtx c, float3 rnd, out float3 wo, out float3 f, out float pdf)
{
  wo = 0.0f;
  f = 0.0f;
  pdf = 0.0f;
  float3 Y, Z;
  const float3 wi = hy_huang_frame(cl, c, Y, Z);
  const float roughness = cl.alpha, roughness2 = roughness * roughness, sqrt_roughness = sqrt(roughness);
  const float b = cl.fb.y, tilt = cl.fb.x, eta = cl.ior;

  uint rng = hy_huang_seed(c, rnd);
  float sample_lobe = rnd.x;
  const float2 sample_h1 = float2(rnd.z, hy_lcg(rng));
  float2 sample_h2, sample_h3;
  sample_h2.x = hy_lcg(rng);
  sample_h2.y = hy_lcg(rng);
  sample_h3.x = hy_lcg(rng);
  sample_h3.y = hy_lcg(rng);

  /* The far field samples h again: the hit might have numerical issues. */
  const float radius = hy_huang_radius(cl, wi);
  const float h_div_r = radius > cl.fb.z ? cl.energy_scale / radius : (rnd.y * 2.0f - 1.0f);
  const float gamma_mi = hy_huang_h_to_gamma(h_div_r, b, wi);
  const float3 wmi_ = hy_huang_sphg_dir(0.0f, gamma_mi, b);
  const float3 wmi = float3(wmi_.x * cos(tilt), sin(tilt), wmi_.z * cos(tilt));
  const float cos_mi1 = dot(wmi, wi);
  if (cos_mi1 < 0.0f || dot(wmi_, wi) < 0.0f) {
    return false;
  }

  /* R */
  const float3 wh1 = hy_huang_sample_wh(roughness, wi, wmi, sample_h1);
  const float3 wr = -reflect(wi, wh1);
  if (!hy_huang_visible(wi, wmi_, wh1)) {
    return false;
  }
  float cos_theta_t1;
  const float R1 = hy_huang_fresnel(dot(wi, wh1), eta, cos_theta_t1);
  const float scale1 = hy_huang_energy_scale(cl, cos_mi1, sqrt_roughness, eta);
  const float r = cl.hair.x * R1 * scale1 * (hy_huang_visible(wr, wmi_, wh1) ? 1.0f : 0.0f) * hy_huang_Go(roughness2, cos_mi1, dot(wmi, wr));

  /* TT */
  const float inv_eta = 1.0f / eta;
  const float3 wt = hy_huang_refract(wi, wh1, cos_theta_t1, inv_eta);
  const float phi_t = hy_huang_dir_phi(wt);
  const float gamma_mt = 2.0f * hy_huang_to_phi(phi_t, b) - gamma_mi;
  const float3 wmt = hy_huang_sphg_dir(-tilt, gamma_mt, b);
  const float3 wmt_ = hy_huang_sphg_dir(0.0f, gamma_mt, b);
  const float3 wh2 = hy_huang_sample_wh(roughness, -wt, wmt, sample_h2);
  const float3 wtr = -reflect(wt, wh2);

  float3 wtt = 0.0f, wtrt = 0.0f, wtrrt = 0.0f;
  float3 TT = 0.0f, TRT = 0.0f, TRRT = 0.0f;
  const float cos_mi2 = dot(-wt, wmt);
  if (cos_mi2 > 0.0f && hy_huang_visible(-wt, wmi_, wh1) && hy_huang_visible(-wt, wmt_, wh2)) {
    const float3 mu_a = cl.f0;
    const float3 A_t = exp(mu_a / hy_huang_cos_theta(wt) *
                           (b == 1.0f ? 2.0f * cos(phi_t - gamma_mi) : -length(hy_huang_to_point(gamma_mi, b) - hy_huang_to_point(gamma_mt + HY_PI, b))));
    float cos_theta_t2;
    const float R2 = hy_huang_fresnel(dot(-wt, wh2), inv_eta, cos_theta_t2);
    const float T1 = (1.0f - R1) * scale1 * hy_huang_Go(roughness2, cos_mi1, dot(wmi, -wt));
    const float T2 = 1.0f - R2;
    const float scale2 = hy_huang_energy_scale(cl, cos_mi2, sqrt_roughness, inv_eta);
    wtt = hy_huang_refract(-wt, wh2, cos_theta_t2, eta);
    if (dot(wmt, -wtt) > 0.0f && T2 > 0.0f && hy_huang_visible(-wtt, wmt_, wh2)) {
      TT = cl.hair.y * T1 * A_t * T2 * scale2 * hy_huang_Go(roughness2, cos_mi2, dot(wmt, -wtt));
    }

    /* TRT */
    const float phi_tr = hy_huang_dir_phi(wtr);
    const float gamma_mtr = gamma_mi - 2.0f * (hy_huang_to_phi(phi_t, b) - hy_huang_to_phi(phi_tr, b)) + HY_PI;
    const float3 wmtr = hy_huang_sphg_dir(-tilt, gamma_mtr, b);
    const float3 wh3 = hy_huang_sample_wh(roughness, wtr, wmtr, sample_h3);
    float cos_theta_t3;
    const float R3 = hy_huang_fresnel(dot(wtr, wh3), inv_eta, cos_theta_t3);
    wtrt = hy_huang_refract(wtr, wh3, cos_theta_t3, eta);
    const float cos_mi3 = dot(wmtr, wtr);
    if (cos_mi3 > 0.0f) {
      const float3 A_tr = exp(mu_a / hy_huang_cos_theta(wtr) *
                              -(b == 1.0f ? 2.0f * abs(cos(phi_tr - gamma_mt)) : length(hy_huang_to_point(gamma_mt, b) - hy_huang_to_point(gamma_mtr, b))));
      const float3 TR = T1 * R2 * scale2 * A_t * A_tr * hy_huang_energy_scale(cl, cos_mi3, sqrt_roughness, inv_eta) *
                        hy_huang_Go(roughness2, cos_mi2, dot(wmt, -wtr));
      const float T3 = 1.0f - R3;
      if (T3 > 0.0f && hy_huang_visible2(wtr, -wtrt, float3(wmtr.x, 0.0f, wmtr.z), wh3)) {
        TRT = cl.hair.z * TR * T3 * hy_huang_Go(roughness2, cos_mi3, dot(wmtr, -wtrt));
      }

      /* TRRT+: a direction around the mirror of wi, attenuation from the bounces so far. */
      const float rand_theta = max(hy_lcg(rng), 1e-5f);
      const float fac = 1.0f + 4.0f * roughness * log(rand_theta + (1.0f - rand_theta) * exp(-0.5f / roughness));
      const float sin_theta_o = -fac * wi.y + hy_cos_from_sin(fac) * cos(HY_2PI * hy_lcg(rng)) * hy_huang_cos_theta(wi);
      const float cos_theta_o = hy_cos_from_sin(sin_theta_o);
      const float phi_o = HY_2PI * hy_lcg(rng);
      wtrrt = float3(sin(phi_o) * cos_theta_o, sin_theta_o, cos(phi_o) * cos_theta_o);
      const float3 A_avg = sqrt(A_t * A_tr);
      const float T_avg = max(0.5f * (T2 + T3), 1e-5f);
      const float3 A_res = A_avg * T_avg / (1.0f - A_avg * (1.0f - T_avg));
      TRRT = TR * R3 * A_res * hy_huang_Go(roughness2, cos_mi3, dot(wmtr, -reflect(wtr, wh3)));
    }
  }

  /* Pick a lobe by its energy. */
  const float tt = hy_average(TT), trt = hy_average(TRT), trrt = hy_average(TRRT);
  const float total = r + tt + trt + trrt;
  if (total == 0.0f) {
    return false;
  }
  float3 local_O;
  sample_lobe *= total;
  if (sample_lobe < r) {
    local_O = wr;
    f = (float3)total;
  }
  else if (sample_lobe < (r + tt)) {
    local_O = wtt;
    f = TT / tt * total;
  }
  else if (sample_lobe < (r + tt + trt)) {
    local_O = wtrt;
    f = TRT / trt * total;
  }
  else {
    local_O = wtrrt;
    f = TRRT / trrt * total;
  }
  wo = cl.N * local_O.x + Y * local_O.y + Z * local_O.z;
  /* The same pdf as in evaluation: the value holds the importance sampling already, this one is only for MIS. */
  pdf = 1.0f;
  return true;
}
#endif

/* ---- closure/bsdf.h ---------------------------------------------------------------------------------- */

float3 hy_hair_eval(uint type, Closure cl, ShadeCtx c, float3 wo, out float pdf)
{
  pdf = 0.0f;
  if (type == HY_CL_HAIR_CHIANG) {
    return hy_chiang_eval(cl, c, wo, pdf);
  }
#ifdef HY_HUANG_DECL
  if (type == HY_CL_HAIR_HUANG) {
    return hy_huang_eval(cl, c, wo, pdf);
  }
#endif
  return hy_hair_rt_eval(type, cl, c.I, wo, pdf);
}

/* u: as rand of bsdf_sample(), u.z is what is left of the closure pick. rough: bsdf_get_specular_roughness_squared(). */
bool hy_hair_sample(uint type, Closure cl, ShadeCtx c, float3 u, out float3 wo, out float3 f, out float pdf, out uint label, out float rough)
{
  rough = 1.0f;
  wo = -c.I;
  f = 0.0f;
  pdf = 0.0f;
  label = HY_LABEL_NONE;
  if (type == HY_CL_HAIR_CHIANG) {
    hy_chiang_sample(cl, c, u, wo, f, pdf, label);
    return true;
  }
#ifdef HY_HUANG_DECL
  if (type == HY_CL_HAIR_HUANG) {
    label = HY_LABEL_GLOSSY | HY_LABEL_REFLECT;
    return hy_huang_sample(cl, c, u, wo, f, pdf);
  }
#endif
  hy_hair_rt_sample(type, cl, c.I, u.xy, wo, f, pdf, label);
  return true;
}

/* bsdf_blur(): Filter Glossy. Reflection and transmission have none. */
void hy_hair_blur(uint type, inout Closure cl, float roughness)
{
  if (type == HY_CL_HAIR_CHIANG) {
    cl.alpha = max(roughness, cl.alpha);
    cl.energy_scale = max(roughness, cl.energy_scale);
    cl.fb.x = max(roughness, cl.fb.x);
  }
  else if (type == HY_CL_HAIR_HUANG) {
    cl.alpha = max(roughness, cl.alpha);
  }
}

/* bsdf_albedo() without the weight */
float3 hy_hair_albedo(uint type, Closure cl, ShadeCtx c)
{
  if (type == HY_CL_HAIR_CHIANG) {
    const float cos_theta_o = hy_cos_from_sin(dot(c.I, hy_safe_normalize(c.dPdu)));
    const float f = hy_fresnel_dielectric_cos(cos_theta_o * hy_cos_from_sin(cl.fb.z), cl.ior);
    return exp(-sqrt(cl.f0) * hy_hair_roughness_scale(cl.alpha)) + f;
  }
#ifdef HY_HUANG_DECL
  if (type == HY_CL_HAIR_HUANG) {
    float3 Y, Z;
    const float3 wi = hy_huang_frame(cl, c, Y, Z);
    const float3 wmi = float3(cl.energy_scale, 0.0f, hy_cos_from_sin(cl.energy_scale));
    float cos_t;
    const float f = hy_huang_fresnel(dot(wmi, wi), cl.ior, cos_t);
    const float3 wt = hy_huang_refract(wi, wmi, cos_t, 1.0f / cl.ior);
    const float3 A = exp(2.0f * cl.f0 * cos_t / (1.0f - wt.y * wt.y));
    return hy_safe_divide(A - 2.0f * f * A + f, 1.0f - f * A);
  }
#endif
  return 1.0f;
}

/* film/denoising_passes.h: Huang gives the tangent. */
float3 hy_hair_feature_normal(uint type, Closure cl, ShadeCtx c) { return type == HY_CL_HAIR_HUANG ? hy_safe_normalize(c.dPdu) : cl.N; }

#endif /* HAYATE_HAIR_HLSLI */
