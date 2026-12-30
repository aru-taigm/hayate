/* SPDX-FileCopyrightText: 2009-2010 Sony Pictures Imageworks Inc., et al. All Rights Reserved. (noise)
 * SPDX-FileCopyrightText: 2013 Inigo Quilez (voronoi)
 * SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Hayate authors
 *
 * SPDX-License-Identifier: Apache-2.0 AND BSD-3-Clause AND MIT
 *
 * Shader nodes, ported from the Cycles 5.2 kernel (kernel/svm, util). */
#ifndef HAYATE_NODES_HLSLI
#define HAYATE_NODES_HLSLI

#include "hayate_common.hlsli"

/* ---- util/math_base.h, util/math_float3.h ------------------------------ */

float hy_average(float3 v) { return (v.x + v.y + v.z) * (1.0f / 3.0f); }
float hy_max3(float3 v) { return max(max(v.x, v.y), v.z); }
float hy_min3(float3 v) { return min(min(v.x, v.y), v.z); }
float hy_fract(float x) { return x - floor(x); }
float hy_mix(float a, float b, float t) { return a + t * (b - a); }
float3 hy_mix(float3 a, float3 b, float t) { return a + t * (b - a); }
float hy_safe_divide(float a, float b) { return (b != 0.0f) ? a / b : 0.0f; }
float3 hy_safe_divide(float3 a, float3 b)
{
  return float3(hy_safe_divide(a.x, b.x), hy_safe_divide(a.y, b.y), hy_safe_divide(a.z, b.z));
}
float3 hy_safe_normalize(float3 a)
{
  const float t = length(a);
  return (t != 0.0f) ? a * (1.0f / t) : a;
}
float3 hy_safe_normalize_fallback(float3 a, float3 fallback)
{
  const float t = length(a);
  return (t != 0.0f) ? a * (1.0f / t) : fallback;
}
float hy_sign(float f) { return (f < 0.0f) ? -1.0f : 1.0f; }
/* C fmod: exact for |a| < |b|. */
float hy_fmod(float a, float b) { return a - b * trunc(a / b); }
float hy_compatible_pow(float x, float y)
{
  if (y == 0.0f) {
    return 1.0f;
  }
  if (x == 0.0f) {
    return 0.0f;
  }
  if (x < 0.0f) {
    return (hy_fmod(-y, 2.0f) == 0.0f) ? pow(-x, y) : -pow(-x, y);
  }
  return pow(x, y);
}
float hy_safe_pow(float a, float b)
{
  if (a < 0.0f && b != trunc(b)) {
    return 0.0f;
  }
  return hy_compatible_pow(a, b);
}
float hy_safe_log(float a, float b)
{
  return (a <= 0.0f || b <= 0.0f) ? 0.0f : hy_safe_divide(log(a), log(b));
}
float hy_smoothstep(float edge0, float edge1, float x)
{
  if (x < edge0) {
    return 0.0f;
  }
  if (x >= edge1) {
    return 1.0f;
  }
  const float t = (x - edge0) / (edge1 - edge0);
  return (3.0f - 2.0f * t) * (t * t);
}
float hy_smootherstep(float edge0, float edge1, float x)
{
  x = clamp(hy_safe_divide(x - edge0, edge1 - edge0), 0.0f, 1.0f);
  return x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
}
/* math_float3.h refract(): not the HLSL intrinsic. */
float3 hy_refract(float3 incident, float3 normal, float eta)
{
  const float k = 1.0f - eta * eta * (1.0f - dot(normal, incident) * dot(normal, incident));
  return (k < 0.0f) ? (float3)0.0f :
                      eta * incident - (eta * dot(normal, incident) + sqrt(k)) * normal;
}
float3 hy_rotate_around_axis(float3 p, float3 axis, float angle)
{
  const float costheta = cos(angle);
  const float sintheta = sin(angle);
  float3 r;
  r.x = ((costheta + (1 - costheta) * axis.x * axis.x) * p.x) +
        (((1 - costheta) * axis.x * axis.y - axis.z * sintheta) * p.y) +
        (((1 - costheta) * axis.x * axis.z + axis.y * sintheta) * p.z);
  r.y = (((1 - costheta) * axis.x * axis.y + axis.z * sintheta) * p.x) +
        ((costheta + (1 - costheta) * axis.y * axis.y) * p.y) +
        (((1 - costheta) * axis.y * axis.z - axis.x * sintheta) * p.z);
  r.z = (((1 - costheta) * axis.x * axis.z - axis.y * sintheta) * p.x) +
        (((1 - costheta) * axis.y * axis.z + axis.x * sintheta) * p.y) +
        ((costheta + (1 - costheta) * axis.z * axis.z) * p.z);
  return r;
}
/* util/transform.h euler_to_transform() */
float3x3 hy_euler_to_matrix(float3 euler)
{
  float3 c, s;
  sincos(euler, s, c);
  return float3x3(c.y * c.z, s.y * s.x * c.z - c.x * s.z, s.y * c.x * c.z + s.x * s.z,
                  c.y * s.z, s.y * s.x * s.z + c.x * c.z, s.y * c.x * s.z - s.x * c.z,
                  -s.y, c.y * s.x, c.y * c.x);
}

/* ---- svm/math_util.h ----------------------------------------------------- */

float hy_math_wrap(float value, float mx, float mn)
{
  const float range = mx - mn;
  return (range != 0.0f) ? value - (range * floor((value - mn) / range)) : mn;
}
float hy_math_pingpong(float a, float b)
{
  return (b != 0.0f) ? abs(hy_fract((a - b) / (b * 2.0f)) * b * 2.0f - b) : 0.0f;
}
float hy_math_smoothmin(float a, float b, float k)
{
  if (k != 0.0f) {
    const float h = max(k - abs(a - b), 0.0f) / k;
    return min(a, b) - h * h * h * k * (1.0f / 6.0f);
  }
  return min(a, b);
}
float hy_math_modulo(float a, float b) { return (b != 0.0f) ? hy_fmod(a, b) : 0.0f; }
float hy_math_floored_modulo(float a, float b) { return (b != 0.0f) ? a - floor(a / b) * b : 0.0f; }
float hy_math_atan2(float y, float x) { return (x == 0.0f && y == 0.0f) ? 0.0f : atan2(y, x); }
float hy_math_sign(float f) { return (f == 0.0f) ? 0.0f : hy_sign(f); }
float hy_math_compare(float a, float b, float c)
{
  return ((a == b) || (abs(a - b) <= max(c, 1.1920928955078125e-7f))) ? 1.0f : 0.0f;
}
float hy_math_inverse_sqrt(float f) { return (f > 0.0f) ? 1.0f / sqrt(f) : 0.0f; }

float3 hy_vmath_wrap(float3 v, float3 mx, float3 mn)
{
  const float3 a = v - mn, b = mx - mn;
  return float3(hy_math_floored_modulo(a.x, b.x), hy_math_floored_modulo(a.y, b.y), hy_math_floored_modulo(a.z, b.z)) + mn;
}
float3 hy_vmath_modulo(float3 a, float3 b)
{
  return float3(hy_math_modulo(a.x, b.x), hy_math_modulo(a.y, b.y), hy_math_modulo(a.z, b.z));
}
float3 hy_vmath_project(float3 v, float3 p)
{
  const float l = dot(p, p);
  return (l != 0.0f) ? (dot(v, p) / l) * p : (float3)0.0f;
}
float3 hy_vmath_reflect(float3 a, float3 b)
{
  b = hy_safe_normalize(b);
  return a - 2.0f * b * dot(a, b);
}
float3 hy_vmath_pow(float3 a, float3 b)
{
  return float3(hy_safe_pow(a.x, b.x), hy_safe_pow(a.y, b.y), hy_safe_pow(a.z, b.z));
}
float3 hy_vmath_sign(float3 v) { return float3(hy_math_sign(v.x), hy_math_sign(v.y), hy_math_sign(v.z)); }

/* ---- util/color.h ----------------------------------------------------------- */

float3 hy_rgb_to_hsv(float3 rgb)
{
  const float cmax = max(rgb.x, max(rgb.y, rgb.z));
  const float cmin = min(rgb.x, min(rgb.y, rgb.z));
  const float cdelta = cmax - cmin;
  float h = 0.0f, s = 0.0f;
  if (cmax != 0.0f) {
    s = cdelta / cmax;
  }
  if (s != 0.0f) {
    const float3 c = (cmax - rgb) / cdelta;
    if (rgb.x == cmax) {
      h = c.z - c.y;
    }
    else if (rgb.y == cmax) {
      h = 2.0f + c.x - c.z;
    }
    else {
      h = 4.0f + c.y - c.x;
    }
    h /= 6.0f;
    if (h < 0.0f) {
      h += 1.0f;
    }
  }
  return float3(h, s, cmax);
}
float3 hy_hsv_to_rgb(float3 hsv)
{
  float h = hsv.x;
  const float s = hsv.y, v = hsv.z;
  if (s == 0.0f) {
    return float3(v, v, v);
  }
  if (h == 1.0f) {
    h = 0.0f;
  }
  h *= 6.0f;
  const float i = floor(h);
  const float f = h - i;
  const float p = v * (1.0f - s);
  const float q = v * (1.0f - (s * f));
  const float t = v * (1.0f - (s * (1.0f - f)));
  if (i == 0.0f) {
    return float3(v, t, p);
  }
  if (i == 1.0f) {
    return float3(q, v, p);
  }
  if (i == 2.0f) {
    return float3(p, v, t);
  }
  if (i == 3.0f) {
    return float3(p, q, v);
  }
  if (i == 4.0f) {
    return float3(t, p, v);
  }
  return float3(v, p, q);
}
float3 hy_rgb_to_hsl(float3 rgb)
{
  const float cmax = max(rgb.x, max(rgb.y, rgb.z));
  const float cmin = min(rgb.x, min(rgb.y, rgb.z));
  const float l = min(1.0f, (cmax + cmin) / 2.0f);
  float h = 0.0f, s = 0.0f;
  if (cmax != cmin) {
    const float d = cmax - cmin;
    s = l > 0.5f ? d / (2.0f - cmax - cmin) : d / (cmax + cmin);
    if (cmax == rgb.x) {
      h = (rgb.y - rgb.z) / d + (rgb.y < rgb.z ? 6.0f : 0.0f);
    }
    else if (cmax == rgb.y) {
      h = (rgb.z - rgb.x) / d + 2.0f;
    }
    else {
      h = (rgb.x - rgb.y) / d + 4.0f;
    }
  }
  return float3(h / 6.0f, s, l);
}
float3 hy_hsl_to_rgb(float3 hsl)
{
  const float nr = clamp(abs(hsl.x * 6.0f - 3.0f) - 1.0f, 0.0f, 1.0f);
  const float ng = clamp(2.0f - abs(hsl.x * 6.0f - 2.0f), 0.0f, 1.0f);
  const float nb = clamp(2.0f - abs(hsl.x * 6.0f - 4.0f), 0.0f, 1.0f);
  const float chroma = (1.0f - abs(2.0f * hsl.z - 1.0f)) * hsl.y;
  return (float3(nr, ng, nb) - 0.5f) * chroma + hsl.z;
}
float hy_srgb_to_linear(float c)
{
  if (c < 0.04045f) {
    return (c < 0.0f) ? 0.0f : c * (1.0f / 12.92f);
  }
  return pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);
}
float3 hy_srgb_to_linear(float3 c)
{
  return float3(hy_srgb_to_linear(c.x), hy_srgb_to_linear(c.y), hy_srgb_to_linear(c.z));
}

/* ---- svm/color_util.h: mix node ---------------------------------------------- */

float3 hy_mix_blend(float t, float3 a, float3 b) { return hy_mix(a, b, t); }
float3 hy_mix_add(float t, float3 a, float3 b) { return hy_mix(a, a + b, t); }
float3 hy_mix_mul(float t, float3 a, float3 b) { return hy_mix(a, a * b, t); }
float3 hy_mix_screen(float t, float3 a, float3 b)
{
  return 1.0f - ((1.0f - t) + t * (1.0f - b)) * (1.0f - a);
}
float hy_mix_overlay1(float t, float a, float b)
{
  const float tm = 1.0f - t;
  return (a < 0.5f) ? a * (tm + 2.0f * t * b) : 1.0f - (tm + 2.0f * t * (1.0f - b)) * (1.0f - a);
}
float3 hy_mix_overlay(float t, float3 a, float3 b)
{
  return float3(hy_mix_overlay1(t, a.x, b.x), hy_mix_overlay1(t, a.y, b.y), hy_mix_overlay1(t, a.z, b.z));
}
float3 hy_mix_sub(float t, float3 a, float3 b) { return hy_mix(a, a - b, t); }
float hy_mix_div1(float t, float a, float b) { return (b != 0.0f) ? (1.0f - t) * a + t * a / b : a; }
float3 hy_mix_div(float t, float3 a, float3 b)
{
  return float3(hy_mix_div1(t, a.x, b.x), hy_mix_div1(t, a.y, b.y), hy_mix_div1(t, a.z, b.z));
}
float3 hy_mix_diff(float t, float3 a, float3 b) { return hy_mix(a, abs(a - b), t); }
float3 hy_mix_exclusion(float t, float3 a, float3 b)
{
  return max(hy_mix(a, a + b - 2.0f * a * b, t), 0.0f);
}
float3 hy_mix_dark(float t, float3 a, float3 b) { return hy_mix(a, min(a, b), t); }
float3 hy_mix_light(float t, float3 a, float3 b) { return hy_mix(a, max(a, b), t); }
float hy_mix_dodge1(float t, float a, float b)
{
  if (a == 0.0f) {
    return a;
  }
  const float tmp = 1.0f - t * b;
  return (tmp <= 0.0f) ? 1.0f : min(a / tmp, 1.0f);
}
float3 hy_mix_dodge(float t, float3 a, float3 b)
{
  return float3(hy_mix_dodge1(t, a.x, b.x), hy_mix_dodge1(t, a.y, b.y), hy_mix_dodge1(t, a.z, b.z));
}
float hy_mix_burn1(float t, float a, float b)
{
  const float tmp = (1.0f - t) + t * b;
  return (tmp <= 0.0f) ? 0.0f : clamp(1.0f - (1.0f - a) / tmp, 0.0f, 1.0f);
}
float3 hy_mix_burn(float t, float3 a, float3 b)
{
  return float3(hy_mix_burn1(t, a.x, b.x), hy_mix_burn1(t, a.y, b.y), hy_mix_burn1(t, a.z, b.z));
}
float3 hy_mix_hue(float t, float3 a, float3 b)
{
  const float3 hsv2 = hy_rgb_to_hsv(b);
  if (hsv2.y != 0.0f) {
    float3 hsv = hy_rgb_to_hsv(a);
    hsv.x = hsv2.x;
    return hy_mix(a, hy_hsv_to_rgb(hsv), t);
  }
  return a;
}
float3 hy_mix_sat(float t, float3 a, float3 b)
{
  float3 hsv = hy_rgb_to_hsv(a);
  if (hsv.y != 0.0f) {
    hsv.y = (1.0f - t) * hsv.y + t * hy_rgb_to_hsv(b).y;
    return hy_hsv_to_rgb(hsv);
  }
  return a;
}
float3 hy_mix_val(float t, float3 a, float3 b)
{
  float3 hsv = hy_rgb_to_hsv(a);
  hsv.z = (1.0f - t) * hsv.z + t * hy_rgb_to_hsv(b).z;
  return hy_hsv_to_rgb(hsv);
}
float3 hy_mix_color(float t, float3 a, float3 b)
{
  const float3 hsv2 = hy_rgb_to_hsv(b);
  if (hsv2.y != 0.0f) {
    float3 hsv = hy_rgb_to_hsv(a);
    hsv.xy = hsv2.xy;
    return hy_mix(a, hy_hsv_to_rgb(hsv), t);
  }
  return a;
}
float3 hy_mix_soft(float t, float3 a, float3 b)
{
  const float3 scr = 1.0f - (1.0f - b) * (1.0f - a);
  return (1.0f - t) * a + t * ((1.0f - a) * b * a + a * scr);
}
float3 hy_mix_linear(float t, float3 a, float3 b) { return a + t * (2.0f * b - 1.0f); }
float hy_mix_float(float t, float a, float b) { return a * (1.0f - t) + b * t; }
float3 hy_mix_vector(float t, float3 a, float3 b) { return a * (1.0f - t) + b * t; }
float3 hy_mix_vector_nu(float3 t, float3 a, float3 b) { return a * (1.0f - t) + b * t; }

float3 hy_node_hsv(float3 in_color, float hue, float sat, float val, float fac)
{
  float3 c = hy_rgb_to_hsv(in_color);
  c.x = hy_fract(c.x + hue + 0.5f);
  c.y = saturate(c.y * sat);
  c.z *= val;
  c = hy_hsv_to_rgb(c);
  return max(fac * c + (1.0f - fac) * in_color, 0.0f);
}
float3 hy_node_bright_contrast(float3 c, float brightness, float contrast)
{
  return max((1.0f + contrast) * c + (brightness - contrast * 0.5f), 0.0f);
}
float3 hy_node_gamma(float3 c, float gamma)
{
  if (gamma == 0.0f) {
    return (float3)1.0f;
  }
  return float3(c.x > 0.0f ? pow(c.x, gamma) : c.x, c.y > 0.0f ? pow(c.y, gamma) : c.y,
                c.z > 0.0f ? pow(c.z, gamma) : c.z);
}
float3 hy_node_invert(float3 c, float fac) { return fac * (1.0f - c) + (1.0f - fac) * c; }

/* ---- svm/map_range.h (without the final clamp node) ------------------------------ */

float hy_map_range_linear(float v, float fmin, float fmax, float tmin, float tmax)
{
  return (fmax != fmin) ? tmin + ((v - fmin) / (fmax - fmin)) * (tmax - tmin) : 0.0f;
}
float hy_map_range_stepped(float v, float fmin, float fmax, float tmin, float tmax, float steps)
{
  if (fmax == fmin) {
    return 0.0f;
  }
  float f = (v - fmin) / (fmax - fmin);
  f = (steps > 0.0f) ? floor(f * (steps + 1.0f)) / steps : 0.0f;
  return tmin + f * (tmax - tmin);
}
float hy_map_range_smoothstep(float v, float fmin, float fmax, float tmin, float tmax)
{
  if (fmax == fmin) {
    return 0.0f;
  }
  const float f = (fmin > fmax) ? 1.0f - hy_smoothstep(fmax, fmin, v) : hy_smoothstep(fmin, fmax, v);
  return tmin + f * (tmax - tmin);
}
float hy_map_range_smootherstep(float v, float fmin, float fmax, float tmin, float tmax)
{
  if (fmax == fmin) {
    return 0.0f;
  }
  const float f = (fmin > fmax) ? 1.0f - hy_smootherstep(fmax, fmin, v) :
                                  hy_smootherstep(fmin, fmax, v);
  return tmin + f * (tmax - tmin);
}
float hy_clamp_range(float v, float mn, float mx) { return (mn > mx) ? clamp(v, mx, mn) : clamp(v, mn, mx); }
float3 hy_vmap_range(float3 v, float3 fmin, float3 fmax, float3 tmin, float3 tmax, float3 steps, uint type, bool use_clamp)
{
  float3 f = hy_safe_divide(v - fmin, fmax - fmin);
  if (type == 1u) { /* STEPPED */
    f = float3(steps.x > 0.0f ? floor(f.x * (steps.x + 1.0f)) / steps.x : 0.0f,
               steps.y > 0.0f ? floor(f.y * (steps.y + 1.0f)) / steps.y : 0.0f,
               steps.z > 0.0f ? floor(f.z * (steps.z + 1.0f)) / steps.z : 0.0f);
  }
  else if (type == 2u) { /* SMOOTHSTEP */
    f = saturate(f);
    f = (3.0f - 2.0f * f) * (f * f);
  }
  else if (type == 3u) { /* SMOOTHERSTEP */
    f = saturate(f);
    f = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
  }
  float3 r = tmin + f * (tmax - tmin);
  if (use_clamp && type < 2u) {
    r = float3(hy_clamp_range(r.x, tmin.x, tmax.x), hy_clamp_range(r.y, tmin.y, tmax.y), hy_clamp_range(r.z, tmin.z, tmax.z));
  }
  return r;
}

/* ---- util/hash.h ------------------------------------------------------------------- */

#define hy_rot(x, k) (((x) << (k)) | ((x) >> (32 - (k))))
#define hy_hash_final(a, b, c) \
  c ^= b; c -= hy_rot(b, 14); \
  a ^= c; a -= hy_rot(c, 11); \
  b ^= a; b -= hy_rot(a, 25); \
  c ^= b; c -= hy_rot(b, 16); \
  a ^= c; a -= hy_rot(c, 4); \
  b ^= a; b -= hy_rot(a, 14); \
  c ^= b; c -= hy_rot(b, 24);
#define hy_hash_mix(a, b, c) \
  a -= c; a ^= hy_rot(c, 4); c += b; \
  b -= a; b ^= hy_rot(a, 6); a += c; \
  c -= b; c ^= hy_rot(b, 8); b += a; \
  a -= c; a ^= hy_rot(c, 16); c += b; \
  b -= a; b ^= hy_rot(a, 19); a += c; \
  c -= b; c ^= hy_rot(b, 4); b += a;

#define HY_HASH_DEFINE(T) \
  T hy_hash1(T kx) \
  { \
    T a, b, c; \
    a = b = c = (T)(0xdeadbeefu + (1u << 2u) + 13u); \
    a += kx; \
    hy_hash_final(a, b, c) \
    return c; \
  } \
  T hy_hash2(T kx, T ky) \
  { \
    T a, b, c; \
    a = b = c = (T)(0xdeadbeefu + (2u << 2u) + 13u); \
    b += ky; \
    a += kx; \
    hy_hash_final(a, b, c) \
    return c; \
  } \
  T hy_hash3(T kx, T ky, T kz) \
  { \
    T a, b, c; \
    a = b = c = (T)(0xdeadbeefu + (3u << 2u) + 13u); \
    c += kz; \
    b += ky; \
    a += kx; \
    hy_hash_final(a, b, c) \
    return c; \
  } \
  T hy_hash4(T kx, T ky, T kz, T kw) \
  { \
    T a, b, c; \
    a = b = c = (T)(0xdeadbeefu + (4u << 2u) + 13u); \
    a += kx; \
    b += ky; \
    c += kz; \
    hy_hash_mix(a, b, c) \
    a += kw; \
    hy_hash_final(a, b, c) \
    return c; \
  }
HY_HASH_DEFINE(uint)
HY_HASH_DEFINE(uint4)

float hy_uint_to_01(uint n) { return (float)n * (1.0f / 4294967295.0f); }
float hy_hash_f1(float k) { return hy_uint_to_01(hy_hash1(asuint(k))); }
float hy_hash_f2(float2 k) { return hy_uint_to_01(hy_hash2(asuint(k.x), asuint(k.y))); }
float hy_hash_f3(float3 k) { return hy_uint_to_01(hy_hash3(asuint(k.x), asuint(k.y), asuint(k.z))); }
float hy_hash_f4(float4 k)
{
  return hy_uint_to_01(hy_hash4(asuint(k.x), asuint(k.y), asuint(k.z), asuint(k.w)));
}
float2 hy_hash_i2_to_f2(int2 v)
{
  v = v * 1664525 + 1013904223;
  v.x += v.y * 1664525;
  v.y += v.x * 1664525;
  v = v ^ (v >> 16);
  v.x += v.y * 1664525;
  v.y += v.x * 1664525;
  return (float2)(v & 0x7FFFFFFF) * (1.0f / 2147483647.0f);
}
float3 hy_hash_i3_to_f3(int3 v)
{
  v = v * 1664525 + 1013904223;
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v = v ^ (v >> 16);
  v.x += v.y * v.z;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  return (float3)(v & 0x7FFFFFFF) * (1.0f / 2147483647.0f);
}
float3 hy_hash_i2_to_f3(int2 k) { return hy_hash_i3_to_f3(int3(k, 0)); }

/* ---- svm/white_noise.h ---------------------------------------------------------------- */

float hy_white_noise1(float w) { return hy_hash_f1(w); }
float hy_white_noise2(float3 v) { return hy_hash_f2(v.xy); }
float hy_white_noise3(float3 v) { return hy_hash_f3(v); }
float hy_white_noise4(float3 v, float w) { return hy_hash_f4(float4(v, w)); }
float3 hy_white_noise1_color(float w)
{
  return float3(hy_hash_f1(w), hy_hash_f2(float2(w, 1.0f)), hy_hash_f2(float2(w, 2.0f)));
}
float3 hy_white_noise2_color(float3 v)
{
  return float3(hy_hash_f2(v.xy), hy_hash_f3(float3(v.xy, 1.0f)), hy_hash_f3(float3(v.xy, 2.0f)));
}
float3 hy_white_noise3_color(float3 v)
{
  return float3(hy_hash_f3(v), hy_hash_f4(float4(v, 1.0f)), hy_hash_f4(float4(v, 2.0f)));
}
float3 hy_white_noise4_color(float3 v, float w)
{
  return float3(hy_hash_f4(float4(v, w)), hy_hash_f4(float4(v.z, v.x, w, v.y)), hy_hash_f4(float4(w, v.z, v.y, v.x)));
}

/* ---- svm/noise.h -------------------------------------------------------------------------- */

float2 hy_fade(float2 t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
float3 hy_fade(float3 t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
float4 hy_fade(float4 t) { return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f); }
/* negate_if(v, h & (1 << bit)) */
float4 hy_negate_bit(float4 v, uint4 h, uint bit)
{
  return asfloat(asuint(v) ^ ((h << (31u - bit)) & 0x80000000u));
}

float hy_grad1(uint hash, float x)
{
  const uint h = hash & 15u;
  const float g = 1.0f + (float)(h & 7u);
  return ((h & 8u) ? -g : g) * x;
}
float hy_perlin(float x)
{
  const float fl = floor(x);
  const int X = (int)fl;
  const float f = x - fl;
  const float u = f * f * f * (f * (f * 6.0f - 15.0f) + 10.0f);
  return hy_mix(hy_grad1(hy_hash1((uint)X), f), hy_grad1(hy_hash1((uint)(X + 1)), f - 1.0f), u);
}
float hy_perlin(float2 p)
{
  const float2 fl = floor(p);
  const uint2 X = (uint2)(int2)fl;
  const float2 f = p - fl;
  const float2 u = hy_fade(f);
  const uint4 kx = uint4(X.x, X.x + 1u, X.x, X.x + 1u);
  const uint4 ky = uint4(X.y, X.y, X.y + 1u, X.y + 1u);
  const float4 x = float4(f.x, f.x - 1.0f, f.x, f.x - 1.0f);
  const float4 y = float4(f.y, f.y, f.y - 1.0f, f.y - 1.0f);
  const uint4 h = hy_hash2(kx, ky);
  const bool4 lt4 = (h & 4u) == 0u;
  const float4 a = select(lt4, x, y);
  const float4 b = 2.0f * select(lt4, y, x);
  const float4 g = hy_negate_bit(a, h, 0u) + hy_negate_bit(b, h, 1u);
  const float2 gx = g.xz * (1.0f - u.x) + g.yw * u.x;
  return gx.x * (1.0f - u.y) + gx.y * u.y;
}
float4 hy_grad3(uint4 h, float4 x, float4 y, float z)
{
  /* u = h < 8 ? x : y;  v = h < 4 ? y : (h == 12 || h == 14) ? x : z (h & 15) */
  const float4 u = select((h & 8u) == 0u, x, y);
  const float4 vt = select((h & 13u) == 12u, x, (float4)z);
  const float4 v = select((h & 12u) == 0u, y, vt);
  return hy_negate_bit(u, h, 0u) + hy_negate_bit(v, h, 1u);
}
float hy_perlin(float3 p)
{
  const float3 fl = floor(p);
  const uint3 X = (uint3)(int3)fl;
  const float3 f = p - fl;
  const float3 u = hy_fade(f);
  const uint4 kx = uint4(X.x, X.x + 1u, X.x, X.x + 1u);
  const uint4 ky = uint4(X.y, X.y, X.y + 1u, X.y + 1u);
  const float4 x = float4(f.x, f.x - 1.0f, f.x, f.x - 1.0f);
  const float4 y = float4(f.y, f.y, f.y - 1.0f, f.y - 1.0f);
  const float4 g0 = hy_grad3(hy_hash3(kx, ky, (uint4)X.z), x, y, f.z);
  const float4 g1 = hy_grad3(hy_hash3(kx, ky, (uint4)(X.z + 1u)), x, y, f.z - 1.0f);
  const float4 g = g0 * (1.0f - u.z) + g1 * u.z;
  const float2 gx = g.xz * (1.0f - u.x) + g.yw * u.x;
  return gx.x * (1.0f - u.y) + gx.y * u.y;
}
float4 hy_grad4(uint4 h, float4 x, float4 y, float z, float w)
{
  h &= 31u;
  const float4 u = select(h < 24u, x, y);
  const float4 v = select(h < 16u, y, (float4)z);
  const float4 s = select(h < 8u, (float4)z, (float4)w);
  return hy_negate_bit(u, h, 0u) + hy_negate_bit(v, h, 1u) + hy_negate_bit(s, h, 2u);
}
float hy_perlin(float4 p)
{
  const float4 fl = floor(p);
  const uint4 X = (uint4)(int4)fl;
  const float4 f = p - fl;
  const float4 u = hy_fade(f);
  const uint4 kx = uint4(X.x, X.x + 1u, X.x, X.x + 1u);
  const uint4 ky = uint4(X.y, X.y, X.y + 1u, X.y + 1u);
  const float4 x = float4(f.x, f.x - 1.0f, f.x, f.x - 1.0f);
  const float4 y = float4(f.y, f.y, f.y - 1.0f, f.y - 1.0f);
  const uint4 z0 = X.z, z1 = X.z + 1u, w0 = X.w, w1 = X.w + 1u;
  const float4 g00 = hy_grad4(hy_hash4(kx, ky, z0, w0), x, y, f.z, f.w);
  const float4 g10 = hy_grad4(hy_hash4(kx, ky, z1, w0), x, y, f.z - 1.0f, f.w);
  const float4 g01 = hy_grad4(hy_hash4(kx, ky, z0, w1), x, y, f.z, f.w - 1.0f);
  const float4 g11 = hy_grad4(hy_hash4(kx, ky, z1, w1), x, y, f.z - 1.0f, f.w - 1.0f);
  const float4 g = lerp(lerp(g00, g10, u.z), lerp(g01, g11, u.z), u.w);
  const float2 gx = g.xz * (1.0f - u.x) + g.yw * u.x;
  return gx.x * (1.0f - u.y) + gx.y * u.y;
}

/* Repeats every 100000 on each axis like Cycles. */
template<typename T> T hy_noise_wrap(T p)
{
  return p - 100000.0f * trunc(p * 1e-5f) + 0.5f * (T)(abs(p) >= 1000000.0f);
}
float hy_snoise(float p) { return 0.2500f * hy_perlin(hy_noise_wrap<float>(p)); }
float hy_snoise(float2 p) { return 0.6616f * hy_perlin(hy_noise_wrap<float2>(p)); }
float hy_snoise(float3 p) { return 0.9820f * hy_perlin(hy_noise_wrap<float3>(p)); }
float hy_snoise(float4 p) { return 0.8344f * hy_perlin(hy_noise_wrap<float4>(p)); }

/* ---- svm/fractal_noise.h ------------------------------------------------------------------- */

#define HY_NOISE_MULTIFRACTAL 0u
#define HY_NOISE_FBM 1u
#define HY_NOISE_HYBRID_MULTIFRACTAL 2u
#define HY_NOISE_RIDGED_MULTIFRACTAL 3u
#define HY_NOISE_HETERO_TERRAIN 4u

template<typename T> float hy_noise_fbm(T p, float detail, float roughness, float lacunarity, bool normalize)
{
  /* One loop for the whole octaves and the fractional one: a single perlin body. */
  const int n = (int)detail;
  const float rmd = detail - floor(detail);
  const int last = (rmd != 0.0f) ? n + 1 : n;
  float fscale = 1.0f, amp = 1.0f, maxamp = 0.0f, sum = 0.0f;
  float prev_sum = 0.0f, prev_maxamp = 1.0f;
  [loop] for (int i = 0; i <= last; i++) {
    prev_sum = sum;
    prev_maxamp = maxamp;
    sum += hy_snoise(fscale * p) * amp;
    maxamp += amp;
    amp *= roughness;
    fscale *= lacunarity;
  }
  if (rmd != 0.0f) {
    return normalize ? hy_mix(0.5f * prev_sum / prev_maxamp + 0.5f, 0.5f * sum / maxamp + 0.5f, rmd) :
                       hy_mix(prev_sum, sum, rmd);
  }
  return normalize ? 0.5f * sum / maxamp + 0.5f : sum;
}
template<typename T> float hy_noise_multi_fractal(T p, float detail, float roughness, float lacunarity)
{
  float value = 1.0f, pwr = 1.0f;
  const int n = (int)detail;
  [loop] for (int i = 0; i <= n; i++) {
    value *= (pwr * hy_snoise(p) + 1.0f);
    pwr *= roughness;
    p *= lacunarity;
  }
  const float rmd = detail - floor(detail);
  if (rmd != 0.0f) {
    value *= (rmd * pwr * hy_snoise(p) + 1.0f);
  }
  return value;
}
template<typename T> float hy_noise_hetero_terrain(T p, float detail, float roughness, float lacunarity, float offset)
{
  float pwr = roughness;
  float value = offset + hy_snoise(p);
  p *= lacunarity;
  const int n = (int)detail;
  [loop] for (int i = 1; i <= n; i++) {
    value += (hy_snoise(p) + offset) * pwr * value;
    pwr *= roughness;
    p *= lacunarity;
  }
  const float rmd = detail - floor(detail);
  if (rmd != 0.0f) {
    value += rmd * ((hy_snoise(p) + offset) * pwr * value);
  }
  return value;
}
template<typename T>
float hy_noise_hybrid_multi_fractal(T p, float detail, float roughness, float lacunarity, float offset, float gain)
{
  float pwr = 1.0f, value = 0.0f, weight = 1.0f;
  const int n = (int)detail;
  [loop] for (int i = 0; (weight > 0.001f) && (i <= n); i++) {
    weight = min(weight, 1.0f);
    const float signal = (hy_snoise(p) + offset) * pwr;
    pwr *= roughness;
    value += weight * signal;
    weight *= gain * signal;
    p *= lacunarity;
  }
  const float rmd = detail - floor(detail);
  if ((rmd != 0.0f) && (weight > 0.001f)) {
    weight = min(weight, 1.0f);
    value += rmd * weight * ((hy_snoise(p) + offset) * pwr);
  }
  return value;
}
template<typename T>
float hy_noise_ridged_multi_fractal(T p, float detail, float roughness, float lacunarity, float offset, float gain)
{
  float pwr = roughness;
  float signal = offset - abs(hy_snoise(p));
  signal *= signal;
  float value = signal;
  float weight = 1.0f;
  const int n = (int)detail;
  [loop] for (int i = 1; i <= n; i++) {
    p *= lacunarity;
    weight = saturate(signal * gain);
    signal = offset - abs(hy_snoise(p));
    signal *= signal;
    signal *= weight;
    value += signal * pwr;
    pwr *= roughness;
  }
  return value;
}

/* ---- svm/noisetex.h -------------------------------------------------------------------------- */

template<uint TYPE, bool NORMALIZE, typename T>
float hy_noise_select(T p, float detail, float roughness, float lacunarity, float offset, float gain)
{
  if (TYPE == HY_NOISE_MULTIFRACTAL) {
    return hy_noise_multi_fractal<T>(p, detail, roughness, lacunarity);
  }
  if (TYPE == HY_NOISE_HYBRID_MULTIFRACTAL) {
    return hy_noise_hybrid_multi_fractal<T>(p, detail, roughness, lacunarity, offset, gain);
  }
  if (TYPE == HY_NOISE_RIDGED_MULTIFRACTAL) {
    return hy_noise_ridged_multi_fractal<T>(p, detail, roughness, lacunarity, offset, gain);
  }
  if (TYPE == HY_NOISE_HETERO_TERRAIN) {
    return hy_noise_hetero_terrain<T>(p, detail, roughness, lacunarity, offset);
  }
  return hy_noise_fbm<T>(p, detail, roughness, lacunarity, NORMALIZE);
}

/* Distortion of the noise coordinate. The offsets are random_float*_offset(seed) of noisetex.h. */
static const float hy_noise_ofs1[3] = {158.24258422851562f, 114.83605194091797f, 188.4886932373047f};
static const float4 hy_noise_ofs[6] = {
  float4(186.03128051757812f, 114.9559555053711f, 154.447509765625f, 142.50491333007812f),
  float4(199.83999633789062f, 162.2926025390625f, 154.04823303222656f, 142.26760864257812f),
  float4(111.63384246826172f, 157.369384765625f, 199.08810424804688f, 178.43612670898438f),
  float4(165.44528198242188f, 162.76821899414062f, 193.40841674804688f, 145.25550842285156f),
  float4(155.58091735839844f, 177.15463256835938f, 138.14002990722656f, 180.18572998046875f),
  float4(188.85379028320312f, 132.6776885986328f, 162.05215454101562f, 185.26815795898438f)};

float hy_noise_distort(float p, float d) { return p + hy_snoise(p + hy_noise_ofs1[0]) * d; }
float2 hy_noise_distort(float2 p, float d)
{
  return p + float2(hy_snoise(p + hy_noise_ofs[0].xy), hy_snoise(p + hy_noise_ofs[1].xy)) * d;
}
float3 hy_noise_distort(float3 p, float d)
{
  float3 r;
  [loop] for (uint i = 0; i < 3; i++) {
    r[i] = hy_snoise(p + hy_noise_ofs[i].xyz);
  }
  return p + r * d;
}
float4 hy_noise_distort(float4 p, float d)
{
  float4 r;
  [loop] for (uint i = 0; i < 4; i++) {
    r[i] = hy_snoise(p + hy_noise_ofs[i]);
  }
  return p + r * d;
}

/* Batches of 3D fBM (compiler/ir.py, batch_noise). A material adds the positions that are needed, hy_noise_run() evaluates them all in one loop
 * with a single perlin body and leaves the results in hy_nr[]. Same arithmetic as hy_noise_fbm(). The material defines HY_NOISE_CONSTS
 * (octaves - 1 + 64 if normalized, roughness, lacunarity, fraction of the last octave), HY_NOISE_N and HY_NOISE_Q (longest batch). */
#ifdef HY_NOISE_N
static const float4 hy_nc[HY_NOISE_N] = {HY_NOISE_CONSTS};
static float hy_nr[HY_NOISE_N];
static float4 hy_nq[HY_NOISE_Q];
static uint hy_nn = 0;
void hy_noise_add(uint k, float3 p) { hy_nq[hy_nn] = float4(p, asfloat(k)); hy_nn++; }
void hy_noise_run()
{
  const uint n = hy_nn;
  uint r = 0, k = 0;
  int i = 0, last = -1;
  float3 p = 0.0f;
  float4 c = 0.0f;
  float fscale = 1.0f, amp = 1.0f, maxamp = 0.0f, sum = 0.0f, prev_sum = 0.0f, prev_maxamp = 1.0f;
  bool norm = false;
  hy_nn = 0;
  [loop] while (true) {
    if (i > last) {                    /* next request */
      if (r >= n) break;
      const float4 q = hy_nq[r];
      r++;
      p = q.xyz;
      k = asuint(q.w);
      c = hy_nc[k];
      norm = c.x >= 64.0f;
      last = (int)c.x & 63;
      i = 0;
      fscale = 1.0f; amp = 1.0f; maxamp = 0.0f; sum = 0.0f;
    }
    prev_sum = sum;
    prev_maxamp = maxamp;
    sum += hy_snoise(fscale * p) * amp;
    maxamp += amp;
    amp *= c.y;
    fscale *= c.z;
    i++;
    if (i > last) {
      if (c.w != 0.0f) {
        hy_nr[k] = norm ? hy_mix(0.5f * prev_sum / prev_maxamp + 0.5f, 0.5f * sum / maxamp + 0.5f, c.w) : hy_mix(prev_sum, sum, c.w);
      }
      else {
        hy_nr[k] = norm ? 0.5f * sum / maxamp + 0.5f : sum;
      }
    }
  }
}
#endif

/* ---- svm/voronoi.h ------------------------------------------------------------------------------ */

#define HY_VORONOI_F1 0u
#define HY_VORONOI_F2 1u
#define HY_VORONOI_SMOOTH_F1 2u
#define HY_VORONOI_EUCLIDEAN 0u
#define HY_VORONOI_MANHATTAN 1u
#define HY_VORONOI_CHEBYCHEV 2u
#define HY_VORONOI_MINKOWSKI 3u

struct HyVoronoi {
  float distance;
  float3 color;
  float3 position;
  float w;        /* 4th coordinate of the position (1D and 4D) */
};

float hy_reduce_add(float v) { return v; }
float hy_reduce_max(float v) { return v; }
float hy_reduce_add(float4 v) { return v.x + v.y + v.z + v.w; }
float hy_reduce_max(float4 v) { return max(max(v.x, v.y), max(v.z, v.w)); }
float hy_reduce_add(float2 v) { return v.x + v.y; }
float hy_reduce_add(float3 v) { return v.x + v.y + v.z; }
float hy_reduce_max(float2 v) { return max(v.x, v.y); }
float hy_reduce_max(float3 v) { return max(max(v.x, v.y), v.z); }
float2 hy_cell_hash(int2 c) { return hy_hash_i2_to_f2(c); }
float3 hy_cell_hash(int3 c) { return hy_hash_i3_to_f3(c); }
float3 hy_cell_color(int2 c) { return hy_hash_i2_to_f3(c); }
float3 hy_cell_color(int3 c) { return hy_hash_i3_to_f3(c); }
float3 hy_pad3(float2 v) { return float3(v, 0.0f); }
float3 hy_pad3(float3 v) { return v; }
float3 hy_pad3(float v) { return 0.0f; }
float3 hy_pad3(float4 v) { return v.xyz; }
float hy_posw(float v) { return v; }
float hy_posw(float2 v) { return 0.0f; }
float hy_posw(float3 v) { return 0.0f; }
float hy_posw(float4 v) { return v.w; }
/* util/hash.h: 1D hashes the float cell position, 4D is PCG. */
float4 hy_hash_i4_to_f4(int4 v)
{
  v = v * 1664525 + 1013904223;
  v.x += v.y * v.w;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v.w += v.y * v.z;
  v = v ^ (v >> 16);
  v.x += v.y * v.w;
  v.y += v.z * v.x;
  v.z += v.x * v.y;
  v.w += v.y * v.z;
  return (float4)(v & 0x7FFFFFFF) * (1.0f / 2147483647.0f);
}
float hy_cell_hash(int c) { return hy_hash_f1((float)c); }
float4 hy_cell_hash(int4 c) { return hy_hash_i4_to_f4(c); }
float3 hy_cell_color(int c) { return float3(hy_hash_f1((float)c), hy_hash_f2(float2((float)c, 1.0f)), hy_hash_f2(float2((float)c, 2.0f))); }
float3 hy_cell_color(int4 c) { return hy_hash_i4_to_f4(c).xyz; }

template<uint METRIC, typename T> float hy_voronoi_distance(T a, T b, float exponent)
{
  if (METRIC == HY_VORONOI_EUCLIDEAN) {
    return length(a - b);
  }
  if (METRIC == HY_VORONOI_MANHATTAN) {
    return hy_reduce_add(abs(a - b));
  }
  if (METRIC == HY_VORONOI_CHEBYCHEV) {
    return hy_reduce_max(abs(a - b));
  }
  return pow(hy_reduce_add(pow(abs(a - b), (T)exponent)), 1.0f / exponent);
}
template<uint METRIC, typename T> float hy_voronoi_bound(T a, T b, float exponent)
{
  if (METRIC == HY_VORONOI_EUCLIDEAN) {
    return dot(a - b, a - b);
  }
  if (METRIC == HY_VORONOI_MINKOWSKI) {
    return hy_reduce_add(pow(abs(a - b), (T)exponent));
  }
  return hy_voronoi_distance<METRIC, T>(a, b, exponent);
}

/* Offset of cell i, x fastest, range -r..r. */
int2 hy_cell(int i, int r, int2 tag)
{
  const int n = 2 * r + 1;
  return int2(i % n, i / n) - r;
}
int3 hy_cell(int i, int r, int3 tag)
{
  const int n = 2 * r + 1;
  return int3(i % n, (i / n) % n, i / (n * n)) - r;
}
int hy_cell(int i, int r, int tag) { return i - r; }
int4 hy_cell(int i, int r, int4 tag)
{
  const int n = 2 * r + 1;
  return int4(i % n, (i / n) % n, (i / (n * n)) % n, i / (n * n * n)) - r;
}
#define HY_CELLS(IT, n) ((sizeof(IT) == 4) ? (n) : (sizeof(IT) == 8) ? (n) * (n) : (sizeof(IT) == 12) ? (n) * (n) * (n) : (n) * (n) * (n) * (n))

template<uint METRIC, typename T, typename IT> HyVoronoi hy_voronoi_f1(T coord, float randomness, float exponent)
{
  const T cell_f = floor(coord);
  const T local = coord - cell_f;
  const IT cell = (IT)cell_f;
  float min_distance = HY_FLT_MAX;
  IT target_offset = (IT)0;
  T target = (T)0.0f;
  const IT tag = (IT)0;
  [loop] for (int i = 0; i < HY_CELLS(IT, 3); i++) {
    const IT ofs = hy_cell(i, 1, tag);
    const T pt = (T)ofs + hy_cell_hash(cell + ofs) * randomness;
    const float d = hy_voronoi_bound<METRIC, T>(pt, local, exponent);
    if (d < min_distance) {
      target_offset = ofs;
      min_distance = d;
      target = pt;
    }
  }
  HyVoronoi o;
  o.distance = hy_voronoi_distance<METRIC, T>(target, local, exponent);
  o.color = hy_cell_color(cell + target_offset);
  o.position = hy_pad3(target + cell_f);
  o.w = hy_posw(target + cell_f);
  return o;
}
template<uint METRIC, typename T, typename IT> HyVoronoi hy_voronoi_f2(T coord, float randomness, float exponent)
{
  const T cell_f = floor(coord);
  const T local = coord - cell_f;
  const IT cell = (IT)cell_f;
  float d1 = HY_FLT_MAX, d2 = HY_FLT_MAX;
  IT o1 = (IT)0, o2 = (IT)0;
  T p1 = (T)0.0f, p2 = (T)0.0f;
  const IT tag = (IT)0;
  [loop] for (int i = 0; i < HY_CELLS(IT, 3); i++) {
    const IT ofs = hy_cell(i, 1, tag);
    const T pt = (T)ofs + hy_cell_hash(cell + ofs) * randomness;
    const float d = hy_voronoi_distance<METRIC, T>(pt, local, exponent);
    if (d < d1) {
      d2 = d1; d1 = d;
      o2 = o1; o1 = ofs;
      p2 = p1; p1 = pt;
    }
    else if (d < d2) {
      d2 = d;
      o2 = ofs;
      p2 = pt;
    }
  }
  HyVoronoi o;
  o.distance = d2;
  o.color = hy_cell_color(cell + o2);
  o.position = hy_pad3(p2 + cell_f);
  o.w = hy_posw(p2 + cell_f);
  return o;
}
template<uint METRIC, typename T, typename IT>
HyVoronoi hy_voronoi_smooth_f1(T coord, float randomness, float exponent, float smoothness)
{
  const T cell_f = floor(coord);
  const T local = coord - cell_f;
  const IT cell = (IT)cell_f;
  float smooth_distance = 0.0f;
  float3 smooth_color = 0.0f;
  T smooth_position = (T)0.0f;
  const IT tag = (IT)0;
  [loop] for (int i = 0; i < HY_CELLS(IT, 5); i++) {
    const IT ofs = hy_cell(i, 2, tag);
    /* A cell whose points are all farther than smooth_distance + smoothness gets h = 0: skip it
     * (exact). The largest component of the offset bounds every metric from below, except for
     * Minkowski with an exponent < 1, where it still holds (norms only grow). */
    const T lo = max((T)ofs - local, local - ((T)ofs + randomness));
    if (i > 0 && hy_reduce_max(lo) > smooth_distance + smoothness) {
      continue;
    }
    const T rnd = hy_cell_hash(cell + ofs);
    const T pt = (T)ofs + rnd * randomness;
    const float d = hy_voronoi_distance<METRIC, T>(pt, local, exponent);
    const float h = (i == 0) ? 1.0f :
                               hy_smoothstep(0.0f, 1.0f, 0.5f + 0.5f * (smooth_distance - d) / smoothness);
    float corr = smoothness * h * (1.0f - h);
    smooth_distance = hy_mix(smooth_distance, d, h) - corr;
    corr /= 1.0f + 3.0f * smoothness;
    smooth_color = hy_mix(smooth_color, hy_cell_color(cell + ofs), h) - corr;
    smooth_position = smooth_position + h * (pt - smooth_position) - corr;
  }
  HyVoronoi o;
  o.distance = smooth_distance;
  o.color = smooth_color;
  o.position = hy_pad3(cell_f + smooth_position);
  o.w = hy_posw(cell_f + smooth_position);
  return o;
}
float hy_voronoi_edge_1d(float coord, float randomness)
{
  const float cell = floor(coord);
  const float local = coord - cell;
  const float mid = hy_hash_f1(cell) * randomness;
  const float left = -1.0f + hy_hash_f1(cell - 1.0f) * randomness;
  const float right = 1.0f + hy_hash_f1(cell + 1.0f) * randomness;
  return min(abs((mid + left) / 2.0f - local), abs((mid + right) / 2.0f - local));
}
template<typename T, typename IT> float hy_voronoi_edge(T coord, float randomness)
{
  if (sizeof(T) == 4) {
    return hy_voronoi_edge_1d(hy_posw(coord), randomness);
  }
  const T cell_f = floor(coord);
  const T local = coord - cell_f;
  const IT cell = (IT)cell_f;
  T closest = (T)0.0f;
  float min_distance = HY_FLT_MAX;
  const IT tag = (IT)0;
  int i;
  [loop] for (i = 0; i < HY_CELLS(IT, 3); i++) {
    const IT ofs = hy_cell(i, 1, tag);
    const T v = (T)ofs + hy_cell_hash(cell + ofs) * randomness - local;
    const float d = dot(v, v);
    if (d < min_distance) {
      min_distance = d;
      closest = v;
    }
  }
  min_distance = HY_FLT_MAX;
  [loop] for (i = 0; i < HY_CELLS(IT, 3); i++) {
    const IT ofs = hy_cell(i, 1, tag);
    const T v = (T)ofs + hy_cell_hash(cell + ofs) * randomness - local;
    const T perp = v - closest;
    const float l = dot(perp, perp);
    if (l > 0.0001f) {
      min_distance = min(min_distance, dot((closest + v) / 2.0f, perp / sqrt(l)));
    }
  }
  return min_distance;
}
template<typename T, typename IT> float hy_voronoi_n_sphere_radius(T coord, float randomness)
{
  const T cell_f = floor(coord);
  const T local = coord - cell_f;
  const IT cell = (IT)cell_f;
  T closest = (T)0.0f, closest2 = (T)0.0f;
  IT closest_ofs = (IT)0;
  float min_distance = HY_FLT_MAX;
  const IT tag = (IT)0;
  int i;
  [loop] for (i = 0; i < HY_CELLS(IT, 3); i++) {
    const IT ofs = hy_cell(i, 1, tag);
    const T pt = (T)ofs + hy_cell_hash(cell + ofs) * randomness;
    const float d = dot(pt - local, pt - local);
    if (d < min_distance) {
      min_distance = d;
      closest = pt;
      closest_ofs = ofs;
    }
  }
  min_distance = HY_FLT_MAX;
  [loop] for (i = 0; i < HY_CELLS(IT, 3); i++) {
    if (i == HY_CELLS(IT, 3) / 2) {
      continue;
    }
    const IT ofs = hy_cell(i, 1, tag) + closest_ofs;
    const T pt = (T)ofs + hy_cell_hash(cell + ofs) * randomness;
    const float d = dot(closest - pt, closest - pt);
    if (d < min_distance) {
      min_distance = d;
      closest2 = pt;
    }
  }
  return length(closest2 - closest) / 2.0f;
}

template<uint FEATURE, uint METRIC, typename T, typename IT>
HyVoronoi hy_voronoi_octave(T coord, float smoothness, float exponent, float randomness)
{
  if (FEATURE == HY_VORONOI_F2) {
    return hy_voronoi_f2<METRIC, T, IT>(coord, randomness, exponent);
  }
  if (FEATURE == HY_VORONOI_SMOOTH_F1) {
    if (smoothness != 0.0f) {
      return hy_voronoi_smooth_f1<METRIC, T, IT>(coord, randomness, exponent, smoothness);
    }
  }
  return hy_voronoi_f1<METRIC, T, IT>(coord, randomness, exponent);
}
/* coord = Vector * Scale (first two components in 2D). The other inputs are the raw sockets. */
template<uint FEATURE, uint METRIC, bool NORMALIZE, typename T, typename IT>
HyVoronoi hy_tex_voronoi(T coord, float scale_in, float detail, float roughness, float lacunarity,
                         float smoothness, float exponent, float randomness)
{
  detail = clamp(detail, 0.0f, 15.0f);
  roughness = saturate(roughness);
  randomness = saturate(randomness);
  smoothness = clamp(smoothness / 2.0f, 0.0f, 0.5f);
  const float max_distance = hy_voronoi_distance<METRIC, T>((T)0.0f, (T)(0.5f + 0.5f * randomness), exponent) *
                             ((FEATURE == HY_VORONOI_F2) ? 2.0f : 1.0f);
  HyVoronoi o;
  float max_amplitude = 1.0f;
  if (detail == 0.0f || roughness == 0.0f) {
    o = hy_voronoi_octave<FEATURE, METRIC, T, IT>(coord, smoothness, exponent, randomness);
  }
  else {
    float amplitude = 1.0f, scale = 1.0f;
    max_amplitude = 0.0f;
    o.distance = 0.0f;
    o.color = 0.0f;
    o.position = 0.0f;
    o.w = 0.0f;
    const int n = (int)ceil(detail);
    [loop] for (int i = 0; i <= n; i++) {
      const float remainder = ((float)i <= detail) ? 1.0f : detail - floor(detail);
      if (remainder == 0.0f) {
        break;
      }
      const HyVoronoi v = hy_voronoi_octave<FEATURE, METRIC, T, IT>(coord * scale, smoothness, exponent, randomness);
      max_amplitude = hy_mix(max_amplitude, max_amplitude + amplitude, remainder);
      o.distance = hy_mix(o.distance, o.distance + v.distance * amplitude, remainder);
      o.color = hy_mix(o.color, o.color + v.color * amplitude, remainder);
      o.position = hy_mix(o.position, hy_mix(o.position, v.position / scale, amplitude), remainder);
      o.w = hy_mix(o.w, hy_mix(o.w, v.w / scale, amplitude), remainder);
      scale *= lacunarity;
      amplitude *= roughness;
    }
  }
  if (NORMALIZE) {
    o.distance /= max_amplitude * max_distance;
    o.color /= max_amplitude;
  }
  o.position = (scale_in != 0.0f) ? o.position / scale_in : (float3)0.0f;
  o.w = (scale_in != 0.0f) ? o.w / scale_in : 0.0f;
  return o;
}
template<bool NORMALIZE, typename T, typename IT>
float hy_tex_voronoi_edge(T coord, float detail, float roughness, float lacunarity, float randomness)
{
  detail = clamp(detail, 0.0f, 15.0f);
  roughness = saturate(roughness);
  randomness = saturate(randomness);
  const float max_distance = 0.5f + 0.5f * randomness;
  float max_amplitude = max_distance;
  float distance = 8.0f;
  if (detail == 0.0f || roughness == 0.0f) {
    distance = hy_voronoi_edge<T, IT>(coord, randomness);
  }
  else {
    float amplitude = 1.0f, scale = 1.0f;
    const int n = (int)ceil(detail);
    [loop] for (int i = 0; i <= n; i++) {
      const float d = hy_voronoi_edge<T, IT>(coord * scale, randomness);
      const float a = hy_mix(max_amplitude, max_distance / scale, amplitude);
      const float l = hy_mix(distance, min(distance, d / scale), amplitude);
      if ((float)i <= detail) {
        max_amplitude = a;
        distance = l;
        scale *= lacunarity;
        amplitude *= roughness;
      }
      else {
        const float remainder = detail - floor(detail);
        if (remainder != 0.0f) {
          max_amplitude = hy_mix(max_amplitude, a, remainder);
          distance = hy_mix(distance, min(distance, l), remainder);
        }
      }
    }
  }
  return NORMALIZE ? distance / max_amplitude : distance;
}

/* ---- svm/gradient.h, checker.h, wave.h, magic.h --------------------------------------------------- */

float hy_tex_gradient(float3 p, uint type)
{
  float f = 0.0f;
  if (type == 0u) { /* LINEAR */
    f = p.x;
  }
  else if (type == 1u) { /* QUADRATIC */
    const float r = max(p.x, 0.0f);
    f = r * r;
  }
  else if (type == 2u) { /* EASING */
    const float r = saturate(p.x);
    f = 3.0f * r * r - 2.0f * r * r * r;
  }
  else if (type == 3u) { /* DIAGONAL */
    f = (p.x + p.y) * 0.5f;
  }
  else if (type == 4u) { /* RADIAL */
    f = hy_math_atan2(p.y, p.x) / HY_2PI + 0.5f;
  }
  else {
    const float r = max(0.999999f - length(p), 0.0f);
    f = (type == 5u) ? r * r : r; /* QUADRATIC_SPHERE, SPHERICAL */
  }
  return saturate(f);
}
float hy_tex_checker(float3 p)
{
  p = (p + 0.000001f) * 0.999999f;
  const uint3 i = (uint3)abs((int3)floor(p));
  return (((i.x & 1u) == (i.y & 1u)) == ((i.z & 1u) != 0u)) ? 1.0f : 0.0f;
}
float hy_tex_wave(uint type, uint dir, uint profile, float3 p, float distortion, float detail, float dscale, float droughness, float phase)
{
  p = (p + 0.000001f) * 0.999999f;
  float n;
  if (type == 0u) {
    n = (dir == 3u) ? (p.x + p.y + p.z) * 10.0f : p[min(dir, 2u)] * 20.0f;
  }
  else {
    float3 rp = p;
    if (dir < 3u) {
      rp[min(dir, 2u)] = 0.0f;
    }
    n = length(rp) * 20.0f;
  }
  n += phase;
  if (distortion != 0.0f) {
    n += distortion * (hy_noise_fbm<float3>(p * dscale, detail, droughness, 2.0f, true) * 2.0f - 1.0f);
  }
  if (profile == 0u) {
    return 0.5f + 0.5f * sin(n - HY_PI_2);
  }
  n /= HY_2PI;
  return (profile == 1u) ? n - floor(n) : abs(n - floor(n + 0.5f)) * 2.0f;
}

/* ---- svm/image.h: BOX projection --------------------------------------------------------------------- */

/* Weights of the three projections. N: object space normal. */
float3 hy_box_weights(float3 N, float blend)
{
  N = abs(N);
  N /= (N.x + N.y + N.z);
  float3 weight = 0.0f;
  const float limit = 0.5f * (1.0f + blend);
  if (N.x > limit * (N.x + N.y) && N.x > limit * (N.x + N.z)) {
    weight.x = 1.0f;
  }
  else if (N.y > limit * (N.x + N.y) && N.y > limit * (N.y + N.z)) {
    weight.y = 1.0f;
  }
  else if (N.z > limit * (N.x + N.z) && N.z > limit * (N.y + N.z)) {
    weight.z = 1.0f;
  }
  else if (blend > 0.0f) {
    if (N.z < (1.0f - limit) * (N.y + N.x)) {
      weight.x = saturate((N.x / (N.x + N.y) - 0.5f * (1.0f - blend)) / blend);
      weight.y = 1.0f - weight.x;
    }
    else if (N.x < (1.0f - limit) * (N.y + N.z)) {
      weight.y = saturate((N.y / (N.y + N.z) - 0.5f * (1.0f - blend)) / blend);
      weight.z = 1.0f - weight.y;
    }
    else if (N.y < (1.0f - limit) * (N.x + N.z)) {
      weight.x = saturate((N.x / (N.x + N.z) - 0.5f * (1.0f - blend)) / blend);
      weight.z = 1.0f - weight.x;
    }
    else {
      weight = ((2.0f - limit) * N + (limit - 1.0f)) / (2.0f * limit - 1.0f);
    }
  }
  else {
    weight.x = 1.0f;
  }
  return weight;
}
float4 hy_tex_box(uint image, float3 co, float3 signed_N, float3 weight, uint extension, uint interpolation)
{
  float4 f = 0.0f;
  if (weight.x > 0.0f) {
    f += weight.x * hy_tex(image, float2((signed_N.x < 0.0f) ? 1.0f - co.y : co.y, co.z), extension, interpolation);
  }
  if (weight.y > 0.0f) {
    f += weight.y * hy_tex(image, float2((signed_N.y > 0.0f) ? 1.0f - co.x : co.x, co.z), extension, interpolation);
  }
  if (weight.z > 0.0f) {
    f += weight.z * hy_tex(image, float2((signed_N.z > 0.0f) ? 1.0f - co.y : co.y, co.x), extension, interpolation);
  }
  return f;
}
float4 hy_tex_box_tiles(uint image, float3 co, float3 signed_N, float3 weight, uint extension, uint interpolation)
{
  float4 f = 0.0f;
  if (weight.x > 0.0f) {
    f += weight.x * hy_tex_tiles(image, float2((signed_N.x < 0.0f) ? 1.0f - co.y : co.y, co.z), extension, interpolation);
  }
  if (weight.y > 0.0f) {
    f += weight.y * hy_tex_tiles(image, float2((signed_N.y > 0.0f) ? 1.0f - co.x : co.x, co.z), extension, interpolation);
  }
  if (weight.z > 0.0f) {
    f += weight.z * hy_tex_tiles(image, float2((signed_N.z > 0.0f) ? 1.0f - co.y : co.y, co.x), extension, interpolation);
  }
  return f;
}

/* ---- geom/object.h normal transforms ---------------------------------------------------------------------- */

/* object_inverse_normal_transform(): world -> object */
float3 hy_normal_w2o(ShadeCtx c, float3 N) { return hy_safe_normalize(mul(N, (float3x3)c.o2w)); }
/* object_normal_transform(): object -> world */
float3 hy_normal_o2w(ShadeCtx c, float3 N) { return hy_safe_normalize(mul(N, (float3x3)c.w2o)); }

/* ---- svm/tex_coord.h: normal map ----------------------------------------------------------------------------- */

float3 hy_normal_map_finish(ShadeCtx c, float3 N) { return (all(N == 0.0f) || any(!isfinite(N))) ? c.N : N; }
/* color: 2 * (rgb - .5), green already flipped for DirectX maps. */
float3 hy_normal_map_tangent(ShadeCtx c, uint tangent_slot, float3 color, float strength)
{
#if HY_HAIR
  if (c.kind != 0u) {
    return c.N; /* tangent space normal maps are for triangles */
  }
#endif
  const float4 t = hy_tangent(c, tangent_slot);
  const float3 normal = hy_safe_normalize(hy_normal_os(c)); /* 5.2 normalizes despite the function's name */
  if (t.w == 0.0f) {
    return c.N; /* no tangent on this mesh */
  }
  color.xy *= strength;
  color.z = hy_mix(1.0f, color.z, saturate(strength));
  const float3 B = t.w * cross(normal, t.xyz);
  float3 N = hy_safe_normalize(color.x * t.xyz + color.y * B + color.z * normal);
  N = hy_normal_o2w(c, N);
  return hy_normal_map_finish(c, c.backfacing ? -N : N);
}
/* The same with "Base: Original" on a displaced mesh: tangent and normal are those from before the vertices moved. */
float3 hy_normal_map_original(ShadeCtx c, uint tangent_slot, uint normal_slot, float3 color, float strength)
{
#if HY_HAIR
  if (c.kind != 0u) {
    return c.N;
  }
#endif
  const float4 t = hy_tangent(c, tangent_slot), n = hy_tangent(c, normal_slot);
  if (n.w == 0.0f) {
    return hy_normal_map_tangent(c, tangent_slot, color, strength); /* flat or not displaced */
  }
  if (t.w == 0.0f) {
    return c.N;
  }
  float3 N = hy_safe_normalize(color.x * t.xyz + color.y * (t.w * cross(n.xyz, t.xyz)) + color.z * n.xyz);
  N = hy_normal_o2w(c, N);
  if (c.backfacing) {
    N = -N;
  }
  if (strength != 1.0f) {
    N = hy_safe_normalize(c.N + (N - c.N) * max(strength, 0.0f));
  }
  return hy_normal_map_finish(c, N);
}
float3 hy_normal_map_space(ShadeCtx c, float3 color, float strength, bool object_space, bool blender)
{
  if (blender) {
    color.yz = -color.yz;
  }
  float3 N = object_space ? hy_normal_o2w(c, color) : hy_safe_normalize(color);
  if (c.backfacing) {
    N = -N;
  }
  if (strength != 1.0f) {
    N = hy_safe_normalize(c.N + (N - c.N) * max(strength, 0.0f));
  }
  return hy_normal_map_finish(c, N);
}

/* ---- svm/displace.h: bump ---------------------------------------------------------------------------------------- */

float3 hy_bump(ShadeCtx c, float h_c, float h_x, float h_y, float3 N, float distance, float strength, float filter_width, bool invert)
{
  const float3 Rx = cross(c.dPdy, N);
  const float3 Ry = cross(N, c.dPdx);
  const float det = dot(c.dPdx, Rx);
  const float3 surfgrad = (h_x - h_c) * Rx + (h_y - h_c) * Ry;
  const float absdet = abs(det);
  if (invert) {
    distance = -distance;
  }
  strength = max(strength, 0.0f);
  const float3 n = filter_width * absdet * N - distance * hy_sign(det) * surfgrad;
  const float l = length(n);
  if (l == 0.0f) {
    return N;
  }
  return normalize(strength * (n / l) + (1.0f - strength) * N);
}

/* ---- svm/displace.h ----------------------------------------------------------------------------------------------- */

float3 hy_displacement_object(ShadeCtx c, float3 N, float height) { return hy_transform_dir(c.o2w, hy_normal_w2o(c, N) * height); }
float3 hy_vector_displacement_tangent(ShadeCtx c, uint tangent_slot, float3 v)
{
  const float3 N = hy_normal_w2o(c, c.N);
  const float4 t = hy_tangent(c, tangent_slot);
  const float3 B = hy_safe_normalize(cross(N, t.xyz)) * t.w;
  return hy_transform_dir(c.o2w, t.xyz * v.x + N * v.y + B * v.z);
}
/* The bump of a material with displacement and bump is computed in object space (use_object_space), dx and dy are the steps on the original surface. */
float3 hy_bump_object(ShadeCtx c, float3 dx, float3 dy, float h_c, float h_x, float h_y, float filter_width)
{
  c.dPdx = hy_transform_dir(c.w2o, dx);
  c.dPdy = hy_transform_dir(c.w2o, dy);
  return hy_normal_o2w(c, hy_bump(c, h_c, h_x, h_y, hy_normal_w2o(c, c.N), 1.0f, 1.0f, filter_width, false));
}
/* svm/bump.h: position and normal as if the vertices had not been moved (displacement and bump). As in Cycles the lookups
 * for the slope still step along the displaced surface (c.dPdx); only the bump itself uses the steps on the original one. */
void hy_undisplace(inout ShadeCtx c, uint position_slot, uint normal_slot, out float3 dx, out float3 dy)
{
#if HY_HAIR
  if (c.kind != 0u) { /* curves and points do not move */
    dx = c.dPdx;
    dy = c.dPdy;
    return;
  }
#endif
  const float3 p = hy_attr3(c, position_slot, float2(0.0f, 0.0f)), e1 = hy_transform_dir(c.o2w, hy_attr3(c, position_slot, float2(1.0f, 0.0f)) - p), e2 = hy_transform_dir(c.o2w, hy_attr3(c, position_slot, float2(0.0f, 1.0f)) - p);
  c.P = hy_transform_point(c.o2w, p) + e1 * c.bary.x + e2 * c.bary.y;
  dx = e1 * c.du.x + e2 * c.dv.x;
  dy = e1 * c.du.y + e2 * c.dv.y;
  c.dP = 0.5f * (length(dx) + length(dy));
  const float3 N = hy_normal_o2w(c, hy_tangent(c, normal_slot).xyz);
  c.N = c.backfacing ? -N : N;
}
/* ---- svm/tex_coord.h: tangent, svm/vector_transform.h, svm/wireframe.h ------------------------------------------- */

float3 hy_radial_tangent(float3 g, uint axis)
{
  return axis == 0u ? float3(0.0f, -(g.z - 0.5f), g.y - 0.5f) : (axis == 1u ? float3(-(g.z - 0.5f), 0.0f, g.x - 0.5f) : float3(-(g.y - 0.5f), g.x - 0.5f, 0.0f));
}
float3 hy_tangent_at(ShadeCtx c, uint slot, float2 bary)
{
  c.bary = bary;
  return hy_tangent(c, slot).xyz;
}
float3 hy_tangent_finish(ShadeCtx c, float3 T) { return cross(c.N, hy_safe_normalize(cross(hy_normal_o2w(c, T), c.N))); }
/* Geometry > Tangent is primitive_tangent(): along the curve on curves and points. */
#if HY_HAIR
float3 hy_geometry_tangent(ShadeCtx c, float3 T) { return c.kind != 0u ? hy_safe_normalize(c.dPdu) : T; }
#  define HY_GEOM_TANGENT(c, T) hy_geometry_tangent(c, T)
/* svm_node_hair_info(): curve_tangent_normal() */
float3 hy_tangent_normal(ShadeCtx c)
{
  if (!hy_on_curve(c)) {
    return 0.0f;
  }
  return normalize(c.I + c.dPdu * (dot(c.dPdu, -c.I) / dot(c.dPdu, c.dPdu)));
}
#else
#  define HY_GEOM_TANGENT(c, T) T
#endif

/* hy_world_to_camera() is a rigid transform, so its transpose is the inverse rotation. */
float3 hy_camera_to_world_vector(float3 v) { return mul(v, (float3x3)hy_world_to_camera()); }
float3 hy_camera_to_world_normal(float3 v) { return hy_safe_normalize(hy_camera_to_world_vector(v)); }
float3 hy_camera_to_world_point(float3 p)
{
  const float3x4 m = hy_world_to_camera();
  return hy_camera_to_world_vector(p - float3(m[0].w, m[1].w, m[2].w));
}

float hy_wireframe(ShadeCtx c, float3 P, float size, bool pixel_size)
{
#if HY_HAIR
  if (c.kind != 0u) {
    return 0.0f; /* triangles only */
  }
#endif
  float3 co[3];
  hy_tri_vertices(c, co[0], co[1], co[2]);
  [unroll] for (int j = 0; j < 3; j++) co[j] = hy_transform_point(c.o2w, co[j]);
  float width = 1.0f;
  if (pixel_size) {
    width = (length(c.dPdx - dot(c.dPdx, c.I) * c.I) + length(c.dPdy - dot(c.dPdy, c.I) * c.I)) * 0.5f;
  }
  width *= 0.5f * size;
  width *= width;
  for (int i = 0; i < 3; i++) {
    const float3 edge = co[i] - co[i != 0 ? i - 1 : 2];
    const float3 crs = cross(edge, P - co[i]);
    if (dot(crs, crs) < dot(edge, edge) * width) {
      return 1.0f;
    }
  }
  return 0.0f;
}

/* ---- closure/bsdf_util.h: Fresnel ----------------------------------------------------------------------------------- */

float hy_fresnel_dielectric_cos(float cosi, float eta)
{
  const float c = abs(cosi);
  float g = eta * eta - 1.0f + c * c;
  if (g > 0.0f) {
    g = sqrt(g);
    const float A = (g - c) / (g + c);
    const float B = (c * (g + c) - 1.0f) / (c * (g - c) + 1.0f);
    return 0.5f * A * A * (1.0f + B * B);
  }
  return 1.0f;
}
/* svm/fresnel.h */
float hy_node_fresnel(ShadeCtx c, float3 N, float ior)
{
  const float eta = max(ior, 1e-5f);
  return hy_fresnel_dielectric_cos(dot(c.I, N), c.backfacing ? 1.0f / eta : eta);
}
float hy_node_layer_weight_fresnel(ShadeCtx c, float3 N, float blend)
{
  const float eta = max(1.0f - blend, 1e-5f);
  return hy_fresnel_dielectric_cos(dot(c.I, N), c.backfacing ? eta : 1.0f / eta);
}
float hy_node_layer_weight_facing(ShadeCtx c, float3 N, float blend)
{
  float f = abs(dot(c.I, N));
  if (blend != 0.5f) {
    blend = clamp(blend, 0.0f, 1.0f - 1e-5f);
    blend = (blend < 0.5f) ? 2.0f * blend : 0.5f / (1.0f - blend);
    f = pow(f, blend);
  }
  return 1.0f - f;
}

/* ---- svm/geometry.h, svm/camera.h, misc ------------------------------------------------------------------------------- */

float hy_view_distance(ShadeCtx c) { return length(hy_transform_point(hy_world_to_camera(), c.P)); }
float hy_view_z(ShadeCtx c) { return hy_transform_point(hy_world_to_camera(), c.P).z; }
float3 hy_view_vector(ShadeCtx c) { return normalize(hy_transform_point(hy_world_to_camera(), c.P)); }
float3 hy_texco_camera(ShadeCtx c, float3 P) { return hy_transform_point(hy_world_to_camera(), P); }
float3 hy_texco_normal(ShadeCtx c) { return hy_normal_w2o(c, c.N); }
float3 hy_texco_reflection(ShadeCtx c) { return -(c.I - 2.0f * c.N * dot(c.I, c.N)); }
/* Bevel with an input normal keeps the difference to the smooth normal. */
float3 hy_bevel_with_normal(ShadeCtx c, float3 bevel_N, float3 N)
{
  return hy_safe_normalize(N + (bevel_N - c.N));
}

/* ---- svm/magic.h ---------------------------------------------------------------------------------------------------- */

float3 hy_tex_magic(float3 p, float scale, int depth, float distortion)
{
  const float tau = 6.2831853071795864f;
  const float px = hy_fmod(p.x * scale, tau), py = hy_fmod(p.y * scale, tau), pz = hy_fmod(p.z * scale, tau);
  float x = sin((px + py + pz) * 5.0f);
  float y = cos((-px + py - pz) * 5.0f);
  float z = -cos((-px - py + pz) * 5.0f);
  if (depth > 0) {
    x *= distortion;
    y *= distortion;
    z *= distortion;
    y = -cos(x - y + z);
    y *= distortion;
    if (depth > 1) { x = cos(x - y - z); x *= distortion;
    if (depth > 2) { z = sin(-x - y - z); z *= distortion;
    if (depth > 3) { x = -cos(-x + y - z); x *= distortion;
    if (depth > 4) { y = -sin(-x + y + z); y *= distortion;
    if (depth > 5) { y = -cos(-x + y + z); y *= distortion;
    if (depth > 6) { x = cos(x + y + z); x *= distortion;
    if (depth > 7) { z = sin(x + y - z); z *= distortion;
    if (depth > 8) { x = -cos(-x - y + z); x *= distortion;
    if (depth > 9) { y = -sin(x - y + z); y *= distortion; } } } } } } } } }
  }
  if (distortion != 0.0f) {
    distortion *= 2.0f;
    x /= distortion;
    y /= distortion;
    z /= distortion;
  }
  return float3(0.5f - x, 0.5f - y, 0.5f - z);
}

/* ---- svm/vector_rotate.h -------------------------------------------------------------------------------------------- */

float3 hy_vector_rotate(float3 v, float3 center, float3 axis, float angle)
{
  const float l = length(axis);
  return l != 0.0f ? hy_rotate_around_axis(v - center, axis / l, angle) + center : v;
}

/* ---- svm/ramp.h: curve extrapolation -------------------------------------------------------------------------------- */

float hy_curve_extend(float f, float v, float c0, float d0, float c1, float d1) { return f < 0.0f ? c0 + d0 * -f * 256.0f : (f > 1.0f ? c1 + d1 * (f - 1.0f) * 256.0f : v); }
float3 hy_curve_extend(float3 f, float3 v, float3 c0, float3 d0, float3 c1, float3 d1)
{
  return select(f < 0.0f, c0 + d0 * -f * 256.0f, select(f > 1.0f, c1 + d1 * (f - 1.0f) * 256.0f, v));
}

/* ---- svm/blackbody.h, svm/math_util.h, tables.h --------------------------------------------------------------------- */

static const float hy_blackbody_r[7][3] = {
 {1.61919106e+03f, -2.05010916e-03f, 5.02995757e+00f},
 {2.48845471e+03f, -1.11330907e-03f, 3.22621544e+00f},
 {3.34143193e+03f, -4.86551192e-04f, 1.76486769e+00f},
 {4.09461742e+03f, -1.27446582e-04f, 7.25731635e-01f},
 {4.67028036e+03f, 2.91258199e-05f, 1.26703442e-01f},
 {4.59509185e+03f, 2.87495649e-05f, 1.50345020e-01f},
 {3.78717450e+03f, 9.35907826e-06f, 3.99075871e-01f}
};
static const float hy_blackbody_g[7][3] = {
 {-4.88999748e+02f, 6.04330754e-04f, -7.55807526e-02f},
 {-7.55994277e+02f, 3.16730098e-04f, 4.78306139e-01f},
 {-1.02363977e+03f, 1.20223470e-04f, 9.36662319e-01f},
 {-1.26571316e+03f, 4.87340896e-06f, 1.27054498e+00f},
 {-1.42529332e+03f, -4.01150431e-05f, 1.43972784e+00f},
 {-1.17554822e+03f, -2.16378048e-05f, 1.30408023e+00f},
 {-5.00799571e+02f, -4.59832026e-06f, 1.09098763e+00f}
};
static const float hy_blackbody_b[7][4] = {
 {5.96945309e-11f, -4.85742887e-08f, -9.70622247e-05f, -4.07936148e-03f},
 {2.40430366e-11f, 5.55021075e-08f, -1.98503712e-04f, 2.89312858e-02f},
 {-1.40949732e-11f, 1.89878968e-07f, -3.56632824e-04f, 9.10767778e-02f},
 {-3.61460868e-11f, 2.84822009e-07f, -4.93211319e-04f, 1.56723440e-01f},
 {-1.97075738e-11f, 1.75359352e-07f, -2.50542825e-04f, -2.22783266e-02f},
 {-1.61997957e-13f, -1.64216008e-08f, 3.86216271e-04f, -7.38077418e-01f},
 {6.72650283e-13f, -2.73078809e-08f, 4.24098264e-04f, -7.52335691e-01f}
};

float3 hy_blackbody(float t)
{
  if (t >= 12000.0f) {
    return float3(0.8262954810464208f, 0.9945080501520986f, 1.566307710274283f);
  }
  if (t < 800.0f) {
    return float3(5.413294490189271f, 0.0f, 0.0f);
  }
  const int i = (t >= 6365.0f) ? 6 : (t >= 3315.0f) ? 5 : (t >= 1902.0f) ? 4 : (t >= 1449.0f) ? 3 : (t >= 1167.0f) ? 2 : (t >= 965.0f) ? 1 : 0;
  const float t_inv = 1.0f / t;
  return max(float3(hy_blackbody_r[i][0] * t_inv + hy_blackbody_r[i][1] * t + hy_blackbody_r[i][2],
                    hy_blackbody_g[i][0] * t_inv + hy_blackbody_g[i][1] * t + hy_blackbody_g[i][2],
                    ((hy_blackbody_b[i][0] * t + hy_blackbody_b[i][1]) * t + hy_blackbody_b[i][2]) * t + hy_blackbody_b[i][3]),
             0.0f);
}

/* ---- svm/wavelength.h, tables.h ------------------------------------------------------------------------------------- */

static const float hy_cie[81][3] = {
  {0.0014f, 0.0000f, 0.0065f}, {0.0022f, 0.0001f, 0.0105f}, {0.0042f, 0.0001f, 0.0201f},
  {0.0076f, 0.0002f, 0.0362f}, {0.0143f, 0.0004f, 0.0679f}, {0.0232f, 0.0006f, 0.1102f},
  {0.0435f, 0.0012f, 0.2074f}, {0.0776f, 0.0022f, 0.3713f}, {0.1344f, 0.0040f, 0.6456f},
  {0.2148f, 0.0073f, 1.0391f}, {0.2839f, 0.0116f, 1.3856f}, {0.3285f, 0.0168f, 1.6230f},
  {0.3483f, 0.0230f, 1.7471f}, {0.3481f, 0.0298f, 1.7826f}, {0.3362f, 0.0380f, 1.7721f},
  {0.3187f, 0.0480f, 1.7441f}, {0.2908f, 0.0600f, 1.6692f}, {0.2511f, 0.0739f, 1.5281f},
  {0.1954f, 0.0910f, 1.2876f}, {0.1421f, 0.1126f, 1.0419f}, {0.0956f, 0.1390f, 0.8130f},
  {0.0580f, 0.1693f, 0.6162f}, {0.0320f, 0.2080f, 0.4652f}, {0.0147f, 0.2586f, 0.3533f},
  {0.0049f, 0.3230f, 0.2720f}, {0.0024f, 0.4073f, 0.2123f}, {0.0093f, 0.5030f, 0.1582f},
  {0.0291f, 0.6082f, 0.1117f}, {0.0633f, 0.7100f, 0.0782f}, {0.1096f, 0.7932f, 0.0573f},
  {0.1655f, 0.8620f, 0.0422f}, {0.2257f, 0.9149f, 0.0298f}, {0.2904f, 0.9540f, 0.0203f},
  {0.3597f, 0.9803f, 0.0134f}, {0.4334f, 0.9950f, 0.0087f}, {0.5121f, 1.0000f, 0.0057f},
  {0.5945f, 0.9950f, 0.0039f}, {0.6784f, 0.9786f, 0.0027f}, {0.7621f, 0.9520f, 0.0021f},
  {0.8425f, 0.9154f, 0.0018f}, {0.9163f, 0.8700f, 0.0017f}, {0.9786f, 0.8163f, 0.0014f},
  {1.0263f, 0.7570f, 0.0011f}, {1.0567f, 0.6949f, 0.0010f}, {1.0622f, 0.6310f, 0.0008f},
  {1.0456f, 0.5668f, 0.0006f}, {1.0026f, 0.5030f, 0.0003f}, {0.9384f, 0.4412f, 0.0002f},
  {0.8544f, 0.3810f, 0.0002f}, {0.7514f, 0.3210f, 0.0001f}, {0.6424f, 0.2650f, 0.0000f},
  {0.5419f, 0.2170f, 0.0000f}, {0.4479f, 0.1750f, 0.0000f}, {0.3608f, 0.1382f, 0.0000f},
  {0.2835f, 0.1070f, 0.0000f}, {0.2187f, 0.0816f, 0.0000f}, {0.1649f, 0.0610f, 0.0000f},
  {0.1212f, 0.0446f, 0.0000f}, {0.0874f, 0.0320f, 0.0000f}, {0.0636f, 0.0232f, 0.0000f},
  {0.0468f, 0.0170f, 0.0000f}, {0.0329f, 0.0119f, 0.0000f}, {0.0227f, 0.0082f, 0.0000f},
  {0.0158f, 0.0057f, 0.0000f}, {0.0114f, 0.0041f, 0.0000f}, {0.0081f, 0.0029f, 0.0000f},
  {0.0058f, 0.0021f, 0.0000f}, {0.0041f, 0.0015f, 0.0000f}, {0.0029f, 0.0010f, 0.0000f},
  {0.0020f, 0.0007f, 0.0000f}, {0.0014f, 0.0005f, 0.0000f}, {0.0010f, 0.0004f, 0.0000f},
  {0.0007f, 0.0002f, 0.0000f}, {0.0005f, 0.0002f, 0.0000f}, {0.0003f, 0.0001f, 0.0000f},
  {0.0002f, 0.0001f, 0.0000f}, {0.0002f, 0.0001f, 0.0000f}, {0.0001f, 0.0000f, 0.0000f},
  {0.0001f, 0.0000f, 0.0000f}, {0.0001f, 0.0000f, 0.0000f}, {0.0000f, 0.0000f, 0.0000f}
};

float3 hy_wavelength(float nm)
{
  float ii = (nm - 380.0f) * (1.0f / 5.0f);
  const int i = (int)ii;
  if (i < 0 || i >= 80) {
    return 0.0f;
  }
  ii -= i;
  const float3 xyz = lerp(float3(hy_cie[i][0], hy_cie[i][1], hy_cie[i][2]), float3(hy_cie[i + 1][0], hy_cie[i + 1][1], hy_cie[i + 1][2]), ii);
  /* XYZ -> linear Rec.709 */
  const float3 rgb = float3(dot(xyz, float3(3.2404542f, -1.5371385f, -0.4985314f)), dot(xyz, float3(-0.9692660f, 1.8760108f, 0.0415560f)),
                            dot(xyz, float3(0.0556434f, -0.2040259f, 1.0572252f)));
  return max(rgb * (1.0f / 2.52f), 0.0f);
}

/* ---- svm/brick.h ---------------------------------------------------------------------------------------------------- */

float hy_brick_noise(uint n)
{
  n = (n + 1013u) & 0x7fffffffu;
  n = (n >> 13) ^ n;
  const uint nn = (n * (n * n * 60493u + 19990303u) + 1376312589u) & 0x7fffffffu;
  return 0.5f * ((float)nn / 1073741824.0f);
}

/* (tint, mortar factor) */
float2 hy_tex_brick(float3 p, float mortar_size, float mortar_smooth, float bias, float brick_width, float row_height, float offset_amount, int offset_frequency,
                    float squash_amount, int squash_frequency)
{
  float offset = 0.0f;
  const int rownum = (int)floor(p.y / row_height);
  if (offset_frequency != 0 && squash_frequency != 0) {
    brick_width *= (rownum % squash_frequency) != 0 ? 1.0f : squash_amount;
    offset = (rownum % offset_frequency) != 0 ? 0.0f : brick_width * offset_amount;
  }
  const int bricknum = (int)floor((p.x + offset) / brick_width);
  const float x = (p.x + offset) - brick_width * bricknum;
  const float y = p.y - row_height * rownum;
  const float tint = saturate(hy_brick_noise(((uint)rownum << 16) + ((uint)bricknum & 0xffffu)) + bias);
  float min_dist = min(min(x, y), min(brick_width - x, row_height - y));
  float mortar = 0.0f;
  if (min_dist < mortar_size) {
    mortar = 1.0f;
    if (mortar_smooth != 0.0f) {
      min_dist = 1.0f - min_dist / mortar_size;
      mortar = hy_smoothstep(0.0f, 1.0f, min_dist / mortar_smooth);
    }
  }
  return float2(tint, mortar);
}

float3 hy_brick_color(float2 b, float3 color1, float3 color2, float3 mortar)
{
  if (b.y != 1.0f) {
    color1 = (1.0f - b.x) * color1 + b.x * color2;
  }
  return color1 * (1.0f - b.y) + mortar * b.y;
}

/* ---- svm/ramp.h: table lookup ---------------------------------------------------------------------------------------- */

#define HY_RAMP_LOOKUP(NAME, T, TABLE, SIZE, INTERPOLATE)   T NAME(float f)   {     f = saturate(f) * (float)((SIZE) - 1);     const int i = clamp((int)f, 0, (SIZE) - 1);     const float t = f - (float)i;     T a = TABLE[i];     if ((INTERPOLATE) && t > 0.0f) {       a = (1.0f - t) * a + t * TABLE[min(i + 1, (SIZE) - 1)];     }     return a;   }

#include "radial_tiling.hlsli"

#endif /* HAYATE_NODES_HLSLI */
