/* SPDX-FileCopyrightText: 2026 Hayate authors
 * SPDX-License-Identifier: Apache-2.0
 * Packing of cached surface values (used by the generated hy_static_pack / hy_static_unpack). */
#ifndef HAYATE_STATIC_PACK_HLSLI
#define HAYATE_STATIC_PACK_HLSLI
#include "nodes.hlsli"
float3 hy_oct_decode(uint p) {
  float2 e = max(float2(int2(p << 16, p) >> 16) / 32767.0f, -1.0f); float3 v = float3(e, 1.0f - abs(e.x) - abs(e.y));
  if (v.z < 0.0f) v.xy = (1.0f - abs(v.yx)) * float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
  return normalize(v);
}
uint hy_pack_color(float3 v, float rnd) {   // 9 9 9 e5, randomly rounded so that the mean is exact
  v = clamp(v, 0.0f, 65408.0f); float m = hy_max3(v); if (!(m > 3e-5f)) return 0;
  int e = clamp((int)floor(log2(m)) + 16, 0, 31); float k = exp2(float(24 - e)); if (m * k > 510.99f) { e = min(e + 1, 31); k = exp2(float(24 - e)); }
  uint3 q = min((uint3)(v * k + rnd), 511u); return q.x | (q.y << 9) | (q.z << 18) | ((uint)e << 27);
}
float3 hy_unpack_color(uint p) { return float3(p & 511u, (p >> 9) & 511u, (p >> 18) & 511u) * exp2(float((int)(p >> 27) - 24)); }
uint hy_pack_normal(ShadeCtx c, float3 n) {   // octahedral in the frame of the smooth normal; that normal itself is exact
  float3 T, B; hy_make_orthonormals(c.N, T, B); float3 l = float3(dot(n, T), dot(n, B), dot(n, c.N)); l /= abs(l.x) + abs(l.y) + abs(l.z);
  float2 e = l.z < 0.0f ? (1.0f - abs(l.yx)) * float2(l.x >= 0.0f ? 1.0f : -1.0f, l.y >= 0.0f ? 1.0f : -1.0f) : l.xy;
  int2 q = (int2)round(clamp(e, -1.0f, 1.0f) * 32767.0f); return ((uint)q.x & 0xffffu) | ((uint)q.y << 16);
}
float3 hy_unpack_normal(ShadeCtx c, uint p) { float3 T, B, l = hy_oct_decode(p); hy_make_orthonormals(c.N, T, B); return l.x * T + l.y * B + l.z * c.N; }
#endif
