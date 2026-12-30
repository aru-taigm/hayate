// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Panoramic lenses: place in the picture <-> direction, both ways. Follows Cycles kernel/camera/projection.h, also used by the denoiser.
// The kinds are those of LENS in export/hayate_export.py, which also fills a and b:
//   0 perspective, 1 orthographic (neither is handled here)
//   2 equirectangular       a: range of longitude (size, start) and latitude (size, start)
//   3 face of a cube map with equal angles
//   4 mirror ball
//   5 fisheye, equidistant  a: field of view
//   6 fisheye, equisolid    a: focal length, field of view, sensor
//   7 fisheye, polynomial   a: k1..k4, b: k0, field of view, sensor
//   8 central cylinder      a: longitude and height at the edges
#ifndef HY_LENS_HLSLI
#define HY_LENS_HLSLI
#define LENS_PERSPECTIVE 0u
#define LENS_ORTHOGRAPHIC 1u
#define LENS_MIRRORBALL 4u
static const float LENS_PI = 3.14159265358979323846f;
float lens_acos(float x) { return acos(clamp(x, -1.0f, 1.0f)); }
float3 lens_fisheye(float theta, float2 p, float r) {
  float phi = lens_acos(r != 0.0f ? p.x / r : 0.0f); if (p.y < 0.0f) phi = -phi;
  return float3(cos(theta), -cos(phi) * sin(theta), sin(phi) * sin(theta));
}
// Directions of the camera that this lens has in Cycles: +X is the middle of the picture, +Z is up (mirror ball: -Y is the middle). 0: the lens shows nothing here.
float3 lens_direction(uint kind, float4 a, float4 b, float2 p) {
  switch (kind) {
    case 2u: { float phi = a.x * p.x + a.y, theta = a.z * p.y + a.w, s = sin(theta); return float3(s * cos(phi), s * sin(phi), cos(theta)); }
    case 3u: return normalize(float3(1.0f, tan((0.5f - p.x) * LENS_PI * 0.5f), tan((p.y - 0.5f) * LENS_PI * 0.5f)));
    case 4u: {
      float2 q = 2.0f * p - 1.0f; float d = dot(q, q); if (d > 1.0f) return 0;
      float3 n = float3(q.x, -sqrt(max(1.0f - d, 0.0f)), q.y); return 2.0f * -n.y * n + float3(0, 1, 0);
    }
    case 5u: { float2 q = (p - 0.5f) * 2.0f; float r = length(q); if (r > 1.0f) return 0; return lens_fisheye(r * a.x * 0.5f, q, r); }
    case 6u: { float2 q = (p - 0.5f) * a.zw; float r = length(q); if (r > 2.0f * a.x * sin(a.y * 0.25f)) return 0; return lens_fisheye(2.0f * asin(clamp(r / (2.0f * a.x), -1.0f, 1.0f)), q, r); }
    case 7u: {
      float2 q = (p - 0.5f) * b.zw; float r = length(q), r2 = r * r, theta = -(b.x + dot(a, float4(r, r2, r2 * r, r2 * r2)));
      if (abs(theta) > 0.5f * b.y) return 0; return lens_fisheye(theta, q, r);
    }
    default: { float t = lerp(a.x, a.y, p.x); return float3(cos(t), sin(t), lerp(a.z, a.w, p.y)); }
  }
}
// The way back, d need not have length 1. A place outside of 0..1 is not in the picture.
float2 lens_place(uint kind, float4 a, float4 b, float3 d) {
  float2 yz = normalize(abs(d.y) + abs(d.z) > 0.0f ? d.yz : float2(1, 0));
  switch (kind) {
    case 2u: return float2((atan2(d.y, d.x) - a.y) / a.x, (lens_acos(d.z / length(d)) - a.w) / a.z);
    case 3u: return float2(0.5f - atan2(d.y, d.x) * 2.0f / LENS_PI, atan2(d.z, d.x) * 2.0f / LENS_PI + 0.5f);
    case 4u: { d = normalize(d); d.y -= 1.0f; float k = 2.0f * sqrt(max(-0.5f * d.y, 0.0f)); return 0.5f * ((k > 0.0f ? d.xz / k : d.xz) + 1.0f); }
    case 5u: { float r = atan2(length(d.yz), d.x) / a.x; return float2(0.5f - r * yz.x, r * yz.y + 0.5f); }
    case 6u: { float r = 2.0f * a.x * sin(lens_acos(d.x / length(d)) * 0.5f); return float2(0.5f - r * yz.x / a.z, r * yz.y / a.w + 0.5f); }
    case 7u: {
      float theta = -lens_acos(d.x / length(d)), r = (theta - b.x) / a.x;
      for (int i = 0; i < 20; i++) { float r2 = r * r, o = r; r += (theta - (b.x + dot(a, float4(r, r2, r2 * r, r2 * r2)))) / dot(float4(1, 2, 3, 4) * a, float4(1, r, r2, r2 * r)); if (abs(r - o) < 1e-6f) break; }
      return float2(0.5f - r * yz.x / b.z, r * yz.y / b.w + 0.5f);
    }
    default: { float t = atan2(d.y, d.x), z = d.z / length(d.xy); return float2((t - a.x) / (a.y - a.x), (z - a.z) / (a.w - a.z)); }
  }
}
#endif
