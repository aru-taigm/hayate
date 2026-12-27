// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// The coarse grid of a volume that varies in space: P.a VGrid, P.b cells, P.c 0: start; 1: mean extinction and smallest and largest at a few points of each cell; 3: those at the voxels of grid P.d; 2: largest difference to the mean; 4: result.
// The points can miss something small. Then the correction in vol_track() is large but rare, which is noise: a little of the neighbours and of the largest value anywhere is added to the bound.
#include "engine.hlsli"
#include HY_VOLUME_FILE
#include "vol.hlsli"
#define POINTS 128u
#define ROW (16384u * 64u)
static const uint kinds[6] = { HY_VIS_CAMERA, HY_VIS_SHADOW, HY_VIS_DIFFUSE, HY_VIS_GLOSSY, HY_VIS_TRANSMIT, HY_VIS_VOLUME_SCATTER };
struct Point { float3 mean, lo, hi; bool on; };
Point at(VStack s, uint flags, float3 X) {
  Point p; p.mean = p.hi = 0; p.lo = HY_FLT_MAX; p.on = false; const uint nk = flags & VG_BY_RAY ? 6u : 1u;
  for (uint w = 0; w < nk; w++) { 
#if HY_MOTION
    g_time = vt_rand();
#endif
    VRay r; r.vis = kinds[w]; r.flags = kinds[w] & (HY_VIS_DIFFUSE | HY_VIS_GLOSSY | HY_VIS_VOLUME_SCATTER) ? PF_REFLECT : 0u; r.b0 = w > 1u ? 1u : 0u; r.transparent = 0; HyCoef v; vol_eval(s, r, X, VE_VARY, v); const float3 c = select(isfinite(v.sigma_t), v.sigma_t, 0.0f); p.lo = min(p.lo, c); p.hi = max(p.hi, c); p.mean += c / nk; p.on = p.on || any(c != 0.0f) || any(v.emission != 0.0f); }
  return p;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint i = id.x + id.y * ROW; if (i >= P.b && P.c != 3u) return;
  StructuredBuffer<VGrid> gb = ResourceDescriptorHeap[H_VGRID]; const VGrid g = gb[P.a]; const int3 n = int3(g.dims & 255u, (g.dims >> 8) & 255u, (g.dims >> 16) & 255u); const int3 k = int3(i % n.x, i / n.x % n.y, i / (n.x * n.y));
  RWStructuredBuffer<uint4> tmp = ResourceDescriptorHeap[U_VGTMP]; const uint LO = P.b + 1u, HI = 2u * P.b + 1u;      // smallest and largest, w: is there anything
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; const float3x4 M = m34(ib[g.entry >> 8].o2w); VStack s; [unroll] for (uint q = 0; q < VS_N; q++) s.e[q] = VS_NONE; s.e[0] = g.entry;
  if (P.c == 0u) { if (i == 0u) tmp[P.b] = 0u; }
  else if (P.c == 1u) {
    vt_seed(i, 77u, 5u);
    float3 sum = 0; bool on = false; float3 lo = HY_FLT_MAX, hi = 0;
    for (uint j = 0; j < POINTS; j++) {
      const float3 e = float3(j & 1u, (j >> 1) & 1u, (j >> 2) & 1u), u = j < 8u ? lerp(0.01f, 0.99f, e) : 0.5f * (e + float3(vt_rand(), vt_rand(), vt_rand())); const float3 X = hy_transform_point(M, g.lo + (float3(k) + u) / g.inv);
      const Point p = at(s, g.flags, X); lo = min(lo, p.lo); hi = max(hi, p.hi); on = on || p.on; sum += p.mean;
    }
    tmp[i] = asuint(float4(sum / POINTS, 0.0f)); tmp[LO + i] = asuint(float4(lo, 0.0f)); tmp[HI + i] = uint4(asuint(hi), on);
  }
#ifdef HY_GRIDS
  else if (P.c == 3u) {
    StructuredBuffer<GridRec> gr = ResourceDescriptorHeap[H_GRID]; const GridRec r = gr[g.grids + P.d]; const uint3 d = uint3(r.dims); if (i >= d.x * d.y * d.z) return;
    const float3 a = r.m[0].xyz, b = r.m[1].xyz, c = r.m[2].xyz; const float det = dot(a, cross(b, c)); const float3 A = cross(b, c) / det, B = cross(c, a) / det, C = cross(a, b) / det;      // back to object space
    const float3 u = (float3(i % d.x, i / d.x % d.y, i / (d.x * d.y)) + 0.5f) / r.dims - float3(r.m[0].w, r.m[1].w, r.m[2].w), X = A * u.x + B * u.y + C * u.z, reach = abs(A) / r.dims.x + abs(B) / r.dims.y + abs(C) / r.dims.z;
    const float3 lo = (X - reach - g.lo) * g.inv, hi = (X + reach - g.lo) * g.inv; if (any(hi < 0.0f) || any(lo > float3(n))) return;
    vt_seed(i, 78u, P.d); const Point p = at(s, g.flags, hy_transform_point(M, X)); const int3 k0 = clamp(int3(floor(lo)), 0, n - 1), k1 = clamp(int3(floor(hi)), 0, n - 1); const uint3 pl = asuint(p.lo), ph = asuint(p.hi);
    for (int z = k0.z; z <= k1.z; z++) for (int y = k0.y; y <= k1.y; y++) for (int x = k0.x; x <= k1.x; x++) {
      const uint e = uint(x + n.x * (y + n.y * z)); InterlockedMin(tmp[LO + e].x, pl.x); InterlockedMin(tmp[LO + e].y, pl.y); InterlockedMin(tmp[LO + e].z, pl.z);
      if (p.on) { InterlockedMax(tmp[HI + e].x, ph.x); InterlockedMax(tmp[HI + e].y, ph.y); InterlockedMax(tmp[HI + e].z, ph.z); InterlockedMax(tmp[HI + e].w, 1u); }
    }
  }
#endif
  else if (P.c == 2u) {      // largest difference to the mean
    const float3 mean = asfloat(tmp[i].xyz), d = max(asfloat(tmp[HI + i].xyz) - mean, mean - asfloat(tmp[LO + i].xyz)); const bool on = tmp[HI + i].w != 0u;
    tmp[i].w = asuint(on ? max((g.flags & VG_EXACT ? 1.01f : 1.25f) * max3(d), 1e-20f) : 0.0f); InterlockedMax(tmp[P.b].x, asuint(max3(asfloat(tmp[HI + i].xyz))));
  }
  else {
    float4 c = asfloat(tmp[i]); float b = 0;
    if (!(g.flags & VG_EXACT)) {
      for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { const int3 q = k + int3(x, y, z); if (all(q >= 0) && all(q < n)) b = max(b, asfloat(tmp[uint(q.x + n.x * (q.y + n.y * q.z))].w)); }
      if (b > 0.0f) b = max(b, 0.25f * asfloat(tmp[P.b].x));
    }
    RWStructuredBuffer<float4> cell = ResourceDescriptorHeap[U_VGCELL]; cell[g.first + i] = float4(c.xyz, max(c.w, 0.5f * b));
  }
}
