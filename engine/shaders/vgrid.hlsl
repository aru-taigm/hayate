// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// The coarse grid of a volume that varies in space: P.a VGrid, P.b cells, P.c 0: start; 1: mean extinction and largest difference to it at a few points of each cell; 2: result.
// The points can miss something small. Then the correction in vol_track() is large but rare, which is noise: a little of the neighbours and of the largest value anywhere is added to the bound.
#include "engine.hlsli"
#include HY_VOLUME_FILE
#include "vol.hlsli"
#define POINTS 128u
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint i = id.x; if (i >= P.b) return;
  StructuredBuffer<VGrid> gb = ResourceDescriptorHeap[H_VGRID]; const VGrid g = gb[P.a]; const int3 n = int3(g.dims & 255u, (g.dims >> 8) & 255u, (g.dims >> 16) & 255u); const int3 k = int3(i % n.x, i / n.x % n.y, i / (n.x * n.y));
  RWStructuredBuffer<uint4> tmp = ResourceDescriptorHeap[U_VGTMP];
  if (P.c == 0u) { if (i == 0u) tmp[P.b] = 0u; }
  else if (P.c == 1u) {
    StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; const float3x4 M = m34(ib[g.entry >> 8].o2w); vt_seed(i, 77u, 5u);
    VStack s; [unroll] for (uint q = 0; q < VS_N; q++) s.e[q] = VS_NONE; s.e[0] = g.entry;
    static const uint kinds[6] = { HY_VIS_CAMERA, HY_VIS_SHADOW, HY_VIS_DIFFUSE, HY_VIS_GLOSSY, HY_VIS_TRANSMIT, HY_VIS_VOLUME_SCATTER };
    float3 sum = 0; bool on = false; const uint nk = g.flags & VG_BY_RAY ? 6u : 1u; float3 lo = HY_FLT_MAX, hi = 0;
    for (uint j = 0; j < POINTS; j++) {
      const float3 e = float3(j & 1u, (j >> 1) & 1u, (j >> 2) & 1u), u = j < 8u ? lerp(0.01f, 0.99f, e) : 0.5f * (e + float3(vt_rand(), vt_rand(), vt_rand())); const float3 X = hy_transform_point(M, g.lo + (float3(k) + u) / g.inv);
      float3 a = 0; for (uint w = 0; w < nk; w++) { VRay r; r.vis = kinds[w]; r.flags = kinds[w] & (HY_VIS_DIFFUSE | HY_VIS_GLOSSY | HY_VIS_VOLUME_SCATTER) ? PF_REFLECT : 0u; r.b0 = w > 1u ? 1u : 0u; r.transparent = 0; HyVolume v; vol_eval(s, r, X, VE_VARY, v); const float3 c = select(isfinite(v.sigma_t), v.sigma_t, 0.0f); lo = min(lo, c); hi = max(hi, c); a += c / nk; on = on || any(c != 0.0f) || any(v.emission != 0.0f); }
      sum += a;
    }
    const float3 mean = sum / POINTS, d = max(hi - mean, mean - lo); tmp[i] = asuint(float4(mean, on ? max(1.25f * max3(d), 1e-20f) : 0.0f)); InterlockedMax(tmp[P.b].x, asuint(max3(hi)));
  }
  else {
    float4 c = asfloat(tmp[i]); float b = 0; for (int z = -1; z <= 1; z++) for (int y = -1; y <= 1; y++) for (int x = -1; x <= 1; x++) { const int3 q = k + int3(x, y, z); if (all(q >= 0) && all(q < n)) b = max(b, asfloat(tmp[uint(q.x + n.x * (q.y + n.y * q.z))].w)); }
    if (b > 0.0f) b = max(b, 0.25f * asfloat(tmp[P.b].x));
    RWStructuredBuffer<float4> cell = ResourceDescriptorHeap[U_VGCELL]; cell[g.first + i] = float4(c.xyz, max(c.w, 0.5f * b));
  }
}
