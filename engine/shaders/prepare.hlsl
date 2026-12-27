// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Collects live slots, starts new samples on free ones (camera rays). Follows Cycles kernel/camera/camera.h.
#include "engine.hlsli"
#include "film.hlsli"
#if HY_VOLUME
#include HY_VOLUME_FILE
#include "vol.hlsli"
#endif
/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0 (aperture and camera code) */
float2 uniform_disk(float2 r) {
  float a = 2.0f * r.x - 1.0f, b = 2.0f * r.y - 1.0f, phi, rad;
  if (a == 0.0f && b == 0.0f) return 0;
  if (a * a > b * b) { rad = a; phi = HY_PI_4 * (b / a); } else { rad = b; phi = HY_PI_2 - HY_PI_4 * (a / b); }
  return rad * float2(cos(phi), sin(phi));
}
float2 regular_polygon(float corners, float rotation, float2 r) {
  float u = r.x, v = r.y, corner = floor(u * corners);
  u = sqrt(u * corners - corner); v = v * u; u = 1.0f - u;
  float angle = HY_PI / corners; float2 p = float2((u + v) * cos(angle), (u - v) * sin(angle));
  rotation += corner * 2.0f * angle; float c = cos(rotation), s = sin(rotation);
  return float2(c * p.x - s * p.y, s * p.x + c * p.y);
}
void cam_at(float time, out float3x3 R, out float3 pos) {
  StructuredBuffer<float4> cb = ResourceDescriptorHeap[H_CAM];
  int m = int(F.cam_steps) - 1, i = min(int(time * m), max(m - 1, 0)); float t = m > 0 ? time * m - i : 0.0f; int j = min(i + 1, m);
  float4 q = normalize(cb[i * 2] * (1.0f - t) + cb[j * 2] * t); pos = cb[i * 2 + 1].xyz * (1.0f - t) + cb[j * 2 + 1].xyz * t;
  R = float3x3(1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.w * q.z), 2 * (q.x * q.z + q.w * q.y),
               2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.w * q.x),
               2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y));
}
float filter_at(float u) {
  StructuredBuffer<float> f = ResourceDescriptorHeap[H_FILTER];
  float x = u * (F.filter_n - 1); uint i = min(uint(x), F.filter_n - 1), j = min(i + 1, F.filter_n - 1); return lerp(f[i], f[j], x - i);
}
void start_path(uint slot, uint k) {
  rng_setup(slot, k); g_dim = 0;
  float2 fu = rng2(DIM_FILTER); float3 tl = rng3(DIM_LENS);
  float2 px = float2(slot_pixel(slot)) + float2(F.crop_x, F.crop_y) + float2(filter_at(fu.x), filter_at(fu.y));
  float2 ps = float2(F.viewplane.y - F.viewplane.x, F.viewplane.w - F.viewplane.z) / float2(F.full_w, F.full_h);
  float2 v = float2(F.viewplane.x + px.x * ps.x, F.viewplane.w - px.y * ps.y);
  float3 c = float3(v, 1.0f), P0 = 0, D = normalize(c);        // camera space, +z forward
  float zinv = length(c);                                       // 1 / normalize(c).z
  float dD = 0.5f * (length(normalize(c + float3(ps.x, 0, 0)) - D) + length(normalize(c + float3(0, ps.y, 0)) - D));
  if (F.aperture > 0.0f) {
    float2 l = F.blades == 0 ? uniform_disk(tl.yz) : regular_polygon(float(F.blades), F.blade_rot, tl.yz);
    l.x *= 1.0f / F.blade_ratio; l *= F.aperture;
    P0 = float3(l, 0.0f); D = normalize(c * F.focus - P0);
  }
  float3x3 R; float3 pos; cam_at(tl.x, R, pos);
  P0 = float3(P0.xy, -P0.z); D = float3(D.xy, -D.z);            // Blender cameras look along -z
  float3 wP = mul(R, P0) + pos, wD = normalize(mul(R, D));
  float n = F.cam_near * zinv;
  RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY];
  ray[slot * 2] = float4(wP + n * wD, 0.0f); ray[slot * 2 + 1] = float4(wD, F.cam_far * zinv - n);
#if HY_HAIR
  { RWStructuredBuffer<uint2> sf = ResourceDescriptorHeap[U_SELF]; sf[slot] = uint2(ST_NONE, 0); }
#endif
  RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH];
  PathRec p; p.thr = 1; p.mis_pdf = 0; p.min_pdf = HY_FLT_MAX; p.dP = n * dD; p.dD = dD; p.b0 = 0;
  p.b1 = (HY_VIS_CAMERA << 8) | ((PF_MIS_SKIP | ((F.flags & FF_AOV) ? PF_FEATURES : PF_AOV_DONE)) << 16);
  p.sample = k + 1; p.fthr = pack_f11(1.0f); p.goal = path[slot].goal & 0xffffffu; path[slot] = p;
  RWStructuredBuffer<float4> film = ResourceDescriptorHeap[U_FILM];
  film[slot * 2 + (g_sample & 1u)].w += 1.0f;
#if HY_VOLUME
  VolRec vr; vr.prob = 1.0f; vr.state = 0; RWStructuredBuffer<VolRec> vb = ResourceDescriptorHeap[U_VREC]; vb[slot] = vr;
#if HY_MOTION
  g_time = tl.x;
#endif
  vs_store(slot, vol_enclosing(wP + n * wD, HY_VIS_CAMERA));
#endif
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint slot = id.x; bool live = false, stop = false;
  if (slot < F.nslots) {
    RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY];
    uint kv = key[slot];
    stop = kv == KEY_LIVE_STOP; live = kv == KEY_LIVE || stop;
    if (kv == KEY_DEAD) {
      RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH];
      uint k = path[slot].sample;
      if (k < (path[slot].goal & 0xffffffu)) { start_path(slot, k); live = true; } else key[slot] = KEY_DONE;
    }
  }
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], q = ResourceDescriptorHeap[U_QUEUE];
  uint n = WaveActiveCountBits(live), base = 0;
  if (WaveIsFirstLane()) InterlockedAdd(cnt[CNT_ACTIVE], n, base);
  base = WaveReadLaneFirst(base) + WavePrefixCountBits(live);
  if (live) q[base] = slot | (stop ? QUEUE_STOP : 0u);
}
