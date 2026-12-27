// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Rays that left the scene: environment and sun disc, weighted against next event estimation.
#include "engine.hlsli"
#include "light.hlsli"
#include "film.hlsli"
#if HY_LAMPS
#include "lamps.hlsli"
#endif
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= P.b) return;
  RWStructuredBuffer<uint> s = ResourceDescriptorHeap[U_SORTED], key = ResourceDescriptorHeap[U_KEY]; uint slot = s[P.a + id.x];
  RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY]; RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH];
  PathRec p = path[slot]; float3 D = ray[slot * 2 + 1].xyz; uint fl = p.b1 >> 16; float3 L = 0;
  bool skip = fl & PF_MIS_SKIP;
  float pick = 1.0f;
#if HY_LAMPS
  if (F.light_flags & 16u) pick = float(p.goal >> 24) / 255.0f;
#endif
  if (F.light_flags & 1u) L += env_radiance(D) * (skip ? 1.0f : power_heuristic(p.mis_pdf, env_pdf(D) * F.env_mis * pick));
  if (in_sun(D)) L += sun_radiance(D) * (skip ? 1.0f : power_heuristic(p.mis_pdf, F.sun_pdf));
#if HY_LAMPS
  if (F.nlamp) L += lamps_in_sky(ray[slot * 2].xyz, D, (p.b1 >> 8) & 255u, (fl & PF_REFLECT) != 0, p.mis_pdf, skip);
#endif
  float3 c = film_clamp(p.thr * L, int(p.b0 & 255u) - 1);
  film_add(slot, p.sample - 1, c);
  if (F.flags & FF_AOV) {
    RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV];
    if (fl & PF_FEATURES) aov[slot].albedo += unpack_f11(p.fthr) * c;
    if (!(fl & PF_AOV_DONE)) {   // camera ray saw the sky
      AovRec a = aov[slot];
      if (a.obj == 0xffffffffu) { a.votes++; a.n += 1; a.pos += D; } else if (a.votes == 0) { a.obj = 0xffffffffu; a.votes = 1; a.n = 1; a.pos = D; a.inst = 0xffffffffu; } else a.votes--;
      aov[slot].obj = a.obj; aov[slot].votes = a.votes; aov[slot].n = a.n; aov[slot].pos = a.pos; aov[slot].inst = a.inst;
    }
  }
  key[slot] = 0xffffffffu;
}
