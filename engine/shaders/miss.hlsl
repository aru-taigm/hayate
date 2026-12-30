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
#if HY_ALPHA
  if ((F.flags & FF_CLEAR) && !(fl & PF_AWAY)) film_clear(slot, avg3(p.thr)); else {
#endif
  if (F.light_flags & 32u) {
    StructuredBuffer<SkyRec> sk = ResourceDescriptorHeap[H_WORLDS]; SkyRec r = sk[sky_kind((p.b1 >> 8) & 255u, fl)];
    L += sky_map(r, D) * (skip || !(F.light_flags & 1u) ? 1.0f : power_heuristic(p.mis_pdf, env_pdf(D) * F.env_mis * pick));
    if (in_sun(D) && any(sun_radiance(D) + r.sun_bottom + r.sun_top > 0.0f)) L += sun_disc(D, r.sun_bottom, r.sun_top) * (skip ? 1.0f : power_heuristic(p.mis_pdf, sun_mis(pick)));
  }
  else if (F.light_flags & 1u) L += env_radiance(D) * (skip ? 1.0f : power_heuristic(p.mis_pdf, env_pdf(D) * F.env_mis * pick));
  if (!(F.light_flags & 32u) && in_sun(D)) L += sun_radiance(D) * (skip ? 1.0f : power_heuristic(p.mis_pdf, sun_mis(pick)));
#if HY_ALPHA
  }
#endif
#if HY_LAMPS
  if (F.nlamp) L += lamps_in_sky(ray[slot * 2].xyz, D, (p.b1 >> 8) & 255u, (fl & PF_REFLECT) != 0, p.mis_pdf, skip, ray[slot * 2 + 1].w);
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
