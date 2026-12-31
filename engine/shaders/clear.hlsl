// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Resets per frame slot state.
#include "engine.hlsli"
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint s = id.x + P.a; if (s >= F.nslots) return;
#if HY_CATCHER
  RWStructuredBuffer<float4> c = ResourceDescriptorHeap[U_CATCH]; uint i;
  if (P.b == 1u) {      // FF_CATCH_PASS starts: the same samples again where one of them saw a shadow catcher
    RWStructuredBuffer<uint> kb = ResourceDescriptorHeap[U_KEY]; RWStructuredBuffer<PathRec> pb = ResourceDescriptorHeap[U_PATH];
    kb[s] = KEY_DEAD; pb[s].sample = 0; if (!(c[s * 5u].w + c[s * 5u + 1u].w > 0.0f)) pb[s].goal = 0; return;
  }
  for (i = 0; i < 5u; i++) c[s * 5u + i] = 0.0f;
#if HY_VOLUME
  for (i = 0; i < 5u; i++) c[(F.nslots + s) * 5u + i] = 0.0f;
#endif
#endif
  RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; key[s] = KEY_DEAD;
  RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH]; path[s].sample = 0; path[s].goal = (F.spp + F.slots_per_pixel - 1u - s % F.slots_per_pixel) / F.slots_per_pixel;
  RWStructuredBuffer<float4> film = ResourceDescriptorHeap[U_FILM]; film[s * 2] = 0; film[s * 2 + 1] = 0;
#if HY_VOLUME
  film[(F.nslots + s) * 2] = 0; film[(F.nslots + s) * 2 + 1] = 0;
#endif
#if HY_ALPHA
  { RWStructuredBuffer<float> al = ResourceDescriptorHeap[U_ALPHA]; al[s] = 0; }
#endif
  if (F.flags & FF_AOV) { RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV]; AovRec z = (AovRec)0; z.obj = 0xffffffffu; z.inst = 0xffffffffu; aov[s] = z; }
}
