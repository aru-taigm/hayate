// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Resets per frame slot state.
#include "engine.hlsli"
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  uint s = id.x + P.a; if (s >= F.nslots) return;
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
