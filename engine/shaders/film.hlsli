// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Film writes. Every slot owns its film entries, so no atomics are needed.
#ifndef HY_FILM_HLSLI
#define HY_FILM_HLSLI
// Cycles film_clamp_light: limit on the sum of the channels; the limit is already multiplied by 3 on the host
float3 film_clamp(float3 L, int bounce) {
  if (!all(isfinite(L))) { RWStructuredBuffer<uint> n = ResourceDescriptorHeap[U_COUNT]; InterlockedAdd(n[CNT_BAD], 1u); return 0; }
  float lim = bounce > 0 ? F.clamp_indirect : F.clamp_direct, s = abs(L.x) + abs(L.y) + abs(L.z);
  return (lim > 0.0f && s > lim) ? L * (lim / s) : L;
}
void film_add(uint slot, uint k, float3 L) {
  RWStructuredBuffer<float4> f = ResourceDescriptorHeap[U_FILM];
  uint s = F.sample_base + k * F.slots_per_pixel + slot % F.slots_per_pixel;
  uint i = slot * 2u + (s & 1u); f[i].rgb = f[i].rgb + L;
}
#if HY_ALPHA
// film_write_transparent(): what a path that the camera sees straight through carries to the background or to a holdout
void film_clear(uint slot, float a) { if (isfinite(a)) { RWStructuredBuffer<float> al = ResourceDescriptorHeap[U_ALPHA]; al[slot] += a; } }
#endif
#if HY_VOLUME
// Light on a volume has entries of its own: two shadow rays of a slot can end at the same time
void film_add_volume(uint slot, uint k, float3 L) {
  RWStructuredBuffer<float4> f = ResourceDescriptorHeap[U_FILM];
  uint s = F.sample_base + k * F.slots_per_pixel + slot % F.slots_per_pixel;
  uint i = (F.nslots + slot) * 2u + (s & 1u); f[i].rgb = f[i].rgb + L;
}
#endif
#endif
