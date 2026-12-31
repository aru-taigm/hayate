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
#if HY_CATCHER
/* Shadow catchers, as in Cycles kernel/film/light_passes.h: where the camera sees one, the light on it is counted twice, once as it is and once in a world where only the catchers and the lights exist.
 * What the first is of the second is the shadow (or the light that other objects throw there). Cycles splits the path in two. Here the same samples are traced once more, FF_CATCH_PASS, with the same
 * random numbers: without a shadow both are equal, sample by sample. U_FILM then holds only what is seen beside the catchers.
 * Entries per slot: light on catchers, even and odd samples (w: how many samples saw one) | the same with nothing else there | the background behind them (w: how much of the other picture is empty) */
#define CATCH_N 5u
void film_catch(uint slot, uint i, float4 v) { RWStructuredBuffer<float4> c = ResourceDescriptorHeap[U_CATCH]; i += slot * CATCH_N; c[i] = c[i] + v; }
bool film_catcher(uint slot, uint s, float3 L, uint fl) {
  if (F.flags & FF_CATCH_PASS) { if (fl & PF_CATCHER) film_catch(slot, 2u + (s & 1u), float4(L, 0.0f)); return true; }
  if (!(fl & PF_CATCHER)) return false;
  film_catch(slot, s & 1u, float4(L, 0.0f)); return true;
}
#endif
void film_add(uint slot, uint k, float3 L, uint fl) {      // fl: PF_* of the path
  RWStructuredBuffer<float4> f = ResourceDescriptorHeap[U_FILM];
  uint s = F.sample_base + k * F.slots_per_pixel + slot % F.slots_per_pixel;
#if HY_CATCHER
  if (film_catcher(slot, s, L, fl)) return;
#endif
  uint i = slot * 2u + (s & 1u); f[i].rgb = f[i].rgb + L;
}
#if HY_ALPHA
// film_write_transparent(): what a path that the camera sees straight through carries to the background or to a holdout
void film_clear(uint slot, float a, uint fl) {
  if (!isfinite(a)) return;
#if HY_CATCHER
  if ((F.flags & FF_CATCH_PASS) && !(fl & PF_CATCHER)) return;
  if (!(fl & PF_CATCHER)) film_catch(slot, 4u, float4(0, 0, 0, a));
#endif
  RWStructuredBuffer<float> al = ResourceDescriptorHeap[U_ALPHA]; al[slot] += a;
}
#endif
#if HY_VOLUME
// Light on a volume has entries of its own: two shadow rays of a slot can end at the same time
void film_add_volume(uint slot, uint k, float3 L, uint fl) {
  RWStructuredBuffer<float4> f = ResourceDescriptorHeap[U_FILM];
  uint s = F.sample_base + k * F.slots_per_pixel + slot % F.slots_per_pixel;
#if HY_CATCHER
  if (film_catcher(F.nslots + slot, s, L, fl)) return;
#endif
  uint i = (F.nslots + slot) * 2u + (s & 1u); f[i].rgb = f[i].rgb + L;
}
#endif
#endif
