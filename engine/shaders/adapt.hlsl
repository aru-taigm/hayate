// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Adaptive sampling: from the noise between the two halves of the first samples to a number of samples per pixel.
// sd = noise of the denoiser input relative to the brightness as the eye sees it; wanted samples = k * sd^.7, k is solved on the CPU from the histogram so that the mean is right.
// P.a: step, P.b: asuint(k), P.c, P.d: least and most samples
#include "engine.hlsli"
#define NP (F.w * F.h)
float lum(float3 c) { return dot(min(c, 50.0f), float3(0.2126f, 0.7152f, 0.0722f)); }
float blur(uint2 p, uint plane, bool vert, float sigma) {
  RWStructuredBuffer<float> t = ResourceDescriptorHeap[U_ADAPT]; int r = int(ceil(2.5f * sigma)); float s = 0, w = 0; int2 lim = int2(F.w, F.h);
  for (int i = -r; i <= r; i++) { int2 q = int2(p) + (vert ? int2(0, i) : int2(i, 0)); if (any(q < 0) || any(q >= lim)) continue; float g = exp(-0.5f * i * i / (sigma * sigma)); s += g * t[plane * NP + q.y * F.w + q.x]; w += g; }
  return s / w;
}
#define HBIN(x) (uint)clamp((log2(max(x, 1e-9f)) + 20.0f) * 32.0f, 0.0f, 1023.0f)
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= F.w || id.y >= F.h) return; uint i = id.y * F.w + id.x, k;
  RWStructuredBuffer<float> t = ResourceDescriptorHeap[U_ADAPT]; RWStructuredBuffer<uint> hs = ResourceDescriptorHeap[U_AHIST];
  uint first = pixel_slot(id.xy);
  if (P.a == 0) {        // brightness, squared noise of the mean
    RWStructuredBuffer<float4> film = ResourceDescriptorHeap[U_FILM]; float4 A = 0, B = 0; for (k = 0; k < F.slots_per_pixel; k++) { A += film[(first + k) * 2]; B += film[(first + k) * 2 + 1]; }
#if HY_VOLUME
    for (k = 0; k < F.slots_per_pixel; k++) { A += film[(F.nslots + first + k) * 2]; B += film[(F.nslots + first + k) * 2 + 1]; }
#endif
#if HY_CATCHER
    { RWStructuredBuffer<float4> c = ResourceDescriptorHeap[U_CATCH]; for (k = 0; k < F.slots_per_pixel; k++) { A.rgb += c[(first + k) * 5u].rgb; B.rgb += c[(first + k) * 5u + 1u].rgb; }
#if HY_VOLUME
      for (k = 0; k < F.slots_per_pixel; k++) { A.rgb += c[(F.nslots + first + k) * 5u].rgb; B.rgb += c[(F.nslots + first + k) * 5u + 1u].rgb; }
#endif
    }
#endif
   
    float a = lum(A.rgb / max(A.w, 1.0f)), b = lum(B.rgb / max(B.w, 1.0f)); t[i] = 0.5f * (a + b); t[NP + i] = (a - b) * (a - b) * 0.25f;
  }
  else if (P.a == 1) t[2 * NP + i] = blur(id.xy, 0, false, 2.0f);
  else if (P.a == 2) t[3 * NP + i] = t[NP + i] / pow(blur(id.xy, 2, true, 2.0f) + 0.05f, 1.2f);
  else if (P.a == 3) t[i] = blur(id.xy, 3, false, 4.0f);
  else if (P.a == 4) { float x = pow(max(blur(id.xy, 0, true, 4.0f), 0.0f), 0.35f); t[NP + i] = x; uint o; InterlockedAdd(hs[HBIN(x)], 1u, o); }
  else if (P.a == 5) {
    uint n = (uint)clamp(asfloat(P.b) * t[NP + i] + 0.5f, (float)P.c, (float)P.d), m = 2u * F.slots_per_pixel; n = (n + m / 2) / m * 2u;     // per slot, even: both halves get the same number
    RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH];
    for (k = 0; k < F.slots_per_pixel; k++) if (n > path[first + k].sample) { path[first + k].goal = n; key[first + k] = KEY_DEAD; }
  }
}
