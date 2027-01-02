// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Adaptive sampling: from the noise between the two halves of the first samples to a number of samples per pixel.
// sd = noise relative to the brightness as the eye sees it, of what the denoiser left over in the frame before or, without one, of this picture; wanted samples = k * sd, k is solved on the CPU from the histogram so that the mean is right.
// P.a: step, P.b: asuint(k); in step 0 what is left over of a noise of 1 where the frame before did not see the place, 0: there is no frame before. P.c, P.d: least and most samples
#include "engine.hlsli"
#include "moves.hlsli"
float lum(float3 c) { return dot(min(c, 50.0f), float3(0.2126f, 0.7152f, 0.0722f)); }
cbuffer Back : register(b2) { float4 back0, back1, back3; };      // place of a point in the picture of the frame before: x, y and the divisor
// What the denoiser could not remove is what matters, not the noise before it: a smooth wall needs few samples however noisy it is. Two halves of the frame before, each denoised alone, tell how much is left where.
// It is measured with other samples than those of this frame, so it cannot make the picture darker either. Squared error of the brightness for 64 samples, below 0 if the frame before does not show this place.
float left_over(uint first, uint at) {
  RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV]; AovRec a = aov[first]; for (uint j = 1; j < F.slots_per_pixel; j++) { AovRec q = aov[first + j]; if (q.obj == a.obj) { a.pos += q.pos; a.n += q.n; } else if (q.n > a.n) a = q; }
  uint i = at;      // the sky, with fog in front of it perhaps: close enough, the noise is blurred anyway
  if (a.obj != 0xffffffffu) {
    if (!(a.n > 0.0f)) return -1.0f; float3 dp, dn; aov_moves(a, dp, dn); const float4 X = float4(a.pos / a.n + dp, 1.0f); const float w = dot(back3, X); const float2 u = float2(dot(back0, X), dot(back1, X)) / w;
    if (!(w > 0.0f) || !all(u >= 0.0f) || !all(u < float2(F.w, F.h))) return -1.0f; i = uint(u.y) * F.w + uint(u.x);
  }
  RWByteAddressBuffer place = ResourceDescriptorHeap[U_BACK], light = ResourceDescriptorHeap[U_BACK + 1], guide = ResourceDescriptorHeap[U_BACK + 2], clean = ResourceDescriptorHeap[U_BACK + 3];
  if (place.Load(i * 16 + 12) != a.obj) return -1.0f; const uint2 c = clean.Load2(i * 16); const float n = max(f16tof32(light.Load(i * 16 + 12)), 1.0f), sd = f16tof32(guide.Load(i * 8 + 4) >> 16) * (lum(f16tof32(uint3(c.x, c.x >> 16, c.y))) + 0.02f);
  return sd * sd * pow(n / 64.0f, 0.6f);
}
#define NP (F.w * F.h)
// The number of a pixel must not depend on its own samples: if a rare bright sample asked for more samples, it would count less in the mean than it has to, and the picture would get darker.
// So the last blur leaves the pixel itself out (own: its weight in the two blurs of sigma 4), only the noise around it counts.
float blur(uint2 p, uint plane, bool vert, float sigma) {
  RWStructuredBuffer<float> t = ResourceDescriptorHeap[U_ADAPT]; int r = int(ceil(2.5f * sigma)); float s = 0, w = 0; int2 lim = int2(F.w, F.h);
  for (int i = -r; i <= r; i++) { int2 q = int2(p) + (vert ? int2(0, i) : int2(i, 0)); if (any(q < 0) || any(q >= lim)) continue; float g = exp(-0.5f * i * i / (sigma * sigma)); s += g * t[plane * NP + q.y * F.w + q.x]; w += g; }
  return s / w;
}
float weight0(uint at, uint size, float sigma) { int r = int(ceil(2.5f * sigma)); float w = 0; for (int i = -r; i <= r; i++) { int q = int(at) + i; if (q >= 0 && q < int(size)) w += exp(-0.5f * i * i / (sigma * sigma)); } return 1.0f / w; }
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
   
    float a = lum(A.rgb / max(A.w, 1.0f)), b = lum(B.rgb / max(B.w, 1.0f)); t[i] = 0.5f * (a + b); float v = (a - b) * (a - b) * 0.25f;
    if (P.b != 0u) {
      const float e = left_over(first, i); v *= P.c / 64.0f; uint o;      // both for 64 samples
      if (e > 0.0f && v > 0.0f) { InterlockedAdd(hs[1024], 1u, o); InterlockedAdd(hs[1025], uint((clamp(log2(e) - log2(v), -20.0f, 20.0f) + 20.0f) * 4.0f), o); }      // their usual ratio, for the next frame
      v = e < 0.0f ? v * asfloat(P.b) : e;
    }
    t[NP + i] = v;
  }
  else if (P.a == 1) t[2 * NP + i] = blur(id.xy, 0, false, 2.0f);
  else if (P.a == 2) t[3 * NP + i] = t[NP + i] / pow(blur(id.xy, 2, true, 2.0f) + 0.05f, 1.2f);
  else if (P.a == 3) t[i] = blur(id.xy, 3, false, 4.0f);
  else if (P.a == 4) { const float own = weight0(id.x, F.w, 4.0f) * weight0(id.y, F.h, 4.0f), x = sqrt(max((blur(id.xy, 0, true, 4.0f) - own * t[3 * NP + i]) / (1.0f - own), 0.0f)); t[NP + i] = x; uint o; InterlockedAdd(hs[HBIN(x)], 1u, o); }
  else if (P.a == 5) {
    uint n = (uint)clamp(asfloat(P.b) * t[NP + i] + 0.5f, (float)P.c, (float)P.d), m = 2u * F.slots_per_pixel; n = (n + m / 2) / m * 2u;     // per slot, even: both halves get the same number
    RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH];
    for (k = 0; k < F.slots_per_pixel; k++) if (n > path[first + k].sample) { path[first + k].goal = n; key[first + k] = KEY_DEAD; }
  }
}
