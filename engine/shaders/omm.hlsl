// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Bakes 4-state opacity micromaps of cutout triangles by sampling hy_cutout densely.
// P.a first omm, P.b count, P.c subdivision level, P.d output byte offset. One thread writes 16 micro triangles (32 bits).
#include "engine.hlsli"
#include "cut.hlsli"
uint even_bits(uint x) { x &= 0x55555555u; x = (x | (x >> 1)) & 0x33333333u; x = (x | (x >> 2)) & 0x0f0f0f0fu; x = (x | (x >> 4)) & 0x00ff00ffu; x = (x | (x >> 8)) & 0x0000ffffu; return x; }
uint prefix_eor(uint x) { x ^= x >> 1; x ^= x >> 2; x ^= x >> 4; x ^= x >> 8; return x; }
// position on the micromap curve -> barycentrics of the micro triangle (order defined by the DXR 1.2 specification)
void micro_bary(uint index, uint level, out float2 a, out float2 b, out float2 c) {
  uint b0 = even_bits(index), b1 = even_bits(index >> 1), fx = prefix_eor(b0), fy = prefix_eor(b0 & ~b1), t = fy ^ b1, m = (1u << level) - 1u;
  uint iu = ((fx & ~t) | (b0 & ~t) | (~b0 & ~fx & t)) & m, iv = (fy ^ b0) & m, iw = ((~fx & ~t) | (b0 & ~t) | (~b0 & fx & t)) & m;
  bool up = ((iu ^ iv ^ iw) & 1u) != 0; if (!up) { iu++; iv++; }
  float s = 1.0f / float(1u << level), d = up ? s : -s; a = float2(iu, iv) * s; b = a + float2(d, 0); c = a + float2(0, d);
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
  StructuredBuffer<uint4> list = ResourceDescriptorHeap[H_OMMTRI]; RWByteAddressBuffer o = ResourceDescriptorHeap[U_OMM];
  uint words = 1u << (2u * P.c - 4u), i = (gid.y * 65535u + gid.x) * 64u + gi; if (i >= P.b * words) return;
  uint4 T = list[P.a + i / words]; uint w = i % words, bits = 0;    // T: instance-less: mesh, prim, material, first stream
  load_tri(T.x, T.y); bind_material(T.zw); ShadeCtx c = (ShadeCtx)0; c.mesh = T.x; c.prim = T.y; c.N = c.Ng = float3(0, 0, 1);
  for (uint k = 0; k < 16; k++) {
    float2 a, b, d; micro_bary(w * 16u + k, P.c, a, b, d); uint n = 0, hit = 0; const uint R = OMM_SAMPLES;
    for (uint y = 0; y <= R; y++) for (uint x = 0; x <= R - y; x++) { c.bary = a + (b - a) * (float(x) / R) + (d - a) * (float(y) / R); if (hy_cutout(T.z, c)) hit++; n++; }
    bits |= (hit == 0 ? 0u : hit == n ? 1u : 3u) << (2u * k);
  }
  o.Store(P.d + i * 4u, bits);
}
