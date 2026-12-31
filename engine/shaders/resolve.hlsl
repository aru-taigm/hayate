// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Slots -> image layers. P.a: byte offsets come from the layout in render.cpp (all layers are w*h, rows top to bottom).
#include "engine.hlsli"
cbuffer L : register(b2) { uint4 off0, off1, off2; };   // color, color_a, color_b, albedo | normal, position, object, coverage | dprev, dnext, -, -
// f32tof16 rounds towards zero, so round to the nearest half first
uint2 h4(float4 v) { uint4 h = f32tof16(asfloat((asuint(clamp(v, -65504.0f, 65504.0f)) + 0x1000u) & ~0x1fffu)); return uint2(h.x | (h.y << 16), h.z | (h.w << 16)); }
#if HY_CATCHER
// film_calculate_shadow_catcher(): what is left of the light. on: light on the catchers (w: samples that saw one), free: the same without other objects, a: alpha of the whole picture
float3 catch_ratio(float4 on, float3 free, float a) {
  const float3 r = on.w > 0.0f ? select(free != 0.0f, on.rgb / select(free != 0.0f, free, 1.0f), 1.0f) : 1.0f; return (1.0f - a) + a * r;
}
#endif
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= F.w || id.y >= F.h) return;
  RWStructuredBuffer<float4> film = ResourceDescriptorHeap[U_FILM]; RWByteAddressBuffer o = ResourceDescriptorHeap[U_OUT];
  uint first = pixel_slot(id.xy), i = id.y * F.w + id.x; float4 A = 0, B = 0;
  for (uint k = 0; k < F.slots_per_pixel; k++) { A += film[(first + k) * 2]; B += film[(first + k) * 2 + 1]; }
#if HY_VOLUME
  for (uint m = 0; m < F.slots_per_pixel; m++) { A += film[(F.nslots + first + m) * 2]; B += film[(F.nslots + first + m) * 2 + 1]; }
#endif
  float n = A.w + B.w, alpha = 1.0f;
#if HY_ALPHA
  { RWStructuredBuffer<float> al = ResourceDescriptorHeap[U_ALPHA]; float t = 0.0f; for (uint z = 0; z < F.slots_per_pixel; z++) t += al[first + z]; alpha = saturate(1.0f - t / max(n, 1.0f)); }
#endif
#if HY_CATCHER
  // film_calculate_shadow_catcher_matte_with_shadow(). Layers from off2.z on: shadow, what is behind (w: alpha without shadow), and for the denoiser the shadow of both halves and a grey albedo
  {
    RWStructuredBuffer<float4> cb = ResourceDescriptorHeap[U_CATCH]; float4 c[5]; uint x, y; [unroll] for (x = 0; x < 5u; x++) c[x] = 0.0f;
    for (y = 0; y < F.slots_per_pixel; y++) for (x = 0; x < 5u; x++) c[x] += cb[(first + y) * 5u + x];
#if HY_VOLUME
    for (y = 0; y < F.slots_per_pixel; y++) for (x = 0; x < 5u; x++) c[x] += cb[(F.nslots + first + y) * 5u + x];
#endif
    const float3 r = catch_ratio(c[0] + c[1], c[2].rgb + c[3].rgb, alpha), M = (A.rgb + B.rgb) / max(n, 1.0f), back = c[4].rgb / max(n, 1.0f); const float am = saturate(1.0f - c[4].w / max(n, 1.0f)), all_ = (1.0f - am) * (1.0f - saturate(avg3(r))) + am;
    const uint size = (F.w * F.h * 8u + 15u) & ~15u, at = off2.z + i * 8u;
    o.Store2(off0.x + i * 8, h4(F.flags & FF_CATCH_APART ? float4(M, am) : F.flags & FF_CATCH_OVER ? float4(M + back * (1.0f - all_), 1.0f) : float4(M, all_)));
    o.Store2(at, h4(float4(r, c[0].w + c[1].w > 0.0f))); o.Store2(at + size, h4(float4(back, am)));
    if (F.flags & FF_AOV) { o.Store2(at + 2u * size, h4(float4(catch_ratio(c[0], c[2].rgb, alpha), 1.0f))); o.Store2(at + 3u * size, h4(float4(B.w > 0.0f ? catch_ratio(c[1], c[3].rgb, alpha) : catch_ratio(c[0], c[2].rgb, alpha), 1.0f))); o.Store2(at + 4u * size, h4(float4(0.5f, 0.5f, 0.5f, 1.0f))); }
  }
#else
  o.Store2(off0.x + i * 8, h4(float4((A.rgb + B.rgb) / max(n, 1.0f), alpha)));
#endif
  if (!(F.flags & FF_AOV)) return;
  o.Store2(off0.y + i * 8, h4(float4(A.rgb / max(A.w, 1.0f), 1.0f))); o.Store2(off0.z + i * 8, h4(float4((B.w > 0 ? B.rgb / max(B.w, 1.0f) : A.rgb / max(A.w, 1.0f)), 1.0f)));
  RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV]; AovRec a = aov[first]; float3 al = a.albedo, no = a.normal;
  for (uint j = 1; j < F.slots_per_pixel; j++) { AovRec q = aov[first + j]; al += q.albedo; no += q.normal; if (q.obj == a.obj) { a.pos += q.pos; a.n += q.n; } else if (q.n > a.n) a = q; }
  o.Store2(off0.w + i * 8, h4(float4(al / max(n, 1.0f), 1.0f))); o.Store2(off1.x + i * 8, h4(float4(no / max(n, 1.0f), 0.0f)));
  o.Store3(off1.y + i * 12, asuint(a.pos / max(a.n, 1.0f))); o.Store(off1.z + i * 4, a.obj); o.Store(off1.w + i * 4, asuint(a.n / max(n, 1.0f)));
  float3 dp = 0, dn = 0;
  if (a.inst != 0xffffffffu && a.obj != 0xffffffffu) {
    StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; InstRec I = ib[a.inst]; load_tri(I.mesh, a.prim);
#if HY_HAIR
    if (mesh_kind()) {      // moves with the middle of the curve
      StructuredBuffer<float4> xp = ResourceDescriptorHeap[H_XPREV], xn = ResourceDescriptorHeap[H_XNEXT]; uint x = a.inst * 3, i1 = g_vi.x + (mesh_kind() == HY_KIND_POINT ? 0u : 1u); float3 q = lerp(hair_key_at(g_mesh.pos, g_vi.x).xyz, hair_key_at(g_mesh.pos, i1).xyz, a.u), W = hy_transform_point(m34(I.o2w), q);
      dp = hy_transform_point(float3x4(xp[x], xp[x + 1], xp[x + 2]), lerp(hair_key_at(g_mesh.pos_prev, g_vi.x).xyz, hair_key_at(g_mesh.pos_prev, i1).xyz, a.u)) - W;
      dn = hy_transform_point(float3x4(xn[x], xn[x + 1], xn[x + 2]), lerp(hair_key_at(g_mesh.pos_next, g_vi.x).xyz, hair_key_at(g_mesh.pos_next, i1).xyz, a.u)) - W;
    } else {
#endif
    StructuredBuffer<float4> xp = ResourceDescriptorHeap[H_XPREV], xn = ResourceDescriptorHeap[H_XNEXT]; uint x = a.inst * 3; float3 v0, v1, v2; float w0 = 1.0f - a.u - a.v;
    tri_verts(g_mesh.pos, v0, v1, v2); float3 q = v0 * w0 + v1 * a.u + v2 * a.v, W = hy_transform_point(m34(I.o2w), q), r = q;
    if (g_mesh.flags & MESH_DYNAMIC) { tri_verts(g_mesh.pos_prev, v0, v1, v2); r = v0 * w0 + v1 * a.u + v2 * a.v; }
    dp = hy_transform_point(float3x4(xp[x], xp[x + 1], xp[x + 2]), r) - W; r = q;
    if (g_mesh.flags & MESH_DYNAMIC) { tri_verts(g_mesh.pos_next, v0, v1, v2); r = v0 * w0 + v1 * a.u + v2 * a.v; }
    dn = hy_transform_point(float3x4(xn[x], xn[x + 1], xn[x + 2]), r) - W;
#if HY_HAIR
    }
#endif
  }
  o.Store2(off2.x + i * 8, h4(float4(dp, 0))); o.Store2(off2.y + i * 8, h4(float4(dn, 0)));
}
