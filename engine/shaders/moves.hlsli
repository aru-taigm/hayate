// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// From this frame to the one before and the one after: how far what a pixel shows moves in the world.
#ifndef HY_MOVES_HLSLI
#define HY_MOVES_HLSLI
void aov_moves(AovRec a, out float3 dp, out float3 dn) {
  dp = 0; dn = 0;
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
}
#endif
