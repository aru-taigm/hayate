// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// How far the vertices of a mesh move: the Displacement output of one material at every vertex, in object space.
// Set up like Cycles' shader_setup_from_displace(). P.a first entry of H_DLIST, P.b count, P.c mesh.
#include HY_MATERIAL_FILE
#include "engine.hlsli"
[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gi : SV_GroupIndex) {
  uint i = (gid.y * 65535u + gid.x) * 64u + gi; if (i >= P.b) return; i += P.a;
  StructuredBuffer<DispVertex> list = ResourceDescriptorHeap[H_DLIST]; DispVertex v = list[i]; StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_DINST]; InstRec I = ib[0];
  uint prim = v.corner / 3u, k = v.corner % 3u; load_tri(P.c, prim); g_streams = tri_binding(prim).y;
  ShadeCtx c = (ShadeCtx)0; c.mesh = P.c; c.prim = prim; c.bary = float2(k == 1u, k == 2u); c.o2w = m34(I.o2w); c.w2o = m34(I.w2o); c.obj_random = I.random; c.obj_color = I.color; c.particle = I.pad; c.min_ray_pdf = HY_FLT_MAX;
  float3 a, b, d; tri_verts(0, a, b, d); float3 e1 = hy_transform_dir(c.o2w, b - a), e2 = hy_transform_dir(c.o2w, d - a);
  c.P = hy_transform_point(c.o2w, k == 0u ? a : k == 1u ? b : d); c.Ng = normalize(hy_transform_dir_transposed(c.w2o, normalize(cross(b - a, d - a))));
  c.N = length(v.n) > 0.0f ? normalize(hy_transform_dir_transposed(c.w2o, v.n)) : c.Ng; c.I = c.N;
  c.dP = 0.5f * (length(e1) + length(e2)); float3 x, y; hy_make_orthonormals(c.Ng, x, y); c.dPdx = c.dP * x; c.dPdy = c.dP * y; c.du = float2(1, 0); c.dv = float2(0, 1);
  if (g_mesh.island != ST_NONE) c.island = avg3(asfloat(GEO.Load(g_mesh.island + prim * 4u)));
  float3 o = hy_transform_dir(c.w2o, material_displacement(c)); if (!all(isfinite(o))) o = 0;
  RWByteAddressBuffer r = ResourceDescriptorHeap[U_DOUT]; r.Store3(i * 12u, asuint(o));
}
