// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Grids of volumes (OpenVDB files, geometry nodes, smoke simulations). Included by volume_mat.hlsli when a material reads one.
/* What a grid gives follows Cycles kernel/geom/volume.h, util/image_3d.h
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0 */
#ifndef HY_GRIDS_HLSLI
#define HY_GRIDS_HLSLI
static uint hy_grids = 0xffffffffu;       // first GridRec of the mesh: where it is filled, then one for each name in the package. Set by vol_eval_add()
static float3 hy_grid_gs;                 // Generated coordinates per unit of object space
float vt_rand();
GridRec hy_grid_rec(uint k) { StructuredBuffer<GridRec> b = ResourceDescriptorHeap[H_GRID]; return b[hy_grids + k]; }
Texture3D<float4> hy_grid_tex(GridRec g) { return ResourceDescriptorHeap[NonUniformResourceIndex(H_GRIDTEX + (g.tex & 0xffffu))]; }
float3 hy_grid_at(GridRec g, float3 P) { return float3(dot(g.m[0], float4(P, 1.0f)), dot(g.m[1], float4(P, 1.0f)), dot(g.m[2], float4(P, 1.0f))); }
/* 0 where Cycles has no volume, else the scale of the density */
float hy_grid_weight(ShadeCtx c, float3 P)
{
  if (hy_grids == 0xffffffffu) return 1.0f;
  const GridRec g = hy_grid_rec(0u); const float3 q = hy_grid_at(g, P);
  if (any(q < 0.0f) || any(q >= 1.0f)) return 0.0f;
  if (!(hy_grid_tex(g).Load(int4(int3(q * g.dims), 0)).x > 0.0f)) return 0.0f;
  return g.tex & GRID_OBJECT_SPACE ? 1.0f / length(hy_transform_dir(c.o2w, float3(0.57735027f, 0.57735027f, 0.57735027f))) : 1.0f;
}
float4 hy_grid_smooth(GridRec g, float3 q, bool cubic)
{
  Texture3D<float4> t = hy_grid_tex(g);
  if (!cubic) return t.SampleLevel(S_lin_zero, q, 0);
  const float3 x = q * g.dims - 0.5f, i = floor(x), f = x - i, e = 1.0f - f, f2 = f * f, f3 = f2 * f;
  const float3 w0 = e * e * e / 6.0f, w1 = (4.0f - 6.0f * f2 + 3.0f * f3) / 6.0f, w3 = f3 / 6.0f, w2 = 1.0f - w0 - w1 - w3, a = w0 + w1, b = w2 + w3;
  const float3 p0 = (i - 0.5f + w1 / a) / g.dims, p1 = (i + 1.5f + w3 / b) / g.dims; float4 s = 0;
  for (uint k = 0; k < 8u; k++) { const bool3 o = bool3(k & 1u, k & 2u, k & 4u); const float3 w = select(o, b, a); s += w.x * w.y * w.z * t.SampleLevel(S_lin_zero, select(o, p1, p0), 0); }
  return s;
}
/* attributes of Principled Volume: Cycles takes one voxel at random. Where the value only scales the result, the mean does the same */
float hy_grid_f(uint k, float3 P, bool cubic)
{
  if (hy_grids == 0xffffffffu) return 1.0f;
  const GridRec g = hy_grid_rec(k); if (!g.tex) return 1.0f;
  const float4 v = hy_grid_smooth(g, hy_grid_at(g, P), cubic); return g.tex & GRID_COLOR ? hy_average(v.xyz) : v.x;
}
float3 hy_grid_rgb(uint k, float3 P, bool cubic)
{
  if (hy_grids == 0xffffffffu) return 1.0f;
  const GridRec g = hy_grid_rec(k); if (!g.tex) return 1.0f;
  const float4 v = hy_grid_smooth(g, hy_grid_at(g, P), cubic); return g.tex & GRID_COLOR ? v.xyz : v.xxx;
}
/* volume_shader_motion_blur(): what is at P at the time of the sample is taken from where it was, or will be, in the middle of the frame. Grid k: the way it goes in object space while the shutter is open */
void hy_grid_move(uint k, inout ShadeCtx c, inout float3 Po, inout float3 Pg)
{
#if HY_MOTION
  if (hy_grids == 0xffffffffu) return;
  const GridRec g = hy_grid_rec(k); if (!g.tex) return;
  const float dt = g_time - 0.5f; const float3 A = Po; Po = A - dt * hy_grid_smooth(g, hy_grid_at(g, A), false).xyz; Po = A - dt * hy_grid_smooth(g, hy_grid_at(g, Po), false).xyz;
  c.P = hy_transform_point(c.o2w, Po); Pg += (Po - A) * hy_grid_gs;
#endif
}
float4 hy_grid_voxel(GridRec g, float3 q, bool cubic)      /* one voxel at random, with the weights of the interpolation */
{
  float3 x = q * g.dims + float3(vt_rand(), vt_rand(), vt_rand()) - 0.5f;       /* the sum of n uniform numbers is spread like a B-spline of degree n - 1 */
  if (cubic) for (uint i = 0; i < 2u; i++) x += float3(vt_rand(), vt_rand(), vt_rand()) - 0.5f;
  if (any(x < 0.0f) || any(x >= g.dims)) return 0.0f;
  return hy_grid_tex(g).Load(int4(int3(x), 0));
}
float hy_grid_pick(uint k, float3 P, bool cubic)
{
  if (hy_grids == 0xffffffffu) return 1.0f;
  const GridRec g = hy_grid_rec(k); if (!g.tex) return 1.0f;
  const float4 v = hy_grid_voxel(g, hy_grid_at(g, P), cubic); return g.tex & GRID_COLOR ? hy_average(v.xyz) : v.x;
}
/* Attribute node: colour and alpha. how: see linear() in the compiler */
float4 hy_grid_attr(uint k, float3 P, bool cubic, uint how)
{
  if (hy_grids == 0xffffffffu) return 0.0f;
  const GridRec g = hy_grid_rec(k); if (!g.tex) return 0.0f;
  const float3 q = hy_grid_at(g, P);
  if (how != 0u || !(g.tex & GRID_ALPHA)) { const float4 v = how == 2u ? hy_grid_voxel(g, q, cubic) : hy_grid_smooth(g, q, cubic); return float4(g.tex & GRID_COLOR ? v.xyz : v.xxx, g.tex & GRID_ALPHA ? v.w : 1.0f); }
  /* the colour is multiplied with the alpha before the voxels are mixed and divided afterwards; the texture holds it divided */
  const float3 x = q * g.dims - 0.5f, i = floor(x), f = x - i, e = 1.0f - f, f3 = f * f * f, e3 = e * e * e; float4 s = 0; Texture3D<float4> t = hy_grid_tex(g);
  const float3 w[4] = { e3 / 6.0f, (4.0f - 6.0f * f * f + 3.0f * f3) / 6.0f, (4.0f - 6.0f * e * e + 3.0f * e3) / 6.0f, f3 / 6.0f }; const int lo = cubic ? -1 : 0, hi = cubic ? 2 : 1;
  for (int z = lo; z <= hi; z++) for (int y = lo; y <= hi; y++) for (int o = lo; o <= hi; o++) {
    const int3 j = int3(o, y, z); const float3 n = cubic ? float3(w[o + 1].x, w[y + 1].y, w[z + 1].z) : select(j > 0, f, e); const int3 at = int3(i) + j; if (any(at < 0)) continue;
    const float4 v = t.Load(int4(at, 0)); s += n.x * n.y * n.z * float4(v.w > 1e-6f ? v.xyz * v.w : v.xyz, v.w);
  }
  return s.w > 1e-6f ? float4(s.xyz / s.w, s.w) : s;
}
#endif
