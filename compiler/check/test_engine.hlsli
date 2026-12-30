// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
/* Engine functions of Contract 2 on top of per-pixel records, for node_test.py and bsdf_test.py.
 * t0: float4 records, t1: images (float RGBA texels). Slots: attr 0 generated, 1 f1, 2 v3, 3 col, 4 bcol; uv 0 UVMap, 1 UV2; tangent 0. */
#define REC 38u
ByteAddressBuffer t_rec : register(t0);
ByteAddressBuffer t_img : register(t1);
RWByteAddressBuffer u_out : register(u0);
static uint g_rec;
float4 rec(uint i) { return asfloat(t_rec.Load4((g_rec * REC + 32u + i) * 16u)); }
float4 g_const(uint i) { return asfloat(t_rec.Load4(i * 16u)); }
float4 corner(uint i, float2 b) { return rec(i) * (1.0f - b.x - b.y) + rec(i + 1u) * b.x + rec(i + 2u) * b.y; }
float4 attr(uint slot, float2 b) { return slot >= 5u ? 0.0f : corner(slot == 4u ? 33u : 12u + slot * 3u, b); }      /* 5: an attribute the mesh lacks */
float hy_attr_f(ShadeCtx c, uint slot, float2 bary)
{
  const float4 v = attr(slot, bary);
  return (slot == 1u) ? v.x : (v.x + v.y + v.z) / 3.0f;
}
float3 hy_attr3(ShadeCtx c, uint slot, float2 bary) { return attr(slot, bary).xyz; }
float4 hy_attr4(ShadeCtx c, uint slot, float2 bary) { return attr(slot, bary); }
#if HY_HAIR
bool hy_has_attr(ShadeCtx c, uint slot) { return true; }
#endif
float2 hy_uv(ShadeCtx c, uint slot, float2 bary) { return corner(24u + slot * 3u, bary).xy; }
float4 hy_tangent(ShadeCtx c, uint slot) { return corner(30u, c.bary); }
float3 hy_normal_os(ShadeCtx c) { return corner(9u, c.bary).xyz; }
void hy_tri_vertices(ShadeCtx c, out float3 a, out float3 b, out float3 d)      /* the records hold world space corners */
{
  a = hy_transform_point(c.w2o, rec(6u).xyz); b = hy_transform_point(c.w2o, rec(7u).xyz); d = hy_transform_point(c.w2o, rec(8u).xyz);
}
int hy_ext(int i, int n, uint e)
{
  if (e == 0u) return ((i % n) + n) % n;
  if (e == 3u) { i = ((i % (2 * n)) + 2 * n) % (2 * n); return i < n ? i : 2 * n - 1 - i; }
  return clamp(i, 0, n - 1);
}
float4 texel(uint img, int x, int y, uint e)
{
  const int W = 24, H = 16;
  if (e == 2u && (x < 0 || y < 0 || x >= W || y >= H)) return 0.0f;
  return asfloat(t_img.Load4((img * W * H + hy_ext(y, H, e) * W + hy_ext(x, W, e)) * 16u));
}
float spline(int k, float a)
{
  if (k == 0) return (a * (a * (3.0f - a) - 3.0f) + 1.0f) / 6.0f;
  if (k == 1) return (a * a * (3.0f * a - 6.0f) + 4.0f) / 6.0f;
  if (k == 2) return (a * (a * (3.0f - 3.0f * a) + 3.0f) + 1.0f) / 6.0f;
  return a * a * a / 6.0f;
}
float4 hy_tex(uint image, float2 uv, uint extension, uint interpolation)
{
  extension &= 3u;
  float2 p = uv * float2(24.0f, 16.0f);
  float4 r;
  if (interpolation == 0u) {
    r = texel(image, (int)floor(p.x), (int)floor(p.y), extension);
  }
  else if (interpolation == 2u) {
    p -= 0.5f;
    const int2 i = (int2)floor(p);
    const float2 f = p - (float2)i;
    r = 0.0f;
    for (int y = 0; y < 4; y++) for (int x = 0; x < 4; x++) r += spline(x, f.x) * spline(y, f.y) * texel(image, i.x + x - 1, i.y + y - 1, extension);
  }
  else {
    p -= 0.5f;
    const int2 i = (int2)floor(p);
    const float2 t = p - (float2)i;
    r = lerp(lerp(texel(image, i.x, i.y, extension), texel(image, i.x + 1, i.y, extension), t.x),
             lerp(texel(image, i.x, i.y + 1, extension), texel(image, i.x + 1, i.y + 1, extension), t.x), t.y);
  }
  if (g_const(16u + image).x > 0.0f) r.rgb = hy_srgb_to_linear(r.rgb);
  return r;
}
float4 hy_tex_tiles(uint image, float2 uv, uint extension, uint interpolation) { return hy_tex(image, uv - floor(uv), extension, interpolation); }
float3 hy_value3(uint index) { return 0.0f; }
float4 hy_moving_ramp(uint first, bool interpolate, float f) { return 0.0f; }
float hy_value(uint index) { return 0.0f; }
float3x4 hy_world_to_camera() { return float3x4(g_const(6), g_const(7), g_const(8)); }
float hy_ao(inout ShadeCtx c, float3 N, float max_dist, uint samples, bool only_local, bool inside) { return 1.0f; }
float3 hy_bevel(inout ShadeCtx c, float radius, uint samples) { return c.N; }

ShadeCtx load_ctx(uint r)
{
  g_rec = r;
  ShadeCtx c = (ShadeCtx)0;
  c.P = rec(0).xyz; c.dP = rec(0).w;
  c.N = rec(1).xyz; c.ray_length = rec(1).w;
  c.Ng = rec(2).xyz; c.backfacing = rec(2).w > 0.0f;
  c.I = rec(3).xyz;
  c.bary = rec(4).xy;
  c.vis = HY_VIS_CAMERA;
  c.min_ray_pdf = HY_FLT_MAX;
  c.o2w = float3x4(g_const(0), g_const(1), g_const(2));
  c.w2o = float3x4(g_const(3), g_const(4), g_const(5));
  c.obj_color = g_const(9);
  c.obj_random = g_const(10).x;
  hy_ctx_differentials(c, rec(7).xyz - rec(6).xyz, rec(8).xyz - rec(6).xyz);
#if HY_HAIR   /* a triangle: kind 0; dPdu and dPdv are its edges, turned around on back faces */
  c.dPdu = c.backfacing ? rec(6).xyz - rec(7).xyz : rec(7).xyz - rec(6).xyz;
  c.dPdv = c.backfacing ? rec(6).xyz - rec(8).xyz : rec(8).xyz - rec(6).xyz;
#endif
  return c;
}
