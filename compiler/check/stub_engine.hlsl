// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
/* Stand-alone compile check of a generated material (no engine). The engine functions are simple but real
 * resource accesses, so nothing of the material can be optimised away. AO and bevel are stubs: this file is
 * never used for rendering. */
#include HY_MATERIAL_FILE

ByteAddressBuffer t_geo : register(t0);
StructuredBuffer<float4> t_ctx : register(t1);
StructuredBuffer<float> t_values : register(t2);
Texture2D<float4> t_images[] : register(t0, space1);
SamplerState s_wrap : register(s0);
SamplerState s_clamp : register(s1);
RWStructuredBuffer<float4> u_out : register(u0);

float4 fetch(uint slot, uint prim, float2 b)
{
  const uint o = t_geo.Load(slot * 4u);
  return asfloat(t_geo.Load4(o + prim * 48u)) * (1.0f - b.x - b.y) + asfloat(t_geo.Load4(o + prim * 48u + 16u)) * b.x + asfloat(t_geo.Load4(o + prim * 48u + 32u)) * b.y;
}
float hy_attr_f(ShadeCtx c, uint slot, float2 bary) { return fetch(slot, c.prim, bary).x; }
float3 hy_attr3(ShadeCtx c, uint slot, float2 bary) { return fetch(slot, c.prim, bary).xyz; }
float4 hy_attr4(ShadeCtx c, uint slot, float2 bary) { return fetch(slot, c.prim, bary); }
float2 hy_uv(ShadeCtx c, uint slot, float2 bary) { return fetch(32u + slot, c.prim, bary).xy; }
float4 hy_tangent(ShadeCtx c, uint slot) { return fetch(64u + slot, c.prim, c.bary); }
float3 hy_normal_os(ShadeCtx c) { return fetch(96u, c.prim, c.bary).xyz; }
void hy_tri_vertices(ShadeCtx c, out float3 a, out float3 b, out float3 d) { a = fetch(97u, c.prim, float2(0, 0)).xyz; b = fetch(97u, c.prim, float2(1, 0)).xyz; d = fetch(97u, c.prim, float2(0, 1)).xyz; }
float4 hy_tex(uint image, float2 uv, uint extension, uint interpolation)
{
  float4 r = ((extension & 3u) == 0u) ? t_images[image].SampleLevel(s_wrap, uv, 0) : t_images[image].SampleLevel(s_clamp, uv, 0);
  r.rgb = hy_srgb_to_linear(r.rgb);
  return r;
}
float4 hy_tex_tiles(uint image, float2 uv, uint extension, uint interpolation) { return hy_tex(image, uv - floor(uv), extension, interpolation); }
float3 hy_value3(uint index) { return t_values[index]; }
float4 hy_moving_ramp(uint first, bool interpolate, float f) { return t_values[first + (uint)f]; }
float hy_value(uint index) { return t_values[index]; }
float3x4 hy_world_to_camera() { return float3x4(t_ctx[20], t_ctx[21], t_ctx[22]); }
float hy_ao(inout ShadeCtx c, float3 N, float max_dist, uint samples, bool only_local, bool inside) { return asfloat(t_geo.Load(1024u + (uint)(dot(N, c.P) * max_dist) * 4u)); }
float3 hy_bevel(inout ShadeCtx c, float radius, uint samples) { return asfloat(t_geo.Load3(2048u + (uint)(c.P.x * radius) * 4u)); }

[RootSignature("SRV(t0), SRV(t1), SRV(t2), UAV(u0), DescriptorTable(SRV(t0, space = 1, numDescriptors = unbounded)), StaticSampler(s0), StaticSampler(s1, addressU = TEXTURE_ADDRESS_CLAMP, addressV = TEXTURE_ADDRESS_CLAMP)")]
[numthreads(8, 8, 1)] void main(uint3 id : SV_DispatchThreadID)
{
  const uint i = (id.y * 1024u + id.x) * 16u + 32u;
  ShadeCtx c = (ShadeCtx)0;
  c.P = t_ctx[i].xyz;
  c.N = t_ctx[i + 1].xyz;
  c.Ng = t_ctx[i + 2].xyz;
  c.I = t_ctx[i + 3].xyz;
  c.backfacing = t_ctx[i + 3].w > 0.0f;
  c.dP = t_ctx[i].w;
  c.ray_length = t_ctx[i + 1].w;
  c.vis = asuint(t_ctx[i + 2].w);
  c.path_flags = asuint(t_ctx[i + 4].x);
  c.min_ray_pdf = t_ctx[i + 4].y;
  c.prim = asuint(t_ctx[i + 4].z);
  c.island = t_ctx[i + 4].w;
  c.bary = t_ctx[i + 5].xy;
  c.obj_random = t_ctx[i + 5].z;
  c.obj_color = t_ctx[i + 6];
  c.o2w = float3x4(t_ctx[i + 7], t_ctx[i + 8], t_ctx[i + 9]);
  c.w2o = float3x4(t_ctx[i + 10], t_ctx[i + 11], t_ctx[i + 12]);
  hy_ctx_differentials(c, t_ctx[i + 13].xyz, t_ctx[i + 14].xyz);
  const uint o = (id.y * 1024u + id.x) * 6u;
#if defined(MODE_TRANSPARENCY)
  u_out[o] = float4(material_transparency(c), 0);
#elif defined(MODE_EMISSION)
  u_out[o] = float4(material_emission(c), 0);
#else
  Surface s;
  material_eval(c, s);
  float3 f, wi, g;
  float p, r, q, r2;
  uint l;
  bsdf_eval(s, c, t_ctx[i + 15].xyz, f, p, r);
  const bool ok = bsdf_sample(s, c, float3(t_ctx[i + 13].w, t_ctx[i + 14].w, t_ctx[i + 15].w), wi, g, q, l, r2);
  u_out[o] = float4(s.emission + s.transparency, p);
  u_out[o + 1] = float4(f, r);
  u_out[o + 2] = float4(wi, q);
  u_out[o + 3] = float4(g, ok ? asfloat(l) : 0.0f);
  u_out[o + 4] = float4(s.albedo, s.feature_weight);
  u_out[o + 5] = float4(s.normal + s.specular_albedo, r2);
#endif
}
