// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Engine side declarations: bindings, records, random numbers, geometry access.
#ifndef HY_ENGINE_HLSLI
#define HY_ENGINE_HLSLI
#include "shared.h"
#ifndef HY_MAX_CLOSURES
#define HY_MAX_CLOSURES 0
#endif
#include "hayate_common.hlsli"

ConstantBuffer<PassCB> P : register(b0);
ConstantBuffer<FrameCB> F : register(b1);
SamplerState S_lin_wrap : register(s0);
SamplerState S_lin_clamp : register(s1);
SamplerState S_lin_zero : register(s2);
SamplerState S_lin_mirror : register(s3);
SamplerState S_pt_wrap : register(s4);
SamplerState S_pt_clamp : register(s5);
SamplerState S_pt_zero : register(s6);
SamplerState S_pt_mirror : register(s7);
SamplerState S_env : register(s8);

// path flags (upper half of b1)
#define PF_REFLECT 1u
#define PF_SINGULAR 2u
#define PF_TRANSPARENT 4u
#define PF_MIS_SKIP 8u
#define PF_TERM_NEXT 16u        // stop at the next surface, its emission still counts
#define PF_TERM_AFTER_TR 32u    // only straight-through and emission from now on
#define PF_FEATURES 64u         // denoising features still wanted
#define PF_ALIVE 128u
#define PF_AOV_DONE 256u
#define PF_AWAY 1024u           // the camera does not see straight through to here any more: what follows is no part of the alpha channel
#define PF_SSS 512u             // the hit is where the path comes out of an object: shaded as a diffuse surface
#define PF_CATCHER 2048u        // the camera has seen a shadow catcher on this path: what follows belongs to its shadow
#define SHADOW_CATCHER 0x8000u  // the same as a bit of ShadowRec.tbounce

#define MAX_GROUPS 65535u       // of one dispatch in x; the queues of the shadow rays can be longer when there are volumes
uint queue_index(uint3 id) {
#if HY_VOLUME
  return id.y * (MAX_GROUPS * 64u) + id.x;
#else
  return id.x;
#endif
}
uint rd(uint slot, uint i) { StructuredBuffer<uint> b = ResourceDescriptorHeap[slot]; return b[i]; }

/* ---- Sobol-Burley, ported from Cycles kernel/sample/sobol_burley.h and util/hash.h
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0 ---- */
uint hash_hp(uint i) { i ^= i >> 16; i *= 0x21f0aaadu; i ^= i >> 15; i *= 0xd35a2d97u; i ^= i >> 15; return i ^ 0xe6fe3bebu; }
uint hash_iqnt2d(uint x, uint y) { uint qx = 1103515245u * ((x >> 1) ^ y), qy = 1103515245u * ((y >> 1) ^ x); return 1103515245u * (qx ^ (qy >> 3)); }
uint rev_owen(uint n, uint seed) { n ^= n * 0x3d20adeau; n += seed; n *= (seed >> 16) | 1u; n ^= n * 0x05526c56u; n ^= n * 0x53a22864u; return n; }
// Adds one per lane to b[base + key] and returns the old values, one atomic per distinct key of the wave.
// (A WaveReadLaneFirst loop is miscompiled by NVIDIA driver 621.14: items got lost.)
uint count_key(RWStructuredBuffer<uint> b, uint base, uint k) {
  uint4 m = WaveMatch(k), lt = uint4(0, 0, 0, 0); uint me = WaveGetLaneIndex(); uint n = countbits(m.x) + countbits(m.y) + countbits(m.z) + countbits(m.w);
  uint lead = m.x ? firstbitlow(m.x) : m.y ? 32 + firstbitlow(m.y) : m.z ? 64 + firstbitlow(m.z) : 96 + firstbitlow(m.w);
  uint o = 0; if (me == lead) InterlockedAdd(b[base + k], n, o);
  return WaveReadLaneAt(o, lead) + WaveMultiPrefixCountBits(true, m);
}
float u2f(uint n) { return float(n) * (1.0f / 4294967808.0f); }
// table lookup by byte; dim 0 is the plain bit reversal
uint sobol_rev(uint idx, uint dim) {   // returns the value with reversed bits, ready for rev_owen
  StructuredBuffer<uint> t = ResourceDescriptorHeap[H_SOBOL];
  uint b = dim * 1024u;
  uint r = t[b + (idx & 255u)] ^ t[b + 256u + ((idx >> 8) & 255u)];
  if (idx >> 16) r ^= t[b + 512u + ((idx >> 16) & 255u)] ^ t[b + 768u + (idx >> 24)];
  return r;
}
#define SOBOL_MASK 0x000fffffu    // sequence length 2^20
uint sobol_index(uint index, uint seed) { return reversebits(rev_owen(reversebits(index), seed)) & SOBOL_MASK; }
static uint g_seed, g_sample, g_dim;    // pixel seed, sample index, dimension offset of the bounce
float rng1_at(uint s, uint dim) {
  uint seed = g_seed ^ hash_hp(dim), i = sobol_index(s, seed ^ 0xbff95bfeu);
  return u2f(reversebits(rev_owen(sobol_rev(i, 0), seed ^ 0x635c77bdu)));
}
float2 rng2_at(uint s, uint dim) {
  uint seed = g_seed ^ hash_hp(dim), i = sobol_index(s, seed ^ 0xf8ade99au);
  return float2(u2f(reversebits(rev_owen(sobol_rev(i, 0), seed ^ 0xe0aaaf76u))), u2f(reversebits(rev_owen(sobol_rev(i, 1), seed ^ 0x94964d4eu))));
}
float3 rng3_at(uint s, uint dim) {
  uint seed = g_seed ^ hash_hp(dim), i = sobol_index(s, seed ^ 0xcaa726acu);
  return float3(u2f(reversebits(rev_owen(sobol_rev(i, 0), seed ^ 0x9e78e391u))), u2f(reversebits(rev_owen(sobol_rev(i, 1), seed ^ 0x67c33241u))),
                u2f(reversebits(rev_owen(sobol_rev(i, 2), seed ^ 0x78c395c5u))));
}
float rng1(uint dim) { return rng1_at(g_sample, g_dim + dim); }
float2 rng2(uint dim) { return rng2_at(g_sample, g_dim + dim); }
float3 rng3(uint dim) { return rng3_at(g_sample, g_dim + dim); }
#define DIM_FILTER 0u
#define DIM_LENS 1u
#define DIM_TERMINATE 0u
#define DIM_LIGHT 1u
#define DIM_LIGHT_TERM 2u
#define DIM_BSDF 3u
#define DIM_AO 4u
#define DIM_BEVEL 5u
#define DIM_LAMP 6u
#define DIM_LAMP_UV 7u
#define DIM_BOUNCE 16u

/* ---- slots and pixels ---- */
// slot -> pixel in 8x8 tiles so that neighbouring slots are neighbouring pixels
// Time of a sample, 0 .. 1 over the shutter, as camera_sample() makes it from a random number. y: line of the full picture
float shutter_time(float u, uint y) {
  if (F.flags & FF_SHUTTER) { StructuredBuffer<float> f = ResourceDescriptorHeap[H_FILTER]; float x = saturate(u) * (SHUTTER_N - 1); uint i = min(uint(x), SHUTTER_N - 1u), j = min(i + 1u, SHUTTER_N - 1u); u = lerp(f[F.filter_n + i], f[F.filter_n + j], x - i); }
  if (F.flags & FF_ROLLING) { float line_ = (y + 1.0f) / F.full_h; u = F.rolling != 0.0f ? (u - 0.5f) * F.rolling + (line_ - 0.5f) * (1.0f - F.rolling) + 0.5f : line_; }
  return u;
}
uint2 slot_pixel(uint slot) {
  uint i = slot / F.slots_per_pixel;
  uint rowpix = F.w * 8u, ty = i / rowpix;             // rows of 8 pixels
  uint r = i - ty * rowpix, hh = min(8u, F.h - ty * 8u);
  uint tx = r / (8u * hh), q = r - tx * 8u * hh;
  uint ww = min(8u, F.w - tx * 8u);
  return uint2(tx * 8u + q % ww, ty * 8u + q / ww);
}
uint pixel_slot(uint2 p) {
  uint ty = p.y / 8u, tx = p.x / 8u, hh = min(8u, F.h - ty * 8u), ww = min(8u, F.w - tx * 8u);
  return (ty * F.w * 8u + tx * 8u * hh + (p.y & 7u) * ww + (p.x & 7u)) * F.slots_per_pixel;
}
void rng_setup(uint slot, uint k) {   // k: running number of the sample on this slot
  uint2 p = slot_pixel(slot) + uint2(F.crop_x, F.crop_y);
  g_seed = hash_iqnt2d(p.x, p.y) ^ F.seed;
  g_sample = F.sample_base + k * F.slots_per_pixel + slot % F.slots_per_pixel;
}

/* ---- packing ---- */
uint pack_f11(float3 v) {   // unsigned r11g11b10 float via half
  v = min(max(v, 0.0f), 64000.0f); uint3 h = f32tof16(v);
  return (h.x >> 4) | ((h.y >> 4) << 11) | ((h.z >> 5) << 22);
}
float3 unpack_f11(uint p) { return f16tof32(uint3((p & 0x7ffu) << 4, ((p >> 11) & 0x7ffu) << 4, (p >> 22) << 5)); }
float max3(float3 v) { return max(v.x, max(v.y, v.z)); }
float sum3(float3 v) { return v.x + v.y + v.z; }
float avg3(float3 v) { return (v.x + v.y + v.z) * (1.0f / 3.0f); }
float ray_end(float w) { return w < 0.0f ? HY_FLT_MAX : w; }      // see lamp_tag()
// path_state_continuation_probability(), n: transparent bounces so far after one of those, else the others. Cycles only starts after the first bounce, and the alpha channel depends on that: a path that ends takes the hole it has not reached with it
float rr_prob(uint fl, uint n, float3 thr) {
#if HY_ALPHA
  if (n == 1u && !(fl & PF_AWAY)) n = 0u;
#endif
  return n > 0u ? min(sqrt(max3(abs(thr))), 1.0f) : 1.0f;
}
// The sun's pdf in the MIS weights. Behind clear glass the camera misses the sun but light sampling does not, so its weight has to be that of Cycles, which picks the sun and the map in turns. pick: how often it takes them and not a lamp
float sun_mis(float pick) {
#if HY_ALPHA
  if (F.clear_alpha2 >= 0.0f) return F.sun_pdf * (1.0f - F.env_share) * pick;
#endif
  if (F.light_flags & 256u) return F.sun_pdf * (1.0f - F.env_share) * pick;
  return F.sun_pdf;
}
float power_heuristic(float a, float b) { a *= a; b *= b; return a > 0.0f ? a / (a + b) : 0.0f; }

/* ---- geometry ---- */
static MeshRec g_mesh;
static uint3 g_vi;       // vertex indices of the current triangle
static uint g_prim;
static uint g_streams;   // first stream of (mesh, material)
#ifndef HY_GEO_CHUNKS
#define HY_GEO_CHUNKS 1
#endif
ByteAddressBuffer geo_of(uint chunk) {
#if HY_GEO_CHUNKS == 1
  return ResourceDescriptorHeap[H_GEO];
#else
  return ResourceDescriptorHeap[NonUniformResourceIndex(H_GEO + chunk)];
#endif
}
#define GEO geo_of(g_mesh.geo)
float3 oct_decode(float2 e) {
  float3 v = float3(e, 1.0f - abs(e.x) - abs(e.y));
  if (v.z < 0.0f) v.xy = (1.0f - abs(v.yx)) * float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
  return normalize(v);
}
#if HY_HAIR
uint mesh_kind() { return g_mesh.kind & 15u; }
#else
uint mesh_kind() { return 0; }
#endif
// The instance and triangle (or curve) a ray starts on. As in Cycles the ray does not see it and starts right on it: a step off the surface, however small, would jump over what lies next to it
static uint2 g_self = uint2(ST_NONE, 0);
bool is_self(uint inst, uint prim) { return prim == g_self.y && inst == g_self.x; }
void self_load(uint slot) { RWStructuredBuffer<uint2> b = ResourceDescriptorHeap[U_SELF]; g_self = b[slot]; }
void self_store(uint slot, uint inst) { RWStructuredBuffer<uint2> b = ResourceDescriptorHeap[U_SELF]; b[slot] = uint2(inst, mesh_kind() ? g_vi.y : g_prim); }      // after load_tri()
float2 sn2(uint v) { return max(float2(int2(v << 16, v) >> 16) / 32767.0f, -1.0f); }
#if HY_MOTION
static uint g_def = ST_NONE; float3 motion_vert(uint i); float3 motion_nrm(uint corner); void motion_mesh(uint mesh); void load_tri(uint mesh, uint prim);
#else
void motion_time(uint slot, uint k) {}
#endif
float3 load_nrm(uint corner) {
#if HY_MOTION
  if (g_def != ST_NONE) return motion_nrm(corner);
#endif
  return oct_decode(sn2(GEO.Load(g_mesh.nrm + corner * 4u)));
}
bool tri_flat(uint prim) { return GEO.Load(g_mesh.nrm + (prim * 3u + 1u) * 4u) == 0x80008000u; }   // not shaded smooth: the exporter marks the second corner
float3 tri_normal_os(uint prim, float2 b) {   // interpolated, not normalised
  uint e = prim * 3u;
#if HY_MOTION
  if (g_def != ST_NONE && tri_flat(prim)) { float3 a = motion_vert(g_vi.x), n = cross(motion_vert(g_vi.y) - a, motion_vert(g_vi.z) - a); return dot(n, n) > 0.0f ? normalize(n) : float3(0, 0, 1); }
#endif
  if (tri_flat(prim)) return load_nrm(e);
  return load_nrm(e) * (1.0f - b.x - b.y) + load_nrm(e + 1u) * b.x + load_nrm(e + 2u) * b.y;
}
void tri_verts(uint base, out float3 a, out float3 b, out float3 c) {
#ifdef HY_DISPLACE
  ByteAddressBuffer p = ResourceDescriptorHeap[H_DPOS]; a = asfloat(p.Load3(g_vi.x * 12u)); b = asfloat(p.Load3(g_vi.y * 12u)); c = asfloat(p.Load3(g_vi.z * 12u)); return;
#endif
#if HY_MOTION
  if (g_def != ST_NONE && base == g_mesh.pos) { a = motion_vert(g_vi.x); b = motion_vert(g_vi.y); c = motion_vert(g_vi.z); return; }
#endif
  a = asfloat(GEO.Load3(base + g_vi.x * 12u)); b = asfloat(GEO.Load3(base + g_vi.y * 12u)); c = asfloat(GEO.Load3(base + g_vi.z * 12u));
}
void load_tri(uint mesh, uint prim) {
  StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH];
  g_mesh = mb[mesh]; g_prim = prim; g_vi = GEO.Load3(g_mesh.idx + prim * 12u);
#if HY_MOTION
  motion_mesh(mesh);
#endif
}
uint tri_slot(uint prim) {
  if (g_mesh.mat == ST_NONE) return 0;
  uint o = g_mesh.mat + prim * 2u, w = GEO.Load(o & ~3u);
  return (o & 2u) ? (w >> 16) : (w & 0xffffu);
}
uint2 tri_binding(uint prim) { StructuredBuffer<uint2> b = ResourceDescriptorHeap[H_BIND]; return b[g_mesh.bind + tri_slot(prim)]; }   // material, first stream
uint mat_flags(uint m) { return rd(H_MATFLAG, m); }
uint object_kind(uint inst) { StructuredBuffer<InstRec> b = ResourceDescriptorHeap[H_INST]; return b[inst].hidden; }      // INST_*

float4 stream_at(uint2 s, uint elem) {
  uint n = s.y & 15u, fmt = (s.y >> 4) & 15u;
  if (fmt == ST_F32) {
    uint o = s.x + elem * n * 4u;
    switch (n) {
      case 1: return float4(asfloat(GEO.Load(o)), 0, 0, 1);
      case 2: return float4(asfloat(GEO.Load2(o)), 0, 1);
      case 3: return float4(asfloat(GEO.Load3(o)), 1);
      default: return asfloat(GEO.Load4(o));
    }
  }
  if (fmt == ST_U8N) { uint w = GEO.Load(s.x + elem * 4u); return float4(w & 255u, (w >> 8) & 255u, (w >> 16) & 255u, w >> 24) / 255.0f; }
  uint2 w = GEO.Load2(s.x + elem * 8u); return float4(sn2(w.x), sn2(w.y));   // snorm16x4
}
float4 stream_interp(uint first, float2 bary) {
  StructuredBuffer<uint2> t = ResourceDescriptorHeap[H_STREAM]; uint2 s = t[g_streams + first];
  if (s.x == ST_NONE) return 0;      // attribute missing on this mesh: Cycles returns 0
  uint dom = s.y >> 8;
  if (dom == ST_TRI) return stream_at(s, g_prim);
#if HY_HAIR
  if (mesh_kind()) { float4 a = stream_at(s, g_vi.x); return mesh_kind() == HY_KIND_POINT ? a : lerp(a, stream_at(s, g_vi.x + 1u), bary.x); }
#endif
  uint3 e = dom == ST_POINT ? g_vi : g_prim * 3u + uint3(0, 1, 2);
  // Same rounding as Cycles on the GPU (triangle_interpolate with fused multiply-adds): White Noise of an interpolated value hashes its bits.
  precise float w0 = 1.0f - bary.x - bary.y; precise float4 r = stream_at(s, e.x) * w0; r = mad(stream_at(s, e.y), bary.x, r); r = mad(stream_at(s, e.z), bary.y, r); return r;
}
// Cycles average(make_float3(v)) of a scalar: up to 1 ulp off v
float avg3(float v) { precise float s = v + v + v; precise float a = s * (1.0f / 3.0f); return a; }
float3x4 m34(float4 r[3]) { return float3x4(r[0], r[1], r[2]); }
#if HY_MOTION
#include "motion.hlsli"
#endif
#if HY_HAIR
#include "curves.hlsli"
#endif

/* ---- material interface: attributes, images, values ---- */
#if HY_SHARED   // one shader for several materials: what differs is data
static uint g_par;   // set by bind_params()
float hy_par_table(uint i) { return asfloat(rd(H_PARAMS, g_par + i)); }
float hy_par(uint i) { return asfloat(rd(H_PARAMS, g_par + HY_TABLE + i)); }
void bind_params(uint mat) { g_par = rd(H_PARAMS, mat); }
#endif
#if defined(HY_NATTR)
static const uint g_nattr = HY_NATTR, g_nuv = HY_NUV;
#else
static uint g_nattr, g_nuv;   // traversal shaders handle many materials: set by bind_material()
void bind_material(uint2 b) { uint f = mat_flags(b.x); g_streams = b.y; g_nattr = (f >> 8) & 255u; g_nuv = (f >> 16) & 255u; }
#endif
uint attr_comps(uint slot) { StructuredBuffer<uint2> t = ResourceDescriptorHeap[H_STREAM]; return t[g_streams + slot].y & 15u; }
// conversions between attribute types as in Cycles svm/attribute.h
float hy_attr_f(ShadeCtx c, uint slot, float2 bary) { float4 v = stream_interp(slot, bary); if (attr_comps(slot) >= 3u) { precise float m = (v.x + v.y + v.z) * (1.0f / 3.0f); v.x = m; } return avg3(v.x); }
float3 hy_attr3(ShadeCtx c, uint slot, float2 bary) { float4 v = stream_interp(slot, bary); return attr_comps(slot) == 1u ? v.xxx : v.xyz; }
float4 hy_attr4(ShadeCtx c, uint slot, float2 bary) { return stream_interp(slot, bary); }
float4 hy_inst_attr(ShadeCtx c, uint slot) { StructuredBuffer<float4> b = ResourceDescriptorHeap[H_INSTATTR]; return b[c.inst * F.ninstattr + slot]; }
#if HY_HAIR
bool hy_has_attr(ShadeCtx c, uint slot) { StructuredBuffer<uint2> t = ResourceDescriptorHeap[H_STREAM]; return t[g_streams + slot].x != ST_NONE; }
#endif
float2 hy_uv(ShadeCtx c, uint slot, float2 bary) { return stream_interp(g_nattr + slot, bary).xy; }
float4 hy_tangent(ShadeCtx c, uint slot) {
  StructuredBuffer<uint2> t = ResourceDescriptorHeap[H_STREAM]; uint2 s = t[g_streams + g_nattr + g_nuv + slot];
  if (s.x == ST_NONE || mesh_kind()) return 0;
  uint3 e = g_prim * 3u + uint3(0, 1, 2);
  float4 a = stream_at(s, e.x), b = stream_at(s, e.y), d = stream_at(s, e.z); float w = 1.0f - c.bary.x - c.bary.y;
  return float4(oct_decode(a.xy) * w + oct_decode(b.xy) * c.bary.x + oct_decode(d.xy) * c.bary.y, a.z * w + b.z * c.bary.x + d.z * c.bary.y);
}
float3 hy_normal_os(ShadeCtx c) {
#if HY_HAIR
  if (mesh_kind()) return normalize(hy_transform_dir_transposed(c.o2w, c.N));
#endif
  return tri_normal_os(g_prim, c.bary);
}
void hy_tri_vertices(ShadeCtx c, out float3 a, out float3 b, out float3 d) { tri_verts(g_mesh.pos, a, b, d); }
float3 srgb_to_linear(float3 c) { return select(c < 0.04045f, max(c, 0.0f) * (1.0f / 12.92f), pow((c + 0.055f) * (1.0f / 1.055f), 2.4f)); }
// flags of an image (H_NULL): 1 sRGB, 2 premultiplied storage
float4 hy_tex_linear(Texture2D<float4> t, float2 uv, uint extension) {
  [branch] switch (extension) {
    case 0: return t.SampleLevel(S_lin_wrap, frac(uv), 0);
    case 1: return t.SampleLevel(S_lin_clamp, uv, 0);
    case 2: return t.SampleLevel(S_lin_zero, uv, 0);
    default: return t.SampleLevel(S_lin_mirror, uv, 0);
  }
}
// extension + 4: the Alpha output of the picture is used too. Only then Cycles divides the colour by the alpha again; without it a picture with an alpha of its own stays dark where it is transparent.
float4 tex_read(Texture2D<float4> t, uint fl, float2 uv, uint extension, uint interpolation) {
  const bool divide = (extension & 4u) != 0u; extension &= 3u;
  float4 r;
  if (interpolation == 2u) {   // B-spline of 4 x 4 texels from 4 bilinear lookups, as on the GPU in Cycles
    float2 s, x; t.GetDimensions(s.x, s.y); x = uv * s - 0.5f; float2 p = floor(x), f = x - p;
    float2 w0 = (f * (f * (3.0f - f) - 3.0f) + 1.0f) / 6.0f, w1 = (f * f * (3.0f * f - 6.0f) + 4.0f) / 6.0f, w3 = f * f * f / 6.0f, g0 = w0 + w1, g1 = 1.0f - g0;
    float2 a = (p + w1 / g0 - 0.5f) / s, b = (p + w3 / g1 + 1.5f) / s;
    r = g0.y * (g0.x * hy_tex_linear(t, a, extension) + g1.x * hy_tex_linear(t, float2(b.x, a.y), extension)) + g1.y * (g0.x * hy_tex_linear(t, float2(a.x, b.y), extension) + g1.x * hy_tex_linear(t, b, extension));
  }
  else [branch] switch (extension + interpolation * 4u) {
    case 0: r = t.SampleLevel(S_pt_wrap, uv, 0); break;
    case 1: r = t.SampleLevel(S_pt_clamp, uv, 0); break;
    case 2: r = t.SampleLevel(S_pt_zero, uv, 0); break;
    case 3: r = t.SampleLevel(S_pt_mirror, uv, 0); break;
    case 4: r = t.SampleLevel(S_lin_wrap, frac(uv), 0); break;
    case 5: r = t.SampleLevel(S_lin_clamp, uv, 0); break;
    case 6: r = t.SampleLevel(S_lin_zero, uv, 0); break;
    default: r = t.SampleLevel(S_lin_mirror, uv, 0); break;
  }
  if (divide && (fl & 2u) && r.a != 1.0f && r.a != 0.0f) r.rgb /= r.a;
  if (fl & 1u) r.rgb = srgb_to_linear(r.rgb);
  return r;
}
float4 hy_tex(uint image, float2 uv, uint extension, uint interpolation) {
  Texture2D<float4> t = ResourceDescriptorHeap[H_IMAGES + image]; StructuredBuffer<uint> info = ResourceDescriptorHeap[H_NULL];
  return tex_read(t, info[image], uv, extension, interpolation);
}
// kernel_image_udim_map(): every whole number of uv has a picture of its own. The entry of the image leads to a list behind the entries: how many tiles, then number and image of each.
// extension & 8: only the first tile, all that Cycles loads for a box projection. It also leaves out tiles that no corner of a mesh lies in; they are kept here
float4 hy_tex_tiles(uint image, float2 uv, uint extension, uint interpolation) {
  StructuredBuffer<uint> info = ResourceDescriptorHeap[H_NULL]; const int2 q = int2(uv); const uint o = info[image], n = info[o], tile = 1001 + 10 * q.y + q.x; uint id = 0xffffffffu;
  if (q.x >= 0 && q.y >= 0 && q.x < 10 && ((extension & 8u) == 0u || tile == 1001u)) for (uint i = 0; i < n; i++) if (info[o + 1u + 2u * i] == tile) { id = info[o + 2u + 2u * i]; break; }
  if (id == 0xffffffffu) return float4(1, 0, 1, 1);      // IMAGE_MISSING_RGBA
  Texture2D<float4> t = ResourceDescriptorHeap[NonUniformResourceIndex(H_IMAGES + id)]; return tex_read(t, info[id], uv - q, extension, interpolation);
}
#ifdef HY_DISPLACE
#define HY_VALUE_SLOT H_DVALUES
#else
#define HY_VALUE_SLOT H_VALUES
#endif
float3 hy_value3(uint index) { StructuredBuffer<float4> v = ResourceDescriptorHeap[HY_VALUE_SLOT]; return v[index].xyz; }
float4 hy_value4(uint index) { StructuredBuffer<float4> v = ResourceDescriptorHeap[HY_VALUE_SLOT]; return v[index]; }
// A colour ramp with key frames: its 257 colours are values of the frame. See HY_RAMP_LOOKUP
float4 hy_moving_ramp(uint first, bool interpolate, float f) {
  f = saturate(f) * 256.0f; const int i = clamp((int)f, 0, 256); const float t = f - (float)i; float4 a = hy_value4(first + i);
  if (interpolate && t > 0.0f) a = (1.0f - t) * a + t * hy_value4(first + min(i + 1, 256)); return a;
}
float hy_value(uint index) { StructuredBuffer<float4> v = ResourceDescriptorHeap[HY_VALUE_SLOT]; return v[index].x; }
float3x4 hy_world_to_camera() { return m34(F.w2c); }

/* ---- shading context ---- */
// Follows shader_setup_from_ray(). D: ray direction, dP/dD: compact ray differentials at the origin.
/* How far a new ray has to start from the triangle at P so that the hardware test does not find that triangle again: the largest error of P and of the test, along the normal,
 * estimated as in NVIDIA's "self-intersection-avoidance". Not more: a larger step passes through leaves that lie close together. Cycles skips the triangle and hardly ever takes a step. */
float ray_error(ShadeCtx c, float3 a, float3 b, float3 d, float3 Po, float3 no) {
  const float U = 1.0f / 16777216.0f;      // half a unit in the last place of 1
  const float3x3 R = (float3x3)c.o2w, I = (float3x3)c.w2o; const float3 T = float3(c.o2w._m03, c.o2w._m13, c.o2w._m23), J = float3(c.w2o._m03, c.w2o._m13, c.w2o._m23);
  float3 eo = U * (4.0f * max(max(abs(a), abs(b)), abs(d)) + 6.0f * max3(max(max(abs(b - a), abs(d - a)), abs(d - b))));      // interpolation; triangle test, whose error along one axis comes from all three
  eo += 2.0f * U * (mul(abs(I), abs(c.P)) + abs(J));                          // the ray in object space
  const float3 ew = U * (3.0f * mul(abs(R), abs(Po)) + 2.0f * abs(T));        // P in the world
  const float3 nw = mul(no, I); const float l = length(nw);
  return l > 0.0f ? 2.0f * (dot(eo, abs(no)) + dot(ew, abs(nw))) / l : 0.0f;  // twice, for the step itself and what is done with the ray before it is traced
}
#if HY_HAIR
static float3 g_ray_O;             // where the ray of fill_ctx() starts
#endif
static float g_ray_eps = 0.0f;   // how far rays inside a material node (AO, bevel) start from the current triangle, see ray_error()
void fill_ctx(out ShadeCtx c, uint inst, uint prim, float2 bary, float t, float3 D, float dP, float dD) {
  c = (ShadeCtx)0;
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; InstRec I = ib[inst];
  load_tri(I.mesh, prim);
  c.inst = inst; c.prim = prim; c.mesh = I.mesh; c.bary = bary; c.ray_length = t; c.I = -D;
  c.o2w = m34(I.o2w); c.w2o = m34(I.w2o); c.obj_random = I.random; c.obj_color = I.color; c.particle = I.pad;
#if HY_MOTION
  motion_transform(inst, c.o2w, c.w2o);
#endif
#if HY_HAIR
  if (mesh_kind()) {
    c.dP = dP + t * dD; c.dI = dD; c.P = g_ray_O + D * t; hair_ctx(c, t, D); g_ray_eps = 0.0f; hy_ctx_differentials(c, c.dPdu, c.dPdv); return;
  }
#endif
  float3 a, b, d; tri_verts(g_mesh.pos, a, b, d);
  float3 e1 = b - a, e2 = d - a;
  const float3 Po = a * (1.0f - bary.x - bary.y) + b * bary.x + d * bary.y, no = normalize(cross(e1, e2));
  c.P = hy_transform_point(c.o2w, Po); g_ray_eps = ray_error(c, a, b, d, Po, no);
  c.Ng = normalize(hy_transform_dir_transposed(c.w2o, no));
  float3 n = hy_normal_os(c); float l = length(n);
  c.N = l > 0.0f ? normalize(hy_transform_dir_transposed(c.w2o, n / l)) : c.Ng;
  c.backfacing = dot(c.Ng, c.I) < 0.0f;
  if (c.backfacing) { c.Ng = -c.Ng; c.N = -c.N; }
  c.dP = dP + t * dD; c.dI = dD;
  if (g_mesh.island != ST_NONE) c.island = avg3(asfloat(GEO.Load(g_mesh.island + prim * 4u)));   // the Attribute node averages; White Noise hashes the bits
  e1 = hy_transform_dir(c.o2w, e1); e2 = hy_transform_dir(c.o2w, e2);
#if HY_HAIR
  c.dPdu = c.backfacing ? -e1 : e1; c.dPdv = c.backfacing ? -e2 : e2;
#endif
  hy_ctx_differentials(c, e1, e2);
}
float3 ray_offset(float3 p, float3 n) {
#if HY_HAIR
  if (mesh_kind()) return p;      // the ray does not see the curve it starts on
#endif
  return p + n * g_ray_eps;
}
float next_t(float t) { return t == 0.0f ? 1.17549435e-38f : asfloat(asuint(t) + 1u); }
#endif
