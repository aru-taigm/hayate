// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Objects that move or deform while the shutter is open (HY_MOTION, only in packages that need it).
/* After Cycles util/transform.h, kernel/geom/motion_triangle.h and util/math_intersect.h.
 * In the scene's acceleration structure such an instance is one box around its whole way. A ray that meets the box is moved to
 * object space at the time of its sample and enters the mesh's own structure: triangles, or boxes around the way of every triangle.
 * H_MOTION: offset of the instance table; per mesh the offset of its vertex steps; per instance the offset of its transform steps (ST_NONE: none). */
#ifndef HY_MOTION_HLSLI
#define HY_MOTION_HLSLI
static float g_time = 0.5f;                  // 0 .. 1 over the shutter
static uint g_def_a, g_def_b; static float g_def_t = 0.0f;   // vertex steps around g_time of the mesh of load_tri(); g_def: ST_NONE or bytes from positions to normals
void motion_time(uint slot, uint k) {        // the time prepare.hlsl gave the camera ray of this sample
  uint2 p = slot_pixel(slot) + uint2(F.crop_x, F.crop_y); uint seed = hash_iqnt2d(p.x, p.y) ^ F.seed ^ hash_hp(DIM_LENS), i = sobol_index(F.sample_base + k * F.slots_per_pixel + slot % F.slots_per_pixel, seed ^ 0xcaa726acu);
  g_time = shutter_time(u2f(reversebits(rev_owen(sobol_rev(i, 0), seed ^ 0x9e78e391u))), p.y);
}
uint motion_step(uint steps, out float t) { int m = int(steps) - 1, i = min(int(g_time * m), m - 1); t = g_time * m - i; return uint(i); }
uint motion_mesh_record(uint mesh) { ByteAddressBuffer b = ResourceDescriptorHeap[H_MOTION]; return b.Load(4u + mesh * 4u); }
// record: steps, bytes of the positions, bytes of the normals, 0; then per step positions and normals
void motion_mesh(uint mesh) {
  g_def = motion_mesh_record(mesh); if (g_def == ST_NONE) return;
  ByteAddressBuffer b = ResourceDescriptorHeap[H_MOTION]; uint3 r = b.Load3(g_def); uint i = motion_step(r.x, g_def_t), size = r.y + r.z; g_def_a = g_def + 16u + i * size; g_def_b = g_def_a + size; g_def = r.y;   // from here on: bytes of the positions
}
float3 motion_vert(uint i) { ByteAddressBuffer b = ResourceDescriptorHeap[H_MOTION]; return asfloat(b.Load3(g_def_a + i * 12u)) * (1.0f - g_def_t) + asfloat(b.Load3(g_def_b + i * 12u)) * g_def_t; }
#if HY_HAIR
float4 motion_key(uint i) { ByteAddressBuffer b = ResourceDescriptorHeap[H_MOTION]; return asfloat(b.Load4(g_def_a + i * 16u)) * (1.0f - g_def_t) + asfloat(b.Load4(g_def_b + i * 16u)) * g_def_t; }
#endif
float3 motion_nrm(uint corner) {
  ByteAddressBuffer b = ResourceDescriptorHeap[H_MOTION]; return normalize(oct_decode(sn2(b.Load(g_def_a + g_def + corner * 4u))) * (1.0f - g_def_t) + oct_decode(sn2(b.Load(g_def_b + g_def + corner * 4u))) * g_def_t);
}
// Transform of an instance at g_time. Steps: quaternion; translation, scale xx; scale xy xz yx yy; scale yz zx zy zz
void motion_transform(uint inst, inout float3x4 o2w, inout float3x4 w2o) {
  ByteAddressBuffer b = ResourceDescriptorHeap[H_MOTION]; uint o = b.Load(b.Load(0) + inst * 4u); if (o == ST_NONE) return;
  float t; uint i = motion_step(b.Load(o), t), a = o + 16u + i * 64u; float s = 1.0f - t;
  float4 q = normalize(asfloat(b.Load4(a)) * s + asfloat(b.Load4(a + 64u)) * t), y = asfloat(b.Load4(a + 16u)) * s + asfloat(b.Load4(a + 80u)) * t, z = asfloat(b.Load4(a + 32u)) * s + asfloat(b.Load4(a + 96u)) * t, w = asfloat(b.Load4(a + 48u)) * s + asfloat(b.Load4(a + 112u)) * t;
  float3x3 R = float3x3(1 - 2 * (q.y * q.y + q.z * q.z), 2 * (q.x * q.y - q.w * q.z), 2 * (q.x * q.z + q.w * q.y), 2 * (q.x * q.y + q.w * q.z), 1 - 2 * (q.x * q.x + q.z * q.z), 2 * (q.y * q.z - q.w * q.x), 2 * (q.x * q.z - q.w * q.y), 2 * (q.y * q.z + q.w * q.x), 1 - 2 * (q.x * q.x + q.y * q.y));
  float3x3 M = mul(R, float3x3(y.w, z.x, z.y, z.z, z.w, w.x, w.y, w.z, w.w)); float3 T = y.xyz;
  o2w = float3x4(float4(M[0], T.x), float4(M[1], T.y), float4(M[2], T.z));
  float3 c0 = float3(M[0].x, M[1].x, M[2].x), c1 = float3(M[0].y, M[1].y, M[2].y), c2 = float3(M[0].z, M[1].z, M[2].z), r0 = cross(c1, c2); float det = dot(c0, r0), k = det != 0.0f ? 1.0f / det : 0.0f;
  r0 *= k; float3 r1 = cross(c2, c0) * k, r2 = cross(c0, c1) * k; w2o = float3x4(float4(r0, -dot(r0, T)), float4(r1, -dot(r1, T)), float4(r2, -dot(r2, T)));
}
RaytracingAccelerationStructure motion_tlas(uint mesh) { return ResourceDescriptorHeap[NonUniformResourceIndex(H_LOCAL + mesh)]; }
bool motion_triangle(float3 P, float3 D, float tmin, float tmax, float3 a, float3 b, float3 c, out float t, out float2 uv) {   // Pluecker test, as Embree and Cycles
  t = 0; uv = 0; float3 v0 = a - P, v1 = b - P, v2 = c - P, e0 = v2 - v0, e1 = v0 - v1, e2 = v1 - v2;
  float U = dot(cross(e0, v2 + v0), D), V = dot(cross(e1, v0 + v1), D), W = dot(cross(e2, v1 + v2), D), S = U + V + W, eps = 1.1920929e-7f * abs(S);
  if (!(min(U, min(V, W)) >= -eps || max(U, max(V, W)) <= eps)) return false;
  float3 N = 2.0f * cross(e1, e0); float den = dot(N, D); if (den == 0.0f) return false;
  t = dot(v0, N) / den; if (!(t >= tmin && t <= tmax)) return false;
  float r = abs(S) < 1e-18f ? 0.0f : 1.0f / S; uv = float2(min(U * r, 1.0f), min(V * r, 1.0f)); return true;
}
// Candidate box of a deforming triangle: does the ray hit the triangle at this time? Object space.
bool motion_candidate(uint mesh, uint prim, float3 P, float3 D, float tmin, float tmax, out float t, out float2 uv) {
  load_tri(mesh, prim); return motion_triangle(P, D, tmin, tmax, motion_vert(g_vi.x), motion_vert(g_vi.y), motion_vert(g_vi.z), t, uv);
}
#if HY_HAIR
// The boxes inside of a moving instance: triangles that deform, or pieces of curves. prim comes in as the number of the box.
bool hair_candidate(uint inst, uint mesh, uint box, float3 P, float3 D, float tmin, float tmax, out float t, out float2 uv, out uint prim);
bool motion_box(uint inst, uint mesh, inout uint prim, float3 P, float3 D, float tmin, float tmax, out float t, out float2 uv) {
  StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; if (mb[mesh].kind) { uint p; bool hit = hair_candidate(inst, mesh, prim, P, D, tmin, tmax, t, uv, p); prim = p; return hit; }
  return motion_candidate(mesh, prim, P, D, tmin, tmax, t, uv);
}
#else
bool motion_box(uint inst, uint mesh, uint prim, float3 P, float3 D, float tmin, float tmax, out float t, out float2 uv) { return motion_candidate(mesh, prim, P, D, tmin, tmax, t, uv); }
#endif
// Anything between tmin and tmax inside the moving instance, every triangle counts as opaque (Ambient Occlusion)
bool motion_occluded(uint inst, float3 P, float3 D, float tmin, float tmax) {
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; InstRec I = ib[inst]; float3x4 o2w = m34(I.o2w), w2o = m34(I.w2o); motion_transform(inst, o2w, w2o); MeshRec keep = g_mesh; uint3 vi = g_vi; uint pr = g_prim, ka = g_def, kb = g_def_a, kc = g_def_b; float kt = g_def_t; bool hit = false;
  RayDesc r; r.Origin = hy_transform_point(w2o, P); r.Direction = hy_transform_dir(w2o, D); r.TMin = tmin; r.TMax = tmax;
  RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q; q.TraceRayInline(motion_tlas(I.mesh), 0, 0xff, r);
  while (q.Proceed()) { float t; float2 b; uint k = q.CandidatePrimitiveIndex(); if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE && motion_box(inst, I.mesh, k, r.Origin, r.Direction, tmin, tmax, t, b)) { hit = true; q.Abort(); } }
  if (q.CommittedStatus() != COMMITTED_NOTHING) hit = true;
  g_mesh = keep; g_vi = vi; g_prim = pr; g_def = ka; g_def_a = kb; g_def_b = kc; g_def_t = kt; return hit;   // the shading point's own triangle again
}
#endif
