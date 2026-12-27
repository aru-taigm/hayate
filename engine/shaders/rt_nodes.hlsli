// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Ambient Occlusion and Bevel nodes with inline rays.
/* Ported from Cycles kernel/svm/ao.h, kernel/svm/bevel.h, kernel/geom/geom_intersect.h
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0 */
#ifndef HY_RT_NODES_HLSLI
#define HY_RT_NODES_HLSLI
#if HY_USES_RT
RaytracingAccelerationStructure local_tlas(uint mesh) { return ResourceDescriptorHeap[NonUniformResourceIndex(H_LOCAL + mesh)]; }
float2 rt_disk(float2 r) {
  float a = 2.0f * r.x - 1.0f, b = 2.0f * r.y - 1.0f, phi, rad;
  if (a == 0.0f && b == 0.0f) return 0;
  if (a * a > b * b) { rad = a; phi = HY_PI_4 * (b / a); } else { rad = b; phi = HY_PI_2 - HY_PI_4 * (a / b); }
  return rad * float2(cos(phi), sin(phi));
}
float hy_ao(inout ShadeCtx c, float3 N, float max_dist, uint samples, bool only_local, bool inside) {
  if (max_dist <= 0.0f || samples < 1) return 1.0f;
  if (inside) N = -N;
#if HY_HAIR
  if (only_local && mesh_kind()) return 1.0f;      // Cycles only looks for triangles there
  const MeshRec own_m = g_mesh; const uint3 own_v = g_vi; const uint own_p = g_prim; g_self = mesh_kind() ? uint2(c.inst, g_vi.y) : uint2(ST_NONE, 0);
#endif
  float3 T, B; hy_make_orthonormals(N, T, B); uint open = 0;
  for (uint i = 0; i < samples; i++) {
    float2 d = rt_disk(rng2_at(g_sample * samples + i, g_dim + DIM_AO)); float3 D = d.x * T + d.y * B + sqrt(max(1.0f - dot(d, d), 0.0f)) * N;
    // offset to the side the ray leaves to; Cycles skips the primitive itself instead
    RayDesc r; r.TMin = 0.0f; r.TMax = max_dist; r.Origin = ray_offset(c.P, dot(c.Ng, D) < 0.0f ? -c.Ng : c.Ng); r.Direction = D;
    bool hit;
    if (only_local) {
      r.Origin = hy_transform_point(c.w2o, r.Origin); r.Direction = hy_transform_dir(c.w2o, D);
      RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q; q.TraceRayInline(local_tlas(c.mesh), 0, 0xff, r);
#if HY_MOTION
      uint3 vi = g_vi; uint pr = g_prim; float t; float2 b;
      while (q.Proceed()) if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE && motion_candidate(c.mesh, q.CandidatePrimitiveIndex(), r.Origin, r.Direction, r.TMin, r.TMax, t, b)) q.CommitProceduralPrimitiveHit(t);
      g_vi = vi; g_prim = pr;
#else
      q.Proceed();
#endif
      hit = q.CommittedStatus() != COMMITTED_NOTHING;
    }
    else {
      RaytracingAccelerationStructure as = ResourceDescriptorHeap[H_TLAS_NOOMM];
      RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q; q.TraceRayInline(as, 0, HY_VIS_SHADOW_OPAQUE, r);
#if HY_HAIR
      while (q.Proceed()) {
        if (q.CandidateType() != CANDIDATE_PROCEDURAL_PRIMITIVE) continue;
        if (q.CandidateInstanceContributionToHitGroupIndex() == HIT_BOXES) {
          StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; float t; float2 b; uint pr;
          if (hair_candidate(q.CandidateInstanceID(), ib[q.CandidateInstanceID()].mesh, q.CandidatePrimitiveIndex(), q.CandidateObjectRayOrigin(), q.CandidateObjectRayDirection(), r.TMin, r.TMax, t, b, pr)) q.CommitProceduralPrimitiveHit(t);
        }
#if HY_MOTION
        else if (motion_occluded(q.CandidateInstanceID(), r.Origin, r.Direction, r.TMin, r.TMax)) q.CommitProceduralPrimitiveHit(r.TMax);
#endif
      }
      g_mesh = own_m; g_vi = own_v; g_prim = own_p;
#elif HY_MOTION
      while (q.Proceed()) if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE && motion_occluded(q.CandidateInstanceID(), r.Origin, r.Direction, r.TMin, r.TMax)) q.CommitProceduralPrimitiveHit(r.TMax);
#else
      q.Proceed();
#endif
      hit = q.CommittedStatus() != COMMITTED_NOTHING;
    }
    if (!hit) open++;
  }
  return float(open) / float(samples);
}
float bevel_eval(float R, float r) { if (r >= R) return 0.0f; float R5 = (R * R) * (R * R) * R, f = R - r; return (10.0f * f * f * f) / (R5 * HY_PI); }
float bevel_root(float xi) {
  float x = 0.25f;
  for (int i = 0; i < 10; i++) {
    float x2 = x * x, x3 = x2 * x, nx = 1.0f - x, f = 10.0f * x2 - 20.0f * x3 + 15.0f * x2 * x2 - 4.0f * x2 * x3 - xi, f_ = 20.0f * (x * nx) * (nx * nx);
    if (abs(f) < 1e-6f || f_ == 0.0f) break;
    x = saturate(x - f / f_);
  }
  return x;
}
uint hash_uint3(uint kx, uint ky, uint kz) {   // Jenkins final mix
#define ROT(x, k) (((x) << (k)) | ((x) >> (32 - (k))))
  uint a, b, c; a = b = c = 0xdeadbeefu + (3u << 2) + 13u; c += kz; b += ky; a += kx;
  c ^= b; c -= ROT(b, 14); a ^= c; a -= ROT(c, 11); b ^= a; b -= ROT(a, 25); c ^= b; c -= ROT(b, 16); a ^= c; a -= ROT(c, 4); b ^= a; b -= ROT(a, 14); c ^= b; c -= ROT(b, 24);
  return c;
}
float3 hy_bevel(inout ShadeCtx c, float radius, uint samples) {
#if HY_HAIR
  if (mesh_kind()) return c.N;
#endif
  if (radius <= 0.0f || samples < 1 || c.min_ray_pdf < 8.0f) return c.N;
  uint lcg = hash_uint3(g_seed ^ 0x64c6a40eu, g_dim, g_sample); float3 sum_N = 0;
  RaytracingAccelerationStructure as = local_tlas(c.mesh);
  for (uint i = 0; i < samples; i++) {
    float2 u = rng2_at(g_sample * samples + i, g_dim + DIM_BEVEL);
    float3 dN = c.Ng, dT, dB, t; hy_make_orthonormals(dN, dT, dB); float3 pick;
    if (u.x < 0.5f) { pick = float3(0.5f, 0.25f, 0.25f); u.x *= 2.0f; }
    else if (u.x < 0.75f) { t = dN; dN = dT; dT = t; pick = float3(0.25f, 0.5f, 0.25f); u.x = (u.x - 0.5f) * 4.0f; }
    else { t = dN; dN = dB; dB = t; pick = float3(0.25f, 0.25f, 0.5f); u.x = (u.x - 0.75f) * 4.0f; }
    float phi = HY_2PI * u.x, r_ = bevel_root(u.y) * radius, h = sqrt(max(radius * radius - r_ * r_, 0.0f));
    RayDesc r; r.Origin = hy_transform_point(c.w2o, c.P + dN * h + (r_ * cos(phi)) * dT + (r_ * sin(phi)) * dB); r.Direction = hy_transform_dir(c.w2o, -dN); r.TMin = 0.0f; r.TMax = 2.0f * h;
    RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q; q.TraceRayInline(as, 0, 0xff, r);
    uint n = 0; uint hp[4]; float2 hb[4]; float ht[4];           // a random subset of at most 4 hits
    [unroll] for (uint z = 0; z < 4; z++) { hp[z] = 0; hb[z] = 0; ht[z] = -1.0f; }
#if HY_MOTION
    uint3 own = g_vi; uint pr = g_prim;
#endif
    while (q.Proceed()) {
#if HY_MOTION
      float tt; float2 bc; if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) { if (!motion_candidate(c.mesh, q.CandidatePrimitiveIndex(), r.Origin, r.Direction, r.TMin, r.TMax, tt, bc)) continue; } else { tt = q.CandidateTriangleRayT(); bc = q.CandidateTriangleBarycentrics(); }
#else
      float tt = q.CandidateTriangleRayT(); float2 bc = q.CandidateTriangleBarycentrics();
#endif
      uint m = min(n, 4u); bool dup = false;
      for (uint k = 0; k < m; k++) if (ht[k] == tt) dup = true;
      if (dup) continue;
      n++; uint s = n - 1;
      if (n > 4) { lcg = 1103515245u * lcg + 12345u; s = lcg % n; if (s >= 4) continue; }
      hp[s] = q.CandidatePrimitiveIndex(); hb[s] = bc; ht[s] = tt;
    }
#if HY_MOTION
    g_vi = own; g_prim = pr;
#endif
    for (uint k = 0; k < min(n, 4u); k++) {
      uint3 vi = GEO.Load3(g_mesh.idx + hp[k] * 12u); float2 b = hb[k]; float w0 = 1.0f - b.x - b.y;
      float3 p0 = asfloat(GEO.Load3(g_mesh.pos + vi.x * 12u)), p1 = asfloat(GEO.Load3(g_mesh.pos + vi.y * 12u)), p2 = asfloat(GEO.Load3(g_mesh.pos + vi.z * 12u));
#if HY_MOTION
      if (g_def != ST_NONE) { p0 = motion_vert(vi.x); p1 = motion_vert(vi.y); p2 = motion_vert(vi.z); }
#endif
      float3 hP = hy_transform_point(c.o2w, p0 * w0 + p1 * b.x + p2 * b.y), g = normalize(cross(p1 - p0, p2 - p0));
      float3 n_ = tri_normal_os(hp[k], b); if (dot(n_, n_) == 0.0f) n_ = g;
      float3 N = normalize(hy_transform_dir_transposed(c.w2o, normalize(n_))); g = normalize(hy_transform_dir_transposed(c.w2o, g));
      float3 pdf = pick * abs(float3(dot(dN, g), dot(dT, g), dot(dB, g)));
      float w = pdf.x / dot(pdf, pdf); if (n > 4) w *= n * 0.25f;
      w *= bevel_eval(radius, length(hP - c.P)) / bevel_eval(radius, r_);
      if (isfinite(w)) sum_N += w * N;
    }
  }
  float l = length(sum_N); if (!(l > 0.0f)) return c.N;
  return (c.backfacing ? -sum_N : sum_N) / l;
}
#else
// never called: the compiler reported uses_ao = uses_bevel = false for this material
float hy_ao(inout ShadeCtx c, float3 N, float max_dist, uint samples, bool only_local, bool inside) { return 1.0f; }
float3 hy_bevel(inout ShadeCtx c, float radius, uint samples) { return c.N; }
#endif
#endif
