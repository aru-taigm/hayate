// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Alpha test of candidate triangles. HY_CUTOUT_FILE is written by the material compiler.
#ifndef HY_CUT_HLSLI
#define HY_CUT_HLSLI
#ifdef HY_CUTOUT_FILE
#include HY_CUTOUT_FILE
#else
bool hy_cutout(uint mat, ShadeCtx c) { return true; }
#endif
// 0 pass through, 1 opaque, 2 semi transparent (shadow rays must evaluate the material)
uint classify(uint inst, uint prim, float2 bary, float t, float3 D, bool shadow, out uint mat) {
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; load_tri(ib[inst].mesh, prim);
  uint2 b = tri_binding(prim); mat = b.x; uint f = mat_flags(mat);
#if HY_VOLUME
  if (f & MF_NOSURF) return 0;
#endif
  if (f & MF_CUTOUT) {
    if (F.flags & FF_NO_CUTOUT) return 1;
    if (shadow && (f & MF_NOTSHADOW)) return 1;
    ShadeCtx c; fill_ctx(c, inst, prim, bary, t, D, 0, 0); bind_material(b); return hy_cutout(mat, c) ? 1 : 0;
  }
  if (shadow && (f & MF_SEMI) && !(f & MF_NOTSHADOW)) return 2;
  return 1;
}
#if HY_HAIR
// A box of the scene's structure that belongs to curves. Same results as classify(), h: the hit.
uint hair_classify(uint inst, uint box, float3 Po, float3 Do, float tmin, float tmax, bool shadow, out HitRec h, out uint mat) {
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; float2 b; h.inst = inst; mat = 0; const bool hit = hair_candidate(inst, ib[inst].mesh, box, Po, Do, tmin, tmax, h.t, b, h.prim); h.u = b.x; h.v = b.y; if (!hit) return 0;
  mat = tri_binding(h.prim).x; const uint f = mat_flags(mat); return shadow && (f & MF_SEMI) && !(f & MF_NOTSHADOW) ? 2u : 1u;
}
#endif
#if HY_MOTION
// Ray against an instance that moves while the shutter is open. Returns whether h is an opaque hit before tmax; semi: nearest semi transparent one (shadow rays).
bool motion_trace(uint inst, float3 P, float3 D, float tmin, float tmax, bool shadow, out HitRec h, inout HitRec semi, inout uint semi_mat) {
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; InstRec I = ib[inst]; float3x4 o2w = m34(I.o2w), w2o = m34(I.w2o); motion_transform(inst, o2w, w2o); h.t = tmax; h.inst = inst; h.prim = 0; h.u = h.v = 0; bool hit = false;
  RayDesc r; r.Origin = hy_transform_point(w2o, P); r.Direction = hy_transform_dir(w2o, D); r.TMin = tmin; r.TMax = tmax;
  RayQuery<RAY_FLAG_NONE> q; q.TraceRayInline(motion_tlas(I.mesh), (shadow ? RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH : RAY_FLAG_NONE) | (inst == g_self.x ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE), 0xff, r);      // the triangle the ray starts on has to be reported to be skipped
  while (q.Proceed()) {
    bool box = q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE; uint prim = q.CandidatePrimitiveIndex(), m; float t; float2 b;
    if (box) { if (!motion_box(inst, I.mesh, prim, r.Origin, r.Direction, tmin, q.CommittedRayT(), t, b)) continue; } else { t = q.CandidateTriangleRayT(); b = q.CandidateTriangleBarycentrics(); }
    if (!(box && mesh_kind()) && is_self(inst, prim)) continue;      // hair_candidate() has looked at the curve; prim is a segment of it
    uint k = classify(inst, prim, b, t, D, shadow, m);
    if (k == 1) { if (box) { h.t = t; h.prim = prim; h.u = b.x; h.v = b.y; hit = true; q.CommitProceduralPrimitiveHit(t); } else q.CommitNonOpaqueTriangleHit(); }
    else if (k == 2 && t < semi.t) { semi.t = t; semi.inst = inst; semi.prim = prim; semi.u = b.x; semi.v = b.y; semi_mat = m; }
  }
  if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) { h.t = q.CommittedRayT(); h.prim = q.CommittedPrimitiveIndex(); float2 b = q.CommittedTriangleBarycentrics(); h.u = b.x; h.v = b.y; hit = true; }
  return hit;
}
#endif
#endif
