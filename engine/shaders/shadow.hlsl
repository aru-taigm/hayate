// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Shadow rays: any opaque hit blocks, binary cutouts are resolved here, semi transparent hits are queued for shading.
#include "engine.hlsli"
#include "film.hlsli"
#include "cut.hlsli"
#if HY_VOLUME
#include HY_VOLUME_FILE
#include "vol.hlsli"
#endif
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], q = ResourceDescriptorHeap[U_SQUEUE];
#if HY_VOLUME && ENTRY == 1
  RWStructuredBuffer<uint> vq = ResourceDescriptorHeap[U_VOLQ]; const uint at = queue_index(id); if (at >= cnt[CNT_VOLQ]) return;
  uint slot = vq[at];
#else
  const uint at = queue_index(id); if (at >= cnt[CNT_SHADOW]) return;
  uint slot = q[at];
#endif
  RWStructuredBuffer<ShadowRec> sb = ResourceDescriptorHeap[U_SHADOW]; ShadowRec s = sb[slot];
#if HY_VOLUME
  const uint rec = slot; const bool of_volume = rec >= F.nslots; slot = rec % F.nslots; if (!of_volume)
#endif
  if (!(asuint(s.tmin) & SEES_SELF)) self_load(slot);
  RayDesc d; d.Origin = s.P; d.TMin = abs(s.tmin); d.Direction = s.D; d.TMax = HY_FLT_MAX;
#if HY_LAMPS
  d.TMax = asfloat(s.pad); int bounce = int((s.tbounce >> 16) & 255u);   // the free word holds the end of the ray, the bounce moved up
#else
  int bounce = int(s.pad);
#endif
#if HY_CATCHER
  const uint fl = s.tbounce & SHADOW_CATCHER ? PF_CATCHER : 0u; s.tbounce &= ~SHADOW_CATCHER;
#if HY_VOLUME
  vx_off = (F.flags & FF_CATCH_PASS) != 0;
#endif
#else
  const uint fl = 0;
#endif
#if HY_VOLUME && ENTRY == 1
  const bool blocked = false; uint mat = 0; HitRec h; h.t = HY_FLT_MAX; h.u = h.v = 0; h.inst = h.prim = 0;
  if (F.has_semi) { RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_SHIT]; h = hb[rec]; }
#if HY_MOTION
  { RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH]; motion_time(slot, pr[slot].sample - 1); }
#endif
#else
  RaytracingAccelerationStructure as = ResourceDescriptorHeap[H_TLAS];
#if HY_CATCHER
  RaytracingAccelerationStructure catchers = ResourceDescriptorHeap[H_TLAS_CATCH];
#endif
  RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rq;
  HitRec h; h.t = HY_FLT_MAX; h.u = h.v = 0; h.inst = h.prim = 0; uint mat = 0;
#if HY_MOTION
  { RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH]; motion_time(slot, pr[slot].sample - 1); }
#endif
#if HY_HAIR
#if HY_VOLUME
  const uint at_ = rec;
#else
  const uint at_ = slot;
#endif
  if (F.has_semi && d.TMin > 0.0f) {
    RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_SHIT]; const HitRec last = hb[at_]; StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST];
    load_tri(ib[last.inst].mesh, last.prim); if (mesh_kind()) g_last = uint2(last.inst, last.prim);
  }
#endif
  // The ray does not see the triangle it starts on, see trace.hlsl. An opaque one ends the search: then what lies behind it, and at last what lies before it
  bool blocked = false; float at_self = -1.0f;
  RayDesc e = d; [loop] for (uint go = 0; go < 3; go++) {
#if HY_CATCHER
  [branch] if (F.flags & FF_CATCH_PASS) rq.TraceRayInline(catchers, go == 2 ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE, HY_VIS_SHADOW, e); else
#endif
  rq.TraceRayInline(as, go == 2 ? RAY_FLAG_FORCE_NON_OPAQUE : RAY_FLAG_NONE, HY_VIS_SHADOW, e);
  while (rq.Proceed()) {
#if HY_HAIR
    if (rq.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE && rq.CandidateInstanceContributionToHitGroupIndex() == HIT_BOXES) {
      HitRec g; uint gm; uint k = hair_classify(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex(), rq.CandidateObjectRayOrigin(), rq.CandidateObjectRayDirection(), e.TMin, rq.CommittedRayT(), true, g, gm);
      if (k == 1) rq.CommitProceduralPrimitiveHit(g.t); else if (k == 2 && g.t < h.t) { h = g; mat = gm; }
      continue;
    }
#endif
#if HY_MOTION
    if (rq.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) { HitRec g; if (motion_trace(rq.CandidateInstanceID(), s.P, s.D, e.TMin, rq.CommittedRayT(), true, g, h, mat)) rq.CommitProceduralPrimitiveHit(g.t); continue; }
#endif
    if (is_self(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex())) continue;
    uint m; float t = rq.CandidateTriangleRayT(); uint k = classify(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex(), rq.CandidateTriangleBarycentrics(), t, s.D, true, m);
    if (k == 1) rq.CommitNonOpaqueTriangleHit();
    else if (k == 2 && t < h.t) { h.t = t; h.inst = rq.CandidateInstanceID(); h.prim = rq.CandidatePrimitiveIndex(); float2 b = rq.CandidateTriangleBarycentrics(); h.u = b.x; h.v = b.y; mat = m; }
  }
  blocked = rq.CommittedStatus() != COMMITTED_NOTHING;
  if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT && is_self(rq.CommittedInstanceID(), rq.CommittedPrimitiveIndex())) { blocked = false; at_self = rq.CommittedRayT(); e.TMin = next_t(at_self); }
  else if (!blocked && at_self > 0.0f && go == 1) { e.TMin = d.TMin; e.TMax = next_t(at_self); }
  else break;
  }
#endif
#if HY_VOLUME
  RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; const uint bit = of_volume ? KEY_NOWAIT2 : KEY_NOWAIT; uint was; bool on = !blocked;
  [branch] if (on) {
    RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH]; VRay r; r.vis = HY_VIS_SHADOW; r.flags = 0; r.b0 = (pr[slot].b0 & ~255u) | uint(bounce); r.transparent = s.tbounce & 0xffffu;
#if HY_VARY
    vt_seed(rec, pr[slot].sample * 64u + uint(bounce), asuint(s.D.x) ^ asuint(s.P.y));
#endif
    VStack st = vs_load(F.nslots + rec);
#if ENTRY == 0
    vx_find(s.P, s.D, d.TMin, min(h.t, d.TMax), r.vis);
    if (vx_n > 0 || st.e[0] != VS_NONE) { if (F.has_semi) { RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_SHIT]; hb[rec] = h; } vol_queue(rec); return; }
#else
    if (h.t < HY_FLT_MAX) { StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; StructuredBuffer<uint2> bb = ResourceDescriptorHeap[H_BIND]; g_mesh = mb[ib[h.inst].mesh]; mat = bb[g_mesh.bind + tri_slot(h.prim)].x; }
    s.L *= vol_transmittance(s.P, s.D, d.TMin, min(h.t, d.TMax), r, st); on = max3(abs(s.L)) > 0.0f;
    if (on && h.t < HY_FLT_MAX) { sb[rec].L = s.L; vs_store(F.nslots + rec, st); }
#endif
  }
  if (F.has_semi && (!on || h.t == HY_FLT_MAX)) InterlockedOr(key[slot], bit, was);   // done: free the slot
  if (!on) return;
  if (h.t < HY_FLT_MAX) {
    RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_SHIT]; hb[rec] = h;
    RWStructuredBuffer<uint> q2 = ResourceDescriptorHeap[U_SQUEUE2], hist = ResourceDescriptorHeap[U_HIST]; uint i; InterlockedAdd(cnt[CNT_SEMI], 1u, i); q2[i] = rec; InterlockedAdd(hist[mat], 1u); return;
  }
  RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH]; const float3 L = film_clamp_light(s.L, bounce, s.tbounce >> 24);
  if (of_volume) film_add_volume(slot, path[slot].sample - 1, L, fl); else film_add(slot, path[slot].sample - 1, L, fl);
#else
  if (F.has_semi && (blocked || h.t == HY_FLT_MAX)) { RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; uint kv = key[slot]; if (!(kv & KEY_NOWAIT)) key[slot] = kv | KEY_NOWAIT; }   // done: free the slot
  if (blocked) return;
  if (h.t < HY_FLT_MAX) {
    RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_SHIT]; hb[slot] = h;
    RWStructuredBuffer<uint> q2 = ResourceDescriptorHeap[U_SQUEUE2], hist = ResourceDescriptorHeap[U_HIST]; uint i; InterlockedAdd(cnt[CNT_SEMI], 1u, i); q2[i] = slot; InterlockedAdd(hist[mat], 1u); return;
  }
  RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH];
  film_add(slot, path[slot].sample - 1, film_clamp_light(s.L, bounce, s.tbounce >> 24), fl);
#endif
}
