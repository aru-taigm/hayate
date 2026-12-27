// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Shadow rays: any opaque hit blocks, binary cutouts are resolved here, semi transparent hits are queued for shading.
#include "engine.hlsli"
#include "film.hlsli"
#include "cut.hlsli"
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], q = ResourceDescriptorHeap[U_SQUEUE];
  if (id.x >= cnt[CNT_SHADOW]) return;
  uint slot = q[id.x]; RWStructuredBuffer<ShadowRec> sb = ResourceDescriptorHeap[U_SHADOW]; ShadowRec s = sb[slot];
  RayDesc d; d.Origin = s.P; d.TMin = s.tmin; d.Direction = s.D; d.TMax = HY_FLT_MAX;
#if HY_LAMPS
  d.TMax = asfloat(s.pad); int bounce = int(s.tbounce >> 16);   // the free word holds the end of the ray, the bounce moved up
#else
  int bounce = int(s.pad);
#endif
  RaytracingAccelerationStructure as = ResourceDescriptorHeap[H_TLAS];
  RayQuery<RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> rq; rq.TraceRayInline(as, 0, HY_VIS_SHADOW, d);
  HitRec h; h.t = HY_FLT_MAX; h.u = h.v = 0; h.inst = h.prim = 0; uint mat = 0;
#if HY_MOTION
  { RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH]; motion_time(slot, pr[slot].sample - 1); }
#endif
  while (rq.Proceed()) {
#if HY_MOTION
    if (rq.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) { HitRec g; if (motion_trace(rq.CandidateInstanceID(), s.P, s.D, s.tmin, rq.CommittedRayT(), true, g, h, mat)) rq.CommitProceduralPrimitiveHit(g.t); continue; }
#endif
    uint m; float t = rq.CandidateTriangleRayT(); uint k = classify(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex(), rq.CandidateTriangleBarycentrics(), t, s.D, true, m);
    if (k == 1) rq.CommitNonOpaqueTriangleHit();
    else if (k == 2 && t < h.t) { h.t = t; h.inst = rq.CandidateInstanceID(); h.prim = rq.CandidatePrimitiveIndex(); float2 b = rq.CandidateTriangleBarycentrics(); h.u = b.x; h.v = b.y; mat = m; }
  }
  bool blocked = rq.CommittedStatus() != COMMITTED_NOTHING;
  if (F.has_semi && (blocked || h.t == HY_FLT_MAX)) { RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; uint kv = key[slot]; if (!(kv & KEY_NOWAIT)) key[slot] = kv | KEY_NOWAIT; }   // done: free the slot
  if (blocked) return;
  if (h.t < HY_FLT_MAX) {
    RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_SHIT]; hb[slot] = h;
    RWStructuredBuffer<uint> q2 = ResourceDescriptorHeap[U_SQUEUE2], hist = ResourceDescriptorHeap[U_HIST]; uint i; InterlockedAdd(cnt[CNT_SEMI], 1u, i); q2[i] = slot; InterlockedAdd(hist[mat], 1u); return;
  }
  RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH];
  film_add(slot, path[slot].sample - 1, film_clamp(s.L, bounce));
}
