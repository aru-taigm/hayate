// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Closest hit for every slot in the queue, then counts hits per material.
#include "engine.hlsli"
#include "cut.hlsli"
#if HY_LAMPS && !HY_VOLUME
#include "lamps.hlsli"
#include "film.hlsli"
#endif
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], q = ResourceDescriptorHeap[U_QUEUE], key = ResourceDescriptorHeap[U_KEY], hist = ResourceDescriptorHeap[U_HIST];
  if (id.x >= cnt[CNT_ACTIVE]) return;
  uint slot = q[id.x]; bool stop = slot & QUEUE_STOP; slot &= ~QUEUE_STOP;
  RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY]; float4 r0 = ray[slot * 2], r1 = ray[slot * 2 + 1];
#if HY_SSS
  { // walk.hlsl has found this hit already
    RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH];
    if ((pr[slot].b1 >> 16) & PF_SSS) {
      RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_HIT]; StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; uint inst = hb[slot].inst;
      g_mesh = mb[ib[inst].mesh]; uint m = tri_binding(hb[slot].prim).x; bool straight = F.cache_buckets && (mat_flags(m) & MF_CACHE) && rd(H_INSTKEY, inst) == 0;
      key[slot] = m | (straight ? KEY_DIRECT : 0u); count_key(hist, 0, straight ? 2u * F.nmat + 2u + m : m); return;
    }
  }
#endif
  RayDesc d; d.Origin = r0.xyz; d.TMin = r0.w; d.Direction = r1.xyz; d.TMax = r1.w;
#if HY_LAMPS
  const float tag = r1.w; r1.w = d.TMax = ray_end(r1.w);
#endif
  RaytracingAccelerationStructure as = ResourceDescriptorHeap[H_TLAS];
#if HY_CATCHER
  RaytracingAccelerationStructure catchers = ResourceDescriptorHeap[H_TLAS_CATCH]; bool alone = false;
  if (F.flags & FF_CATCH_PASS) { RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH]; alone = ((pr[slot].b1 >> 16) & PF_CATCHER) != 0; }
#endif
  uint mask = 0xff;
  [branch] if (F.flags & FF_RAYVIS) { RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH]; mask = (pr[slot].b1 >> 8) & 255u; }
#if HY_VOLUME
  mask &= ~VOLUME_MASK;
#endif
  RayQuery<RAY_FLAG_NONE> rq; uint m; self_load(slot);
#if HY_MOTION || HY_HAIR
  HitRec mv = (HitRec)0;
#endif
#if HY_MOTION
  { RWStructuredBuffer<PathRec> pr = ResourceDescriptorHeap[U_PATH]; motion_time(slot, pr[slot].sample - 1); }
#endif
  // The ray does not see the triangle it starts on. Opaque ones are not reported before they count as a hit: then once more, from behind it
  [loop] for (uint go = 0; go < 2; go++) {
#if HY_CATCHER
  [branch] if (alone) rq.TraceRayInline(catchers, 0, mask, d); else
#endif
  rq.TraceRayInline(as, 0, mask, d);
  while (rq.Proceed()) {
#if HY_HAIR
    if (rq.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE && rq.CandidateInstanceContributionToHitGroupIndex() == HIT_BOXES) {
      HitRec g; if (hair_classify(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex(), rq.CandidateObjectRayOrigin(), rq.CandidateObjectRayDirection(), d.TMin, rq.CommittedRayT(), false, g, m) != 0) { mv = g; rq.CommitProceduralPrimitiveHit(g.t); }
      continue;
    }
#endif
#if HY_MOTION
    if (rq.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) { HitRec g, no = (HitRec)0; uint nm = 0; if (motion_trace(rq.CandidateInstanceID(), r0.xyz, r1.xyz, d.TMin, rq.CommittedRayT(), false, g, no, nm)) { mv = g; rq.CommitProceduralPrimitiveHit(g.t); } continue; }
#endif
    if (is_self(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex())) continue;
    if (classify(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex(), rq.CandidateTriangleBarycentrics(), rq.CandidateTriangleRayT(), r1.xyz, false, m) != 0) rq.CommitNonOpaqueTriangleHit();
  }
  if (rq.CommittedStatus() != COMMITTED_TRIANGLE_HIT || !is_self(rq.CommittedInstanceID(), rq.CommittedPrimitiveIndex())) break;
  d.TMin = next_t(rq.CommittedRayT());
  }
  uint k = F.nmat, direct = 0;
#if HY_LAMPS && !HY_VOLUME
  // lamps do not block: what lies on this segment is added, also for paths that end at the next surface
  if (F.nlamp) {
    RWStructuredBuffer<PathRec> path = ResourceDescriptorHeap[U_PATH]; PathRec p = path[slot]; uint fl = p.b1 >> 16;
    float3 L = lamps_on_segment(r0.xyz, r1.xyz, r0.w, rq.CommittedStatus() != COMMITTED_NOTHING ? rq.CommittedRayT() : r1.w, (p.b1 >> 8) & 255u, (fl & PF_REFLECT) != 0, p.mis_pdf, (fl & PF_MIS_SKIP) != 0, tag);
    if (any(L != 0.0f)) film_add(slot, p.sample - 1, film_clamp(p.thr * L, int(p.b0 & 255u) - 1), fl);
  }
#endif
  if (rq.CommittedStatus() != COMMITTED_NOTHING) {
    RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_HIT]; HitRec h;
    h.t = rq.CommittedRayT(); h.inst = rq.CommittedInstanceID(); h.prim = rq.CommittedPrimitiveIndex(); float2 b = rq.CommittedTriangleBarycentrics(); h.u = b.x; h.v = b.y;
#if HY_MOTION || HY_HAIR
    if (rq.CommittedStatus() == COMMITTED_PROCEDURAL_PRIMITIVE_HIT) h = mv;
#endif
    hb[slot] = h;
    StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH];
    g_mesh = mb[ib[h.inst].mesh]; k = tri_binding(h.prim).x;
#if HY_VOLUME
  }
  key[slot] = k;     // volume.hlsl goes on
#else
    if (stop && !(mat_flags(k) & MF_EMISSIVE)) { key[slot] = KEY_DEAD; return; }   // nothing to add any more
    if (F.cache_buckets && (mat_flags(k) & MF_CACHE) && rd(H_INSTKEY, h.inst) == 0) direct = KEY_DIRECT;
  }
  key[slot] = k | direct;
  count_key(hist, 0, direct ? 2u * F.nmat + 2u + k : k);
#endif
}
