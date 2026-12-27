// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Closest hit for every slot in the queue, then counts hits per material.
#include "engine.hlsli"
#include "cut.hlsli"
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], q = ResourceDescriptorHeap[U_QUEUE], key = ResourceDescriptorHeap[U_KEY], hist = ResourceDescriptorHeap[U_HIST];
  if (id.x >= cnt[CNT_ACTIVE]) return;
  uint slot = q[id.x]; bool stop = slot & QUEUE_STOP; slot &= ~QUEUE_STOP;
  RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY]; float4 r0 = ray[slot * 2], r1 = ray[slot * 2 + 1];
  RayDesc d; d.Origin = r0.xyz; d.TMin = r0.w; d.Direction = r1.xyz; d.TMax = r1.w;
  RaytracingAccelerationStructure as = ResourceDescriptorHeap[H_TLAS];
  RayQuery<RAY_FLAG_NONE> rq; rq.TraceRayInline(as, 0, 0xff, d); uint m;
  while (rq.Proceed())
    if (classify(rq.CandidateInstanceID(), rq.CandidatePrimitiveIndex(), rq.CandidateTriangleBarycentrics(), rq.CandidateTriangleRayT(), r1.xyz, false, m) != 0) rq.CommitNonOpaqueTriangleHit();
  uint k = F.nmat, direct = 0;
  if (rq.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
    RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_HIT]; HitRec h;
    h.t = rq.CommittedRayT(); h.inst = rq.CommittedInstanceID(); h.prim = rq.CommittedPrimitiveIndex(); float2 b = rq.CommittedTriangleBarycentrics(); h.u = b.x; h.v = b.y; hb[slot] = h;
    StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH];
    g_mesh = mb[ib[h.inst].mesh]; k = tri_binding(h.prim).x;
    if (stop && !(mat_flags(k) & MF_EMISSIVE)) { key[slot] = KEY_DEAD; return; }   // nothing to add any more
    if (F.cache_buckets && (mat_flags(k) & MF_CACHE) && rd(H_INSTKEY, h.inst) == 0) direct = KEY_DIRECT;
  }
  key[slot] = k | direct;
  count_key(hist, 0, direct ? 2u * F.nmat + 2u + k : k);
}
