// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Groups slots by material key. P.a: 0 closest hits, 1 semi transparent shadow hits.
#include "engine.hlsli"
uint tri_mat_of(HitRec h) { StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; g_mesh = mb[ib[h.inst].mesh]; return tri_binding(h.prim).x; }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], hist = ResourceDescriptorHeap[U_HIST];
#if SEMI
  RWStructuredBuffer<uint> q = ResourceDescriptorHeap[U_SQUEUE2], o = ResourceDescriptorHeap[U_SORTED]; RWStructuredBuffer<HitRec> sh = ResourceDescriptorHeap[U_SHIT];
  const uint at = queue_index(id); if (at >= cnt[CNT_SEMI]) return;
  uint slot = q[at]; uint k = tri_mat_of(sh[slot]);
#else
  RWStructuredBuffer<uint> q = ResourceDescriptorHeap[U_QUEUE], o = ResourceDescriptorHeap[U_SORTED], key = ResourceDescriptorHeap[U_KEY];
  if (id.x >= cnt[CNT_TRACED]) return;
  uint slot = q[id.x] & ~QUEUE_STOP, k = key[slot]; if (k >= KEY_DONE) return;      // no hit to shade: ended, or scattered in a volume and going on in the next iteration
  if (F.cache_buckets) {
    bool direct = k & KEY_DIRECT; k &= ~KEY_DIRECT;
    [branch] if (direct) { RWStructuredBuffer<uint> mn = ResourceDescriptorHeap[U_MISSN], mq = ResourceDescriptorHeap[U_MISSQ]; mq[mn[F.nmat + k] + count_key(mn, 0, k)] = slot; return; }
  }
#endif
  o[count_key(hist, F.nmat + 1, k)] = slot;
}
