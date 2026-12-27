// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Turns counters into indirect arguments. P.a selects what to prepare.
#include "engine.hlsli"
uint groups(uint n) { return (n + 63u) / 64u; }
#if HY_VOLUME
#define WIDE(n) min(groups(n), MAX_GROUPS)
#define ROWS(n) max((groups(n) + MAX_GROUPS - 1u) / MAX_GROUPS, 1u)
#else
#define WIDE(n) groups(n)
#define ROWS(n) 1
#endif
[numthreads(1, 1, 1)]
void main() {
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], a = ResourceDescriptorHeap[U_ARGS], hist = ResourceDescriptorHeap[U_HIST];
  uint i;
  if (P.a == 0) {        // after prepare: trace arguments, clear histogram
    uint n = cnt[CNT_ACTIVE];
    a[ARG_TRACE / 4] = groups(n); a[ARG_TRACE / 4 + 1] = 1; a[ARG_TRACE / 4 + 2] = 1;
#if HY_SSS
    cnt[CNT_WALK] = 0;
#endif
#if HY_VOLUME
    cnt[CNT_VOLQ] = 0;
#endif
    if (!F.has_semi) cnt[CNT_SHADOW] = 0;   // all of them were traced in the last iteration
    uint left = n + cnt[CNT_SHADOW];     // shadow rays behind semi transparent surfaces carry over
    a[ARG_PREPARE / 4] = left ? groups(F.nslots) : 0; a[ARG_PREPARE / 4 + 1] = 1; a[ARG_PREPARE / 4 + 2] = 1;   // nothing left: later iterations do nothing
    cnt[CNT_LEFT] = left; cnt[CNT_TRACED] = n; cnt[CNT_RAYS] += n; if (left) cnt[CNT_ITER] += 1;
    for (i = 0; i <= F.nmat; i++) { hist[i] = 0; hist[2u * F.nmat + 2u + i] = 0; }
  }
  else if (P.a == 1) {   // after trace: ranges in the order of the shading groups, the miss shader last
    StructuredBuffer<uint> gb = ResourceDescriptorHeap[H_GROUPS]; RWStructuredBuffer<uint> mn = ResourceDescriptorHeap[U_MISSN]; uint o = 0, ng = gb[0];
    for (uint g = 0; g <= ng; g++) {
      uint b = o, q = ARG_MAT / 4 + (g < ng ? g : F.nmat) * 5;
      if (g < ng) for (uint k = gb[1u + g]; k < gb[2u + g]; k++) { i = gb[ng + 2u + k]; hist[F.nmat + 1 + i] = o; o += hist[i]; }
      else { hist[F.nmat + 1 + F.nmat] = o; o += hist[F.nmat]; }
      a[q] = b; a[q + 1] = o - b; a[q + 2] = groups(o - b); a[q + 3] = 1; a[q + 4] = 1;
    }
    if (F.cache_buckets) {   // miss queue: room for all hits of a material; some go there directly (scatter)
      uint b = 0; for (i = 0; i < F.nmat; i++) { uint n = hist[i] + hist[2u * F.nmat + 2u + i]; mn[i] = 0; mn[F.nmat + i] = b; b += n; if (mat_flags(i) & MF_CACHE) cnt[CNT_LOOK] += n; }
    }
    cnt[CNT_ACTIVE] = 0;
  }
  else if (P.a == 4) {   // after a shadow trace with semi transparent hits: per material ranges
    uint o = 0;
    for (i = 0; i <= F.nmat; i++) {
      uint n = hist[i], q = ARG_MAT / 4 + i * 5;
      a[q] = o; a[q + 1] = n; a[q + 2] = WIDE(n); a[q + 3] = ROWS(n); a[q + 4] = 1;
      hist[F.nmat + 1 + i] = o; o += n;
    }
    { uint n = cnt[CNT_SEMI]; a[ARG_SEMI / 4] = WIDE(n); a[ARG_SEMI / 4 + 1] = ROWS(n); a[ARG_SEMI / 4 + 2] = 1; cnt[CNT_SHADOW] = 0; }
  }
  else if (P.a == 2) {   // before a shadow trace
    uint n = cnt[CNT_SHADOW]; cnt[CNT_SRAYS] += n;
#if HY_VOLUME
    cnt[CNT_VOLQ] = 0;
#endif
    a[ARG_SHADOW / 4] = WIDE(n); a[ARG_SHADOW / 4 + 1] = ROWS(n); a[ARG_SHADOW / 4 + 2] = 1;
    if (F.has_semi) { for (i = 0; i <= F.nmat; i++) hist[i] = 0; cnt[CNT_SEMI] = 0; }
  }
  else if (P.a == 5) {   // material cache misses
    RWStructuredBuffer<uint> mn = ResourceDescriptorHeap[U_MISSN];
    for (i = 0; i < F.nmat; i++) {
      uint n = mn[i], q = ARG_MAT / 4 + (F.nmat + 1 + i) * 5;
      a[q] = mn[F.nmat + i]; a[q + 1] = n; a[q + 2] = groups(n); a[q + 3] = 1; a[q + 4] = 1; cnt[CNT_FILL] += n;
    }
  }
#if HY_SSS
  else if (P.a == 7) { a[ARG_WALK / 4] = groups(cnt[CNT_WALK]); a[ARG_WALK / 4 + 1] = 1; a[ARG_WALK / 4 + 2] = 1; }   // paths inside an object
#endif
#if HY_VOLUME
  else if (P.a == 8) { const uint n = cnt[CNT_VOLQ]; a[ARG_VOLQ / 4] = WIDE(n); a[ARG_VOLQ / 4 + 1] = ROWS(n); a[ARG_VOLQ / 4 + 2] = 1; }   // rays that pass through a volume
#endif
  else if (P.a == 6) {   // more samples were asked for: go on
    cnt[CNT_ACTIVE] = 0; cnt[CNT_SHADOW] = 0; cnt[CNT_LEFT] = F.nslots;
    a[ARG_PREPARE / 4] = groups(F.nslots); a[ARG_PREPARE / 4 + 1] = 1; a[ARG_PREPARE / 4 + 2] = 1;
  }
  else if (P.a == 3) {   // start of a frame
    for (i = 0; i < CNT_N; i++) cnt[i] = 0;
    a[ARG_PREPARE / 4] = groups(F.nslots); a[ARG_PREPARE / 4 + 1] = 1; a[ARG_PREPARE / 4 + 2] = 1;
  }
}
