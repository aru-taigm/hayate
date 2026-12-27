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
  if (f & MF_CUTOUT) {
    if (F.flags & FF_NO_CUTOUT) return 1;
    if (shadow && (f & MF_NOTSHADOW)) return 1;
    ShadeCtx c; fill_ctx(c, inst, prim, bary, t, D, 0, 0); bind_material(b); return hy_cutout(mat, c) ? 1 : 0;
  }
  if (shadow && (f & MF_SEMI) && !(f & MF_NOTSHADOW)) return 2;
  return 1;
}
#endif
