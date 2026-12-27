// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Volumes (HY_VOLUME, only in packages that have one): which volumes a point is in, boundaries along a ray, coefficients, transmittance.
#ifndef HY_VOL_HLSLI
#define HY_VOL_HLSLI
#ifdef HY_VOLUME_FILE
#include "volume.hlsli"
#endif

/* ---- the volumes around the start of a ray. Entry: instance << 8 | material slot of the mesh. Ranges of U_VSTACK: path, shadow ray of a surface, shadow ray of a volume */
#define VS_N 8
#define VS_NONE 0xffffffffu
#define VS_WORLD 0x7ffffffeu
#define VS_FRONT 0x80000000u    // of a crossing: the ray goes in
struct VStack { uint e[VS_N]; };
VStack vs_load(uint i) { RWStructuredBuffer<uint4> b = ResourceDescriptorHeap[U_VSTACK]; uint4 a = b[i * 2u], c = b[i * 2u + 1u]; VStack s; s.e[0] = a.x; s.e[1] = a.y; s.e[2] = a.z; s.e[3] = a.w; s.e[4] = c.x; s.e[5] = c.y; s.e[6] = c.z; s.e[7] = c.w; return s; }
void vs_store(uint i, VStack s) { RWStructuredBuffer<uint4> b = ResourceDescriptorHeap[U_VSTACK]; b[i * 2u] = uint4(s.e[0], s.e[1], s.e[2], s.e[3]); b[i * 2u + 1u] = uint4(s.e[4], s.e[5], s.e[6], s.e[7]); }
VStack vs_start() { VStack s; [unroll] for (uint i = 0; i < VS_N; i++) s.e[i] = VS_NONE; if (F.world_volume != VS_NONE) s.e[0] = VS_WORLD; return s; }
// volume_stack_enter_exit()
void vs_cross(inout VStack s, uint x) {
  const uint e = x & ~VS_FRONT; uint i;
  if (x & VS_FRONT) {
    for (i = 0; i < VS_N; i++) { if (s.e[i] == e) return; if (s.e[i] == VS_NONE) { s.e[i] = e; return; } }
    return;      // more overlapping volumes than fit
  }
  for (i = 0; i < VS_N; i++) if (s.e[i] == e) break;
  for (; i < VS_N; i++) s.e[i] = i + 1u < VS_N ? s.e[i + 1u] : VS_NONE;
}
uint vs_entry(uint inst, uint slot, bool front) { return inst << 8 | slot | (front ? VS_FRONT : 0u); }

#ifdef HY_VOLUME_FILE
/* ---- boundaries on a ray in the order of their distance */
#define VX_N 8
static float vx_t[VX_N]; static uint vx_e[VX_N]; static uint vx_n; static bool vx_more;
// Between tmin and tmax. Returns the end of the part that is known: tmax, or less if there are more boundaries than fit (vx_more).
float vx_find(float3 O, float3 D, float tmin, float tmax, uint vis) {
  vx_n = 0; vx_more = false;
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; StructuredBuffer<uint2> bb = ResourceDescriptorHeap[H_BIND];
  RayDesc d; d.Origin = O; d.Direction = D; d.TMin = tmin; d.TMax = tmax;
  RaytracingAccelerationStructure as = ResourceDescriptorHeap[H_TLAS];
  RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q; q.TraceRayInline(as, 0, VOLUME_MASK, d);
  while (q.Proceed()) {
    if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
    const uint inst = q.CandidateInstanceID(); const float t = q.CandidateTriangleRayT();
    if (!(~ib[inst].hidden & vis)) continue;
    g_mesh = mb[ib[inst].mesh]; const uint slot = tri_slot(q.CandidatePrimitiveIndex());
    if (!(mat_flags(bb[g_mesh.bind + slot].x) & MF_VOLUME)) continue;
    if (vx_n == VX_N) { vx_more = true; if (t >= vx_t[VX_N - 1]) continue; vx_n--; }
    int i = int(vx_n++); while (i > 0 && vx_t[i - 1] > t) { vx_t[i] = vx_t[i - 1]; vx_e[i] = vx_e[i - 1]; i--; }
    vx_t[i] = t; vx_e[i] = vs_entry(inst, slot, q.CandidateTriangleFrontFace());
  }
  if (!vx_more) return tmax;
  const float end = vx_t[VX_N - 1]; while (vx_n > 0 && vx_t[vx_n - 1] == end) vx_n--;      // the rest starts there
  return end;
}
float vx_next(float t) { return asfloat(asuint(t) - 1u); }    // start of the rest: everything at t is still in front of it

/* ---- coefficients */
struct VRay { uint vis, flags, b0, transparent; };    // what Light Path nodes ask for
void vol_eval(VStack s, VRay r, out HyVolume v) {
  hy_volume_init(v); StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; StructuredBuffer<uint2> bb = ResourceDescriptorHeap[H_BIND];
  for (uint i = 0; i < VS_N && s.e[i] != VS_NONE; i++) {
    ShadeCtx c = (ShadeCtx)0; uint mat;
    if (s.e[i] == VS_WORLD) mat = F.world_volume;
    else {
      const uint inst = s.e[i] >> 8; const InstRec I = ib[inst]; if ((r.vis & HY_VIS_SHADOW) && !(~I.hidden & HY_VIS_SHADOW)) continue;
      mat = bb[mb[I.mesh].bind + (s.e[i] & 255u)].x; c.inst = inst; c.mesh = I.mesh; c.o2w = m34(I.o2w); c.w2o = m34(I.w2o); c.obj_random = I.random; c.obj_color = I.color; c.particle = I.pad;
    }
    c.vis = r.vis; c.path_flags = r.flags & 7u; c.bounce = r.b0 & 255u; c.diffuse_bounce = (r.b0 >> 8) & 255u; c.glossy_bounce = (r.b0 >> 16) & 255u; c.transmission_bounce = r.b0 >> 24; c.transparent_bounce = r.transparent; c.min_ray_pdf = HY_FLT_MAX;
    hy_volume_add(mat, c, v);
  }
}
float vol_span(float a, float b) { return clamp(b - a, 0.0f, 1e25f); }    // finite: 0 * infinity must stay 0
// (1 - exp(-s d)) / s, exact for small s d too
float3 vol_length(float3 s, float d) {
  const float3 y = s * d; return select(abs(y) < 0.05f, d * (1.0f - y * (0.5f - y * (1.0f / 6.0f - y * (1.0f / 24.0f)))), (1.0f - exp(-y)) / s);
}
// Transmittance from tmin to tmax; the stack is moved along
float3 vol_transmittance(float3 O, float3 D, float tmin, float tmax, VRay r, inout VStack s) {
  float3 T = 1.0f; float t0 = tmin;
  for (uint k = 0; k < 4096u; k++) {
    const float end = vx_find(O, D, t0, tmax, r.vis); const bool more = vx_more;
    for (uint i = 0; i <= vx_n; i++) {
      const float t1 = i < vx_n ? vx_t[i] : end;
      if (t1 > t0 && s.e[0] != VS_NONE) { HyVolume v; vol_eval(s, r, v); T *= exp(-v.sigma_t * vol_span(t0, t1)); }
      if (i < vx_n) vs_cross(s, vx_e[i]);
      t0 = max(t0, t1);
    }
    if (!more || !(max3(T) > 0.0f)) break;
    t0 = vx_next(end);
  }
  return T;
}
// The volumes a camera at P is inside of: those whose first boundary on a ray is met from the inside. integrator_volume_stack_init()
VStack vol_enclosing(float3 P, uint vis) {
  VStack s = vs_start(), in_ = s; const float3 D = float3(0, 0, 1); float t0 = 0.0f;
  for (uint k = 0; k < 4096u; k++) {
    const float end = vx_find(P, D, t0, HY_FLT_MAX, vis);
    for (uint i = 0; i < vx_n; i++) {
      const uint e = vx_e[i] & ~VS_FRONT; bool entered = false; for (uint j = 0; j < VS_N; j++) entered |= in_.e[j] == e;
      if (!(vx_e[i] & VS_FRONT) && !entered) vs_cross(s, e | VS_FRONT);
      vs_cross(in_, vx_e[i]);
    }
    if (!vx_more) break;
    t0 = vx_next(end);
  }
  return s;
}
#endif
#endif
