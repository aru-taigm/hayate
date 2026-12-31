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
    { RWStructuredBuffer<uint> n = ResourceDescriptorHeap[U_COUNT]; if (n[CNT_VSFULL] == 0u) InterlockedOr(n[CNT_VSFULL], 1u); } return;      // more overlapping volumes than fit: a flag, render.cpp warns
  }
  for (i = 0; i < VS_N; i++) if (s.e[i] == e) break;
  for (; i < VS_N; i++) s.e[i] = i + 1u < VS_N ? s.e[i + 1u] : VS_NONE;
}
uint vs_entry(uint inst, uint slot, bool front) { return inst << 8 | slot | (front ? VS_FRONT : 0u); }

#ifdef HY_VOLUME_FILE
// The passes for paths and for shadow rays run twice: ENTRY 0 looks at every ray and only notes those that pass through a volume, ENTRY 1 does the work for them. Mixed with
// the others they would leave most lanes of a wave idle.
void vol_queue(uint x) { RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], q = ResourceDescriptorHeap[U_VOLQ]; uint i; InterlockedAdd(cnt[CNT_VOLQ], 1u, i); q[i] = x; }
// Transform of an instance at the time of the sample
void vol_place(uint inst, inout float3x4 o2w, inout float3x4 w2o) {
#if HY_MOTION
  motion_transform(inst, o2w, w2o);
#endif
}
/* ---- boundaries on a ray in the order of their distance */
#define VX_N 8
static float vx_t[VX_N]; static uint vx_e[VX_N]; static uint vx_n; static bool vx_more;
#if HY_CATCHER
static bool vx_off = false;      // where only the shadow catchers exist there are no volumes
#endif
void vx_add(uint inst, uint slot, float t, bool front) {
  if (vx_n == VX_N) { vx_more = true; if (t >= vx_t[VX_N - 1]) return; vx_n--; }
  int i = int(vx_n++); while (i > 0 && vx_t[i - 1] > t) { vx_t[i] = vx_t[i - 1]; vx_e[i] = vx_e[i - 1]; i--; }
  vx_t[i] = t; vx_e[i] = vs_entry(inst, slot, front);
}
#if HY_MOTION
void vx_moving(uint inst, uint mesh, float3 O, float3 D, float tmin, float tmax) {
  float3x4 o2w = 0, w2o = 0; { StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; o2w = m34(ib[inst].o2w); w2o = m34(ib[inst].w2o); } vol_place(inst, o2w, w2o);
  const MeshRec keep = g_mesh; const uint3 vi = g_vi; const uint pr = g_prim, ka = g_def, kb = g_def_a, kc = g_def_b; const float kt = g_def_t;
  RayDesc r; r.Origin = hy_transform_point(w2o, O); r.Direction = hy_transform_dir(w2o, D); r.TMin = tmin; r.TMax = tmax; StructuredBuffer<uint2> bb = ResourceDescriptorHeap[H_BIND];
  RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q; q.TraceRayInline(motion_tlas(mesh), 0, 0xff, r);
  while (q.Proceed()) {
    const uint prim = q.CandidatePrimitiveIndex(), slot = tri_slot(prim); if (is_self(inst, prim) || !(mat_flags(bb[g_mesh.bind + slot].x) & MF_VOLUME)) continue;
    float t; bool front;
    if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) {
      float2 uv; if (!motion_candidate(mesh, prim, r.Origin, r.Direction, tmin, tmax, t, uv)) continue;
      const float3 a = motion_vert(g_vi.x); front = dot(cross(motion_vert(g_vi.y) - a, motion_vert(g_vi.z) - a), r.Direction) < 0.0f;
    } else { t = q.CandidateTriangleRayT(); front = q.CandidateTriangleFrontFace(); }
    vx_add(inst, slot, t, front);
  }
  g_mesh = keep; g_vi = vi; g_prim = pr; g_def = ka; g_def_a = kb; g_def_b = kc; g_def_t = kt;
}
#endif
// Between tmin and tmax. Returns the end of the part that is known: tmax, or less if there are more boundaries than fit (vx_more).
float vx_find(float3 O, float3 D, float tmin, float tmax, uint vis) {
  vx_n = 0; vx_more = false;
#if HY_CATCHER
  if (vx_off) return tmax;
#endif
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; StructuredBuffer<uint2> bb = ResourceDescriptorHeap[H_BIND];
  RayDesc d; d.Origin = O; d.Direction = D; d.TMin = tmin; d.TMax = tmax;
  RaytracingAccelerationStructure as = ResourceDescriptorHeap[H_TLAS];
  RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q; q.TraceRayInline(as, 0, VOLUME_MASK, d);
  while (q.Proceed()) {
#if HY_MOTION
    if (q.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE) { const uint i = q.CandidateInstanceID(); if (~ib[i].hidden & vis) { g_mesh = mb[ib[i].mesh]; vx_moving(i, ib[i].mesh, O, D, tmin, tmax); } continue; }
#endif
    if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE) continue;
    const uint inst = q.CandidateInstanceID(); const float t = q.CandidateTriangleRayT();
    if (!(~ib[inst].hidden & vis) || is_self(inst, q.CandidatePrimitiveIndex())) continue;
    g_mesh = mb[ib[inst].mesh]; const uint slot = tri_slot(q.CandidatePrimitiveIndex());
    if (!(mat_flags(bb[g_mesh.bind + slot].x) & MF_VOLUME)) continue;
    vx_add(inst, slot, t, q.CandidateTriangleFrontFace());
  }
  if (!vx_more) return tmax;
  const float end = vx_t[VX_N - 1]; while (vx_n > 0 && vx_t[vx_n - 1] == end) vx_n--;      // the rest starts there
  return end;
}
float vx_next(float t) { return asfloat(asuint(t) - 1u); }    // start of the rest: everything at t is still in front of it

/* ---- coefficients */
struct VRay { uint vis, flags, b0, transparent; };    // what Light Path nodes ask for
#define VE_EVEN 1u     // the volumes that are the same everywhere
#define VE_VARY 2u     // those that vary in space, at P
void vol_ctx(VRay r, inout ShadeCtx c) { c.vis = r.vis; c.path_flags = r.flags & 7u; c.bounce = r.b0 & 255u; c.diffuse_bounce = (r.b0 >> 8) & 255u; c.glossy_bounce = (r.b0 >> 16) & 255u; c.transmission_bounce = r.b0 >> 24; c.transparent_bounce = r.transparent; c.min_ray_pdf = HY_FLT_MAX; }
void vol_object(uint inst, InstRec I, inout ShadeCtx c) { c.inst = inst; c.mesh = I.mesh; c.o2w = m34(I.o2w); c.w2o = m34(I.w2o); vol_place(inst, c.o2w, c.w2o); c.obj_random = I.random; c.obj_color = I.color; c.particle = I.pad; }
#if HY_VARY
// A volume that varies in space. rec: its VGrid; grids and mat as they are in there: who knows them already does not have to wait for it, waiting for memory is what costs here
template<typename V> void vol_vary_one(uint inst, uint rec, uint mat, uint grids, VRay r, float3 P, inout V v) {
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<VGrid> gb = ResourceDescriptorHeap[H_VGRID]; ShadeCtx c = (ShadeCtx)0; vol_object(inst, ib[inst], c); vol_ctx(r, c);
  c.P = P; const float3 gs = gb[rec].gs, Po = hy_transform_point(c.w2o, P);
#ifdef HY_GRIDS
  hy_grids = grids; hy_grid_gs = gs;
#endif
  hy_volume_vary(mat, c, Po, Po * gs - gb[rec].gl, v);
}
#endif
template<typename V> void vol_eval_one(uint e, VRay r, float3 P, uint which, inout V v) {
  StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; ShadeCtx c = (ShadeCtx)0; uint mat;
  if (e == VS_WORLD) mat = F.world_volume;
  else {
    const uint inst = e >> 8;
#if HY_VARY
    const uint first = rd(H_VGINST, inst);
    if (first != VS_NONE) {
      StructuredBuffer<VGrid> gb = ResourceDescriptorHeap[H_VGRID]; const uint rec = first + (e & 255u);
      if (gb[rec].flags & VG_VARIES) { if ((which & VE_VARY) && !((r.vis & HY_VIS_SHADOW) && !(~ib[inst].hidden & HY_VIS_SHADOW))) vol_vary_one(inst, rec, gb[rec].mat, gb[rec].grids, r, P, v); return; }
    }
#endif
    if (!(which & VE_EVEN)) return;
    const InstRec I = ib[inst]; if ((r.vis & HY_VIS_SHADOW) && !(~I.hidden & HY_VIS_SHADOW)) return;
    StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; StructuredBuffer<uint2> bb = ResourceDescriptorHeap[H_BIND]; mat = bb[mb[I.mesh].bind + (e & 255u)].x; vol_object(inst, I, c);
  }
  if (which & VE_EVEN) { vol_ctx(r, c); hy_volume_even(mat, c, 0, 0, v); }
}
template<typename V> void vol_eval_add(VStack s, VRay r, float3 P, uint which, inout V v) { for (uint i = 0; i < VS_N && s.e[i] != VS_NONE; i++) vol_eval_one(s.e[i], r, P, which, v); }
template<typename V> void vol_eval(VStack s, VRay r, float3 P, uint which, out V v) { hy_volume_init(v); vol_eval_add(s, r, P, which, v); }
float vol_span(float a, float b) { return clamp(b - a, 0.0f, 1e25f); }    // finite: 0 * infinity must stay 0
// (1 - exp(-s d)) / s, exact for small s d too
float3 vol_length(float3 s, float d) {
  const float3 y = s * d; return select(abs(y) < 0.05f, d * (1.0f - y * (0.5f - y * (1.0f / 6.0f - y * (1.0f / 24.0f)))), (1.0f - exp(-y)) / s);
}
#if HY_VARY
/* ---- volumes that vary in space. A coarse grid per object holds the mean extinction of each cell and a bound of the difference to it (vgrid.hlsl).
 * Along a ray the mean is integrated exactly; random events in proportion to the bound correct for the difference (residual ratio tracking), so the
 * picture does not depend on how good the grid is, only its noise does. (Where the bound is too low the correction would be negative; it stops at 0. With the
 * floor that vgrid.hlsl gives the bound that is a few events in a whole picture.) */
static uint vt_state;       // random numbers for the events
void vt_seed(uint a, uint b, uint c) { vt_state = hash_hp(a ^ hash_hp(b ^ hash_hp(c))); }
float vt_rand() { vt_state = vt_state * 747796405u + 2891336453u; uint w = ((vt_state >> ((vt_state >> 28) + 4u)) ^ vt_state) * 277803737u; return u2f((w >> 22) ^ w); }
float vt_step() { return -log(max(1.0f - vt_rand(), 1e-10f)); }

// The grids of a piece of the ray and the ray in their cells; the first one by itself, more are rare
struct VRayGrid { float3 o; uint first; float3 d; uint dims; uint inst, rec, mat, grids; };
static uint vg_n, vg_flags; static VRayGrid vg_0, vg_more[VS_N - 1];
static struct { float3 sigma_t, sigma_s, emission; } vg_even;      // the sum of the other volumes there
static uint vo_last = VS_NONE;     // all calls of a shader are for the same ray: the volume opened last, if it was alone
void vol_open(VStack s, VRay r, float3 O, float3 D) {
  const bool alone = s.e[1] == VS_NONE; if (alone && s.e[0] == vo_last) return;
  vo_last = alone ? s.e[0] : VS_NONE;
  vg_n = 0; vg_flags = 0; HyCoef v; hy_volume_init(v); StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; StructuredBuffer<VGrid> gb = ResourceDescriptorHeap[H_VGRID];
  for (uint i = 0; i < VS_N && s.e[i] != VS_NONE; i++) {
    const uint e = s.e[i], inst = e >> 8, first = e == VS_WORLD ? VS_NONE : rd(H_VGINST, inst), rec = first + (e & 255u);
    [branch] if (first == VS_NONE || !(gb[rec].flags & VG_VARIES)) { vol_eval_one(e, r, O, VE_EVEN, v); continue; }
    if ((r.vis & HY_VIS_SHADOW) && !(~ib[inst].hidden & HY_VIS_SHADOW)) continue;
    const VGrid g = gb[rec]; float3x4 M = m34(ib[inst].w2o), M2 = m34(ib[inst].o2w); vol_place(inst, M2, M); VRayGrid q; q.inst = inst; q.rec = rec; q.mat = g.mat; q.grids = g.grids;
    q.o = (hy_transform_point(M, O) - g.lo) * g.inv; q.d = hy_transform_dir(M, D) * g.inv; q.dims = g.dims; q.first = g.first; if (vg_n == 0) vg_0 = q; else vg_more[vg_n - 1] = q; vg_flags |= g.flags; vg_n++;
  }
  vg_even.sigma_t = v.sigma_t; vg_even.sigma_s = v.sigma_s; vg_even.emission = v.emission;
}
// Coefficients at P of the volumes that vary, after vol_open()
HyCoef vol_vary(VRay r, float3 P) {
  HyCoef v; hy_volume_init(v);
  for (uint i = 0; i < vg_n; i++) { uint4 a = uint4(vg_0.inst, vg_0.rec, vg_0.mat, vg_0.grids); [branch] if (i > 0) a = uint4(vg_more[i - 1].inst, vg_more[i - 1].rec, vg_more[i - 1].mat, vg_more[i - 1].grids); vol_vary_one(a.x, a.y, a.z, a.w, r, P, v); }
  return v;
}
struct VCell { float3 c; float b; float t1; };      // mean, bound and end of the cells at t
void vol_cell_in(VRayGrid g, float t, inout VCell r) {
  const float3 o = g.o, d = g.d, p = o + d * t; const int3 n = int3(g.dims & 255u, (g.dims >> 8) & 255u, (g.dims >> 16) & 255u); const float3 q = float3(n);
  const bool3 still = abs(d) < 1e-20f; const float3 id = 1.0f / select(still, 1.0f, d);
  if (any(p < -0.01f) || any(p > q + 0.01f)) {      // outside of the box: until the ray gets there
    const float3 a = -o * id, b = (q - o) * id, lo = select(still, -HY_FLT_MAX, min(a, b)), hi = select(still, HY_FLT_MAX, max(a, b)); const float t0 = max3(lo), t2 = min(hi.x, min(hi.y, hi.z));
    if (t0 > t && t0 < t2) r.t1 = min(r.t1, t0);
    return;
  }
  // rounding can leave the ray on the near side of a boundary that it has crossed
  const int3 go = select(d > 0.0f, 1, 0); int3 k = clamp(int3(floor(p)), 0, n - 1); float3 e = select(still, HY_FLT_MAX, (float3(k + go) - o) * id);
  const bool3 behind = e <= t; const int3 k2 = k + 2 * go - 1; const bool3 in_ = and(k2 >= 0, k2 < n);
  e = select(behind, select(in_, (float3(k2 + go) - o) * id, HY_FLT_MAX), e); k = select(and(behind, in_), k2, k);
  StructuredBuffer<float4> gc = ResourceDescriptorHeap[H_VGCELL]; const float4 x = gc[g.first + uint(k.x + n.x * (k.y + n.y * k.z))]; r.c += x.xyz; r.b += x.w; r.t1 = min(r.t1, min(e.x, min(e.y, e.z)));
}
VCell vol_cell(float t, float tend) {
  VCell r; r.c = 0; r.b = 0; r.t1 = tend;
  if (vg_n > 0) vol_cell_in(vg_0, t, r);
  [branch] if (vg_n > 1) for (uint i = 1; i < vg_n; i++) vol_cell_in(vg_more[i - 1], t, r);
  r.t1 = min(max(r.t1, t + max(abs(t) * 2e-7f, 1e-20f)), tend); return r;
}
static float vt_tau, vt_mean;     // of the grids (not random): optical depth so far, extinction at the last point
// Transmittance of a piece after vol_open()
float3 vol_track(VStack s, VRay r, float3 O, float3 D, float t0, float t1) {
  const float d = vol_span(t0, t1); float3 T = exp(-vg_even.sigma_t * d); const float even = avg3(vg_even.sigma_t); vt_tau += even * d; vt_mean = even;
  if (!vg_n) return T;
  float t = t0, left = vt_step();
  for (uint k = 0; k < 8192u && t < t1; k++) {
    const VCell c = vol_cell(t, t1); const float3 T0 = T; vt_tau += avg3(c.c) * (c.t1 - t); vt_mean = even + avg3(c.c);
    T *= exp(-c.c * (c.t1 - t));
    for (uint j = 0; j < 4096u && left < c.b * (c.t1 - t); j++) {
      t += left / c.b; left = vt_step(); const HyCoef v = vol_vary(r, O + D * t); T *= max(1.0f - (v.sigma_t - c.c) / c.b, 0.0f);
    }
    left -= max(c.b * (c.t1 - t), 0.0f); if (left < 0.0f) left = vt_step(); t = c.t1;      // below 0 only when the loop above ran out of steps
    const float m = max3(abs(T)); if (m < 1e-3f) { if (!(m > 0.0f) || vt_rand() < 0.5f) return 0.0f; T *= 2.0f; }
  }
  return T;
}
#endif
// Transmittance from tmin to tmax; the stack is moved along
float3 vol_transmittance(float3 O, float3 D, float tmin, float tmax, VRay r, inout VStack s) {
  float3 T = 1.0f; float t0 = tmin;
  for (uint k = 0; k < 4096u; k++) {
    const float end = vx_find(O, D, t0, tmax, r.vis); const bool more = vx_more;
    for (uint i = 0; i <= vx_n; i++) {
      const float t1 = i < vx_n ? vx_t[i] : end;
#if HY_VARY
      if (t1 > t0 && s.e[0] != VS_NONE) { vol_open(s, r, O, D); T *= vol_track(s, r, O, D, t0, t1); }
#else
      if (t1 > t0 && s.e[0] != VS_NONE) { HyCoef v; vol_eval(s, r, O, VE_EVEN, v); T *= exp(-v.sigma_t * vol_span(t0, t1)); }
#endif
      if (i < vx_n) vs_cross(s, vx_e[i]);
      t0 = max(t0, t1);
    }
    if (!more || !(max3(abs(T)) > 0.0f)) break;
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
