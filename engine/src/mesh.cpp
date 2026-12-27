// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// What Cycles does to a mesh after its vertices were displaced: normals and tangents. The tangent code is that of the exporter.
#pragma warning(disable: 4505)
#define API static
#include "../../export/hyexp.cpp"
#include "mesh.h"
static f3 unoct(const i16 *o) { float x = std::max(o[0] / 32767.f, -1.f), y = std::max(o[1] / 32767.f, -1.f), z = 1 - std::fabs(x) - std::fabs(y); if (z < 0) { float a = (1 - std::fabs(y)) * (x >= 0 ? 1.f : -1.f), b = (1 - std::fabs(x)) * (y >= 0 ? 1.f : -1.f); x = a; y = b; } return norm_or({x, y, z}, {0, 0, 1}); }
static bool flat(const i16 *n, i64 t) { return n[6 * t + 2] == -32768 && n[6 * t + 3] == -32768; }
static f3 face(const f3 *p, const u32 *v) { return norm_or(cross(p[v[1]] - p[v[0]], p[v[2]] - p[v[0]]), {0, 0, 0}); }
// Sum of the plain face normals at every vertex, only triangles of materials that move vertices without bump
static std::vector<f3> vertex_normals(const f3 *p, const MeshMove &m) {
  std::vector<f3> n(m.nv, f3{0, 0, 0}); for (u32 t = 0; t < m.nt; t++) if (m.renew[t]) { f3 f = face(p, &m.idx[3 * t]); for (int k = 0; k < 3; k++) { f3 &q = n[m.idx[3 * t + k]]; q = q + f; } }
  par(m.nv, 65536, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) n[i] = norm_or(n[i], {0, 0, 0}); }); return n;
}
void mesh_move(const MeshMove &m, const float *pos, const i16 *nrm, const float *offset, std::vector<float> &out_pos, std::vector<i16> &out_nrm) {
  const f3 *P = (const f3 *)pos, *D = (const f3 *)offset; out_pos.resize(u64(m.nv) * 3); out_nrm.assign(nrm, nrm + u64(m.nt) * 6); f3 *Q = (f3 *)out_pos.data(); par(m.nv, 65536, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) Q[i] = P[i] + D[i]; });
  std::vector<f3> n1 = vertex_normals(Q, m), n0; if (m.corner) n0 = vertex_normals(P, m);
  par(m.nt, 16384, [&](i64 a, i64 b) { for (i64 t = a; t < b; t++) { i16 *o = &out_nrm[6 * t]; const u32 *v = &m.idx[3 * t];
    if (flat(nrm, t)) { i16 q[2]; oct(norm_or(cross(Q[v[1]] - Q[v[0]], Q[v[2]] - Q[v[0]]), {0, 0, 1}), q); memcpy(o, q, 4); memcpy(o + 4, q, 4); continue; }
    for (int k = 0; k < 3; k++) { f3 n = n1[v[k]]; if (dot(n, n) == 0) continue; if (m.corner) { f3 c = unoct(nrm + 6 * t + 2 * k); n = norm_or(c + (n - n0[v[k]]), c); } oct(n, o + 2 * k); } } });
}
void mesh_original_normals(const i16 *nrm, u32 nt, std::vector<i16> &out) {
  out.resize(u64(nt) * 12); par(nt, 32768, [&](i64 a, i64 b) { for (i64 t = a; t < b; t++) { bool f = flat(nrm, t); for (int k = 0; k < 3; k++) { i16 *o = &out[12 * t + 4 * k]; memcpy(o, nrm + 6 * t + (f ? 0 : 2 * k), 4); o[2] = f ? 0 : 32767; o[3] = 0; } } });
}
void mesh_tangents(const MeshMove &m, const float *pos, const i16 *nrm, const float *uv, std::vector<i16> &out) {
  i64 nt = m.nt; std::vector<f3> cn(nt * 3); std::vector<i3> tri(nt); std::vector<int> tf(nt); std::vector<u8> sharp(nt);
  par(nt, 32768, [&](i64 a, i64 b) { for (i64 t = a; t < b; t++) { tf[t] = int(t); sharp[t] = flat(nrm, t); for (int k = 0; k < 3; k++) { tri[t].a[k] = int(3 * t + k); cn[3 * t + k] = unoct(nrm + 6 * t + (sharp[t] ? 0 : 2 * k)); } } });
  NormalSrc s{(const f3 *)pos, (const int *)m.idx.data(), tri.data(), tf.data(), sharp.data(), cn.data(), nullptr, 0}; out.resize(nt * 12); Tan *T = hy_tan_new(&s, nt, uv); hy_tan_eval(T, &s, out.data()); hy_tan_free(T);
}
