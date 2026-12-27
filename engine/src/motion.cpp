// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Objects that move or deform while the shutter is open: data and acceleration structures for shaders/motion.hlsli.
#include "render.h"
#include <array>
#include <mutex>
// As transform_motion_decompose() of Cycles: rotation (polar decomposition), translation, scale matrix. 16 floats per step.
static void decompose(const float *m, float *o, const float *before) {
  double M[3][3], R[3][3]; for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) R[r][c] = M[r][c] = m[r * 4 + c];
  auto inv = [](const double (&a)[3][3], double (&b)[3][3]) { for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { int i = (c + 1) % 3, j = (c + 2) % 3, k = (r + 1) % 3, l = (r + 2) % 3; b[r][c] = a[i][k] * a[j][l] - a[i][l] * a[j][k]; } double d = a[0][0] * b[0][0] + a[0][1] * b[1][0] + a[0][2] * b[2][0]; if (d == 0) return false; for (auto &x : b) for (auto &y : x) y /= d; return true; };
  bool ok = true; for (int it = 0; it < 100 && ok; it++) { double I[3][3], e = 0; ok = inv(R, I); if (!ok) break; double N[3][3]; for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { N[r][c] = .5 * (R[r][c] + I[c][r]); e = std::max(e, fabs(N[r][c] - R[r][c])); } memcpy(R, N, sizeof R); if (e < 1e-12) break; }
  if (!ok) for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) R[r][c] = r == c;
  double D = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]); if (D < 0) for (auto &x : R) for (auto &y : x) y = -y;
  double q[4], t = R[0][0] + R[1][1] + R[2][2];   // x y z w
  if (t > 0) { double s = sqrt(1 + t); q[3] = .5 * s; s = .5 / s; q[0] = (R[2][1] - R[1][2]) * s; q[1] = (R[0][2] - R[2][0]) * s; q[2] = (R[1][0] - R[0][1]) * s; }
  else { int i = 0; if (R[1][1] > R[i][i]) i = 1; if (R[2][2] > R[i][i]) i = 2; int j = (i + 1) % 3, k = (j + 1) % 3; double s = sqrt(std::max(0., R[i][i] - (R[j][j] + R[k][k]) + 1)); q[i] = .5 * s; if (s != 0) s = .5 / s; q[3] = (R[k][j] - R[j][k]) * s; q[j] = (R[j][i] + R[i][j]) * s; q[k] = (R[k][i] + R[i][k]) * s; }
  for (int k = 0; k < 4; k++) o[k] = (float)q[k]; if (before) { float d = 0; for (int k = 0; k < 4; k++) d += o[k] * before[k]; if (d < 0) for (int k = 0; k < 4; k++) o[k] = -o[k]; }
  double S[3][3]; for (int r = 0; r < 3; r++) for (int c = 0; c < 3; c++) { S[r][c] = 0; for (int k = 0; k < 3; k++) S[r][c] += R[k][r] * M[k][c]; }
  for (int k = 0; k < 3; k++) o[4 + k] = m[k * 4 + 3]; o[7] = (float)S[0][0]; o[8] = (float)S[0][1]; o[9] = (float)S[0][2]; o[10] = (float)S[1][0]; o[11] = (float)S[1][1]; o[12] = (float)S[1][2]; o[13] = (float)S[2][0]; o[14] = (float)S[2][1]; o[15] = (float)S[2][2];
}
static void compose(const float *a, const float *b, float t, float (&m)[3][4]) {
  float d[16], l = 0; for (int k = 0; k < 16; k++) d[k] = a[k] * (1 - t) + b[k] * t; for (int k = 0; k < 4; k++) l += d[k] * d[k]; l = l > 0 ? 1 / sqrtf(l) : 0; float x = d[0] * l, y = d[1] * l, z = d[2] * l, w = d[3] * l;
  float R[3][3] = {{1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)}, {2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)}, {2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)}};
  float S[3][3] = {{d[7], d[8], d[9]}, {d[10], d[11], d[12]}, {d[13], d[14], d[15]}}; for (int r = 0; r < 3; r++) { for (int c = 0; c < 3; c++) m[r][c] = R[r][0] * S[0][c] + R[r][1] * S[1][c] + R[r][2] * S[2][c]; m[r][3] = d[4 + r]; }
}
static void grow_points(float *b, const float *p, u32 nv) { for (u32 i = 0; i < nv; i++) for (int k = 0; k < 3; k++) { b[k] = std::min(b[k], p[3 * i + k]); b[3 + k] = std::max(b[3 + k], p[3 * i + k]); } }
static void empty_box(float *b) { for (int k = 0; k < 3; k++) b[k] = FLT_MAX, b[3 + k] = -FLT_MAX; }
void Mesh::set_bounds(const float *p) { empty_box(bounds); grow_points(bounds, p, nv); }
static u64 a16(u64 x) { return (x + 15) & ~15ull; }

// Buffers whose size does not change: one box for everything that moves, a structure of boxes for every mesh that can deform
void Scene::build_motion() {
  const auto AS = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE; float unit[6] = {0, 0, 0, 1, 1, 1}; Buffer ub = G.buffer(32, L"unit box", false); G.put(ub, 0, unit, 24); G.put_flush();
  auto info = [&](D3D12_RAYTRACING_GEOMETRY_DESC &g, u32 n, D3D12_GPU_VIRTUAL_ADDRESS at, D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS &in) { motion_inputs(g, in, n, at); D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pi{}; G.dev->GetRaytracingAccelerationStructurePrebuildInfo(&in, &pi); return pi; };
  D3D12_RAYTRACING_GEOMETRY_DESC g; D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in; auto pi = info(g, 1, ub.va(), in); box_blas = G.buffer(pi.ResultDataMaxSizeInBytes, L"box BLAS", true, AS); Buffer sc = G.buffer(pi.ScratchDataSizeInBytes, L"box scratch");
  auto &L = G.begin(); D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC b{}; b.Inputs = in; b.DestAccelerationStructureData = box_blas.va(); b.ScratchAccelerationStructureData = sc.va(); L.c->BuildRaytracingAccelerationStructure(&b, 0, nullptr); G.uav_barrier(L.c.Get()); G.wait(G.submit(L));
  for (auto &m : meshes) if (m.dynamic && m.nt && !m.kind) { m.boxes = G.buffer(u64(m.nt) * 24, L"triangle boxes", false); auto p = info(g, m.nt, m.boxes.va(), in); m.box_blas = G.buffer(p.ResultDataMaxSizeInBytes, L"BLAS of boxes", true, AS); m.scratch = std::max<u64>(m.scratch, p.ScratchDataSizeInBytes); mem_blas += p.ResultDataMaxSizeInBytes; }
}
void motion_inputs(D3D12_RAYTRACING_GEOMETRY_DESC &g, D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS &in, u32 n, D3D12_GPU_VIRTUAL_ADDRESS at) {
  g = {}; g.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS; g.Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION; g.AABBs.AABBCount = n; g.AABBs.AABBs = {at, 24};
  in = {}; in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL; in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE; in.NumDescs = 1; in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; in.pGeometryDescs = &g;
}
u64 Renderer::motion_size(const FrameData &d) {
  u64 z = a16(4 + S.meshes.size() * 4) + a16(u64(d.ninst) * 4); for (auto &q : d.movers) z += 16 + q.steps * 64ull; for (auto &y : d.dyn) if (!y.steps.empty()) z += 32 + y.steps.size() * (u64(S.meshes[y.mesh].nv) * S.meshes[y.mesh].stride() + (S.meshes[y.mesh].kind ? 0 : S.meshes[y.mesh].nt * 12ull)); return z;
}
// Fills the motion buffer of a frame. box: six floats per instance, the way of an instance that moves (min > max: does not move).
void Renderer::motion_data(const FrameData &d, u8 *o, std::vector<float> &box) {
  u32 n = d.ninst, nm = (u32)S.meshes.size(); u64 inst = a16(4 + u64(nm) * 4), at = inst + a16(u64(n) * 4); u32 *H = (u32 *)o, *I = (u32 *)(o + inst); H[0] = (u32)inst; memset(H + 1, 255, nm * 4ull); memset(I, 255, n * 4ull); box.resize(u64(n) * 6);
  std::vector<std::array<float, 6>> B(nm); for (u32 i = 0; i < nm; i++) memcpy(&B[i], S.meshes[i].bounds, 24);
  for (auto &y : d.dyn) {
    Mesh &m = S.meshes[y.mesh]; float *b = B[y.mesh].data(); empty_box(b); if (m.kind) memcpy(b, m.bounds, 24); else if (y.steps.empty()) grow_points(b, (const float *)y.pos, m.nv); if (y.steps.empty()) continue;      // the bounds of hair: upload() has just made its boxes
    H[1 + y.mesh] = (u32)at; const u32 pb = m.nv * m.stride(), nb = m.kind ? 0 : m.nt * 12; u32 h[4] = {(u32)y.steps.size(), pb, nb, 0}; memcpy(o + at, h, 16); at += 16;
    for (auto &q : y.steps) { memcpy(o + at, q.first, pb); at += pb; if (nb) memcpy(o + at, q.second, nb); at += nb; if (!m.kind) grow_points(b, (const float *)q.first, m.nv); } at = a16(at);
  }
  for (auto &q : d.movers) { I[q.inst] = (u32)at; u32 h[4] = {q.steps, 0, 0, 0}; memcpy(o + at, h, 16); float *p = (float *)(o + at + 16), *last = nullptr; for (u32 k = 0; k < q.steps; k++, p += 16) { float t[16]; decompose(q.tfm + 12 * k, t, last); memcpy(p, t, 64); last = p; } at += 16 + q.steps * 64ull; }
  if (at > 0xfffffff0ull) fail("frame %d: more motion data than a shader can address", d.frame);
  parallel(n, 256, [&](i64 a, i64 e) { for (i64 i = a; i < e; i++) {
    float *b = &box[6 * i]; empty_box(b); u32 me; memcpy(&me, d.bin->p + i * 136, 4); bool def = H[1 + me] != 0xffffffffu; if (!def && I[i] == 0xffffffffu) continue; const float *m = B[me].data(); float chord = 0;
    auto add = [&](const float (&M)[3][4], float (&c)[8][3], bool first) { for (int v = 0; v < 8; v++) for (int k = 0; k < 3; k++) { float x = M[k][0] * m[v & 1 ? 3 : 0] + M[k][1] * m[v & 2 ? 4 : 1] + M[k][2] * m[v & 4 ? 5 : 2] + M[k][3]; if (!first) chord = std::max(chord, fabsf(x - c[v][k])); c[v][k] = x; b[k] = std::min(b[k], x); b[3 + k] = std::max(b[3 + k], x); } }; float c[8][3], M[3][4];
    if (I[i] == 0xffffffffu) { memcpy(M, d.bin->p + i * 136 + 28, 48); add(M, c, true); } else { u32 st; memcpy(&st, o + I[i], 4); const float *p = (const float *)(o + I[i] + 16); int s = 0; for (u32 k = 0; k + 1 < st; k++) for (int z = 0; z <= 16; z++) { compose(p + 16 * k, p + 16 * (k + 1), z / 16.f, M); add(M, c, s++ == 0); } }
    for (int k = 0; k < 3; k++) { float pad = .1f * chord + 1e-4f * (b[3 + k] - b[k]) + 2e-6f * std::max(fabsf(b[k]), fabsf(b[3 + k])) + 1e-6f; b[k] -= pad; b[3 + k] += pad; }   // between two of the 17 positions a corner leaves the box by less than that
  } });
}
void Renderer::motion_boxes(const FrameData::Dyn &y, float *o) {   // box around the way of every triangle; the vertices move on straight lines between the steps
  Mesh &m = S.meshes[y.mesh]; const u32 *ix = S.index_of(y.mesh);
  parallel(m.nt, 8192, [&](i64 a, i64 e) { for (i64 t = a; t < e; t++) { float *b = o + 6 * t; empty_box(b); for (auto &q : y.steps) for (int k = 0; k < 3; k++) grow_points(b, (const float *)q.first + 3ull * ix[3 * t + k], 1); for (int k = 0; k < 3; k++) { float pad = 1e-4f * (b[3 + k] - b[k]) + 1e-6f * std::max(fabsf(b[k]), fabsf(b[3 + k])) + 1e-9f; b[k] -= pad; b[3 + k] += pad; } } });
}

// ---- curves and points: boxes around the pieces of the segments, see shaders/curves.hlsli ----
// keys: positions and radii at one or more times, they move on straight lines in between
void Scene::hair_boxes(u32 mi, const std::vector<const float *> &keys, float *o, float *bounds) {
  Mesh &m = meshes[mi]; const u32 *ix = index_of(mi); const u32 parts = 1u << m.split; std::mutex mx; empty_box(bounds);
  parallel(m.nt, 4096, [&](i64 a, i64 e) {
    float all[6]; empty_box(all);
    for (i64 t = a; t < e; t++) {
      const u32 k0 = ix[3 * t], fl = ix[3 * t + 2]; float *b = o + 6 * (t << m.split); for (u32 p = 0; p < parts; p++) empty_box(b + 6 * p);
      auto add = [](float *q, const float *P, float r) { for (int k = 0; k < 3; k++) q[k] = std::min(q[k], P[k] - r), q[3 + k] = std::max(q[3 + k], P[k] + r); };
      for (const float *K : keys) {
        const float *P[4]; P[1] = K + 4ull * k0; if (m.kind == HY_KIND_POINT) { add(b, P[1], P[1][3]); continue; }
        P[2] = P[1] + 4; P[0] = fl & 1 ? P[1] : P[1] - 4; P[3] = fl & 2 ? P[2] : P[2] + 4;
        if (m.kind == HY_KIND_LINEAR) { add(b, P[1], P[1][3]); add(b, P[2], P[2][3]); continue; }
        auto at = [&](float u, float *v, float *d) { float s = 1 - u, n[4] = {-u * s * s, 2 + u * u * (3 * u - 5), 2 + s * s * (3 * s - 5), -s * u * u}, g[4] = {-s * s + 2 * s * u, 2 * u * (3 * u - 5) + 3 * u * u, 2 * s * (3 * u + 2) - 3 * s * s, -2 * s * u + u * u}; for (int k = 0; k < 4; k++) { v[k] = d[k] = 0; for (int i = 0; i < 4; i++) v[k] += .5f * n[i] * P[i][k], d[k] += .5f * g[i] * P[i][k]; } };
        for (u32 p = 0; p < parts; p++) {
          const u32 n = m.kind == HY_KIND_RIBBON ? std::max(m.quads >> m.split, 1u) : 1; const float h = 1.f / float(parts * n); float v[4], d[4], w[4], g[4];
          for (u32 i = 0; i < n; i++) {
            at((p * n + i) * h, v, d); at((p * n + i + 1) * h, w, g); add(b + 6 * p, v, fabsf(v[3])); add(b + 6 * p, w, fabsf(w[3])); if (m.kind == HY_KIND_RIBBON) continue;      // straight between two points
            float r = std::max({v[3], v[3] + d[3] * h / 3, w[3] - g[3] * h / 3, w[3], 0.f}); for (int k = 0; k < 4; k++) v[k] += d[k] * h / 3, w[k] -= g[k] * h / 3; add(b + 6 * p, v, r); add(b + 6 * p, w, r);
          }
        }
      }
      for (u32 p = 0; p < parts; p++) { float *q = b + 6 * p; for (int k = 0; k < 3; k++) { float pad = 1e-4f * (q[3 + k] - q[k]) + 2e-6f * std::max(fabsf(q[k]), fabsf(q[3 + k])) + 1e-9f; q[k] -= pad; q[3 + k] += pad; all[k] = std::min(all[k], q[k]); all[3 + k] = std::max(all[3 + k], q[3 + k]); } }
    }
    std::lock_guard<std::mutex> l(mx); for (int k = 0; k < 3; k++) bounds[k] = std::min(bounds[k], all[k]), bounds[3 + k] = std::max(bounds[3 + k], all[3 + k]);
  });
}
void Scene::build_hair() {
  auto &jm = j["meshes"]; for (u32 i = 0; i < meshes.size(); i++) { Mesh &m = meshes[i]; if (!m.kind || !m.nt) continue; auto &d = jm[i]["streams"]["pos"]; const float *p = (const float *)file(d["file"].str(), d["offset"].u64_(), u64(m.nv) * 16); std::vector<float> b(m.nbox() * 6); hair_boxes(i, {p}, b.data(), m.bounds); m.boxes = G.buffer(b.size() * 4, L"boxes of curves", false); G.put(m.boxes, 0, b.data(), b.size() * 4); G.put_flush(); }
}
