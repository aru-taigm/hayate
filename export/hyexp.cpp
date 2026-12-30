// SPDX-FileCopyrightText: 2011 Morten S. Mikkelsen (tangents)
// SPDX-FileCopyrightText: 2011-2026 Blender Foundation (hashes, islands, pointiness)
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0 AND Zlib
// Native helpers for hayate_export.py: reads Blender mesh arrays in place, writes package streams.
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstring>
#include <execution>
#include <numeric>
#include <vector>
#ifndef API      // engine/src/mesh.cpp includes this file for the tangents
#define API extern "C" __declspec(dllexport)
#endif
typedef int64_t i64; typedef uint64_t u64; typedef uint32_t u32; typedef uint16_t u16; typedef int16_t i16; typedef uint8_t u8;

struct f3 { float x, y, z; };
struct i3 { int a[3]; };
static inline f3 operator-(f3 a, f3 b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
static inline f3 operator+(f3 a, f3 b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
static inline f3 operator*(float s, f3 a) { return {s*a.x, s*a.y, s*a.z}; }
static inline float dot(f3 a, f3 b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
static inline f3 cross(f3 a, f3 b) { return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x}; }
static inline float len(f3 a) { return std::sqrt(dot(a, a)); }
static inline bool nz(float x) { return std::fabs(x) > FLT_MIN; }
static inline f3 norm_or(f3 a, f3 d) { float l = len(a); return l > 0 && std::isfinite(l) ? (1.f/l)*a : d; }

template<class F> static void par(i64 n, i64 grain, F f) {
  i64 k = (n+grain-1)/grain;
  if (k <= 1) { if (n > 0) f(i64(0), n); return; }
  std::vector<i64> id(k); std::iota(id.begin(), id.end(), i64(0));
  std::for_each(std::execution::par, id.begin(), id.end(), [&](i64 c) { f(c*grain, std::min(n, (c+1)*grain)); });
}

API void hy_copy(void *d, const void *s, i64 n) { par(n, 4 << 20, [&](i64 a, i64 b) { memcpy((u8*)d+a, (const u8*)s+a, b-a); }); }

// ---- hashing: detects any change of a source array between frames ----
static inline u64 rot(u64 x, int r) { return (x << r) | (x >> (64-r)); }
static u64 hash_block(const u8 *p, i64 n, u64 seed) {
  const u64 P1 = 0x9E3779B185EBCA87ull, P2 = 0xC2B2AE3D27D4EB4Full;
  u64 h[4] = {seed+P1+P2, seed+P2, seed, seed-P1}; i64 i = 0;
  for (; i+32 <= n; i += 32) { u64 w[4]; memcpy(w, p+i, 32); for (int k = 0; k < 4; k++) h[k] = rot(h[k]+w[k]*P2, 31)*P1; }
  u64 r = rot(h[0], 1)+rot(h[1], 7)+rot(h[2], 12)+rot(h[3], 18);
  for (; i < n; i++) r = rot(r^(p[i]*P1), 11)*P2;
  r ^= u64(n); r ^= r >> 33; r *= P2; r ^= r >> 29; return r*P1;
}
API u64 hy_hash(const void *p, i64 n) {
  const i64 B = 1 << 20; i64 k = (n+B-1)/B; std::vector<u64> h(std::max<i64>(k, 1), 0);
  par(n, B, [&](i64 a, i64 b) { h[a/B] = hash_block((const u8*)p+a, b-a, 0); });
  return hash_block((const u8*)h.data(), i64(h.size()*8), u64(n));
}
// many small arrays in one call
API void hy_hash_many(const void *const *p, const i64 *n, i64 count, u64 *out) {
  std::vector<i64> big, small; for (i64 i = 0; i < count; i++) (n[i] > (4 << 20) ? big : small).push_back(i);
  par((i64)small.size(), 4, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) { i64 q = small[i]; const i64 B = 1 << 20; std::vector<u64> h; for (i64 o = 0; o < n[q]; o += B) h.push_back(hash_block((const u8*)p[q]+o, std::min(B, n[q]-o), 0)); if (h.empty()) h.push_back(0); out[q] = hash_block((const u8*)h.data(), i64(h.size()*8), u64(n[q])); } });
  for (i64 q : big) out[q] = hy_hash(p[q], n[q]);
}

// ---- Cycles "Random Per Island": union-find by rank over mesh edges in edge order, value = hash_uint_to_float(root) ----
static u32 hash_final(u32 a, u32 b, u32 c) {
  auto R = [](u32 x, int k) { return (x << k) | (x >> (32-k)); };
  c ^= b; c -= R(b, 14); a ^= c; a -= R(c, 11); b ^= a; b -= R(a, 25); c ^= b; c -= R(b, 16); a ^= c; a -= R(c, 4); b ^= a; b -= R(a, 14); c ^= b; c -= R(b, 24); return c;
}
static u32 hash_uint(u32 x) { u32 i = 0xdeadbeefu+(1u << 2)+13u; return hash_final(i+x, i, i); }
API u32 hy_hash_uint2(u32 x, u32 y) { u32 i = 0xdeadbeefu+(2u << 2)+13u; return hash_final(i+x, i+y, i); }
API void hy_islands(const int *edges, i64 ne, i64 nv, const int *cv, const i3 *tris, i64 nt, float *out) {
  std::vector<u32> par_(nv), rank(nv, 0); std::iota(par_.begin(), par_.end(), 0u);
  auto find = [&](u32 x) { u32 r = x; while (par_[r] != r) r = par_[r]; while (par_[x] != r) { u32 p = par_[x]; par_[x] = r; x = p; } return r; };
  for (i64 i = 0; i < ne; i++) { u32 x = find(edges[2*i]), y = find(edges[2*i+1]); if (x == y) continue; if (rank[x] < rank[y]) std::swap(x, y); par_[y] = x; if (rank[x] == rank[y]) rank[x]++; }
  for (i64 i = 0; i < nt; i++) out[i] = float(hash_uint(find(cv[tris[i].a[0]])))*(1.0f/float(0xFFFFFFFFu));
}

// ---- Geometry > Pointiness: attr_create_pointiness() of Cycles' blender/mesh.cpp. The angle between the vertex normal and the mean direction of the edges, then the mean with the neighbours ----
API void hy_pointiness(const f3 *p, const f3 *vn, i64 nv, const int *edges, i64 ne, float *out) {
  // Vertices in the same place count as one. The order of the sort is no strict one for different places with the same sum; std::sort then decides which vertex stands for the others, as in Cycles.
  std::vector<float> sum(nv); for (i64 i = 0; i < nv; i++) sum[i] = p[i].x+p[i].y+p[i].z;
  std::vector<int> at(nv), org(nv); std::iota(at.begin(), at.end(), 0);
  std::sort(at.begin(), at.end(), [&](int a, int b) { if (p[a].x == p[b].x && p[a].y == p[b].y && p[a].z == p[b].z) return a > b; return sum[a] < sum[b]; });
  par(nv, 4096, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) {
    int v = at[i]; org[v] = v;
    for (i64 j = i+1; j < nv; j++) { int w = at[j]; if (sum[w]-sum[v] > 3*FLT_EPSILON) break; f3 d = p[w]-p[v]; if (dot(d, d) < FLT_EPSILON) { org[v] = w; break; } } } });
  for (i64 i = nv; i-- > 0;) org[at[i]] = org[org[at[i]]];                  // the next one always stands later in the order
  std::vector<f3> n(nv, f3{0, 0, 0}), dir(nv, f3{0, 0, 0}); std::vector<int> cnt(nv, 0); std::vector<float> raw(nv, 0.f);
  for (i64 i = 0; i < nv; i++) n[org[i]] = n[org[i]]+vn[i];
  // every pair of places once, the first edge decides the direction
  std::vector<std::pair<int, int>> E; E.reserve(ne); u64 cap = 16; while (cap < u64(ne)*2) cap <<= 1; { std::vector<u64> tab(cap, ~0ull); for (i64 i = 0; i < ne; i++) { int a = org[edges[2*i]], b = org[edges[2*i+1]]; u64 k = u64(u32(std::min(a, b))) << 32 | u32(std::max(a, b)), h = (k*0x9E3779B185EBCA87ull >> 20) & (cap-1); while (tab[h] != ~0ull && tab[h] != k) h = (h+1) & (cap-1); if (tab[h] == k) continue; tab[h] = k; E.push_back({a, b}); } }
  for (auto [a, b] : E) { f3 d = p[b]-p[a]; float l = len(d); if (l != 0) d = (1.f/l)*d; dir[a] = dir[a]+d; dir[b] = dir[b]-d; cnt[a]++; cnt[b]++; }
  par(nv, 16384, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) if (org[i] == i && cnt[i] > 0) {
    float l = len(n[i]), c = float(cnt[i]), q = dot({n[i].x/l, n[i].y/l, n[i].z/l}, {dir[i].x/c, dir[i].y/c, dir[i].z/c}); q = q > -1.f ? q : -1.f; raw[i] = std::acos(q < 1.f ? q : 1.f)*0.318309886183790671537767526745028724f; } });      // no normal (NaN, two sides of a sheet): counts as -1
  memcpy(out, raw.data(), nv*sizeof(float)); for (auto [a, b] : E) { out[a] += raw[b]; out[b] += raw[a]; }
  for (i64 i = 0; i < nv; i++) if (org[i] == i) out[i] /= float(cnt[i]+1);
  for (i64 i = 0; i < nv; i++) if (org[i] != i) out[i] = out[org[i]];
}

// ---- topology ----
API void hy_tri_index(const int *cv, const i3 *tris, i64 nt, u32 *out) {
  par(nt, 65536, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) for (int k = 0; k < 3; k++) out[3*i+k] = u32(cv[tris[i].a[k]]); });
}
// corners of the static triangulation, from its vertex indices; returns triangles that do not fit
API i64 hy_tris_from_index(const u32 *idx, const int *cv, const int *face_start, const int *tri_face, i64 nt, i3 *out) {
  std::atomic<i64> bad = 0;
  par(nt, 32768, [&](i64 a, i64 b) { i64 c = 0; for (i64 i = a; i < b; i++) for (int k = 0; k < 3; k++) { int f = tri_face[i], r = -1; for (int j = face_start[f]; j < face_start[f+1]; j++) if (u32(cv[j]) == idx[3*i+k]) { r = j; break; } if (r < 0) { c++; r = face_start[f]; } out[i].a[k] = r; } bad += c; });
  return bad;
}
API i64 hy_tri_mat(const int *tri_face, const int *mat, i64 nt, int nslots, u16 *out) {   // Cycles clamps the slot; returns how many had to be clamped
  std::atomic<i64> bad = 0;
  par(nt, 65536, [&](i64 a, i64 b) { i64 c = 0; for (i64 i = a; i < b; i++) { int m = mat ? mat[tri_face[i]] : 0, q = std::clamp(m, 0, std::max(nslots-1, 0)); c += q != m; out[i] = u16(q); } bad += c; });
  return bad;
}
API void hy_bounds(const f3 *p, i64 n, float *out) {
  i64 G = 1 << 16; std::vector<float> t(((n+G-1)/G)*6);
  par(n, G, [&](i64 a, i64 b) { float *q = &t[(a/G)*6]; f3 lo = p[a], hi = p[a]; for (i64 i = a; i < b; i++) { lo.x = std::min(lo.x, p[i].x); lo.y = std::min(lo.y, p[i].y); lo.z = std::min(lo.z, p[i].z); hi.x = std::max(hi.x, p[i].x); hi.y = std::max(hi.y, p[i].y); hi.z = std::max(hi.z, p[i].z); } float r[6] = {lo.x, lo.y, lo.z, hi.x, hi.y, hi.z}; memcpy(q, r, 24); });
  for (int k = 0; k < 3; k++) { out[k] = FLT_MAX; out[k+3] = -FLT_MAX; }
  for (size_t i = 0; i < t.size(); i += 6) for (int k = 0; k < 3; k++) { out[k] = std::min(out[k], t[i+k]); out[k+3] = std::max(out[k+3], t[i+k+3]); }
}
// copy per-corner / per-face elements of `size` bytes (source stride) to per-triangle corners
API void hy_gather_corner(const u8 *src, i64 stride, i64 size, const i3 *tris, i64 nt, u8 *out) {
  if (size == 8 && stride == 8) { par(nt, 32768, [&](i64 a, i64 b) { const u64 *s = (const u64*)src; u64 *o = (u64*)out; for (i64 i = a; i < b; i++) for (int k = 0; k < 3; k++) o[3*i+k] = s[tris[i].a[k]]; }); return; }
  par(nt, 32768, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) for (int k = 0; k < 3; k++) memcpy(out+(3*i+k)*size, src+tris[i].a[k]*stride, size); });
}
API void hy_gather_face(const u8 *src, i64 stride, i64 size, const int *tri_face, i64 nt, u8 *out) {
  par(nt, 32768, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) for (int k = 0; k < 3; k++) memcpy(out+(3*i+k)*size, src+tri_face[i]*stride, size); });
}

// ---- normals ----
static inline void oct(f3 n, i16 *o) {
  float s = std::fabs(n.x)+std::fabs(n.y)+std::fabs(n.z); if (!(s > 0) || !std::isfinite(s)) { o[0] = o[1] = 0; return; }
  float x = n.x/s, y = n.y/s;
  if (n.z < 0) { float a = (1-std::fabs(y))*(x >= 0 ? 1.f : -1.f), b = (1-std::fabs(x))*(y >= 0 ? 1.f : -1.f); x = a; y = b; }
  o[0] = i16(std::lrintf(std::clamp(x, -1.f, 1.f)*32767.f)); o[1] = i16(std::lrintf(std::clamp(y, -1.f, 1.f)*32767.f));
}
static inline f3 tri_normal(const f3 *p, const int *cv, const i3 &t) { f3 a = p[cv[t.a[0]]], b = p[cv[t.a[1]]], c = p[cv[t.a[2]]]; return norm_or(cross(b-a, c-a), {0, 0, 1}); }
// Shading normal per triangle corner. Flat triangles carry the triangle (not polygon) normal, like Cycles.
struct NormalSrc { const f3 *pos; const int *cv; const i3 *tris; const int *tri_face; const u8 *sharp; const f3 *cn; const f3 *vn; int all_flat; };
static inline bool is_flat(const NormalSrc &s, i64 t) { return s.all_flat || (s.sharp && s.sharp[s.tri_face[t]]); }
static inline void corner_normals(const NormalSrc &s, i64 t, f3 o[3]) {
  const i3 &c = s.tris[t];
  if (is_flat(s, t)) { o[0] = o[1] = o[2] = tri_normal(s.pos, s.cv, c); return; }
  for (int k = 0; k < 3; k++) o[k] = s.cn ? s.cn[c.a[k]] : s.vn[s.cv[c.a[k]]];
}
// A flat triangle is marked in its second corner with a value that oct() never makes; the other two corners carry the normal.
API void hy_normals(const NormalSrc *s, i64 nt, i16 *out) {
  par(nt, 16384, [&](i64 a, i64 b) { f3 n[3]; for (i64 i = a; i < b; i++) { corner_normals(*s, i, n); for (int k = 0; k < 3; k++) oct(n[k], out+(3*i+k)*2); if (is_flat(*s, i)) out[(3*i+1)*2] = out[(3*i+1)*2+1] = -32768; } });
}

// ---- tangents: follows MikkTSpace (Morten S. Mikkelsen) on triangles, as Cycles runs it. Groups are kept, so deforming meshes only redo the arithmetic ----
struct Tan { i64 nt; std::vector<u32> gstart; std::vector<u32> gitem; std::vector<u8> gorient, any; std::vector<u32> copy_from; std::vector<float> suv; };
API void hy_tan_free(Tan *t) { delete t; }
API Tan *hy_tan_new(const NormalSrc *s, i64 nt, const float *uv /* per loop */) {
  Tan *T = new Tan; T->nt = nt; i64 nc = nt*3; std::vector<f3> N(nc); T->suv.resize(nc*2);
  par(nt, 16384, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) { corner_normals(*s, i, &N[3*i]); for (int k = 0; k < 3; k++) memcpy(&T->suv[(3*i+k)*2], uv+2*s->tris[i].a[k], 8); } });
  // weld corners with identical position, normal, uv
  struct K { float v[8]; }; std::vector<K> key(nc);
  par(nt, 16384, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) for (int k = 0; k < 3; k++) { K &q = key[3*i+k]; f3 p = s->pos[s->cv[s->tris[i].a[k]]], n = N[3*i+k]; float v[8] = {p.x, p.y, p.z, n.x, n.y, n.z, T->suv[(3*i+k)*2], T->suv[(3*i+k)*2+1]}; for (float &x : v) x += 0.f; memcpy(q.v, v, 32); } });
  std::vector<u32> w(nc); u64 cap = 1; while (cap < u64(nc)*2) cap <<= 1; { std::vector<u32> tab(cap, 0xFFFFFFFFu); for (i64 i = 0; i < nc; i++) { u64 h = hash_block((const u8*)&key[i], 32, 1) & (cap-1); while (tab[h] != 0xFFFFFFFFu && memcmp(&key[tab[h]], &key[i], 32)) h = (h+1) & (cap-1); if (tab[h] == 0xFFFFFFFFu) tab[h] = u32(i); w[i] = tab[h]; } }
  std::vector<K>().swap(key);
  auto P = [&](i64 c) { return s->pos[s->cv[s->tris[c/3].a[c%3]]]; };
  std::vector<u8> degen(nt), orient(nt); T->any.assign(nt, 1);
  auto eq = [](f3 a, f3 b) { return a.x == b.x && a.y == b.y && a.z == b.z; };
  for (i64 t = 0; t < nt; t++) {
    f3 a = P(3*t), b = P(3*t+1), c = P(3*t+2); degen[t] = eq(a, b) || eq(a, c) || eq(b, c); const float *q = &T->suv[6*t];
    float t21x = q[2]-q[0], t21y = q[3]-q[1], t31x = q[4]-q[0], t31y = q[5]-q[1], ar = t21x*t31y-t21y*t31x; f3 d1 = b-a, d2 = c-a; orient[t] = ar > 0;
    if (nz(ar)) { f3 os = t31y*d1-t21y*d2, ot = t21x*d2-t31x*d1; float A = std::fabs(ar); if (nz(len(os)/A) && nz(len(ot)/A)) T->any[t] = 0; }
  }
  // neighbours: shared welded edge with opposite winding
  // counting sort by the smaller vertex, then (b, f) inside each bucket. (MSVC's std::sort(par) returned damaged entries here: lost and doubled edges.)
  struct E { u32 a, b, f; }; std::vector<u32> cnt(nc+1, 0); i64 ne = 0;
  for (i64 t = 0; t < nt; t++) if (!degen[t]) for (int k = 0; k < 3; k++) { cnt[std::min(w[3*t+k], w[3*t+(k+1)%3])+1]++; ne++; }
  for (i64 i = 0; i < nc; i++) cnt[i+1] += cnt[i];
  std::vector<E> ed(ne); { std::vector<u32> at(cnt.begin(), cnt.end()-1); for (i64 t = 0; t < nt; t++) if (!degen[t]) for (int k = 0; k < 3; k++) { u32 x = w[3*t+k], y = w[3*t+(k+1)%3], a = std::min(x, y); ed[at[a]++] = {a, std::max(x, y), u32(t*4+k)}; } }
  par(nc, 65536, [&](i64 a_, i64 b_) { for (i64 i = a_; i < b_; i++) if (cnt[i+1]-cnt[i] > 1) std::sort(ed.begin()+cnt[i], ed.begin()+cnt[i+1], [](const E &x, const E &y) { return x.b != y.b ? x.b < y.b : x.f < y.f; }); });
  std::vector<int> nb(nc, -1);
  for (size_t i = 0; i < ed.size(); i++) { u32 t = ed[i].f/4, k = ed[i].f%4; if (nb[3*t+k] != -1) continue; for (size_t j = i+1; j < ed.size() && ed[j].a == ed[i].a && ed[j].b == ed[i].b; j++) { u32 t2 = ed[j].f/4, k2 = ed[j].f%4; if (nb[3*t2+k2] == -1 && w[3*t+k] == w[3*t2+(k2+1)%3] && t != t2) { nb[3*t+k] = int(t2); nb[3*t2+k2] = int(t); break; } } }
  std::vector<E>().swap(ed);
  // groups
  std::vector<int> grp(nc, -1); std::vector<std::pair<u32, u32>> st; T->gstart.push_back(0);
  for (i64 t = 0; t < nt; t++) if (!degen[t]) for (int k = 0; k < 3; k++) {
    if (T->any[t] || grp[3*t+k] != -1) continue;
    int g = int(T->gorient.size()); u8 o = orient[t]; u32 rep = w[3*t+k]; T->gorient.push_back(o); grp[3*t+k] = g; T->gitem.push_back(u32(3*t+k));
    auto push = [&](i64 tt, int kk) { int L = nb[3*tt+kk], R = nb[3*tt+(kk > 0 ? kk-1 : 2)]; if (R >= 0) st.push_back({u32(R), rep}); if (L >= 0) st.push_back({u32(L), rep}); };
    push(t, k);
    while (!st.empty()) { u32 q = st.back().first; st.pop_back(); int m = w[3*q] == rep ? 0 : w[3*q+1] == rep ? 1 : 2; if (grp[3*q+m] != -1) continue; if (T->any[q] && grp[3*q] == -1 && grp[3*q+1] == -1 && grp[3*q+2] == -1) orient[q] = o; if (orient[q] != o) continue; grp[3*q+m] = g; T->gitem.push_back(3*q+m); push(q, m); }
    T->gstart.push_back(u32(T->gitem.size()));
  }
  // degenerate triangles borrow the tangent of a good corner with the same welded vertex
  T->copy_from.assign(nc, 0xFFFFFFFFu); std::vector<u32> good(nc, 0xFFFFFFFFu);
  for (i64 c = 0; c < nc; c++) if (!degen[c/3] && good[w[c]] == 0xFFFFFFFFu) good[w[c]] = u32(c);
  for (i64 c = 0; c < nc; c++) if (degen[c/3]) T->copy_from[c] = good[w[c]];
  return T;
}
API void hy_tan_eval(const Tan *T, const NormalSrc *s, i16 *out /* 4 per corner */) {
  i64 nt = T->nt, nc = nt*3; std::vector<f3> os(nt); std::vector<f3> N(nc);
  auto P = [&](i64 c) { return s->pos[s->cv[s->tris[c/3].a[c%3]]]; };
  par(nt, 16384, [&](i64 a_, i64 b_) { for (i64 t = a_; t < b_; t++) {
    corner_normals(*s, t, &N[3*t]); const float *q = &T->suv[6*t]; float t21x = q[2]-q[0], t21y = q[3]-q[1], t31x = q[4]-q[0], t31y = q[5]-q[1], ar = t21x*t31y-t21y*t31x; f3 a = P(3*t), d1 = P(3*t+1)-a, d2 = P(3*t+2)-a, o = t31y*d1-t21y*d2;
    if (nz(ar)) { float l = len(o); if (nz(l)) o = ((ar > 0 ? 1.f : -1.f)/l)*o; } os[t] = o;
    for (int k = 0; k < 3; k++) { i16 *w = out+(3*t+k)*4; oct({1, 0, 0}, w); w[2] = -32767; w[3] = 0; } } });
  par(i64(T->gorient.size()), 8192, [&](i64 a_, i64 b_) { for (i64 g = a_; g < b_; g++) {
    f3 r = {0, 0, 0}; 
    for (u32 i = T->gstart[g]; i < T->gstart[g+1]; i++) { i64 c = T->gitem[i], t = c/3; if (T->any[t]) continue; int k = int(c%3); f3 n = norm_or(N[c], N[c]);
      f3 o = os[t]-dot(n, os[t])*n; o = norm_or(o, o); f3 p1 = P(c), v1 = P(3*t+(k+2)%3)-p1, v2 = P(3*t+(k+1)%3)-p1; v1 = v1-dot(n, v1)*n; v2 = v2-dot(n, v2)*n; v1 = norm_or(v1, v1); v2 = norm_or(v2, v2); float an = std::acos(std::clamp(dot(v1, v2), -1.f, 1.f)); r = r+an*o; }
    r = norm_or(r, {1, 0, 0}); i16 e[4]; oct(r, e); e[2] = T->gorient[g] ? 32767 : -32767; e[3] = 0;
    for (u32 i = T->gstart[g]; i < T->gstart[g+1]; i++) memcpy(out+i64(T->gitem[i])*4, e, 8); } });
  for (i64 c = 0; c < nc; c++) if (T->copy_from[c] != 0xFFFFFFFFu) memcpy(out+c*4, out+i64(T->copy_from[c])*4, 8);
}

// ---- adaptive subdivision: triangles are cut until every edge is about one dicing step long on the screen. Whether an edge is cut depends on the edge alone, so neighbours always fit. ----
struct DiceCam { float m[12] /* object to camera, z forward */, right[3], top[3], angle /* of a pixel */, off /* extra step size per distance from the picture */; int ortho; };      // ortho 2: panorama
struct Dice { std::vector<f3> pos; std::vector<int> tri, patch; std::vector<float> uv, vuv; std::vector<int> vpatch; };
static f3 patch_point(const f3 *c, float u, float v) { f3 a = (1-u)*c[0]+u*c[1], b = (1-u)*c[3]+u*c[2]; return (1-v)*a+v*b; }
static float dice_step(const DiceCam *C, int n, f3 p) {   // world size of a pixel there (Camera::world_to_raster_size), the smallest over the cameras
  float r = FLT_MAX;
  for (int i = 0; i < n; i++) {
    const DiceCam &c = C[i]; const float *m = c.m; f3 q = {m[0]*p.x+m[1]*p.y+m[2]*p.z+m[3], m[4]*p.x+m[5]*p.y+m[6]*p.z+m[7], m[8]*p.x+m[9]*p.y+m[10]*p.z+m[11]}; float d = c.ortho ? 1.f : len(q), f;
    if (c.ortho == 2) { r = std::min(r, c.angle*(len(q)+c.off)); continue; }      // panorama, off: near clipping
    float a = q.x*c.right[0]+q.z*c.right[2]-c.right[1], b = -q.x*c.right[0]+q.z*c.right[2]-c.right[1], e = q.y*c.top[0]+q.z*c.top[2]-c.top[1], g = -q.y*c.top[0]+q.z*c.top[2]-c.top[1];
    if (c.ortho) f = std::max({a, b, e, g, -q.z, 0.f}); else f = a > 0 && b > 0 && e > 0 && g > 0 ? d : std::max({a, b, e, g, 0.f});
    r = std::min(r, c.angle*(d+c.off*(c.ortho ? f/std::max(c.right[1], 1e-9f) : f)));
  }
  return r;
}
// corners: 4 points per patch; tri: vertex numbers, uv: place of every corner in its patch, forced: rows (vertex, vertex, middle) of edges that are cut already. Returns null when more than `most` triangles would come out.
API Dice *hy_dice_new(const f3 *corners, const f3 *pos, i64 nv, const int *tri, const float *uv, const int *patch, i64 nt, const int *forced, i64 nf, const DiceCam *cam, int ncam, float rate, float object_len, int levels, i64 most) {
  Dice *D = new Dice; D->pos.assign(pos, pos+nv); struct E { u64 k; i64 c; bool operator<(const E &o) const { return k < o.k || (k == o.k && c < o.c); } }; auto key = [](int a, int b) { return a < b ? u64(a) << 32 | u32(b) : u64(b) << 32 | u32(a); };
  std::vector<int> T(tri, tri+nt*3), P(patch, patch+nt), T2, P2; std::vector<float> U(uv, uv+nt*6), U2; std::vector<E> F(nf); for (i64 i = 0; i < nf; i++) F[i] = {key(forced[3*i], forced[3*i+1]), forced[3*i+2]}; std::sort(F.begin(), F.end());
  auto keep = [&](const int *t, const float *u, int p) { D->tri.insert(D->tri.end(), t, t+3); D->uv.insert(D->uv.end(), u, u+6); D->patch.push_back(p); };
  for (int lv = 0; lv < levels && !T.empty(); lv++) {
    i64 n = i64(P.size()); std::vector<E> e(n*3); par(n, 16384, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) for (int k = 0; k < 3; k++) e[3*i+k] = {key(T[3*i+k], T[3*i+(k+1)%3]), 3*i+k}; }); std::sort(std::execution::par, e.begin(), e.end());
    std::vector<i64> first; for (i64 i = 0; i < n*3; i++) if (!i || e[i].k != e[i-1].k) first.push_back(i); i64 m = i64(first.size()); first.push_back(n*3); std::vector<int> cut(m, -1);
    par(m, 4096, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) { u64 k = e[first[i]].k; auto f = std::lower_bound(F.begin(), F.end(), E{k, -1}); if (f != F.end() && f->k == k) { cut[i] = int(f->c); continue; } f3 x = D->pos[k >> 32], y = D->pos[u32(k)]; float l = len(x-y), s = object_len > 0 ? object_len : rate*dice_step(cam, ncam, .5f*(x+y)); if (l > 1.41421356f*s) cut[i] = -2; } });
    i64 v0 = i64(D->pos.size()), v = v0; for (i64 i = 0; i < m; i++) if (cut[i] == -2) cut[i] = int(v++); if (v > most) { delete D; return nullptr; } D->pos.resize(v); std::vector<int> mid(n*3);
    par(m, 4096, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) { for (i64 j = first[i]; j < first[i+1]; j++) mid[e[j].c] = cut[i]; if (cut[i] < v0) continue; i64 c = e[first[i]].c, t = c/3; int k = int(c%3), l = (k+1)%3; const float *q = &U[6*t]; D->pos[cut[i]] = patch_point(corners+4*i64(P[t]), .5f*(q[2*k]+q[2*l]), .5f*(q[2*k+1]+q[2*l+1])); } });
    T2.clear(); U2.clear(); P2.clear();
    for (i64 i = 0; i < n; i++) {
      const int *M = &mid[3*i]; int c = (M[0] >= 0)+(M[1] >= 0)+(M[2] >= 0); if (!c) { keep(&T[3*i], &U[6*i], P[i]); continue; }
      int V[6]; float W[12]; int r = c == 1 ? (M[0] >= 0 ? 0 : M[1] >= 0 ? 1 : 2) : c == 2 ? (M[0] < 0 ? 1 : M[1] < 0 ? 2 : 0) : 0;      // turned so that edge 0 (and 1) is cut
      for (int k = 0; k < 3; k++) { int s = (k+r)%3, l = (s+1)%3; V[k] = T[3*i+s]; V[3+k] = M[s]; for (int j = 0; j < 2; j++) { W[2*k+j] = U[6*i+2*s+j]; W[6+2*k+j] = .5f*(U[6*i+2*s+j]+U[6*i+2*l+j]); } }
      auto add = [&](int a, int b, int d) { for (int x : {a, b, d}) { T2.push_back(V[x]); U2.push_back(W[2*x]); U2.push_back(W[2*x+1]); } P2.push_back(P[i]); };
      if (c == 1) { add(0, 3, 2); add(3, 1, 2); }
      else if (c == 3) { add(0, 3, 5); add(3, 1, 4); add(5, 4, 2); add(3, 4, 5); }
      else { add(3, 1, 4); f3 a = D->pos[V[0]]-D->pos[V[4]], b = D->pos[V[3]]-D->pos[V[2]]; if (dot(a, a) <= dot(b, b)) { add(0, 3, 4); add(0, 4, 2); } else { add(0, 3, 2); add(3, 4, 2); } }
    }
    T.swap(T2); U.swap(U2); P.swap(P2); if (i64(P.size()+D->patch.size()) > most) { delete D; return nullptr; }
  }
  for (size_t i = 0; i < P.size(); i++) keep(&T[3*i], &U[6*i], P[i]);
  D->vuv.resize(D->pos.size()*2); D->vpatch.assign(D->pos.size(), -1); for (size_t c = 0; c < D->tri.size(); c++) { int v = D->tri[c]; if (D->vpatch[v] < 0) { D->vpatch[v] = D->patch[c/3]; D->vuv[2*v] = D->uv[2*c]; D->vuv[2*v+1] = D->uv[2*c+1]; } }
  return D;
}
API void hy_dice_size(const Dice *d, i64 *n) { n[0] = i64(d->pos.size()); n[1] = i64(d->patch.size()); }
API void hy_dice_get(const Dice *d, f3 *pos, int *tri, int *patch) { memcpy(pos, d->pos.data(), d->pos.size()*12); memcpy(tri, d->tri.data(), d->tri.size()*4); memcpy(patch, d->patch.data(), d->patch.size()*4); }
API void hy_dice_eval(const Dice *d, const float *corners, int c, int per_vertex, float *out) {   // corners: 4 values of c numbers per patch
  i64 n = per_vertex ? i64(d->pos.size()) : i64(d->tri.size());
  par(n, 32768, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) { int p = per_vertex ? d->vpatch[i] : d->patch[i/3]; const float *q = per_vertex ? &d->vuv[2*i] : &d->uv[2*i]; if (p < 0) { for (int j = 0; j < c; j++) out[i*c+j] = 0; continue; } float u = q[0], v = q[1]; const float *x = corners+i64(p)*4*c; for (int j = 0; j < c; j++) out[i*c+j] = (1-v)*((1-u)*x[j]+u*x[c+j])+v*((1-u)*x[3*c+j]+u*x[2*c+j]); } });
}
API void hy_dice_free(Dice *d) { delete d; }
