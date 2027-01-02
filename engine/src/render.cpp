// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#include "render.h"
#include "../../denoise/hayate_denoise.h"
// One lamp of a frame as the exporter wrote it -> the record of the shaders (conventions of Cycles scene/light.cpp).
static LampRec lamp_record(const Json &x) {
  const double PI = 3.14159265358979323846; std::string type = x["type"].str(); auto &m = x["m"]; double c[3][3], len[3], t[3];
  for (int k = 0; k < 3; k++) { for (int r = 0; r < 3; r++) c[k][r] = m[r * 4 + k].num(); len[k] = sqrt(c[k][0] * c[k][0] + c[k][1] * c[k][1] + c[k][2] * c[k][2]); t[k] = m[k * 4 + 3].num(); }
  auto unit = [&](int k, double s) { double l = len[k] > 0 ? s / len[k] : 0; return hy::float3{float(c[k][0] * l), float(c[k][1] * l), float(c[k][2] * l)}; };
  LampRec l{}; l.co = {float(t[0]), float(t[1]), float(t[2])}; l.dir = unit(2, -1); l.max_bounces = x["max_bounces"].u(); bool norm = x["normalize"].boolean();
  u32 f = (x["mis"].boolean() ? LF_MIS : 0) | (x["cast_shadow"].boolean() ? LF_SHADOW : 0) | (x["camera"].boolean() ? LF_CAMERA : 0) | (x["diffuse"].boolean() ? LF_DIFFUSE : 0) | (x["glossy"].boolean() ? LF_GLOSSY : 0) | (x["transmission"].boolean() ? LF_TRANSMIT : 0) | (!x.has("volume") || x["volume"].boolean() ? LF_VOLUME : 0) | (!x.has("catcher") || x["catcher"].boolean() ? LF_CATCHER : 0);
  double inv = 1, fac = 1;   // 1 / area of the emitter; factor on the strength
  if (type == "POINT" || type == "SPOT") {
    double r = x["radius"].num(); l.radius = float(r); f |= type == "SPOT" ? LAMP_SPOT : LAMP_POINT; if (!x["soft_falloff"].boolean()) f |= LF_SPHERE;
    if (r > 0 && norm) inv = 1 / (PI * r * r); fac = inv / (4 * PI);
    if (type == "SPOT") {
      // rows of the inverse of the object's matrix
      double D = c[0][0] * (c[1][1] * c[2][2] - c[1][2] * c[2][1]) - c[1][0] * (c[0][1] * c[2][2] - c[0][2] * c[2][1]) + c[2][0] * (c[0][1] * c[1][2] - c[0][2] * c[1][1]); double e = D != 0 ? 1 / D : 0; hy::float3 *row[3] = {&l.ax, &l.ay, &l.az};
      for (int k = 0; k < 3; k++) { const double *a = c[(k + 1) % 3], *b = c[(k + 2) % 3]; *row[k] = {float((a[1] * b[2] - a[2] * b[1]) * e), float((a[2] * b[0] - a[0] * b[2]) * e), float((a[0] * b[1] - a[1] * b[0]) * e)}; }
      double half = x["spot_size"].num() * .5, blend = x["spot_blend"].num(), cs = cos(half), big = atan(tan(std::min(half, PI / 2 - 1e-6)) * std::max(len[0], len[1]) / std::max(len[2], 1e-12));
      l.p0 = float(cs); l.p1 = float(1 / std::max((1 - cs) * blend, 1e-8)); l.p2 = float(big); l.p3 = float(2 * sin(big * .5) * sin(big * .5));
    }
  }
  else if (type == "AREA") {
    std::string shape = x["shape"].str(); bool round = shape == "DISK" || shape == "ELLIPSE", two = shape == "RECTANGLE" || shape == "ELLIPSE";
    double u = std::max(x["size"].num() * len[0], 1e-4), v = std::max((two ? x["size_y"].num() : x["size"].num()) * len[1], 1e-4); f |= LAMP_AREA | (round ? LF_ELLIPSE : 0);
    l.ax = unit(0, 1); l.ay = unit(1, 1); l.len_u = float(u); l.len_v = float(v); double g = (round ? 4 / PI : 1) / (u * v); if (norm) inv = g; fac = inv / PI;
    double half = x["spread"].num() * .5; l.p2 = float(g);
    if (half < PI / 2 - 1e-4) { double th = tan(half); l.p0 = float(th); l.p1 = float(half > .05 ? 1 / (th - half) : 3 / (half * half * half)); } else l.p0 = 1e30f;
  }
  else if (type == "SUN") {
    double h = x["angle"].num() * .5; f |= LAMP_SUN; l.radius = float(h); double s = sin(h), s2 = sin(h * .5); if (h > 0 && norm) inv = 1 / (PI * s * s); fac = inv; l.p0 = float(2 * s2 * s2);
  }
  else fail("lamp type %s is not supported", type.c_str());
  auto &col = x["strength"]; l.strength = {float(col[0].num() * fac), float(col[1].num() * fac), float(col[2].num() * fac)};
  double lum = (fabs(l.strength.x) + fabs(l.strength.y) + fabs(l.strength.z)) / 3.;   /* Cycles: average(fabs(strength)), a lamp below 0 takes light away */ double area = 1;   // weight: intensity of a point, irradiance of a sun
  if (type == "AREA") area = 1 / l.p2; else if (type == "SUN") area = l.radius > 0 ? PI * pow(sin(l.radius), 2) : 1; else area = l.radius > 0 ? PI * double(l.radius) * l.radius : 1;
  l.weight = float(std::max(lum * area, 0.0)); l.flags = f; return l;
}
// The root of Cycles' light tree: what all lamps but suns and all glowing meshes have in common. Ported from scene/light_tree.cpp; how cones merge depends on the order, so the buckets are repeated too.
namespace {
struct V3 { double x = 0, y = 0, z = 0; double operator[](int k) const { return k == 0 ? x : k == 1 ? y : z; } V3 operator+(V3 o) const { return {x + o.x, y + o.y, z + o.z}; } V3 operator-(V3 o) const { return {x - o.x, y - o.y, z - o.z}; } V3 operator*(double f) const { return {x * f, y * f, z * f}; } };
double dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
V3 cross(V3 a, V3 b) { return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
V3 unit(V3 a) { double l = sqrt(dot(a, a)); return l > 0 ? a * (1 / l) : V3{}; }
V3 place(const float *m, V3 p, double w) { return {m[0] * p.x + m[1] * p.y + m[2] * p.z + m[3] * w, m[4] * p.x + m[5] * p.y + m[6] * p.z + m[7] * w, m[8] * p.x + m[9] * p.y + m[10] * p.z + m[11] * w}; }
const double kPi = 3.14159265358979323846;
struct Measure {
  V3 lo{1e30, 1e30, 1e30}, hi{-1e30, -1e30, -1e30}, axis; double to = 0, te = 0, energy = 0;
  void grow(V3 p) { lo = {std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z)}; hi = {std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z)}; }
  void cone(V3 bx, double bo, double be) {
    if (dot(bx, bx) == 0) return; if (dot(axis, axis) == 0) { axis = bx; to = bo; te = be; return; }
    te = std::max(te, be); if (bo > to) { std::swap(bo, to); std::swap(bx, axis); }
    const double c = dot(axis, bx), d = acos(std::clamp(c, -1., 1.)); if (to + 5e-4 >= std::min(kPi, d + bo)) return;
    const double o = (d + to + bo) / 2; if (o >= kPi) { to = kPi; return; }
    if (c < -.9995) axis = unit(axis.x != axis.y || axis.x != axis.z ? V3{axis.z - axis.y, axis.x - axis.z, axis.y - axis.x} : V3{axis.z - axis.y, axis.x + axis.z, -axis.y - axis.x});
    else axis = axis * cos(o - to) + unit(bx - axis * c) * sin(o - to);
    to = o;
  }
  void add(const Measure &m) { if (m.energy == 0) return; if (energy == 0) { *this = m; return; } grow(m.lo); grow(m.hi); cone(m.axis, m.to, m.te); energy += m.energy; }
};
struct Emitter { V3 at; Measure m; };
Measure measure_node(const std::vector<Emitter> &e) {
  if (e.size() == 1) return e[0].m; double lo = 1e30, hi = -1e30; for (auto &x : e) lo = std::min(lo, x.at.x), hi = std::max(hi, x.at.x);
  Measure b[12], r; for (auto &x : e) b[hi > lo ? std::clamp(int(12 * (x.at.x - lo) / (hi - lo)), 0, 11) : 0].add(x.m); for (auto &x : b) r.add(x); return r;
}
Emitter glow_triangle(const Mesh::Glow &g, const float *pos, const float *o2w, bool flip) {
  V3 p[3]; for (int k = 0; k < 3; k++) { const float *q = pos + 3 * size_t(g.v[k]); p[k] = {q[0], q[1], q[2]}; if (o2w) p[k] = place(o2w, p[k], 1); }
  Emitter e; const V3 n = cross(p[1] - p[0], p[2] - p[0]); e.at = (p[0] + p[1] + p[2]) * (1 / 3.); for (auto &x : p) e.m.grow(x); e.m.energy = .5 * sqrt(dot(n, n)) * g.strength; e.m.te = kPi / 2;
  if (g.sides == 3) { e.m.axis = unit(p[0] - p[1]); e.m.to = kPi / 2; } else e.m.axis = unit(n) * ((g.sides == 2) != flip ? -1. : 1.); return e;
}
}
void Renderer::light_tree_root(FrameCB &c, FrameData &d) {
  std::vector<Emitter> all; u32 lamps = 0, glows = 0;
  for (auto &l : d.lamps) {
    const u32 t = l.flags & LF_TYPE; if (t == LAMP_SUN) continue; Emitter e; e.at = {l.co.x, l.co.y, l.co.z}; const V3 u{l.ax.x, l.ax.y, l.ax.z}, v{l.ay.x, l.ay.y, l.ay.z}; lamps++;
    if (t == LAMP_AREA) { for (int k = 0; k < 4; k++) e.m.grow(e.at + u * (l.len_u * (k & 1 ? .5 : -.5)) + v * (l.len_v * (k & 2 ? .5 : -.5))); } else { const double r = l.radius; e.m.grow(e.at + V3{r, r, r}); e.m.grow(e.at - V3{r, r, r}); }
    e.m.axis = {l.dir.x, l.dir.y, l.dir.z}; e.m.to = t == LAMP_POINT ? kPi : 0; e.m.te = t == LAMP_POINT ? kPi / 2 : t == LAMP_AREA ? atan(double(l.p0)) : l.p2; e.m.energy = l.weight; if (t == LAMP_POINT && dot(e.m.axis, e.m.axis) == 0) e.m.axis = {0, 0, 1}; all.push_back(e);
  }
  if (S.has_glow) {
    std::vector<u32> users(S.meshes.size(), 0); const u8 *src = d.bin->p; for (u32 i = 0; i < d.ninst; i++) { u32 k; memcpy(&k, src + u64(i) * 136, 4); users[k]++; }
    for (u32 i = 0; i < d.ninst; i++) {
      const u8 *q = src + u64(i) * 136; u32 k, hidden; memcpy(&k, q, 4); memcpy(&hidden, q + 128, 4); Mesh &me = S.meshes[k]; if (me.glow.empty() || (~hidden & 30) == 0) continue;      // no scattered ray sees it: HY_VIS_TRANSMIT, DIFFUSE, GLOSSY, VOLUME_SCATTER
      float m[12]; memcpy(m, q + 28, 48); const float *pos = me.glow_pos.data(); if (me.dynamic) for (auto &y : d.dyn) if (y.mesh == k) pos = (const float *)y.pos;
      const V3 x{m[0], m[4], m[8]}, y{m[1], m[5], m[9]}, z{m[2], m[6], m[10]}; const bool flip = dot(cross(x, y), z) < 0; const double s = dot(x, x); Emitter e; glows++;
      auto world = [&](bool buckets) { std::vector<Emitter> t; t.reserve(me.glow.size()); for (auto &g : me.glow) t.push_back(glow_triangle(g, pos, m, flip)); if (buckets) return measure_node(t); Measure r; for (auto &g : t) r.add(g.m); return r; };
      const bool even = fabs(dot(y, y) - s) < 1e-6 && fabs(dot(z, z) - s) < 1e-6 && fabs(dot(x, y)) < 1e-6 && fabs(dot(x, z)) < 1e-6 && fabs(dot(y, z)) < 1e-6;
      if (users[k] > 1 && even) {      // Cycles moves what the mesh has in common, with a new box around the old one
        if (me.dynamic || !me.glow_known) { std::vector<Emitter> t; t.reserve(me.glow.size()); for (auto &g : me.glow) t.push_back(glow_triangle(g, pos, nullptr, false)); const Measure r = measure_node(t); const double v[] = {r.lo.x, r.lo.y, r.lo.z, r.hi.x, r.hi.y, r.hi.z, r.axis.x, r.axis.y, r.axis.z, r.to, r.te, r.energy}; memcpy(me.glow_all, v, sizeof v); me.glow_known = true; }
        const double *v = me.glow_all; for (int j = 0; j < 8; j++) e.m.grow(place(m, {v[j & 1 ? 3 : 0], v[j & 2 ? 4 : 1], v[j & 4 ? 5 : 2]}, 1)); e.m.axis = unit(place(m, {v[6], v[7], v[8]}, 0)); e.m.to = v[9]; e.m.te = v[10]; e.m.energy = v[11] * s;
      }
      else if (!me.dynamic && me.glow_known && users[k] == 1 && !memcmp(me.glow_at, m, 48)) { const double *v = me.glow_all; e.m.lo = {v[0], v[1], v[2]}; e.m.hi = {v[3], v[4], v[5]}; e.m.axis = {v[6], v[7], v[8]}; e.m.to = v[9]; e.m.te = v[10]; e.m.energy = v[11]; }
      else { e.m = world(users[k] == 1); if (users[k] == 1) { const double v[] = {e.m.lo.x, e.m.lo.y, e.m.lo.z, e.m.hi.x, e.m.hi.y, e.m.hi.z, e.m.axis.x, e.m.axis.y, e.m.axis.z, e.m.to, e.m.te, e.m.energy}; memcpy(me.glow_all, v, sizeof v); memcpy(me.glow_at, m, 48); me.glow_known = true; } }
      const float *b = me.bounds; e.at = place(m, {(b[0] + b[3]) * .5, (b[1] + b[4]) * .5, (b[2] + b[5]) * .5}, 1); all.push_back(e);
    }
  }
  c.lt_count = glows ? std::max(lamps + glows, 2u) : lamps; if (glows) c.light_flags |= 128; if (all.empty()) return;      // one lamp alone is weighed as a lamp, a mesh always as a node
  const Measure r = measure_node(all); auto f = [](V3 a) { return hy::float3{float(a.x), float(a.y), float(a.z)}; };
  c.lt_min = f(r.lo); c.lt_max = f(r.hi); c.lt_axis = f(r.axis); c.lt_o = float(r.to); c.lt_e = float(r.te); c.lt_energy = float(r.energy);
}
std::unique_ptr<FrameData> Scene::load_frame(int f) {
  double t0 = now(); auto d = std::make_unique<FrameData>(); d->frame = f; std::string p = o.pkg + fmt("/frames/%04d", f), js = p + ".json"; double t = now(); bool told = false;
  while (!exists(js)) { if (now() - t > o.wait) fail("frame %d: %s did not appear within %.0f s", f, js.c_str(), o.wait); if (!told && now() - t > 5) { LOG("[wait] frame %d is not exported yet", f); told = true; } Sleep(10); }
  t0 = now(); d->j = parse_json(js); if (d->j["frame"].i() != f) fail("%s holds frame %d", js.c_str(), d->j["frame"].i()); d->base = p; d->bin = std::make_unique<MappedFile>(p + ".bin"); auto need = [&](u64 off, u64 n) { if (off + n > d->bin->size) fail("frame %d: data range outside %04d.bin", f, f); };
  auto &c = d->j["cam"]; Camera &q = d->cam; auto &s = c["samples"]; size_t n = s.size(); if (!n) fail("frame %d: no camera samples", f); float pq[4] = {0, 0, 0, 0};
  for (size_t i = 0; i < n; i++) {
    if (n > 1 && fabs(s[i]["t"].num() - double(i) / (n - 1)) > 1e-4) fail("frame %d: camera samples must be evenly spaced", f); auto &m = s[i]["m"]; if (m.size() != 16) fail("frame %d: camera matrix needs 16 numbers", f); double R[3][3]; for (int k = 0; k < 3; k++) { double l = 0; for (int r = 0; r < 3; r++) l += m[r * 4 + k].num() * m[r * 4 + k].num(); l = sqrt(l); for (int r = 0; r < 3; r++) R[r][k] = m[r * 4 + k].num() / l; }
    double w = 1 + R[0][0] + R[1][1] + R[2][2], x, y, z; if (w > 1e-3) { w = sqrt(w) / 2; x = (R[2][1] - R[1][2]) / (4 * w); y = (R[0][2] - R[2][0]) / (4 * w); z = (R[1][0] - R[0][1]) / (4 * w); }
    else if (R[0][0] > R[1][1] && R[0][0] > R[2][2]) { x = sqrt(1 + R[0][0] - R[1][1] - R[2][2]) / 2; w = (R[2][1] - R[1][2]) / (4 * x); y = (R[0][1] + R[1][0]) / (4 * x); z = (R[0][2] + R[2][0]) / (4 * x); }
    else if (R[1][1] > R[2][2]) { y = sqrt(1 + R[1][1] - R[0][0] - R[2][2]) / 2; w = (R[0][2] - R[2][0]) / (4 * y); x = (R[0][1] + R[1][0]) / (4 * y); z = (R[1][2] + R[2][1]) / (4 * y); }
    else { z = sqrt(1 + R[2][2] - R[0][0] - R[1][1]) / 2; w = (R[1][0] - R[0][1]) / (4 * z); x = (R[0][2] + R[2][0]) / (4 * z); y = (R[1][2] + R[2][1]) / (4 * z); }
    float v[4] = {(float)x, (float)y, (float)z, (float)w}; if (v[0] * pq[0] + v[1] * pq[1] + v[2] * pq[2] + v[3] * pq[3] < 0) for (float &e : v) e = -e; memcpy(pq, v, 16); for (float e : v) q.steps.push_back(e); for (int r = 0; r < 3; r++) q.steps.push_back(m[r * 4 + 3].f()); q.steps.push_back(0);
    if (i == n / 2) for (int r = 0; r < 3; r++) { for (int k = 0; k < 3; k++) q.center[r * 4 + k] = (float)R[r][k]; q.center[r * 4 + 3] = m[r * 4 + 3].f(); }
  }
  if (c.has("lens_kind")) { q.type = c["lens_kind"].u(); auto &l = c["lens_values"]; if (q.type > 8 || l.size() != 8) fail("frame %d: unknown lens", f); for (int i = 0; i < 8; i++) q.lens[i] = l[i].f(); }
  if (c.has("zoom")) for (int i = 0; i < 2; i++) q.zoom[i] = c["zoom"][i].f();
  for (int i = 0; i < 4; i++) q.vp[i] = c["viewplane"][i].f(); q.clip[0] = c["clip"][0].f(); q.clip[1] = c["clip"][1].f(); q.focus = c["focus"].f(); q.aperture = c["aperture_radius"].f(); q.blades = c["blades"].i(); if (q.blades == 1 || q.blades == 2) q.blades = 0; q.rotation = c["rotation"].f(); q.ratio = c["ratio"].f(); if (q.aperture > 0 && q.focus <= 0) fail("frame %d: focus distance must be positive", f);
  auto &I = d->j["instances"]; d->ninst = I["count"].u(); if (I["stride"].i() != 136 || I["offset"].i() != 0) fail("frame %d: instance records must have stride 136 and offset 0", f); need(0, u64(d->ninst) * 136);
  for (auto &x : d->j["dynamic"].a) { FrameData::Dyn y; y.mesh = x["mesh"].u(); if (y.mesh >= meshes.size() || !meshes[y.mesh].dynamic) fail("frame %d: mesh %u is not dynamic", f, y.mesh); u64 at = x["pos"].u64_(); need(at, u64(meshes[y.mesh].nv) * meshes[y.mesh].stride()); y.pos = d->bin->p + at; y.nrm = nullptr; if (!meshes[y.mesh].kind) { at = x["nrm"].u64_(); need(at, u64(meshes[y.mesh].nt) * 12); y.nrm = d->bin->p + at; } if (meshes[y.mesh].move) { at = x["dnrm"].u64_(); need(at, u64(meshes[y.mesh].nv) * 12); y.dnrm = d->bin->p + at; } if (x.has("grids")) y.grids = read_grids(x["grids"], "mesh " + meshes[y.mesh].name, [&](u64 a, u64 n) { need(a, n); return d->bin->p + a; }); if (x.has("tan")) for (auto &t : x["tan"].o) { need(t.second.u64_(), u64(meshes[y.mesh].nt) * 24); y.tan.push_back({"tan:" + t.first, d->bin->p + t.second.u64_()}); } if (x.has("attr")) for (auto &t : x["attr"].o) { auto &m = meshes[y.mesh]; auto s = m.streams.find(t.first); if (s == m.streams.end() || (s->second.kind >> 8) != ST_POINT) fail("frame %d: mesh %s has no vertex attribute %s", f, m.name.c_str(), t.first.c_str()); need(t.second.u64_(), u64(m.nv) * s->second.bytes); y.tan.push_back({t.first, d->bin->p + t.second.u64_()}); } if (motion && x.has("steps")) for (auto &q : x["steps"].a) { const bool h = meshes[y.mesh].kind; u64 a = q[0].u64_(), b = h ? 0 : q[1].u64_(); need(a, u64(meshes[y.mesh].nv) * meshes[y.mesh].stride()); if (!h) need(b, u64(meshes[y.mesh].nt) * 12); y.steps.push_back({d->bin->p + a, h ? nullptr : d->bin->p + b}); }
    d->dyn.push_back(std::move(y)); }
  auto &V = d->j["values"]; for (auto &v : values) { const Json *x = V.find(v.key.c_str()); float a = v.def; if (x) a = x->t == Json::Arr ? (*x)[0].f() : x->f(); for (int k = 0; k < 4; k++) d->values.push_back(x && x->t == Json::Arr ? (k < (int)x->size() ? (*x)[k].f() : 1.f) : a); }
  for (auto &k : fixed_rgb) if (const Json *x = V.find(k.first.c_str())) for (size_t i = 0; i < 3 && i < x->size() && i < k.second.size(); i++) if (fabs((*x)[i].f() - k.second[i]) > 1e-6) fail("frame %d: the RGB node '%s' is animated; it was compiled as a constant", f, k.first.c_str());
  if (motion && d->j.has("motion")) for (auto &x : d->j["motion"].a) {   // instances with the same number of steps: rows, 12 floats per step
    u32 n = x["count"].u(), st = x["steps"].u(); u64 a = x["rows"].u64_(), b = x["tfm"].u64_(); need(a, n * 4ull); need(b, u64(n) * st * 48); if (st < 3) fail("frame %d: motion with %u steps", f, st);
    for (u32 i = 0; i < n; i++) { u32 r; memcpy(&r, d->bin->p + a + 4ull * i, 4); if (r >= d->ninst) fail("frame %d: motion of instance %u", f, r); d->movers.push_back({r, st, (const float *)(d->bin->p + b) + u64(i) * st * 12}); } }
  if (ninstattr) { u64 a = d->j["instance_attrs"].u64_(); need(a, u64(d->ninst) * ninstattr * 16); d->instattr = d->bin->p + a; }
  if (has_lamps && d->j.has("lamps")) { for (auto &x : d->j["lamps"].a) { LampRec l = lamp_record(x); if (l.weight > 0) d->lamps.push_back(l); } if (d->lamps.size() > HY_MAX_LAMPS) fail("frame %d: %zu lamps, more than %d are not supported yet", f, d->lamps.size(), HY_MAX_LAMPS);
    // Cycles looks for lamps on rays only if one of them has an extent and MIS (use_light_mis): otherwise the camera does not see any either
    bool any = false; for (auto &l : d->lamps) any |= (l.flags & LF_MIS) && (l.flags & LF_TYPE) != LAMP_SUN && ((l.flags & LF_TYPE) == LAMP_AREA || l.radius > 0); if (!any) for (auto &l : d->lamps) if ((l.flags & LF_TYPE) != LAMP_SUN) l.flags &= ~LF_CAMERA; }
  d->t_load = now() - t0; return d;
}

void Renderer::init() {
  auto &r = S.j["render"]; full_w = o.w ? o.w : r["w"].i(); full_h = o.h ? o.h : r["h"].i(); { double sw = r["w"].num(), sh = r["h"].num(); if (fabs(full_h - full_w * sh / sw) > 1 && fabs(full_w - full_h * sw / sh) > 1) fail("--size %dx%d has another aspect ratio than the scene (%.0fx%.0f): try %dx%d", full_w, full_h, sw, sh, full_w, std::max(1, int(full_w * sh / sw + .5))); }
  x0 = 0; y0 = 0; w = full_w; h = full_h;
  if (o.crop) { // same rounding as Blender's render border: fractions from the bottom left
    int l = int(o.cl * full_w), rr = int(o.cr * full_w), b = int(o.cb * full_h), t = int(o.ct * full_h); w = rr - l; h = t - b; x0 = l; y0 = full_h - t; if (w < 1 || h < 1) fail("empty crop"); }
  u32 np = u32(w) * h; per_pixel = o.slots ? o.slots : std::max<u32>(np <= (5u << 19) && o.denoise == "none" ? 2 : 1, std::min<u32>(64, (1u << 20) / np));   // two samples of a pixel at a time halve the passes for its longest paths (4 % faster); the denoiser needs that memory
  per_pixel = std::min<u32>(per_pixel, std::max(1, o.amin ? o.amin / 4 : o.spp / 2 * 2)); if (per_pixel > 1) per_pixel &= ~1u; nslots = np * per_pixel; if (nslots > 65535u * 64) fail("%u path slots are more than one dispatch can handle, use --slots 1 or a smaller size", nslots);
  auto cs = L"path state"; u64 n = nslots; auto ub = [&](u32 slot, Buffer &b, u32 stride, u64 count) { b = G.buffer(count * stride, cs); G.uav_struct(slot, b, stride); };
  ub(U_RAY, ray, 16, n * 2); ub(U_PATH, path, sizeof(PathRec), n); ub(U_HIT, hit, sizeof(HitRec), n); ub(U_KEY, key, 4, n); ub(U_QUEUE, queue, 4, n); const u64 n2 = S.has_volume ? n * 2 : n; ub(U_SORTED, sorted, 4, n2); ub(U_COUNT, count, 4, CNT_N); ub(U_HIST, hist, 4, 3 * (S.mats.size() + 1) + 2); ub(U_ARGS, args, 4, ARG_MAT / 4 + 10 * (S.mats.size() + 1)); ub(U_SHADOW, shadow, sizeof(ShadowRec), n2); ub(U_SQUEUE, squeue, 4, n2); ub(U_FILM, film, 16, n2 * 2); if (S.has_volume) { ub(U_VSTACK, vstack, 16, n * 6); ub(U_VREC, vrec, sizeof(VolRec), n); ub(U_VOLQ, volq, 4, n2); }
  if (o.amin) { ub(U_ADAPT, adapt, 4, u64(np) * 4); ub(U_AHIST, ahist, 4, 1026); rb_ahist = G.readback(4104, L"sample histogram"); }
  if (S.has_semi) { ub(U_SQUEUE2, squeue2, 4, n2); ub(U_SHIT, shit, sizeof(HitRec), n2); } if (o.aov_on) ub(U_AOV, aov, sizeof(AovRec), n);
  if (o.cache_mb > 0) { // material cache; the number of buckets is odd so that any hash bit counts
    u64 nb = (u64(o.cache_mb) << 20) / 64; nb = (nb - 1) | 1; S.cb.cache_buckets = (u32)nb; G.zeroed = true; cache = G.buffer(nb * 64, L"material cache"); G.zeroed = false; G.uav_struct(U_CACHE, cache, 16); ub(U_MISSQ, missq, 4, n); ub(U_MISSN, missn, 4, S.mats.size() * 10 + 2); if (o.stats_mat) rb_missn = G.readback(S.mats.size() * 40, L"cache statistics"); matkey = G.buffer(S.mats.size() * 4, L"material keys", false); G.srv_struct(H_MATKEY, matkey, 4); }
  if (S.has_lamps) { lamps = G.buffer(u64(HY_MAX_LAMPS) * sizeof(LampRec), L"lamps", false); G.srv_struct(H_LAMPS, lamps, sizeof(LampRec)); }
  ub(U_SELF, selfb, 8, n); if (S.alpha) ub(U_ALPHA, alphab, 4, n); if (S.catcher) ub(U_CATCH, catchb, 16, n2 * 5);
  if (S.has_sss) { ub(U_SSS, sss, sizeof(SssRec), n); ub(U_WALKQ, walkq, 4, n); }
  // output layers
  u64 px = np; auto layer = [&](const char *nm, const char *f, int ch, u32 bpp, const char *ff) { Layer l; l.name = nm; l.off = out_size; l.bpp = bpp; l.channels = ch; l.format = ff; out_size += (px * bpp + 15) & ~15ull; layers.push_back(l); (void)f; };
  layer("color", "", 4, 8, "f16"); if (o.aov_on) { layer("color_a", "", 4, 8, "f16"); layer("color_b", "", 4, 8, "f16"); layer("albedo", "", 4, 8, "f16"); layer("normal", "", 4, 8, "f16"); layer("position", "", 3, 12, "f32"); layer("object", "", 1, 4, "u32"); layer("coverage", "", 1, 4, "f32"); layer("dprev", "", 4, 8, "f16"); layer("dnext", "", 4, 8, "f16"); }
  if (S.catcher) { layer("shadow", "", 4, 8, "f16"); layer("behind", "", 4, 8, "f16"); if (o.aov_on) { layer("shadow_a", "", 4, 8, "f16"); layer("shadow_b", "", 4, 8, "f16"); layer("grey", "", 4, 8, "f16"); } }      // in this order, see resolve.hlsl
  if (out_size > 0xfffffff0ull) fail("image too large"); for (int i = 0; i < (o.denoise == "none" || !o.dn_overlap ? 1 : 2); i++) out[i] = G.buffer(out_size, L"output"); G.uav_raw(U_OUT, out[0]); for (auto &b : rb_out) b = G.readback(out_size, L"output readback"); rb_count = G.readback(256 * CNT_N * 4, L"counter readback");
  D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_TIMESTAMP, NQ, 0}; HR(G.dev->CreateQueryHeap(&qd, IID_PPV_ARGS(&qh))); rb_time = G.readback(NQ * 8, L"timestamps");
  // pipelines
  std::vector<Gpu::Job> jb; auto D = S.common_defs(); auto add = [&](const char *f, Com<ID3D12PipelineState> &p, std::vector<std::string> x = {}, std::string key = "") { Gpu::Job q; q.file = f; q.defs = D; q.defs.insert(q.defs.end(), x.begin(), x.end()); q.out = &p; q.label = f; q.extra_key = key; jb.push_back(q); };
  std::vector<std::string> cut; std::string ck; if (S.has_cut) { cut.push_back("HY_CUTOUT_FILE=\"cutout.hlsli\""); ck = read_text(S.mat_dir + "/cutout.hlsli"); }
  std::vector<std::string> vf; std::string vk; if (S.has_volume) { vf.push_back("HY_VOLUME_FILE=\"volume_mat.hlsli\""); vk = read_text(S.mat_dir + "/volume_mat.hlsli"); { auto x = vf; x.push_back("ENTRY=0"); add("volume.hlsl", p_volume, x, vk); x.back() = "ENTRY=1"; add("volume.hlsl", p_volume2, x, vk); } if (S.has_vary) add("vgrid.hlsl", p_grid, vf, vk); }
  add("clear.hlsl", p_clear); add("prepare.hlsl", p_prepare, vf, vk); auto ct = cut; std::vector<std::string> ds; if (S.has_sss) { ds.push_back("HY_SSS=1"); ct.push_back("HY_SSS=1"); add("walk.hlsl", p_walk, vf, vk); } add("args.hlsl", p_args, ds); add("trace.hlsl", p_trace, ct, ck); add("scatter.hlsl", p_scatter, {"SEMI=0"}); add("miss.hlsl", p_miss); { auto cv = cut; cv.insert(cv.end(), vf.begin(), vf.end()); if (S.has_volume) { cv.push_back("ENTRY=1"); add("shadow.hlsl", p_shadow2, cv, ck + vk); cv.back() = "ENTRY=0"; } add("shadow.hlsl", p_shadow, cv, ck + vk); } add("resolve.hlsl", p_resolve); if (o.amin) add("adapt.hlsl", p_adapt); if (S.has_semi) add("scatter.hlsl", p_scatter2, {"SEMI=1"});
  if (o.serial < 0) o.serial = o.cache_mb > 0 ? 15000.f : 4000.f;   // with the cache few hits need an evaluation, then latency matters more
  size_t nm = S.mats.size(); p_semi.resize(nm); p_fill.resize(nm); float term = (float)r.get("shadow_terminator_geometry_offset", 0.1); std::string ts = term == int(term) ? fmt("HY_TERMINATOR_OFFSET=%d.0f", int(term)) : fmt("HY_TERMINATOR_OFFSET=%.9gf", term);
  auto defs = [&](const Material &m) { return std::vector<std::string>{"HY_MATERIAL_FILE=\"" + m.file + "\"", fmt("HY_NATTR=%zu", m.attrs.size()), fmt("HY_NUV=%zu", m.uvs.size()), fmt("HY_EMISSIVE=%d", int(m.emissive)), ts}; };
  // shading groups: materials that share a shader. Without the cache a cacheable material needs its own complete shader.
  { std::vector<Scene::Group> gs; std::vector<char> in(nm, 0);
    for (auto g : S.groups) { std::erase_if(g.mats, [&](int m) { return !S.mats[m].used || (g.cached && !S.mats[m].cache_words); }); if (g.mats.empty()) continue; for (int m : g.mats) in[m] = 1; gs.push_back(g); }
    for (size_t i = 0; i < nm; i++) if (S.mats[i].used && !in[i]) { auto &m = S.mats[i]; Scene::Group g; g.file = m.file; g.mats = {(int)i}; g.cached = m.cache_words > 0; g.emissive = m.emissive; g.bevel = m.uses_bevel; g.rt = !g.cached && (m.uses_ao || m.uses_bevel); gs.push_back(g); }
    S.groups = gs; std::vector<u32> b = {(u32)gs.size()}; u32 k = 0; for (auto &g : gs) b.push_back(k), k += (u32)g.mats.size(); b.push_back(k); for (auto &g : gs) for (int m : g.mats) b.push_back(m);
    groupbuf = G.buffer(b.size() * 4, L"shading groups", false); G.put(groupbuf, 0, b.data(), b.size() * 4); G.srv_struct(H_GROUPS, groupbuf, 4);
    std::string pb = !o.clay && exists(S.mat_dir + "/params.bin") ? read_text(S.mat_dir + "/params.bin") : std::string(4, 0); params = G.buffer(pb.size(), L"material parameters", false); G.put(params, 0, pb.data(), pb.size()); G.srv_struct(H_PARAMS, params, 4); G.put_flush(); }
  p_group.resize(S.groups.size());
  for (size_t i = 0; i < S.groups.size(); i++) { auto &g = S.groups[i]; auto &m = S.mats[g.mats[0]]; std::vector<std::string> d = {"HY_MATERIAL_FILE=\"" + g.file + "\"", fmt("HY_EMISSIVE=%d", int(g.emissive)), ts, "ENTRY=0", fmt("HY_USES_RT=%d", int(g.rt)), fmt("HY_CACHE=%d", int(g.cached))};
    if (g.shared) { d.push_back("HY_SHARED=1"); d.push_back(fmt("HY_TABLE=%d", g.table)); } else { d.push_back(fmt("HY_NATTR=%zu", m.attrs.size())); d.push_back(fmt("HY_NUV=%zu", m.uvs.size())); }
    if (g.cached) { d.push_back(fmt("HY_USES_BEVEL=%d", int(g.bevel))); if (o.stats_mat) d.push_back("HY_CACHE_STATS=1"); }
    for (int q : g.mats) if (S.mats[q].sss_exit) { d.push_back("HY_SSS=1"); break; }
    add("shade_template.hlsl", p_group[i], d, read_text(S.mat_dir + "/" + g.file)); jb.back().label = "shading " + g.file + " (" + m.name + (g.mats.size() > 1 ? fmt(" and %zu more)", g.mats.size() - 1) : ")"); }
  for (size_t i = 0; i < nm; i++) { auto &m = S.mats[i]; if (!m.used || !(m.cache_words || (m.flags & MF_SEMI))) continue; std::string mk = read_text(S.mat_dir + "/" + m.file); auto d = defs(m); d.push_back(fmt("HY_USES_RT=%d", int(m.uses_ao || m.uses_bevel)));
    if (m.cache_words) { auto e = d; e.push_back("ENTRY=0"); e.push_back("HY_CACHE=2"); e.push_back(fmt("HY_USES_BEVEL=%d", int(m.uses_bevel))); if (m.sss_exit) e.push_back("HY_SSS=1"); add("shade_template.hlsl", p_fill[i], e, mk); jb.back().label = "evaluation of material " + m.name; }
    if (m.flags & MF_SEMI) { d.push_back("ENTRY=1"); add("shade_template.hlsl", p_semi[i], d, mk); jb.back().label = "shadow of material " + m.name; } }
  if (!S.o.clay) {} G.compile(jb); if (o.denoise != "none") dn_init(); u64 u, b; G.vram(u, b); LOG("[film] %dx%d (%u slots, %u per pixel); video memory in use %.0f MB of %.0f MB", w, h, nslots, per_pixel, u / 1e6, b / 1e6); if (u > b) LOG("[warn] %.0f MB more video memory than this GPU has free: buffers are moved to system memory and rendering is much slower. Try --cache-mb 512, --slots 1 or a smaller --window", (u - b) / 1e6);
}
// Coarse grids of the volumes that vary in space: one per instance and material, shared by the instances of a mesh where the shader sees no difference. Those in todo have to be computed.
void Renderer::grids(const FrameData &d, std::vector<VGrid> &g, std::vector<u32> &at, std::vector<GridJob> &todo) {
  at.assign(d.ninst, ST_NONE); std::map<u32, std::array<float, 6>> box; u64 key = 1469598103934665603ull;
  for (auto &y : d.dyn) if (S.meshes[y.mesh].vary) { std::array<float, 6> b = {FLT_MAX, FLT_MAX, FLT_MAX, -FLT_MAX, -FLT_MAX, -FLT_MAX}; const float *p = (const float *)y.pos; for (u32 i = 0; i < S.meshes[y.mesh].nv; i++) for (int k = 0; k < 3; k++) b[k] = std::min(b[k], p[3 * i + k]), b[3 + k] = std::max(b[3 + k], p[3 * i + k]);
    for (auto &q : y.steps) { const float *p = (const float *)q.first; for (u32 i = 0; i < S.meshes[y.mesh].nv; i++) for (int k = 0; k < 3; k++) b[k] = std::min(b[k], p[3 * i + k]), b[3 + k] = std::max(b[3 + k], p[3 * i + k]); } box[y.mesh] = b; }
  struct Use { u32 rec, mesh, mat, inst; }; std::map<std::array<u32, 3>, std::vector<Use>> uses; std::vector<InstRec> I;
  for (u32 i = 0; i < d.ninst; i++) {
    const u8 *q = d.bin->p + u64(i) * 136; u32 mi; memcpy(&mi, q, 4); if (mi >= S.meshes.size() || !S.meshes[mi].vary) continue; Mesh &m = S.meshes[mi]; at[i] = (u32)g.size();
    for (u32 k = 0; k < m.mats.size(); k++) { auto &t = S.mats[m.mats[k]]; VGrid r{}; r.entry = i << 8 | k; r.flags = t.vary_flags | (t.vary ? VG_VARIES : 0); r.mat = (u32)m.mats[k]; r.grids = m.grid_slot < 0 ? ST_NONE : m.grid_slot * (1 + (u32)S.grid_names.size()); if (t.vary) uses[{mi, (u32)m.mats[k], t.vary_own || t.volume_by_ray || (m.grids && m.grids->object_space) ? i : ST_NONE}].push_back({(u32)g.size(), mi, (u32)m.mats[k], i}); g.push_back(r); }
  }
  u64 room = (8u << 20) / std::max<size_t>(uses.size(), 1); const double cells = (double)std::clamp<u64>(room, 64, 1u << 13); u32 first = 0;
  for (auto &u : uses) {
    const Use &a = u.second[0]; Mesh &m = S.meshes[a.mesh]; auto f = box.find(a.mesh); const float *b = f != box.end() ? f->second.data() : m.bounds; const u8 *q = d.bin->p + u64(a.inst) * 136; InstRec R; inst_record(q, R); double e[3], v = 1, z[3]; int n[3];
    for (int k = 0; k < 3; k++) { double l = 0; for (int c = 0; c < 3; c++) { double x = ((float *)&R.o2w[c])[k]; l += x * x; } e[k] = std::max(double(b[3 + k]) - b[k], 0.0); z[k] = e[k] * std::sqrt(l); } double big = std::max({z[0], z[1], z[2], 1e-30}); for (double &x : z) x = std::max(x, big / 128), v *= x;
    const double h = std::cbrt(v / cells); for (int k = 0; k < 3; k++) n[k] = std::clamp((int)std::lround(z[k] / h), 1, 128); while (double(n[0]) * n[1] * n[2] > cells * 1.5) for (int &x : n) x = std::max(1, x * 9 / 10);
    for (auto &t : u.second) { VGrid &r = g[t.rec]; float *lo = &r.lo.x, *iv = &r.inv.x, *gs = &r.gs.x, *gl = &r.gl.x; for (int k = 0; k < 3; k++) { double s = std::max(e[k], 1e-20) * 1.0001; lo[k] = float(b[k] - s * .00005); iv[k] = float(n[k] / s); gs[k] = m.tex[k]; gl[k] = m.tex[3 + k]; } r.first = first; r.dims = n[0] | n[1] << 8 | n[2] << 16; }
    todo.push_back({a.rec, u32(n[0] * n[1] * n[2]), {}}); first += todo.back().cells; key = hash64(&g[a.rec], sizeof(VGrid), key); auto &mt = S.mats[a.mat]; if (m.grid_slot >= 0) for (int x : mt.grids) { u32 k = 1 + x; const GridRec &r = grid_rec[g[a.rec].grids + k]; if (r.tex) todo.back().voxels.push_back({k, u32(r.dims.x * r.dims.y * r.dims.z)}); } if (mt.vary_own || (m.grids && m.grids->object_space)) { key = hash64(&R, sizeof R, key); if (S.motion) key = hash64(&d.frame, sizeof d.frame, key); if (S.ninstattr) key = hash64(d.instattr + u64(a.inst) * S.ninstattr * 16, S.ninstattr * 16, key); } for (int x : mt.values) key = hash64(&d.values[x * 4], 16, key);
  }
  key = hash64(&grid_rev, 8, key); if (key == grid_key) todo.clear(); grid_key = key;
}
// The textures of the grids of this frame. Only the frame that starts uses them, see prepare().
void Renderer::grid_textures(const FrameData &d) {
  const u32 N = 1 + (u32)S.grid_names.size(); const u64 count = u64(S.ngridmesh) * N; if (count > H_COUNT - H_GRIDTEX) fail("%u volumes with grids of %u names, that is too many", S.ngridmesh, N - 1); const bool first = grid_rec.empty(); bool any = first;
  if (first) { grid_rec.assign(count, GridRec{}); grid_tex.resize(count); grid_size.resize(count); grid_buf = G.buffer(count * sizeof(GridRec), L"grids", false); G.srv_struct(H_GRID, grid_buf, sizeof(GridRec)); }
  auto set = [&](Mesh &m, const Grids &g) {
    any = true; const u32 base = m.grid_slot * N; for (u32 k = 0; k < N; k++) grid_rec[base + k] = GridRec{}; memcpy(m.tex, g.tex, 24);
    for (auto &b : g.blocks) {
      const u32 i = base + 1 + b.name; auto &t = grid_tex[i]; auto &z = grid_size[i]; const bool fit = t && t->GetDesc().Format == b.format && z[0] >= b.dims[0] && z[1] >= b.dims[1] && z[2] >= b.dims[2];
      if (!fit) {
        for (int k = 0; k < 3; k++) z[k] = m.dynamic ? std::max(z[k], (b.dims[k] + 15) & ~15u) : b.dims[k];      // room to grow, so that not every frame makes new ones
        if (t) G.flush(); t.Reset(); D3D12_HEAP_PROPERTIES h{D3D12_HEAP_TYPE_DEFAULT}; D3D12_RESOURCE_DESC q{}; q.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D; q.Width = z[0]; q.Height = z[1]; q.DepthOrArraySize = (UINT16)z[2]; q.MipLevels = 1; q.Format = b.format; q.SampleDesc.Count = 1;
        if (FAILED(G.dev->CreateCommittedResource(&h, D3D12_HEAP_FLAG_NONE, &q, D3D12_RESOURCE_STATE_COMMON, 0, IID_PPV_ARGS(&t)))) fail("no memory for a volume of %u x %u x %u voxels (mesh %s)", z[0], z[1], z[2], m.name.c_str());
        D3D12_SHADER_RESOURCE_VIEW_DESC v{}; v.Format = b.format; v.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D; v.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING; v.Texture3D.MipLevels = 1; G.dev->CreateShaderResourceView(t.Get(), &v, G.cpu(H_GRIDTEX + i));
      }
      G.put_texture3d(t.Get(), z[0], z[1], z[2], b.bytes, b.data, b.dims[0], b.dims[1], b.dims[2]);
      GridRec &r = grid_rec[i]; float *f = &r.m[0].x; for (int k = 0; k < 12; k++) f[k] = float(double(b.m[k]) * b.dims[k / 4] / z[k / 4]); r.dims = {float(z[0]), float(z[1]), float(z[2])}; r.tex = i | GRID_ON | (b.color ? GRID_COLOR : 0) | (b.alpha ? GRID_ALPHA : 0) | (g.object_space ? GRID_OBJECT_SPACE : 0);
    } };
  std::vector<u8> has(S.meshes.size(), 0); for (auto &y : d.dyn) if (y.grids) { set(S.meshes[y.mesh], *y.grids); has[y.mesh] = 1; }
  if (first) for (size_t i = 0; i < S.meshes.size(); i++) if (S.meshes[i].grids && !has[i]) set(S.meshes[i], *S.meshes[i].grids);
  if (first) for (auto &m : S.meshes) if (m.grids) m.grids->own.clear();
  if (any) { G.put(grid_buf, 0, grid_rec.data(), count * sizeof(GridRec)); G.put_flush(); grid_rev++; }
}
void Renderer::upload(FrameData &d, FrameData *next, Slot &s) {
  // Everything that changes per frame goes through one upload buffer; the copies run at the start of the frame.
  if (d.swaps() || !S.world_base) { G.flush(); S.frame_world(d); if (!S.moves) S.frame_images(d); }
  if (S.moves) { if (next) { if (next->j.has("images")) { G.flush(); S.frame_images(*next); } S.displace_frame(*next); } S.frame_images(d); S.displace_frame(d); }
  u32 n = d.ninst; bool hist_ok = last_frame == d.frame - 1 && last_id >= 0; int cur = hist_ok ? (last_id + 1) % 3 : 0; if (!o.aov_on) cur = 0;
  std::vector<VGrid> vg; std::vector<u32> va; s.grids.clear(); if (S.has_vary && S.ngridmesh) grid_textures(d); if (S.has_vary) grids(d, vg, va, s.grids);
  u64 size = 65536 + vg.size() * sizeof(VGrid) + va.size() * 4 + 512 + d.lamps.size() * sizeof(LampRec) + 256 + sizeof(FrameCB) + S.mesh_rec.size() * sizeof(MeshRec) + d.values.size() * 4 + u64(n) * (sizeof(InstRec) + 128 + 96 + 4 + S.ninstattr * 16) + 4096 * 8 + (S.catcher ? u64(n) * 64 + sizeof(FrameCB) + 512 : 0); auto dyn_size = [&](FrameData &q, bool all) { u64 z = 0; for (auto &y : q.dyn) { auto &m = S.meshes[y.mesh]; z += ((u64(m.nv) * m.stride() + 255) & ~255ull) + (all && m.kind ? m.nbox() * 24 + 512 : 0) + (all ? ((u64(m.nt) * 12 + 255) & ~255ull) + y.tan.size() * ((std::max(u64(m.nt) * 24, u64(m.nv) * 12) + 255) & ~255ull) : 0); } return z; }; size += dyn_size(d, true); u64 msize = S.motion ? motion_size(d) : 0; if (msize) { size += msize + S.local_de.size() * 64 + 1024; for (auto &y : d.dyn) if (!y.steps.empty()) size += u64(S.meshes[y.mesh].nt) * 24 + 256; } if (next && o.aov_on) size += dyn_size(*next, false);
  if (!s.up || s.up.size < size) s.up = G.upload(size + size / 8, L"frame upload"); s.at = 0; s.copies.clear(); auto take = [&](u64 k) { u64 a = s.at; s.at = (s.at + k + 255) & ~255ull; if (s.at > s.up.size) fail("internal: frame upload buffer too small"); return a; };
  auto copy = [&](const Buffer &b, u64 off, const void *p, u64 k) { u64 a = take(k); parallel((i64)k, 8 << 20, [&](i64 x, i64 y) { memcpy(s.up.map + a + x, (const u8 *)p + x, y - x); }); s.copies.push_back({b.r.Get(), off, a, k}); };
  if (n > cap_inst) { G.flush(); cap_inst = n + n / 4 + 16; auto mk = [&](Buffer &b, u32 slot, u32 st, u64 cnt) { b = G.buffer(cnt * st, L"instances", false); G.srv_struct(slot, b, st); }; mk(inst, H_INST, sizeof(InstRec), cap_inst); mk(xprev, H_XPREV, 16, u64(cap_inst) * 3); mk(xnext, H_XNEXT, 16, u64(cap_inst) * 3); mk(instkey, H_INSTKEY, 4, cap_inst); tdesc = G.buffer(u64(cap_inst) * 64, L"tlas instances", false); if (S.need_noomm) tdesc2 = G.buffer(u64(cap_inst) * 64, L"tlas instances 2", false); if (S.catcher) tdesc3 = G.buffer(u64(cap_inst) * 64, L"tlas instances 3", false);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in{}; in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL; in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE; in.NumDescs = cap_inst; in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pi{}; G.dev->GetRaytracingAccelerationStructurePrebuildInfo(&in, &pi); auto AS = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    tlas = G.buffer(pi.ResultDataMaxSizeInBytes, L"TLAS", true, AS); G.srv_tlas(H_TLAS, tlas.va()); if (S.need_noomm) { tlas2 = G.buffer(pi.ResultDataMaxSizeInBytes, L"TLAS without OMM", true, AS); G.srv_tlas(H_TLAS_NOOMM, tlas2.va()); } if (S.catcher) { tlas3 = G.buffer(pi.ResultDataMaxSizeInBytes, L"TLAS of the shadow catchers", true, AS); G.srv_tlas(H_TLAS_CATCH, tlas3.va()); } u64 sc = (pi.ScratchDataSizeInBytes + 255) & ~255ull; tscratch_step = sc; for (auto &m : S.meshes) if (m.dynamic) sc = std::max(sc, m.scratch); tscratch = G.buffer(sc + tscratch_step * (S.catcher ? 2 : 1), L"TLAS scratch"); }
  for (auto &y : d.dyn) { auto &m = S.meshes[y.mesh]; if (!m.kind) continue; std::vector<const float *> K; for (auto &q : y.steps) K.push_back((const float *)q.first); if (K.empty()) K.push_back((const float *)y.pos); u64 b = take(m.nbox() * 24); S.hair_boxes(y.mesh, K, (float *)(s.up.map + b), m.bounds); s.copies.push_back({m.boxes.r.Get(), 0, b, m.nbox() * 24}); }
  std::vector<float> box; if (msize) {
    if (!mbuf || mbuf.size < msize) { G.flush(); mbuf = G.buffer(msize + msize / 4, L"motion", false); G.srv_raw(H_MOTION, mbuf); }
    u64 a = take(msize); motion_data(d, s.up.map + a, box); s.copies.push_back({mbuf.r.Get(), 0, a, msize}); auto de = S.local_de;
    for (auto &y : d.dyn) if (!y.steps.empty() && !S.meshes[y.mesh].kind) { auto &m = S.meshes[y.mesh]; u64 b = take(u64(m.nt) * 24); motion_boxes(y, (float *)(s.up.map + b)); s.copies.push_back({m.boxes.r.Get(), 0, b, u64(m.nt) * 24}); for (size_t i = 0; i < de.size(); i++) if (S.local_list[i] == y.mesh) { de[i].AccelerationStructure = m.box_blas.va(); de[i].Flags = 0; } }
    if (!d.dyn.empty()) copy(S.local_desc, 0, de.data(), de.size() * 64); }
  if (!vg.empty()) {
    u64 a = 0, b = 0; for (auto &x : s.grids) a += x.cells, b = std::max<u64>(b, x.cells);
    if (!vgrid || vgrid.size < vg.size() * sizeof(VGrid) || vginst.size < va.size() * 4) { G.flush(); vgrid = G.buffer((vg.size() + vg.size() / 4) * sizeof(VGrid), L"volume grids", false); G.srv_struct(H_VGRID, vgrid, sizeof(VGrid)); vginst = G.buffer((va.size() + va.size() / 4 + 4) * 4, L"volume grids of instances", false); G.srv_struct(H_VGINST, vginst, 4); }
    if (a && (!vgcell || vgcell.size < a * 16)) { G.flush(); vgcell = G.buffer(a * 16, L"volume cells"); G.srv_struct(H_VGCELL, vgcell, 16); G.uav_struct(U_VGCELL, vgcell, 16); } if (b && (!vgtmp || vgtmp.size < b * 48 + 16)) { G.flush(); vgtmp = G.buffer(b * 48 + 16, L"volume cells 2"); G.uav_struct(U_VGTMP, vgtmp, 16); }
    copy(vgrid, 0, vg.data(), vg.size() * sizeof(VGrid)); copy(vginst, 0, va.data(), va.size() * 4); }
  // instances
  const u8 *src = d.bin->p, *nx = next && next->ninst == n && o.aov_on ? next->bin->p : nullptr; u64 ai = take(u64(n) * sizeof(InstRec)), at = take(u64(n) * 64), a2 = S.need_noomm ? take(u64(n) * 64) : 0, a3 = S.catcher ? take(u64(n) * 64) : 0, ap = take(u64(n) * 48), an = take(u64(n) * 48); InstRec *R = (InstRec *)(s.up.map + ai); auto *T = (D3D12_RAYTRACING_INSTANCE_DESC *)(s.up.map + at), *T2 = (D3D12_RAYTRACING_INSTANCE_DESC *)(s.up.map + a2), *T3 = (D3D12_RAYTRACING_INSTANCE_DESC *)(s.up.map + a3);
  parallel(n, 1024, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) {
    const u8 *q = src + i * 136; InstRec r; double D = inst_record(q, r); if (r.mesh >= S.meshes.size()) fail("frame %d: instance %lld refers to mesh %u", d.frame, (long long)i, r.mesh);
    R[i] = r; Mesh &me = S.meshes[r.mesh]; D3D12_RAYTRACING_INSTANCE_DESC t{}; memcpy(t.Transform, r.o2w, 48); t.InstanceID = (UINT)i; u32 hidden; memcpy(&hidden, q + 128, 4); t.InstanceMask = D != 0 && me.blas ? 255 & ~hidden : 0; if (S.has_volume && t.InstanceMask) t.InstanceMask = (me.surface ? 127 & ~hidden : 0) | (me.volume ? VOLUME_MASK : 0); t.AccelerationStructure = me.blas; bool way = !box.empty() && box[6 * i] <= box[6 * i + 3]; if (way) { const float *b = &box[6 * i]; memset(t.Transform, 0, 48); for (int k = 0; k < 3; k++) t.Transform[k][k] = b[3 + k] - b[k], t.Transform[k][3] = b[k]; t.AccelerationStructure = S.box_blas.va(); } else if (me.kind) t.InstanceContributionToHitGroupIndex = HIT_BOXES; if (me.volume && me.omm_index) t.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS; T[i] = t;
    if (S.catcher) { auto u = t; if (!(hidden & INST_CATCHER)) u.InstanceMask = 0; else if (me.volume) fail("frame %d: mesh %s is a shadow catcher with a volume", d.frame, me.name.c_str()); T3[i] = u; }
    if (S.need_noomm) { if (me.omm_index && !way) t.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS; T2[i] = t; }
    bool same = hist_ok; memcpy(s.up.map + ap + i * 48, same ? q + 76 : q + 28, 48); bool ok = nx && !memcmp(nx + i * 136, q, 4); memcpy(s.up.map + an + i * 48, ok ? nx + i * 136 + 28 : q + 28, 48); } });
  s.copies.push_back({inst.r.Get(), 0, ai, u64(n) * sizeof(InstRec)}); s.copies.push_back({tdesc.r.Get(), 0, at, u64(n) * 64}); if (S.need_noomm) s.copies.push_back({tdesc2.r.Get(), 0, a2, u64(n) * 64}); if (S.catcher) s.copies.push_back({tdesc3.r.Get(), 0, a3, u64(n) * 64}); s.copies.push_back({xprev.r.Get(), 0, ap, u64(n) * 48}); s.copies.push_back({xnext.r.Get(), 0, an, u64(n) * 48}); s.ninst = n;
  if (o.cache_mb > 0) { // cache keys: an instance that moves or deforms gets key 0 (never cached) or, with --cache-moving, a new key every frame
    std::vector<u32> K(n), M(S.mats.size()); std::map<int, u64> pic; if (d.j.has("images")) for (auto &x : d.j["images"].a) { auto &f = x["key"].str(); pic[x["index"].i()] = hash64(f.data(), f.size(), 5); } parallel(n, 1024, [&](i64 a, i64 b) { for (i64 i = a; i < b; i++) { const u8 *q = src + i * 136; u32 me; memcpy(&me, q, 4); bool mv = S.meshes[me].dynamic || memcmp(q + 28, q + 76, 48); u64 h = hash64(q, 76); h = hash64(q + 124, 4, h); if (S.ninstattr) h = hash64(d.instattr + u64(i) * S.ninstattr * 16, S.ninstattr * 16, h); if (S.meshes[me].dynamic) h = hash64(&uploads, sizeof uploads, h); h ^= h >> 32; K[i] = S.meshes[me].kind || (mv && !o.cache_moving) || (!box.empty() && box[6 * i] <= box[6 * i + 3]) ? 0 : u32(h) | 1u; } });
    for (size_t i = 0; i < M.size(); i++) { u64 h = 7; for (int v : S.mats[i].values) h = hash64(&d.values[v * 4], 16, h); if (!pic.empty()) for (int v : S.mats[i].images) { auto q = pic.find(v); if (q != pic.end()) h = hash64(&q->second, 8, h); } M[i] = u32(h ^ h >> 32); } copy(instkey, 0, K.data(), u64(n) * 4); copy(matkey, 0, M.data(), M.size() * 4); }
  // deforming meshes: positions of three consecutive frames are kept for the motion layers
  auto recs = S.mesh_rec; for (auto &y : d.dyn) { auto &m = S.meshes[y.mesh]; auto &g = S.geo[m.geo]; MeshRec &r = recs[y.mesh]; r.pos = m.pos[cur]; r.pos_prev = hist_ok && o.aov_on ? m.pos[(cur + 2) % 3] : r.pos; r.pos_next = next && o.aov_on ? m.pos[(cur + 1) % 3] : r.pos; if (!(hist_ok && o.aov_on && next_loaded == d.frame)) copy(g, r.pos, y.pos, u64(m.nv) * m.stride()); if (y.nrm) copy(g, r.nrm, y.nrm, u64(m.nt) * 12); for (auto &t : y.tan) { auto f = m.streams.find(t.first); if (f != m.streams.end()) copy(g, f->second.off, t.second, t.first.rfind("attr:", 0) == 0 ? u64(m.nv) * f->second.bytes : u64(m.nt) * 24); } }
  if (next && o.aov_on) { for (auto &y : next->dyn) { auto &m = S.meshes[y.mesh]; copy(S.geo[m.geo], m.pos[(cur + 1) % 3], y.pos, u64(m.nv) * m.stride()); } next_loaded = next->frame; } else next_loaded = -1;
  if (!d.dyn.empty()) copy(S.mesh_buf, 0, recs.data(), recs.size() * sizeof(MeshRec)); s.cur = cur;
  // camera, values, constants
  u64 cs = d.cam.steps.size() * 4; if (!cam || cam.size < cs) { G.flush(); cam = G.buffer(std::max<u64>(cs, 4096), L"camera", false); G.srv_struct(H_CAM, cam, 16); } copy(cam, 0, d.cam.steps.data(), cs); u64 vs = std::max<u64>(d.values.size() * 4, 16); if (!vals || vals.size < vs) { G.flush(); vals = G.buffer(vs, L"values", false); G.srv_struct(H_VALUES, vals, 16); } if (!d.values.empty()) copy(vals, 0, d.values.data(), d.values.size() * 4);
  if (S.ninstattr && n) { u64 z = u64(n) * S.ninstattr * 16; if (!instattr || instattr.size < z) { G.flush(); instattr = G.buffer(z + z / 4, L"instance attributes", false); G.srv_struct(H_INSTATTR, instattr, 16); } copy(instattr, 0, d.instattr, z); }
  if (!d.lamps.empty()) copy(lamps, 0, d.lamps.data(), d.lamps.size() * sizeof(LampRec));
  FrameCB c = S.cb; c.w = w; c.h = h; c.full_w = full_w; c.full_h = full_h; c.crop_x = (float)x0; c.crop_y = (float)y0; c.spp = o.amin ? o.amin : o.spp; c.sample_base = u32((o.spf_offset >= 0 ? o.spf_offset : d.frame) * u64(o.amin ? o.amax : o.spp) & 0xfffff); c.nslots = nslots; c.slots_per_pixel = per_pixel; u32 sd = (u32)o.seed; sd = (sd ^ 61) ^ (sd >> 16); c.seed = o.seed ? sd * 0x27d4eb2d : 0; c.viewplane = {d.cam.vp[0], d.cam.vp[1], d.cam.vp[2], d.cam.vp[3]}; c.cam_near = d.cam.clip[0]; c.cam_far = d.cam.clip[1]; c.focus = d.cam.focus; c.aperture = d.cam.aperture; c.blade_rot = d.cam.rotation; c.blade_ratio = d.cam.ratio; c.cache_p1 = o.cache_p1; c.cache_p2 = o.cache_p2; c.cache_q1 = o.cache_q1; c.cache_q2 = o.cache_q2; c.cache_age = uploads & 15u; c.blades = d.cam.blades; c.cam_steps = u32(d.cam.steps.size() / 8); c.frame = d.frame; c.flags = (o.aov_on ? FF_AOV : 0) | (o.no_cutout ? FF_NO_CUTOUT : 0) | (S.rayvis ? FF_RAYVIS : 0) | (S.clear ? FF_CLEAR : 0) | (S.shutter ? FF_SHUTTER : 0) | (S.rolling >= 0 ? FF_ROLLING : 0) | (!S.catcher ? 0 : S.catch_apart ? FF_CATCH_APART : S.clear ? 0 : FF_CATCH_OVER); c.clear_alpha2 = S.clear_glass;
  c.ninstattr = S.ninstattr; c.nlamp = (u32)d.lamps.size(); if (c.nlamp) c.light_flags |= 8; light_tree_root(c, d); if (!c.nlamp && !(c.light_flags & 128)) c.light_flags &= ~16u;   // nothing to choose instead of the map
  // Clamping with many lamps: tree_prob() takes them for one node and says far too little (8 % darker with 60 lamps and a limit of 1), while Hayate's own choice is close to that of a deep tree (+.7 %)
  if (c.lt_count > 4) { c.light_flags |= 512; if (!S.env_differ) c.light_flags &= ~16u; }
  frame_camera(c, d.cam); s.cb_at = take(sizeof c); memcpy(s.up.map + s.cb_at, &c, sizeof c); s.cb = c; if (S.catcher) { c.flags = (c.flags & ~FF_AOV) | FF_CATCH_PASS; s.cb_again = take(sizeof c); memcpy(s.up.map + s.cb_again, &c, sizeof c); } last_frame = d.frame; last_id = cur; uploads++;
}
// The next frame's upload buffer is filled on another thread while the GPU traces this one. Nothing the GPU uses is touched: when a buffer would have to grow, render() does it later.
bool Renderer::prepare_ahead(FrameData &d, FrameData *next) {
  if (S.moves && !d.dyn.empty()) return false;   // displacement needs the GPU
  if (d.swaps() || !S.world_base) return false;   // textures that the GPU may be reading
  if (S.has_vary) return false;   // the grids of the volumes are still in use
  if (S.motion && (!mbuf || motion_size(d) > mbuf.size)) return false;
  if (S.ninstattr && instattr.size < u64(d.ninst) * S.ninstattr * 16) return false;
  Slot &s = slots[islot % 2]; if (G.fence->GetCompletedValue() < s.done || d.ninst > cap_inst || !cam || cam.size < d.cam.steps.size() * 4 || !vals || vals.size < d.values.size() * 4) return false;
  upload(d, next, s); ready = &d; return true;
}
void Renderer::stamp(ID3D12GraphicsCommandList4 *c, int what) { if (!o.stats || nq >= NQ - 2) return; c->EndQuery(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, nq); qtag[nq++] = what; }
void Renderer::collect() { if (!nq) return; for (u32 i = 0; i + 1 < nq; i++) if (qtag[i] >= 0) { u64 *q = (u64 *)rb_time.map; double t = double(q[i + 1] - q[i]) / G.freq; if (qtag[i] >= T_N + (int)mat_time.size()) { fill_time[qtag[i] - T_N - mat_time.size()] += t; pass_time[T_FILL] += t; } else if (qtag[i] >= T_N) { mat_time[qtag[i] - T_N] += t; pass_time[T_SHADE] += t; } else pass_time[qtag[i]] += t; } nq = 0; }
void Renderer::accel(ID3D12GraphicsCommandList4 *c, FrameData &d, Slot &s) {
  for (auto &y : d.dyn) {
    if (!y.steps.empty() && !S.meshes[y.mesh].kind) { Mesh &m = S.meshes[y.mesh]; D3D12_RAYTRACING_GEOMETRY_DESC g; D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC b{}; motion_inputs(g, b.Inputs, m.nt, m.boxes.va()); b.DestAccelerationStructureData = m.box_blas.va(); b.ScratchAccelerationStructureData = tscratch.va(); c->BuildRaytracingAccelerationStructure(&b, 0, nullptr); G.uav_barrier(c); m.age = 0; continue; }
    Mesh &m = S.meshes[y.mesh]; D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC t; D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC l; auto g = S.geometry(m, t, l); if (!m.kind) { t.VertexBuffer.StartAddress = S.geo[m.geo].va() + m.pos[s.cur]; if (!m.omm_index) g.Triangles = t; } bool full = m.age == 0 || m.age % 24 == int(y.mesh % 24);
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC b{}; b.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL; b.Inputs.NumDescs = 1; b.Inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; b.Inputs.pGeometryDescs = &g; b.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE; if (m.omm_index) b.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DISABLE_OMMS;
    b.DestAccelerationStructureData = m.blas; b.ScratchAccelerationStructureData = tscratch.va(); if (!full) { b.Inputs.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE; b.SourceAccelerationStructureData = m.blas; } m.age++; c->BuildRaytracingAccelerationStructure(&b, 0, nullptr); G.uav_barrier(c);
  }
  if (!d.dyn.empty()) for (size_t i = 0; i < S.local_list.size(); i++) if (S.meshes[S.local_list[i]].dynamic) { D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC b{}; b.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL; b.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE; b.Inputs.NumDescs = 1; b.Inputs.InstanceDescs = S.local_desc.va() + i * 64; b.DestAccelerationStructureData = S.local_tlas.va() + i * S.local_rs; b.ScratchAccelerationStructureData = tscratch.va(); c->BuildRaytracingAccelerationStructure(&b, 0, nullptr); G.uav_barrier(c); }
  for (int k = 0; k < 3; k++) { if (k == 1 ? !S.need_noomm : k == 2 && !S.catcher) continue; D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC b{}; b.Inputs.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL; b.Inputs.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE; b.Inputs.NumDescs = s.ninst; b.Inputs.InstanceDescs = (k == 2 ? tdesc3 : k ? tdesc2 : tdesc).va(); b.DestAccelerationStructureData = (k == 2 ? tlas3 : k ? tlas2 : tlas).va(); b.ScratchAccelerationStructureData = tscratch.va() + k * tscratch_step; c->BuildRaytracingAccelerationStructure(&b, 0, nullptr); } G.uav_barrier(c);
}
void Renderer::iteration(ID3D12GraphicsCommandList4 *c) {
  auto cst = [&](u32 a) { c->SetComputeRoot32BitConstant(0, a, 0); }; const auto UA = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, IA = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT; auto ind = [&](u64 off) { c->ExecuteIndirect(G.sig_dispatch.Get(), 1, args.r.Get(), off, 0, 0); };
  auto prep = [&](u32 mode) { G.transition(c, args, IA, UA); c->SetPipelineState(p_args.Get()); cst(mode); c->Dispatch(1, 1, 1); G.uav_barrier(c); G.transition(c, args, UA, IA); };
  stamp(c, T_PREPARE); c->SetPipelineState(p_prepare.Get()); ind(ARG_PREPARE); G.uav_barrier(c); prep(0);
  stamp(c, T_TRACE); c->SetPipelineState(p_trace.Get()); ind(ARG_TRACE); G.uav_barrier(c);
  if (S.has_volume) { stamp(c, T_VOLUME); c->SetPipelineState(p_volume.Get()); ind(ARG_TRACE); G.uav_barrier(c); prep(8); c->SetPipelineState(p_volume2.Get()); cst(0); ind(ARG_VOLQ); G.uav_barrier(c); }
  stamp(c, T_SORT); prep(1); c->SetPipelineState(p_scatter.Get()); ind(ARG_TRACE); G.uav_barrier(c);
  stamp(c, T_SHADE); c->SetPipelineState(p_miss.Get()); c->ExecuteIndirect(G.sig_material.Get(), 1, args.r.Get(), ARG_MAT + 20 * S.mats.size(), 0, 0);
  // light materials first, all at once, then the heavy ones one after the other: overlapping big shaders evict each other from the instruction cache
  auto run = [&](std::vector<Com<ID3D12PipelineState>> &ps, size_t arg, int tag, auto cost) { bool one = o.serial > 0;
    for (int h = 0; h < 2; h++) for (size_t i = 0; i < ps.size(); i++) if (ps[i] && (one && cost(i) >= o.serial) == (h == 1)) { if (h || o.stats_mat) G.uav_barrier(c); if (o.stats_mat) stamp(c, tag + (int)i); c->SetPipelineState(ps[i].Get()); c->ExecuteIndirect(G.sig_material.Get(), 1, args.r.Get(), ARG_MAT + 20 * (arg + i), 0, 0); } G.uav_barrier(c); };
  run(p_group, 0, T_N, [&](size_t i) { auto &g = S.groups[i]; return g.cached ? 0 : S.mats[g.mats[0]].cost; });
  if (o.cache_mb > 0) { stamp(c, T_FILL); prep(5); run(p_fill, S.mats.size() + 1, T_N + (int)S.mats.size(), [&](size_t i) { return S.mats[i].cost; }); }
  if (S.has_sss) { stamp(c, T_WALK); prep(7); c->SetPipelineState(p_walk.Get()); ind(ARG_WALK); G.uav_barrier(c); }
  stamp(c, T_SHADOW); prep(2); c->SetPipelineState(p_shadow.Get()); cst(0); ind(ARG_SHADOW); G.uav_barrier(c); if (S.has_volume) { prep(8); c->SetPipelineState(p_shadow2.Get()); cst(0); ind(ARG_VOLQ); G.uav_barrier(c); }
  // one step through semi transparent surfaces; rays that go on wait for the next iteration
  if (S.has_semi) { stamp(c, T_SEMI); prep(4); c->SetPipelineState(p_scatter2.Get()); ind(ARG_SEMI); G.uav_barrier(c); for (size_t i = 0; i < p_semi.size(); i++) if (p_semi[i]) { c->SetPipelineState(p_semi[i].Get()); c->ExecuteIndirect(G.sig_material.Get(), 1, args.r.Get(), ARG_MAT + 20 * i, 0, 0); } G.uav_barrier(c); }
}
// Adaptive sampling: after the first o.amin samples every pixel gets its own number, o.amin to o.amax, o.spp on average.
void Renderer::ask_samples(int frame, const std::function<void(ID3D12GraphicsCommandList4 *)> &bind) {
  const auto UA = D3D12_RESOURCE_STATE_UNORDERED_ACCESS; auto step = [&](ID3D12GraphicsCommandList4 *c, u32 a, float k = 0) { u32 v[4] = {a, 0, (u32)o.amin, (u32)o.amax}; memcpy(&v[1], &k, 4); c->SetComputeRoot32BitConstants(0, 4, v, 0); c->Dispatch((w + 7) / 8, (h + 7) / 8, 1); G.uav_barrier(c); };
  hydn::Kept back; float rows[12] = {}; const bool seen = dn && !o.dn_overlap && dn->kept(back) && back.frame == frame - 1 && back.cam.kind < 2;      // what the denoiser left of the noise in the frame before
  if (seen) { for (int i = 0; i < 4; i++) rows[i] = back.cam.w2p[i], rows[4 + i] = back.cam.w2p[4 + i], rows[8 + i] = back.cam.w2p[12 + i]; u32 k = 0; for (auto *r : {back.place, back.light, back.guide, back.clean}) { Buffer b; b.r = r; b.size = r->GetDesc().Width; G.uav_raw(U_BACK + k++, b); } }
  { auto &L = G.begin(); auto *c = L.c.Get(); bind(c); c->SetComputeRoot32BitConstants(2, 12, rows, 0); D3D12_WRITEBUFFERIMMEDIATE_PARAMETER z[1026]; for (u32 i = 0; i < 1026; i++) z[i] = {ahist.va() + i * 4, 0}; G.transition(c, ahist, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST); c->WriteBufferImmediate(1026, z, nullptr); G.transition(c, ahist, D3D12_RESOURCE_STATE_COPY_DEST, UA);
    c->SetPipelineState(p_adapt.Get()); for (u32 a = 0; a < 5; a++) step(c, a, seen ? adapt_ratio : 0); G.transition(c, ahist, UA, D3D12_RESOURCE_STATE_COPY_SOURCE); c->CopyBufferRegion(rb_ahist.r.Get(), 0, ahist.r.Get(), 0, 4104); G.wait(G.submit(L)); }
  const u32 *hs = (const u32 *)rb_ahist.map; if (hs[1024]) adapt_ratio = std::exp2(float(double(hs[1025]) / hs[1024] / 4 - 20)) * .28f;      // .28: the square of one normal number has a mean logarithm of log2(.28)
  double np = double(w) * h; auto mean = [&](double k) { double s = 0; for (int i = 0; i < 1024; i++) s += hs[i] * std::clamp(k * std::exp2((i + .5) / 32 - 20), (double)o.amin, (double)o.amax); return s / np; };
  double lo = 1e-3, hi = 1e9; for (int i = 0; i < 80; i++) { double m = std::sqrt(lo * hi); (mean(m) < o.spp ? lo : hi) = m; } adapt_k = lo;
  auto &L = G.begin(); auto *c = L.c.Get(); bind(c); c->SetPipelineState(p_adapt.Get()); step(c, 5, (float)lo); G.transition(c, args, D3D12_RESOURCE_STATE_COMMON, UA); c->SetPipelineState(p_args.Get()); c->SetComputeRoot32BitConstant(0, 6, 0); c->Dispatch(1, 1, 1); G.uav_barrier(c); G.submit(L);
}
void Renderer::render(FrameData &d, FrameData *next, const std::function<void()> &started) {
  double t0 = now(); Slot &s = slots[islot++ % 2]; G.wait(s.done); if (ready != &d) upload(d, next, s); ready = nullptr; double t1 = now(); memset(pass_time, 0, sizeof pass_time); mat_time.assign(S.mats.size(), 0); fill_time = mat_time; u64 va = s.up.va() + s.cb_at; auto bindcb = [&](ID3D12GraphicsCommandList4 *c) { c->SetComputeRootConstantBufferView(1, va); };
  { auto &L = G.begin(); auto *c = L.c.Get(); for (auto &x : s.copies) c->CopyBufferRegion(x.dst, x.off, s.up.r.Get(), x.src, x.n); G.submit(L); }
  { auto &L = G.begin(); auto *c = L.c.Get(); bindcb(c); stamp(c, T_ACCEL); accel(c, d, s);
    if (!s.grids.empty()) c->SetPipelineState(p_grid.Get());
    for (auto &x : s.grids) { auto pass = [&](u32 k, u32 a, u32 n) { u32 pc[4] = {x.rec, x.cells, k, a}, m = (n + 63) / 64; c->SetComputeRoot32BitConstants(0, 4, pc, 0); c->Dispatch(std::min(m, 16384u), (m + 16383) / 16384, 1); G.uav_barrier(c); }; pass(0, 0, x.cells); pass(1, 0, x.cells); for (auto &v : x.voxels) pass(3, v.first, v.second); pass(2, 0, x.cells); pass(4, 0, x.cells); }
    c->SetPipelineState(p_clear.Get()); c->SetComputeRoot32BitConstant(0, 0, 0); c->SetComputeRoot32BitConstant(0, 0, 1); c->Dispatch((nslots + 63) / 64, 1, 1); c->SetPipelineState(p_args.Get()); c->SetComputeRoot32BitConstant(0, 3, 0); c->Dispatch(1, 1, 1); stamp(c, -1); if (o.stats) c->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nq, rb_time.r.Get(), 0); s.done = G.submit(L); if (o.stats) { G.wait(s.done); collect(); } }
  if (started) started();
  // keep two submissions in flight; each is sized to stay well below the driver time-out
  std::deque<std::pair<u64, int>> fly; int ring = 0; bool done = false; double tb = now(); u32 iters = 0, left0 = 0, it0 = 0; u32 *cnt = (u32 *)rb_count.map; memset(cnt, 0, 256 * CNT_N * 4); u32 last[CNT_N] = {}; double gpu_t0 = now();
  const int stages = (o.amin ? 2 : 1) + (S.catcher ? 1 : 0);
  for (int stage = 0; stage < stages; stage++) {
  if (stage) { for (auto &f : fly) G.wait(f.first); fly.clear();
    if (S.catcher && stage == stages - 1) {      // shadow catchers: the samples that saw one once more, without the other objects
      va = s.up.va() + s.cb_again; auto &L = G.begin(); auto *c = L.c.Get(); bindcb(c); c->SetPipelineState(p_clear.Get()); c->SetComputeRoot32BitConstant(0, 0, 0); c->SetComputeRoot32BitConstant(0, 1, 1); c->Dispatch((nslots + 63) / 64, 1, 1); G.uav_barrier(c);
      G.transition(c, args, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS); c->SetPipelineState(p_args.Get()); c->SetComputeRoot32BitConstant(0, 6, 0); c->Dispatch(1, 1, 1); G.uav_barrier(c); G.submit(L);
    }
    else ask_samples(d.frame, bindcb); done = false; iters = left0 = it0 = 0; tb = now(); }
  while (!done) {
    while (fly.size() < (o.stats ? 1u : 2u)) {
      auto &L = G.begin(); auto *c = L.c.Get(); bindcb(c); G.transition(c, args, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT); for (int i = 0; i < batch; i++) iteration(c); stamp(c, -1); G.transition(c, count, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); c->CopyBufferRegion(rb_count.r.Get(), ring * CNT_N * 4, count.r.Get(), 0, CNT_N * 4); if (o.stats) c->ResolveQueryData(qh.Get(), D3D12_QUERY_TYPE_TIMESTAMP, 0, nq, rb_time.r.Get(), 0); fly.push_back({G.submit(L), ring}); ring = (ring + 1) % 256; iters += batch;
    }
    G.wait(fly.front().first); int r = fly.front().second; fly.pop_front(); memcpy(last, cnt + r * CNT_N, sizeof last); if (o.stats) collect(); double t = now(), dt = (t - tb) * 1000; tb = t; if (!last[CNT_LEFT]) done = true; else if (last[CNT_LEFT] != left0 || iters < 64) { left0 = last[CNT_LEFT]; it0 = iters; } else if (iters - it0 > std::max(4096u, 64u * u32((o.amin ? o.amax : o.spp) / per_pixel))) fail("internal: frame %d: no path has finished for %u iterations (%u left)", d.frame, iters - it0, left0); if (!done && iters > (u32)o.max_iter) fail("frame %d: no end after %u iterations (%u paths left)", d.frame, iters, last[CNT_LEFT]);
    if (!done && last[CNT_LEFT] > nslots / 2) { double per = dt / batch; int b = std::clamp(int(o.batch_ms / std::max(per, .05)), 1, 48); batch = b > batch ? std::min(b, batch * 2) : b; }
  } }
  for (auto &f : fly) G.wait(f.first); double t2 = now(); if (o.stats) nq = 0;
  va = s.up.va() + s.cb_at; int ob = out_buffer(); G.uav_raw(U_OUT, out[ob]);      // nothing on the GPU uses this descriptor now
  { auto &L = G.begin(); auto *c = L.c.Get(); bindcb(c); u32 off[12] = {}; auto lo = [&](size_t i) { return i < layers.size() ? (u32)layers[i].off : 0u; }; for (int i = 0; i < 10; i++) off[i] = lo(i); for (auto &l : layers) if (l.name == "shadow") off[10] = (u32)l.off; c->SetPipelineState(p_resolve.Get()); c->SetComputeRoot32BitConstants(2, 12, off, 0); c->Dispatch((w + 7) / 8, (h + 7) / 8, 1); G.uav_barrier(c); bool files = !dn || !o.aov.empty() || S.alpha; int k = 0; if (files) { G.transition(c, out[ob], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); k = iout++ % NOUT; wait_writer(k); c->CopyBufferRegion(rb_out[k].r.Get(), 0, out[ob].r.Get(), 0, out_size); } u64 v = G.submit(L); s.done = v; G.wait(v); if (files) write(k, d, s.cb); if (dn) { std::lock_guard<std::mutex> l(dn_m); dn_jobs.push_back({ob, s.cb}); dn_busy[ob] = true; dn_cv.notify_all(); }
    if (dn && !o.dn_overlap) { double t = now(); std::unique_lock<std::mutex> l(dn_m); dn_cv.wait(l, [&] { return werr || !dn_busy[ob]; }); dn_wait += now() - t; if (werr) std::rethrow_exception(werr); } }
  if (o.stats_mat && o.cache_mb > 0) { auto &L = G.begin(); G.transition(L.c.Get(), missn, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE); L.c->CopyBufferRegion(rb_missn.r.Get(), 0, missn.r.Get(), 0, S.mats.size() * 40); G.wait(G.submit(L)); }
  double t3 = now(); u64 rays = last[CNT_RAYS], sr = last[CNT_SRAYS]; frames++; total += t3 - t0; if (last[CNT_BAD]) LOG("[warn] frame %d: %u non finite contributions were dropped", d.frame, last[CNT_BAD]); if (last[CNT_VSFULL]) LOG("[warn] frame %d: rays were inside more than %d overlapping volumes; the others were left out", d.frame, 8);
  LOG("[frame %04d] %.3f s  (prepare %.3f, trace+shade %.3f, resolve %.3f)  %.1f ms/spp  %.0f M rays/s (%.2f M path + %.2f M shadow per spp), %u iterations", d.frame, t3 - t0, t1 - t0, t2 - t1, t3 - t2, (t2 - t1) * 1000 / o.spp, (rays + sr) / (t2 - t1) / 1e6, rays / 1e6 / o.spp, sr / 1e6 / o.spp, last[CNT_ITER]);
  if (o.stats) { static const char *nm[] = {"accel", "prepare", "trace", "sort", "shade", "shadow", "semi", "fill", "walk", "volume"}; std::string q = "[gpu]"; double sum = 0; for (int i = 0; i < T_N; i++) { sum += pass_time[i]; q += fmt("  %s %.1f ms", nm[i], pass_time[i] * 1000); } u64 u, b; G.vram(u, b); if (o.cache_mb > 0) q += fmt("  | cache: %.2f M lookups/spp, %.1f%% evaluated", last[CNT_LOOK] / 1e6 / o.spp, last[CNT_LOOK] ? 100.0 * last[CNT_FILL] / last[CNT_LOOK] : 0.0); LOG("%s  | sum %.1f ms | closest %.0f M/s, shadow %.0f M/s | vram %.0f MB", q.c_str(), sum * 1000, pass_time[T_TRACE] > 0 ? rays / pass_time[T_TRACE] / 1e6 : 0, pass_time[T_SHADOW] > 0 ? sr / pass_time[T_SHADOW] / 1e6 : 0, u / 1e6);
    if (o.stats_mat) { auto order = [](const std::vector<double> &t) { std::vector<int> k(t.size()); for (size_t i = 0; i < k.size(); i++) k[i] = (int)i; std::sort(k.begin(), k.end(), [&](int a, int b) { return t[a] > t[b]; }); return k; }; auto kg = order(std::vector<double>(mat_time.begin(), mat_time.begin() + std::min(mat_time.size(), S.groups.size()))), k = order(fill_time);      // mat_time is kept per group of materials (there are no more groups than materials)
      for (size_t i = 0; i < 16 && i < kg.size(); i++) { auto &g = S.groups[kg[i]]; LOG("  %7.1f ms  shade %s  %s%s", mat_time[kg[i]] * 1000, g.file.c_str(), S.mats[g.mats[0]].name.c_str(), g.mats.size() > 1 ? fmt(" + %zu", g.mats.size() - 1).c_str() : ""); }
      if (o.cache_mb > 0) for (int i = 0; i < 16 && i < (int)k.size(); i++) LOG("  %7.1f ms  evaluate %s  %s%s%s", fill_time[k[i]] * 1000, S.mats[k[i]].file.c_str(), S.mats[k[i]].name.c_str(), S.mats[k[i]].uses_ao ? "  [AO]" : "", S.mats[k[i]].uses_bevel ? "  [bevel]" : "");
      if (o.stats_mat && o.cache_mb > 0) { size_t n = S.mats.size(); const u32 *m = (const u32 *)rb_missn.map + 2 * n; std::vector<u32> z(n * 8); cstat.resize(n * 8); for (size_t i = 0; i < n * 8; i++) { z[i] = m[i] - cstat[i]; cstat[i] = m[i]; } u64 T[8] = {}; for (size_t i = 0; i < n; i++) for (int q = 0; q < 8; q++) T[q] += z[i * 8 + q];
        auto line = [&](const char *nm, auto *v) { double u = 1e-3 / o.spp; LOG("  cache k/spp: camera hit %6.0f refresh %5.0f miss %6.0f moving %5.0f | later hit %6.0f refresh %5.0f miss %6.0f moving %5.0f  %s", v[0] * u, v[1] * u, v[2] * u, v[3] * u, v[4] * u, v[5] * u, v[6] * u, v[7] * u, nm); };
        line("all", T); for (int i = 0; i < 14 && i < (int)k.size(); i++) line(S.mats[k[i]].name.c_str(), &z[k[i] * 8]); } } }
}
u64 Renderer::layer_at(const char *n) const { for (auto &l : layers) if (l.name == n) return l.off; fail("internal: no layer %s", n); }
void Renderer::wait_writer(int k) { if (writer[k].joinable()) writer[k].join(); if (werr) std::rethrow_exception(werr); }
void Renderer::write(int k, FrameData &d, const FrameCB &c) {
  int f = d.frame; const u8 *p = rb_out[k].map; auto st = d.cam.steps; writer[k] = std::thread([this, f, p, c] { try {
    if (!o.out.empty() && !dn) write_exr(o.out + fmt("/%04d.exr", f), w, h, (const u16 *)(p + layers[0].off), 4, o.zip, S.alpha, S.catch_apart ? (const u16 *)(p + layer_at("shadow")) : nullptr);
    if (!o.out.empty() && dn && S.catcher) { const u16 *q = (const u16 *)(p + layer_at("behind")); const u16 *s = (const u16 *)(p + layer_at("shadow")); std::vector<u16> a(q, q + size_t(w) * h * 4); for (size_t i = 3; i < a.size(); i += 4) if (!s[i]) a[i] |= 0x8000;      // the sign: no catcher here, so no shadow, whatever the denoiser says
      std::lock_guard<std::mutex> l(dn_m); alphas[f] = std::move(a); alpha_cv.notify_all(); } else
    if (!o.out.empty() && dn && S.alpha) { std::vector<u16> a(size_t(w) * h); const u16 *q = (const u16 *)(p + layers[0].off); for (size_t i = 0; i < a.size(); i++) a[i] = q[i * 4 + 3]; std::lock_guard<std::mutex> l(dn_m); alphas[f] = std::move(a); alpha_cv.notify_all(); }
    if (!o.aov.empty()) {
      std::vector<u8> b; std::string js; u64 off = 0; for (size_t i = 0; i < layers.size(); i++) { auto &l = layers[i]; u64 n = u64(w) * h * l.bpp; js += fmt("%s\"%s\":{\"offset\":%llu,\"format\":\"%s\",\"channels\":%d}", i ? "," : "", l.name.c_str(), (unsigned long long)off, l.format.c_str(), l.channels); b.insert(b.end(), p + l.off, p + l.off + n); off += n; }
      // world -> pixel: x = X/W, (0,0) = top left corner of the crop
      double M[4][4], sx = c.full_w / double(c.viewplane.y - c.viewplane.x); world_to_pixel(c, M); std::string ms; for (int a = 0; a < 4; a++) for (int q = 0; q < 4; q++) ms += fmt("%s%.17g", a || q ? "," : "", M[a][q]);
      std::string s = fmt("{\"version\":1,\"frame\":%d,\"w\":%d,\"h\":%d,\"spp_a\":%d,\"spp_b\":%d,\"cam\":{\"w2p\":[%s],\"pos\":[%.9g,%.9g,%.9g],\"coc\":[%.9g,%.9g,%.9g]%s},\"layers\":{%s}}", f, w, h, (o.spp + 1) / 2, o.spp / 2, ms.c_str(), c.cam_pos.x, c.cam_pos.y, c.cam_pos.z, c.aperture, c.focus, sx, lens_json(c).c_str(), js.c_str());
      write_file(o.aov + fmt("/%04d.bin", f), b.data(), b.size()); write_file(o.aov + fmt("/%04d.json", f), s.data(), s.size()); }
  } catch (...) { std::lock_guard<std::mutex> l(dn_m); werr = std::current_exception(); alpha_cv.notify_all(); } });
}
void Renderer::world_to_pixel(const FrameCB &c, double M[4][4]) const {
  double sx = c.full_w / double(c.viewplane.y - c.viewplane.x), sy = c.full_h / double(c.viewplane.w - c.viewplane.z), cx = -c.viewplane.x * sx - x0, cy = c.viewplane.w * sy - y0; const float *R[3] = {(const float *)&c.w2c[0], (const float *)&c.w2c[1], (const float *)&c.w2c[2]};
  if (c.cam_type >= 2) { for (int k = 0; k < 4; k++) for (int q = 0; q < 4; q++) M[k][q] = k == 3 ? q == 3 : R[k][q]; return; }      // the lens does the rest, see lens_place()
  if (c.cam_type == 1) { for (int q = 0; q < 4; q++) { M[0][q] = sx * R[0][q] + (q == 3 ? cx : 0); M[1][q] = -sy * R[1][q] + (q == 3 ? cy : 0); M[2][q] = R[2][q]; M[3][q] = q == 3; } return; }      // third row: depth
  for (int q = 0; q < 4; q++) { M[0][q] = sx * R[0][q] + cx * R[2][q]; M[1][q] = -sy * R[1][q] + cy * R[2][q]; M[2][q] = 0; M[3][q] = R[2][q]; }
}
void Renderer::pixel_to_place(const FrameCB &c, float p[4]) const { double dx = (c.viewplane.y - c.viewplane.x) / double(c.full_w), dy = (c.viewplane.w - c.viewplane.z) / double(c.full_h); p[0] = float(dx); p[1] = float(c.viewplane.x + x0 * dx); p[2] = float(-dy); p[3] = float(c.viewplane.w - y0 * dy); }
std::string Renderer::lens_json(const FrameCB &c) const {
  if (!c.cam_type) return ""; float p[4], l[8]; pixel_to_place(c, p); memcpy(l, &c.lens_a, 32); std::string s = fmt(",\"kind\":%u,\"lens\":[", c.cam_type); for (int i = 0; i < 8; i++) s += fmt("%s%.9g", i ? "," : "", l[i]); s += "],\"place\":["; for (int i = 0; i < 4; i++) s += fmt("%s%.9g", i ? "," : "", p[i]); return s + "]";
}
void Renderer::finish() {
  for (int i = 0; i < NOUT; i++) wait_writer(i); if (!dn) return;
  { std::lock_guard<std::mutex> l(dn_m); dn_end = true; dn_cv.notify_all(); } if (dn_thread.joinable()) dn_thread.join(); if (werr) std::rethrow_exception(werr); for (auto &f : dn_files) f.get(); dn_files.clear();
  LOG("[denoise] %s: %.3f s/frame (OIDN %.3f), renderer waited %.3f s/frame", o.denoise.c_str(), dn_time / std::max(frames, 1), dn->oidn_ms() / 1000 / std::max(frames, 1), dn_wait / std::max(frames, 1)); if (dn->bad_pixels()) LOG("[warn] the denoiser saw %u non finite input pixels", dn->bad_pixels());
}
Renderer::Renderer(Options &op, Scene &s) : o(op), S(s) {}
Renderer::~Renderer() { if (dn_thread.joinable()) { { std::lock_guard<std::mutex> l(dn_m); dn_end = true; if (!werr) werr = std::make_exception_ptr(std::runtime_error("stopped")); dn_cv.notify_all(); } dn_thread.join(); } for (auto &w_ : writer) if (w_.joinable()) w_.join(); }
// ---- denoising
void Renderer::dn_init() {
  if (o.denoise != "temporal" && o.denoise != "oidn") fail("--denoise %s: use none, oidn or temporal", o.denoise.c_str());
  D3D12_COMMAND_QUEUE_DESC q{D3D12_COMMAND_LIST_TYPE_DIRECT, 0, D3D12_COMMAND_QUEUE_FLAG_NONE, 0}; HR(G.dev->CreateCommandQueue(&q, IID_PPV_ARGS(&dn_queue)));
  dn = std::make_unique<hydn::Denoiser>(); hydn::Settings s; s.mode = o.denoise == "oidn" ? hydn::Settings::OIDN_ONLY : hydn::Settings::TEMPORAL; s.window = o.window; for (auto &x : o.dn_set) { size_t e = x.find('='); if (e == x.npos) fail("--dn-set needs name=value"); s.set.push_back({x.substr(0, e), (float)atof(x.c_str() + e + 1)}); } if (!o.oidn_dir.empty()) s.oidn_dir = o.oidn_dir;
  if (!o.dn_overlap) { u64 n = u64(w) * h; s.scratch = {film.va(), ray.va(), aov.va(), aov.va() + n * 16, aov.va() + n * 32}; }      // the renderer waits for the denoiser: its path state is free then
  dn->init(G.dev.Get(), dn_queue.Get(), w, h, s, G.shader_dir + "/../../denoise/bin"); LOG("[denoise] %s, %s, %.0f MB, a frame comes out %d frames later", o.denoise.c_str(), dn->info().c_str(), dn->vram_bytes() / 1e6, s.mode == hydn::Settings::OIDN_ONLY ? 0 : s.latency()); if (S.catcher) { dn_shadow = std::make_unique<hydn::Denoiser>(); dn_shadow->init(G.dev.Get(), dn_queue.Get(), w, h, s, G.shader_dir + "/../../denoise/bin"); } dn_thread = std::thread([this] { dn_loop(); });
}
int Renderer::out_buffer() {   // an output buffer the denoiser is done with
  if (!dn) return 0; double t = now(); std::unique_lock<std::mutex> l(dn_m); dn_cv.wait(l, [&] { return werr || !dn_busy[0] || !dn_busy[1]; }); dn_wait += now() - t; if (werr) std::rethrow_exception(werr); return dn_busy[0] && o.dn_overlap ? 1 : 0;
}
void Renderer::dn_loop() {
  try {
    hydn::Sink sink = [&](const hydn::Result &r) {
      if (o.out.empty()) return; auto px = std::make_shared<std::vector<u16>>(size_t(w) * h * 4); r.read(px->data());
      if (S.catcher) {      // film_calculate_shadow_catcher_matte_with_shadow() with the denoised pictures
        std::vector<u16> back; { std::unique_lock<std::mutex> l(dn_m); alpha_cv.wait(l, [&] { return werr || alphas.count(r.frame); }); if (werr) return; back = std::move(alphas[r.frame]); alphas.erase(r.frame); }
        auto sh = std::make_shared<std::vector<u16>>(std::move(shadows[r.frame])); shadows.erase(r.frame); if (sh->size() != px->size()) fail("internal: frame %d: no shadow", r.frame);
        parallel(h, 16, [&](i64 a, i64 b) { for (i64 i = a * w; i < b * w; i++) {
          __m128 c = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&(*px)[i * 4])), z = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&back[i * 4])), q = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)&(*sh)[i * 4])); alignas(16) float C[4], Z[4], Q[4]; _mm_store_ps(C, c); _mm_store_ps(Z, z); _mm_store_ps(Q, q);
          const bool none = std::signbit(Z[3]); const float al = std::fabs(Z[3]); if (none) { Q[0] = Q[1] = Q[2] = 1; _mm_storel_epi64((__m128i *)&(*sh)[i * 4], _mm_cvtps_ph(_mm_set1_ps(1.f), 0)); } const float all = (1 - al) * (1 - std::clamp((Q[0] + Q[1] + Q[2]) / 3, 0.f, 1.f)) + al; C[3] = S.catch_apart ? al : all; if (!S.catch_apart && !S.clear) { for (int k = 0; k < 3; k++) C[k] += Z[k] * (1 - all); C[3] = 1; }
          _mm_storel_epi64((__m128i *)&(*px)[i * 4], _mm_cvtps_ph(_mm_load_ps(C), 0)); } });
        while (dn_files.size() >= NOUT) { dn_files.front().get(); dn_files.pop_front(); }
        dn_files.push_back(std::async(std::launch::async, [this, px, sh, f = r.frame] { write_exr(o.out + fmt("/%04d.exr", f), w, h, px->data(), 4, o.zip, true, S.catch_apart ? sh->data() : nullptr); })); return;
      }
      if (S.alpha) { std::unique_lock<std::mutex> l(dn_m); alpha_cv.wait(l, [&] { return werr || alphas.count(r.frame); }); if (werr) return; auto &a = alphas[r.frame]; for (size_t i = 0; i < a.size(); i++) (*px)[i * 4 + 3] = a[i]; alphas.erase(r.frame); }
      while (dn_files.size() >= NOUT) { dn_files.front().get(); dn_files.pop_front(); }
      dn_files.push_back(std::async(std::launch::async, [this, px, f = r.frame] { write_exr(o.out + fmt("/%04d.exr", f), w, h, px->data(), 4, o.zip, S.alpha); })); };
    hydn::Sink keep = [&](const hydn::Result &r) { if (o.out.empty()) return; auto &p = shadows[r.frame]; p.resize(size_t(w) * h * 4); r.read(p.data()); };
    for (;;) {
      DnJob j; { std::unique_lock<std::mutex> l(dn_m); dn_cv.wait(l, [&] { return dn_end || !dn_jobs.empty(); }); if (werr) return; if (dn_jobs.empty()) break; j = dn_jobs.front(); dn_jobs.pop_front(); }
      double t = now(); hydn::Frame f; f.frame = j.cb.frame; f.spp_a = float((o.spp + 1) / 2); f.spp_b = float(o.spp / 2); double M[4][4]; world_to_pixel(j.cb, M); for (int i = 0; i < 16; i++) f.cam.w2p[i] = (float)M[i / 4][i % 4]; f.cam.pos[0] = j.cb.cam_pos.x; f.cam.pos[1] = j.cb.cam_pos.y; f.cam.pos[2] = j.cb.cam_pos.z; f.cam.coc[0] = j.cb.aperture; f.cam.coc[1] = j.cb.focus; f.cam.coc[2] = j.cb.full_w / (j.cb.viewplane.y - j.cb.viewplane.x); f.cam.kind = j.cb.cam_type; if (f.cam.kind >= 2) { memcpy(f.cam.lens, &j.cb.lens_a, 32); pixel_to_place(j.cb, f.cam.place); }
      auto at = [&](const char *n) { for (auto &l : layers) if (l.name == n) return out[j.k].va() + l.off; fail("internal: no layer %s", n); };
      f.color_a = at("color_a"); f.color_b = at("color_b"); f.albedo = at("albedo"); f.normal = at("normal"); f.position = at("position"); f.object = at("object"); f.dprev = at("dprev"); f.dnext = at("dnext");
      if (dn_shadow) { hydn::Frame g = f; const bool one = o.denoise == "oidn"; g.color_a = at(one ? "shadow" : "shadow_a"); g.color_b = at(one ? "shadow" : "shadow_b"); g.albedo = at("grey"); dn_shadow->push(g, keep); }      // as Cycles does it, with an even albedo
      dn->push(f, sink); { std::lock_guard<std::mutex> l(dn_m); dn_busy[j.k] = false; dn_time += now() - t; dn_cv.notify_all(); }
    }
    double t = now(); if (dn_shadow) dn_shadow->finish(keep); dn->finish(sink); dn_time += now() - t;
  } catch (...) { std::lock_guard<std::mutex> l(dn_m); if (!werr) werr = std::current_exception(); dn_cv.notify_all(); }
}
