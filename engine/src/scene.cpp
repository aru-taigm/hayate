// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#include "scene.h"
static const u64 GEO_CHUNK = 2000ull << 20;
const u8 *Scene::file(const std::string &n, u64 off, u64 size) { auto &f = files[n]; if (!f) f = std::make_unique<MappedFile>(o.pkg + "/" + n); if (off + size > f->size) fail("%s: data range %llu+%llu is outside the file (%llu bytes)", n.c_str(), (unsigned long long)off, (unsigned long long)size, (unsigned long long)f->size); return f->p + off; }
static u32 make_kind(const std::string &f, const std::string &d, u32 &bytes) {
  u32 c, k; if (f == "f32") c = 1, k = ST_F32; else if (f == "f32x2") c = 2, k = ST_F32; else if (f == "f32x3") c = 3, k = ST_F32; else if (f == "f32x4") c = 4, k = ST_F32; else if (f == "snorm16x4") c = 4, k = ST_SN16; else if (f == "u8n4") c = 4, k = ST_U8N; else fail("stream format '%s' is not supported", f.c_str());
  u32 dom = d == "POINT" ? ST_POINT : d == "CORNER" ? ST_CORNER : d == "TRI" ? ST_TRI : 99; if (dom == 99) fail("stream domain '%s' is not supported", d.c_str());
  bytes = k == ST_F32 ? c * 4 : k == ST_SN16 ? 8 : 4; return c | (k << 4) | (dom << 8);
}
const u32 *Scene::index_of(u32 mesh) { auto &d = j["meshes"][mesh]["streams"]["idx"]; return (const u32 *)file(d["file"].str(), d["offset"].u64_(), u64(meshes[mesh].nt) * 12); }
std::vector<std::string> Scene::common_defs(bool frame) { std::vector<std::string> d = {fmt("HY_GEO_CHUNKS=%zu", geo.size())}; if (has_lamps || (has_volume && frame)) d.push_back("HY_LAMPS=1"); if (has_volume && frame) d.push_back("HY_VOLUME=1"); if (has_vary && frame) d.push_back("HY_VARY=1"); if (motion && frame) d.push_back("HY_MOTION=1"); if (has_hair && frame) d.push_back("HY_HAIR=1"); if (alpha && frame) d.push_back("HY_ALPHA=1"); if (catcher && frame) d.push_back("HY_CATCHER=1"); return d; }

void Scene::load() {
  double t0 = now(); j = parse_json(o.pkg + "/scene.json"); if (j["version"].i() != 1) fail("package version %d is not supported", j["version"].i()); has_lamps = j.has("lamps") && j["lamps"].boolean(); alpha = j["render"].has("alpha") && j["render"]["alpha"].boolean(); if (alpha) { clear = j["render"]["clear"].boolean(); clear_glass = j["render"]["clear_glass"].f(); if (j["render"].has("catcher")) { catcher = true; catch_apart = j["render"]["catcher"]["apart"].boolean(); } } if (j.has("instance_attrs")) ninstattr = (u32)j["instance_attrs"].size(); motion = j.has("motion") && j["motion"].boolean() && !o.clay;
  load_materials(); load_meshes(); has_lamps |= has_glow; upload_geometry(); load_images(); load_world(j["world"]); tables(); env_rule();
  displace_static(); double t1 = now();
  if (has_hair) build_hair(); build_blas(false); build_blas(true); if (motion) build_motion(); build_local(); u64 u, b; G.vram(u, b);
  for (auto &m : meshes) if (m.kind && !m.dynamic) m.boxes = {};
  if (hairs) LOG("[scene] %.2fM segments of curves and points", hairs / 1e6);
  LOG("[scene] %zu meshes, %.2fM triangles, %zu materials, load %.2f s, acceleration structures %.2f s", meshes.size(), tris / 1e6, mats.size(), t1 - t0, now() - t1);
  LOG("[vram] geometry %.0f MB, textures %.0f MB, BLAS %.0f MB, OMM %.0f MB; process uses %.0f MB of %.0f MB budget", mem_geo / 1e6, mem_tex / 1e6, mem_blas / 1e6, mem_omm / 1e6, u / 1e6, b / 1e6); files.clear();
}
// Where a shadow ray and a scattered ray can see different things (objects hidden from some rays; worlds and volumes that depend on the kind of ray; clear thin glass without caustics), the picture depends on how the two are weighted: use the weights of Cycles
bool Scene::views_differ(const Json &w) {
  bool d = w.has("rays") || (j["render"].has("ray_visibility") && j["render"]["ray_visibility"].boolean()); const size_t wv = w.has("volume") && !o.clay ? w["volume"].u() : size_t(-1);
  if (!j["render"]["caustics"].a[1].boolean()) for (auto &m : mats) d |= m.used && m.thin;
  if (clear_glass >= 0) d = true;      // the camera misses the background behind glass, light sampling does not
  for (size_t i = 0; i < mats.size(); i++) d |= mats[i].volume_by_ray && (mats[i].used || i == wv);
  for (auto &m : meshes) d |= m.kind && m.semi;      // shadows of curves are grey, paths through them are coloured
  return d;
}
// With a limit on the light of a sample the weights decide how much is cut off, so they have to be those of Cycles too
void Scene::env_rule() { const bool clamps = cb.clamp_direct > 0 || cb.clamp_indirect > 0, limit = clamps && cb.env_share > 0; cb.env_mis = env_differ || limit ? cb.env_share : 1.f; cb.light_flags = (cb.light_flags & ~256u) | (limit ? 256u : 0u); if ((env_differ || clamps) && has_lamps) cb.light_flags |= 16; }
// Which inputs does hy_cutout_<i> read?  A micromap can only hold functions of the triangle's own attributes.
void Scene::scan_cutout(Material &m, size_t i) {
  static std::string t; if (t.empty()) t = read_text(mat_dir + "/cutout.hlsli"); size_t a = t.find(fmt("bool hy_cutout_%zu(ShadeCtx c)", i)); if (a == t.npos) fail("cutout.hlsli has no function for material %s", m.name.c_str()); size_t e = t.find("\n}", a); std::string b = t.substr(a, e - a);
  m.cut_static = true; for (size_t p = b.find('{'); p < b.size(); p++) { auto id = [](char c) { return isalnum((u8)c) || c == '_'; };
    if (b.compare(p, 2, "c.") == 0 && !id(b[p - 1])) { size_t q = p + 2; while (q < b.size() && id(b[q])) q++; std::string n = b.substr(p + 2, q - p - 2); if (n == "island") m.cut_streams.push_back("island"); else if (n != "bary") m.cut_static = false; }
    if (b.compare(p, 3, "hy_") == 0 && !id(b[p - 1])) { size_t q = p; while (q < b.size() && id(b[q])) q++; std::string n = b.substr(p, q - p); if (b[q] != '(') continue; size_t k; if (n == "hy_inst_attr" || n == "hy_value" || n == "hy_value3" || n == "hy_moving_ramp" || n == "hy_normal_os" || n == "hy_world_to_camera") m.cut_static = false; if (n == "hy_tex") { int k = atoi(&b[q + 1]); m.cut_images.push_back(k); if (j["images"][k].has("moves")) m.cut_static = false; } if (n == "hy_uv" || n.rfind("hy_attr", 0) == 0) { k = atoi(b.c_str() + b.find(',', q) + 1); auto &v = n == "hy_uv" ? m.uvs : m.attrs; if (k >= v.size()) fail("cutout of %s reads stream %zu", m.name.c_str(), k); if (std::find(m.cut_streams.begin(), m.cut_streams.end(), v[k]) == m.cut_streams.end()) m.cut_streams.push_back(v[k]); } } }
}
void Scene::load_materials() {
  auto &jm = j["materials"]; mats.resize(jm.size()); for (size_t i = 0; i < jm.size(); i++) mats[i].name = jm[i]["name"].str();
  if (o.clay) { mat_dir = G.shader_dir; for (auto &m : mats) m.file = "clay.hlsl", m.nclosures = 1; return; }
  mat_dir = !o.mat.empty() ? o.mat : exists(o.pkg + "/mat/materials_meta.json") ? o.pkg + "/mat" : o.pkg; if (!exists(mat_dir + "/materials_meta.json")) fail("no materials_meta.json in %s: run the material compiler first (or use --clay)", mat_dir.c_str());
  Json q = parse_json(mat_dir + "/materials_meta.json"); auto &a = q["materials"]; if (q.has("grids")) for (auto &n : q["grids"].a) grid_names.push_back(n.str()); if (a.size() != mats.size()) fail("materials_meta.json has %zu materials, scene.json %zu", a.size(), mats.size()); std::map<std::string, u32> vi;
  auto names = [](const Json &x, const char *pre) { std::vector<std::string> r; for (auto &s : x.a) r.push_back(s.str().rfind(pre, 0) == 0 || std::string(pre).empty() ? s.str() : pre + s.str()); return r; };
  for (auto &x : a.a) {
    size_t i = x["index"].u(); if (i >= mats.size()) fail("materials_meta.json: index out of range"); Material &m = mats[i]; if (x["name"].str() != m.name) fail("material %zu: meta says '%s', scene says '%s'", i, x["name"].str().c_str(), m.name.c_str());
    m.file = x["file"].str(); m.attrs = names(x["attrs"], ""); m.uvs = names(x["uvs"], "uv:"); m.tangents = names(x["tangents"], "tan:"); m.emissive = x["emissive"].boolean(); m.uses_ao = x["uses_ao"].boolean(); if (x.has("uses_hair") && x["uses_hair"].boolean()) has_hair = true;      /* its shader wants the fields of curves, also on triangles */ m.thin = x["thin"].boolean(); m.uses_bevel = x["uses_bevel"].boolean(); m.sss = x.has("subsurface") && x["subsurface"].boolean(); m.nclosures = x["max_closures"].i(); u32 f = 0; if (x.has("volume") && x["volume"].t == Json::Obj) { m.volume = true; m.volume_by_ray = x["volume"]["by_ray"].boolean(); f |= MF_VOLUME; if (x["volume"]["varies"].boolean()) { m.vary = true; m.vary_own = x["volume"]["own"].boolean(); m.vary_generated = x["volume"]["generated"].boolean(); if (x["volume"].has("grids")) for (auto &g : x["volume"]["grids"].a) m.grids.push_back(g.i()); m.vary_exact = x["volume"].has("exact") && x["volume"]["exact"].boolean(); m.vary_flags = (x["volume"]["phases"].i() ? VG_SCATTERS : 0) | (x["volume"]["emits"].boolean() ? VG_EMITS : 0) | (m.volume_by_ray ? VG_BY_RAY : 0) | (m.vary_exact ? VG_EXACT : 0); f |= MF_VARY; } if (!x["volume"]["surface"].boolean()) f |= MF_NOSURF; } for (auto &v : x["values"].a) m.values.push_back(v["index"].i());
    for (auto &k : x["images"].a) m.images.push_back(k.i());
    if (x.has("cache") && x["cache"].t == Json::Obj) m.cost = x["cache"]["cost"].f();
    if (o.cache_mb > 0 && x.has("cache") && x["cache"].t == Json::Obj) { m.cache_words = x["cache"]["words"].i(); if (m.cache_words > 6) m.cache_words = 0; if (m.cache_words) f |= MF_CACHE; }
    auto &c = x["cutout"]; std::string k = c["kind"].str(); if (k == "binary") f |= MF_CUTOUT; else if (k == "non_binary") f |= MF_SEMI; else if (k != "none" && k != "always_opaque") fail("material %s: unknown cutout kind '%s'", m.name.c_str(), k.c_str());
    if (jm[i].has("glow")) { m.glow = jm[i]["glow"]["strength"].f(); m.glow_sides = jm[i]["glow"]["sides"].i(); }
    if (m.emissive) f |= MF_EMISSIVE; if (jm[i].has("transparent_shadow") && !jm[i]["transparent_shadow"].boolean()) f |= MF_NOTSHADOW;
    if (f & MF_CUTOUT) scan_cutout(m, i);
    if (x.has("constant_rgb")) for (auto &n : x["constant_rgb"].a) for (auto &nd : jm[i]["tree"]["nodes"].a) if (nd["name"].str() == n.str() && nd.has("outs")) for (auto &ov : nd["outs"].o) if (ov.second.t == Json::Arr) for (auto &q : ov.second.a) fixed_rgb[m.name + "/" + n.str()].push_back(q.f());
    if (m.attrs.size() > 255 || m.uvs.size() > 255) fail("material %s: too many attributes", m.name.c_str()); m.flags = f | (u32)m.attrs.size() << 8 | (u32)m.uvs.size() << 16;
  }
  if (o.share && q.has("shared")) for (auto &x : q["shared"].a) { Group g; g.file = x["file"].str(); for (auto &k : x["materials"].a) g.mats.push_back(k.i()); g.shared = true; g.cached = x["cached"].boolean(); g.emissive = x["emissive"].boolean(); g.bevel = x["uses_bevel"].boolean(); g.rt = x["uses_rt"].boolean(); g.table = x["table"].i(); groups.push_back(g); }
  if (q.has("values")) for (auto &v : q["values"].a) values.push_back({v["material"].str() + "/" + v["node"].str(), (float)v.get("default", 0)});
  else for (auto &x : a.a) for (auto &v : x["values"].a) { (void)v; size_t k = v.has("index") ? v["index"].u() : values.size(); if (values.size() <= k) values.resize(k + 1); values[k] = {v["material"].str() + "/" + v["node"].str(), (float)v.get("default", 0)}; }
}
// Grids of a volume: from the package for the first frame, from the frame where they change
std::unique_ptr<Grids> Scene::read_grids(const Json &x, const std::string &who, const std::function<const u8 *(u64, u64)> &at) {
  auto g = std::make_unique<Grids>(); g->object_space = x["space"].boolean(); for (int i = 0; i < 6; i++) g->tex[i] = x["tex"][i].f();
  for (auto &b : x["blocks"].a) {
    Grids::Block q{}; std::string n = b["name"].str(), f = b["format"].str(); q.name = -1; if (!n.empty()) { auto it = std::find(grid_names.begin(), grid_names.end(), n); if (it == grid_names.end()) continue; q.name = int(it - grid_names.begin()); }
    u32 c = b["channels"].u(); q.color = c == 4; q.alpha = b["alpha"].boolean(); for (int i = 0; i < 3; i++) { q.dims[i] = b["dims"][i].u(); if (!q.dims[i] || q.dims[i] > 2048) fail("%s: grid %s has %u voxels along one side", who.c_str(), n.c_str(), q.dims[i]); } for (int i = 0; i < 12; i++) q.m[i] = b["m"][i].f();
    if (c != 1 && c != 4) fail("%s: grid %s with %u channels", who.c_str(), n.c_str(), c); if (f == "u8" && c == 1) q.format = DXGI_FORMAT_R8_UNORM, q.bytes = 1; else if (f == "f16") q.format = c == 1 ? DXGI_FORMAT_R16_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT, q.bytes = 2 * c; else if (f == "f32") q.format = c == 1 ? DXGI_FORMAT_R32_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT, q.bytes = 4 * c; else fail("%s: grid %s of format %s", who.c_str(), n.c_str(), f.c_str());
    q.data = at(b["offset"].u64_(), u64(q.dims[0]) * q.dims[1] * q.dims[2] * q.bytes); g->blocks.push_back(q);
  }
  return g;
}
void Scene::load_meshes() {
  auto &jm = j["meshes"], &jmat = j["materials"]; meshes.resize(jm.size());
  for (auto &x : jm.a) if (x.has("kind")) { has_hair = true; if (x["kind"].str() != "points") for (auto &k : x["materials"].a) { u32 &f = mats.at(k.i()).flags; if (f & MF_CUTOUT) f = (f & ~MF_CUTOUT) | MF_SEMI; } }   // the shadow of a curve is interpolated between its keys, never cut out
  for (size_t i = 0; i < jm.size(); i++) {
    auto &x = jm[i]; Mesh &m = meshes[i]; m.name = x["name"].str(); m.nv = x["nverts"].u(); m.nt = x["ntris"].u(); m.dynamic = x["dynamic"].boolean(); tris += m.nt; for (auto &k : x["materials"].a) { m.mats.push_back(k.i()); if (k.i() < 0 || k.i() >= (int)mats.size()) fail("mesh %s: material index %d out of range", m.name.c_str(), k.i()); }
    if (m.mats.empty()) fail("mesh %s has no material slot", m.name.c_str());
    if (x.has("kind")) { std::string k = x["kind"].str(); m.kind = k == "ribbon" ? HY_KIND_RIBBON : k == "thick" ? HY_KIND_THICK : k == "linear" ? HY_KIND_LINEAR : k == "points" ? HY_KIND_POINT : 0; if (!m.kind) fail("mesh %s: unknown kind '%s'", m.name.c_str(), k.c_str()); tris -= m.nt; hairs += m.nt; m.quads = m.kind == HY_KIND_RIBBON ? (u32)std::clamp(x["quads"].i(), 1, 16) : 1; }
    { auto &b = x["bounds"]; for (int k = 0; k < 6; k++) m.bounds[k] = float(b[k / 3][k % 3].num()); }
    if (x.has("texspace")) { m.has_tex = true; for (int k = 0; k < 6; k++) m.tex[k] = float(x["texspace"][k / 3][k % 3].num()); }
    if (x.has("grids")) { m.grids = read_grids(x["grids"], "mesh " + m.name, [&](u64 a, u64 n) { return file("geometry.bin", a, n); }); for (auto &b : m.grids->blocks) { m.grids->own.emplace_back(b.data, b.data + u64(b.dims[0]) * b.dims[1] * b.dims[2] * b.bytes); b.data = m.grids->own.back().data(); }      /* the file is closed when the first frame starts */ m.grid_slot = (int)ngridmesh++; }
    if (x.has("move") && !o.clay) { m.move = std::make_unique<MeshMove>(); m.move->nv = m.nv; m.move->nt = m.nt; m.move->corner = x["move"].str() == "CORNER"; moves = true; }
    for (auto &s : x["streams"].o) { if (s.first == "dvtx" || s.first == "dnrm" || s.first.rfind("uvt:", 0) == 0) continue;
      Stream t; auto &d = s.second; t.src = d["offset"].u64_(); std::string f = d["format"].str(), dom = d["domain"].str(); u64 n = dom == "POINT" ? m.nv : dom == "TRI" ? m.nt : u64(m.nt) * 3;
      if (s.first == "idx") t.bytes = 12; else if (s.first == "mat") t.bytes = 2; else if (s.first == "nrm") t.bytes = m.kind ? 12 : 4; else t.kind = make_kind(f, dom, t.bytes);
      if ((s.first == "idx" && f != "u32x3") || (s.first == "mat" && f != "u16") || (s.first == "nrm" && f != (m.kind ? "f32x3" : "snorm16x2")) || (s.first == "pos" && f != (m.kind ? "f32x4" : "f32x3"))) fail("mesh %s: stream %s has format %s", m.name.c_str(), s.first.c_str(), f.c_str());
      file(d["file"].str(), t.src, n * t.bytes); m.streams[s.first] = t;
    }
    for (const char *n : {"pos", "idx", "nrm"}) if (!m.streams.count(n) && !(m.kind && n[0] == 'n')) fail("mesh %s: stream %s is missing", m.name.c_str(), n);
    // which materials do the triangles really use?
    std::vector<u8> used(m.mats.size(), 0); if (m.streams.count("mat")) { auto &d = x["streams"]["mat"]; const u16 *p = (const u16 *)file(d["file"].str(), m.streams["mat"].src, u64(m.nt) * 2); for (u32 t = 0; t < m.nt; t++) { if (p[t] >= m.mats.size()) fail("mesh %s: triangle %u has slot %u of %zu", m.name.c_str(), t, p[t], m.mats.size()); used[p[t]] = 1; } } else used[0] = 1;
    bool sss = false; for (size_t k = 0; k < used.size(); k++) sss |= used[k] && mats[m.mats[k]].sss; if (sss) { has_sss = true; m.local = !m.kind; } if (m.kind) sss = false;   // a path can come out of any face of such an object
    for (size_t k = 0; k < used.size(); k++) if (used[k]) { Material &q = mats[m.mats[k]]; q.used = true; q.sss_exit |= sss || (m.kind && q.sss); if (q.flags & MF_CUTOUT) m.cut = true; if (q.flags & MF_SEMI) m.semi = true; if (q.uses_bevel || q.uses_ao) m.local |= !m.kind; if (q.uses_ao) need_noomm = true; if (q.volume) m.volume = has_volume = true; if (q.vary) { m.vary = has_vary = true; if (q.vary_generated && ((m.dynamic && !m.grids) || !m.has_tex)) fail("mesh %s: the volume varies in space (Generated coordinates of a mesh that changes its shape)", m.name.c_str()); } (q.flags & MF_NOSURF ? m.through : m.surface) = true; }
    if (m.kind) { m.volume = false; m.surface = true; }
    bool glows = false; for (size_t k = 0; k < used.size(); k++) glows |= used[k] && !m.kind && mats[m.mats[k]].glow > 0;
    if (glows) {      // only the vertices that are needed; those of a mesh that changes its shape come with each frame
      auto src = [&](const char *n, u64 b) { auto &d = x["streams"][n]; return file(d["file"].str(), d["offset"].u64_(), b); }; const u32 *ix = (const u32 *)src("idx", u64(m.nt) * 12); const u16 *mt = m.streams.count("mat") ? (const u16 *)src("mat", u64(m.nt) * 2) : nullptr; const float *ps = m.dynamic ? nullptr : (const float *)src("pos", u64(m.nv) * 12);
      for (u32 t = 0; t < m.nt; t++) { const Material &q = mats[m.mats[mt ? mt[t] : 0]]; if (!(q.glow > 0)) continue; Mesh::Glow g{{ix[t * 3], ix[t * 3 + 1], ix[t * 3 + 2]}, q.glow, q.glow_sides}; if (ps) for (u32 &v : g.v) { m.glow_pos.insert(m.glow_pos.end(), ps + 3 * u64(v), ps + 3 * u64(v) + 3); v = u32(m.glow_pos.size() / 3 - 1); } m.glow.push_back(g); }
      has_glow = true;
    }
    if (m.volume && m.mats.size() > 255) fail("mesh %s: volumes on objects with more than 255 materials are not supported", m.name.c_str());
    if (m.move) {
      auto &v = *m.move; auto at = [&](const char *n) { auto &d = x["streams"][n]; return d["offset"].u64_(); }; auto src = [&](const char *n, u64 b) { return file(x["streams"][n]["file"].str(), at(n), b); };
      const u32 *ix = (const u32 *)src("idx", u64(m.nt) * 12), *vx = (const u32 *)src("dvtx", u64(m.nv) * 4); const u16 *mt = (const u16 *)src("mat", u64(m.nt) * 2); v.idx.assign(ix, ix + u64(m.nt) * 3); v.vtx.assign(vx, vx + m.nv); v.renew.resize(m.nt);
      std::vector<u8> plain(m.mats.size()); for (size_t k = 0; k < m.mats.size(); k++) { auto &q = jmat[m.mats[k]]; plain[k] = q.has("displacement") && q["displacement"].str() == "DISPLACEMENT"; } for (u32 t = 0; t < m.nt; t++) v.renew[t] = v.corner || plain[mt[t]];
      std::vector<std::vector<u32>> part(m.mats.size()); for (u32 k = 0; k < m.nv; k++) if (vx[k] != 0xffffffffu) part[mt[vx[k] / 3]].push_back(k); for (size_t k = 0; k < part.size(); k++) if (!part[k].empty()) { v.parts.push_back({m.mats[k], (u32)v.order.size(), (u32)part[k].size()}); v.order.insert(v.order.end(), part[k].begin(), part[k].end()); }
    }
    if (!m.kind) for (size_t k = 0; k < used.size(); k++) if (used[k]) for (auto *l : {&mats[m.mats[k]].attrs, &mats[m.mats[k]].tangents}) for (auto &n : *l) if (n.find(":*") != n.npos && !m.streams.count(n)) {
      std::string uv = n.rfind("tan:*displaced:", 0) == 0 ? n.substr(15) : ""; bool pos = n == "attr:*position"; if (!pos && n != "tan:*normal" && !m.streams.count("tan:" + uv)) continue;   // no such UV map: reads 0 like any missing stream
      if (!pos && n != "tan:*normal" && m.move && !m.move->uv.count(uv)) { auto &d = x["streams"]; std::string u = "uvt:" + uv; if (!d.has(u.c_str())) fail("mesh %s: no UV map to compute tangents from", m.name.c_str()); const float *p = (const float *)file(d[u.c_str()]["file"].str(), d[u.c_str()]["offset"].u64_(), u64(m.nt) * 24); m.move->uv[uv].assign(p, p + u64(m.nt) * 6); }
      Stream t; t.kind = make_kind(pos ? "f32x3" : "snorm16x4", pos ? "POINT" : "CORNER", t.bytes); m.streams[n] = t; m.derived.push_back(n); moves = true; }
    if (m.kind == HY_KIND_RIBBON || m.kind == HY_KIND_THICK) { const u32 most = m.kind == HY_KIND_THICK ? 4 : m.quads; while (m.split < 2 && (2u << m.split) <= most && (u64(m.nt) << (m.split + 1)) <= (16ull << 20)) m.split++; if (const char *e = getenv("HY_SPLIT")) m.split = std::min<u32>(atoi(e), m.split); }
    m.opaque = !m.cut && !m.semi && !m.through; has_cut |= m.cut; has_semi |= m.semi;
  }
}
void Scene::upload_geometry() {
  // plan: every stream goes into a chunk of at most GEO_CHUNK bytes, a mesh never spans two chunks
  std::vector<u64> size(1, 0);
  for (auto &m : meshes) {
    u64 need = 0; auto n = [&](const std::string &s, const Stream &t) { u64 e = (t.kind >> 8) == ST_POINT ? m.nv : (t.kind >> 8) == ST_TRI ? m.nt : u64(m.nt) * 3; if (s == "idx" || s == "mat") e = m.nt; if (s == "nrm") e = m.kind ? m.nv : u64(m.nt) * 3; if (s == "pos") e = m.nv; return (e * t.bytes + 15) & ~15ull; };
    int copies = m.dynamic && o.aov_on ? 3 : 1; for (auto &s : m.streams) need += n(s.first, s.second) * (s.first == "pos" ? copies : 1); if (need > GEO_CHUNK) fail("mesh %s needs %.0f MB of geometry, more than one buffer can hold", m.name.c_str(), need / 1e6);
    if (size.back() + need > GEO_CHUNK) size.push_back(0); m.geo = (u32)size.size() - 1;
    for (auto &s : m.streams) { s.second.off = (u32)size.back(); u64 k = n(s.first, s.second); if (s.first == "pos") for (int c = 0; c < 3; c++) m.pos[c] = s.second.off + u32(k * (c < copies ? c : 0)); size.back() += k * (s.first == "pos" ? copies : 1); }
  }
  if (size.size() > H_GEO_MAX) fail("geometry needs %zu buffers", size.size());
  for (size_t i = 0; i < size.size(); i++) { geo.push_back(G.buffer(size[i] + 16, L"geometry", false)); G.srv_raw(H_GEO + (u32)i, geo.back()); mem_geo += size[i]; }
  auto &jm = j["meshes"]; for (size_t i = 0; i < meshes.size(); i++) { Mesh &m = meshes[i]; for (auto &s : jm[i]["streams"].o) { if (!m.streams.count(s.first)) continue; Stream &t = m.streams[s.first]; u64 e = s.second["domain"].str() == "POINT" ? m.nv : s.second["domain"].str() == "TRI" ? m.nt : u64(m.nt) * 3; const u8 *p = file(s.second["file"].str(), t.src, e * t.bytes); for (int c = 0; c < 3; c++) if (c == 0 || (s.first == "pos" && m.pos[c] != m.pos[0])) G.put(geo[m.geo], s.first == "pos" ? m.pos[c] : t.off, p, e * t.bytes); } }
  G.put_flush();
}
static Com<ID3D12Resource> make_tex(u32 w, u32 h, DXGI_FORMAT f, u64 &mem) {
  D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT}; D3D12_RESOURCE_DESC d{}; d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D; d.Width = w; d.Height = h; d.DepthOrArraySize = d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1; Com<ID3D12Resource> r;
  HRESULT hr = G.dev->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &d, D3D12_RESOURCE_STATE_COMMON, 0, IID_PPV_ARGS(&r)); if (FAILED(hr)) fail("cannot allocate a %ux%u texture (0x%08lx)", w, h, (unsigned long)hr); mem += G.dev->GetResourceAllocationInfo(0, 1, &d).SizeInBytes; return r;
}
static void tex_srv(u32 slot, ID3D12Resource *t, UINT map = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING) { D3D12_SHADER_RESOURCE_VIEW_DESC d{}; d.Format = t->GetDesc().Format; d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; d.Shader4ComponentMapping = map; d.Texture2D.MipLevels = 1; G.dev->CreateShaderResourceView(t, &d, G.cpu(slot)); }
// -1: always 0, -2: always 1 (full scale), j < k: always equal to channel j, k: a channel of its own
static int channel_rule(const u8 *p, u64 n, int b, int k) {
  auto at = [&](u64 i, int c) { return b == 1 ? (u32)p[i * 3 + c] : (u32)((const u16 *)p)[i * 3 + c]; }; auto all = [&](auto f) { for (u64 i = 0; i < n; i++) if (!f(i)) return false; return true; }; u32 one = b == 1 ? 255 : 65535;
  if (all([&](u64 i) { return at(i, k) == 0; })) return -1; if (all([&](u64 i) { return at(i, k) == one; })) return -2; for (int j = 0; j < k; j++) if (all([&](u64 i) { return at(i, k) == at(i, j); })) return j; return k;
}
Image Scene::make_image(const Json &x, const u8 *p) {
  u32 w = x["w"].u(), h = x["h"].u(), c = x["channels"].u(); std::string f = x["format"].str(), cs = x["colorspace"].str(), am = x.gets("alpha_mode", "STRAIGHT"), nm = x["name"].str(); u32 fl = 0;
    if (cs == "sRGB") fl |= 1; else if (cs != "Non-Color" && cs != "Linear Rec.709" && cs != "Linear") fail("image %s: colour space '%s' is not supported", nm.c_str(), cs.c_str());
    u32 b = f == "u8" ? 1 : f == "u16" ? 2 : f == "f32" ? 4 : 0; if (!b) fail("image %s: format '%s' is not supported", nm.c_str(), f.c_str()); if (c < 1 || c > 4) fail("image %s: %u channels", nm.c_str(), c); if (w > 16384 || h > 16384) fail("image %s: %ux%u is larger than a D3D12 texture can be", nm.c_str(), w, h);
    bool alpha = c == 2 || c == 4, premul = alpha && am == "STRAIGHT" && cs != "Non-Color", drop = alpha && am == "NONE"; if (alpha && (am == "STRAIGHT" || am == "PREMUL") && cs != "Non-Color") fl |= 2; u32 tc = c == 3 ? 4 : c; if (!p) p = file(x["file"].str(), 0, u64(w) * h * c * b);
    // RGB images with constant (0 or 1) or equal channels, e.g. packed roughness + height, need only one or two stored channels: same values, half the memory
    int from[2] = {0, 0}, sw[3]; bool packed = false;
    if (c == 3 && b < 4) { int own = 0; for (int k = 0; k < 3; k++) { int r = channel_rule(p, u64(w) * h, b, k); sw[k] = r < 0 ? D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0 - 1 - r : r == k ? own : sw[r]; if (r == k) { if (own < 2) from[own] = k; own++; } } if (own <= 2) packed = true, tc = std::max(own, 1); }
    DXGI_FORMAT df = b == 1 ? (tc == 1 ? DXGI_FORMAT_R8_UNORM : tc == 2 ? DXGI_FORMAT_R8G8_UNORM : DXGI_FORMAT_R8G8B8A8_UNORM) : b == 2 ? (tc == 1 ? DXGI_FORMAT_R16_UNORM : tc == 2 ? DXGI_FORMAT_R16G16_UNORM : DXGI_FORMAT_R16G16B16A16_UNORM) : (tc == 1 ? DXGI_FORMAT_R32_FLOAT : tc == 2 ? DXGI_FORMAT_R32G32_FLOAT : DXGI_FORMAT_R32G32B32A32_FLOAT);
    auto t = make_tex(w, h, df, mem_tex);
    G.put_texture(t.Get(), 0, w, h, tc * b, [=](u32 y, u8 *d) {
      const u8 *s = p + u64(y) * w * c * b; if (packed) { for (u32 q = 0; q < w; q++) for (u32 k = 0; k < tc; k++) memcpy(d + (q * tc + k) * b, s + (q * 3 + from[k]) * b, b); return; } if (c == tc && !premul && !drop) { memcpy(d, s, u64(w) * c * b); return; }
      for (u32 q = 0; q < w; q++) {
        if (b == 1) { const u8 *a = s + q * c; u8 *e = d + q * tc; for (u32 k = 0; k < c; k++) e[k] = a[k]; if (c == 3) e[3] = 255; if (premul) for (u32 k = 0; k + 1 < c; k++) e[k] = u8((a[k] * a[c - 1]) / 255); if (drop) e[c - 1] = 255; }
        else if (b == 2) { const u16 *a = (const u16 *)s + q * c; u16 *e = (u16 *)d + q * tc; for (u32 k = 0; k < c; k++) e[k] = a[k]; if (c == 3) e[3] = 65535; if (premul) for (u32 k = 0; k + 1 < c; k++) e[k] = u16((u32(a[k]) * a[c - 1]) / 65535); if (drop) e[c - 1] = 65535; }
        else { const float *a = (const float *)s + q * c; float *e = (float *)d + q * tc; for (u32 k = 0; k < c; k++) e[k] = a[k]; if (c == 3) e[3] = 1; if (premul) for (u32 k = 0; k + 1 < c; k++) e[k] = a[k] * a[c - 1]; if (drop) e[c - 1] = 1; } } });
    UINT map = packed ? D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(sw[0], sw[1], sw[2], D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1) : tc == 1 ? D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(0, 0, 0, D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1) : tc == 2 ? D3D12_ENCODE_SHADER_4_COMPONENT_MAPPING(0, 0, 0, 1) : D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  Image r; r.tex = t; r.map = map; r.flags = fl; return r;
}
void Scene::load_images() {
  auto &ji = j["images"]; std::vector<u32> info(std::max<size_t>(ji.size(), 1), 0); if (ji.size() > H_IMAGES_MAX) fail("too many images (%zu)", ji.size());
  std::vector<u8> need(ji.size(), o.clay ? 0 : 1); if (!o.clay) { Json q = parse_json(mat_dir + "/materials_meta.json"); std::fill(need.begin(), need.end(), 0); for (auto &x : q["materials"].a) if (mats[x["index"].u()].used) for (auto &k : x["images"].a) { if (k.u() >= need.size()) fail("material %s uses image %u of %zu", x["name"].str().c_str(), k.u(), need.size()); need[k.u()] = 1; } }
  for (size_t i = 0; i < ji.size(); i++) if (need[i] && ji[i].has("tiles")) {      // UDIM: only a list of other images, see hy_tex_tiles()
    auto &t = ji[i]["tiles"]; info[i] = u32(info.size()); info.push_back((u32)t.size()); for (auto &x : t.a) { u32 k = x[1].u(); if (k >= ji.size() || ji[k].has("tiles")) fail("image %s: tile %u", ji[i]["name"].str().c_str(), k); need[k] = 1; info.push_back(x[0].u()); info.push_back(k); } }
  for (size_t i = 0; i < ji.size(); i++) if (need[i] && !ji[i].has("tiles")) { Image q = make_image(ji[i], nullptr); tex_srv(H_IMAGES + (u32)i, q.tex.Get(), q.map); textures.push_back(q.tex); info[i] = q.flags; }
  img_need = need; img_flags = info;
  img_info = G.buffer(info.size() * 4, L"image info", false); G.put(img_info, 0, info.data(), info.size() * 4); G.srv_struct(H_NULL, img_info, 4); G.put_flush();
}
// Pictures of image sequences in this frame. The GPU must be idle. Those of the last calls are kept: a frame that is displaced ahead of its turn needs its own ones for a moment.
void Scene::frame_images(const FrameData &d) {
  if (!d.j.has("images")) return; swapped++;
  for (auto &x : d.j["images"].a) {
    u32 i = x["index"].u(); if (i >= img_need.size()) fail("frame %d: image %u of %zu", d.frame, i, img_need.size()); if (!img_need[i]) continue; std::string f = x["file"].str(), k = std::to_string(i) + ":" + f; auto &q = frame_tex[k];
    if (!q.tex) { Json y = j["images"][i]; for (auto &e : y.o) if (e.first == "w" || e.first == "h" || e.first == "channels" || e.first == "format") e.second = x[e.first]; MappedFile m(o.pkg + "/" + f); u32 b = y["format"].str() == "u8" ? 1 : y["format"].str() == "u16" ? 2 : 4; if (m.size < u64(y["w"].u()) * y["h"].u() * y["channels"].u() * b) fail("frame %d: %s is too short", d.frame, f.c_str()); u64 z = mem_tex; q = make_image(y, m.p); mem_tex = z; }
    q.used = swapped; tex_srv(H_IMAGES + i, q.tex.Get(), q.map); img_flags[i] = q.flags;
  }
  G.put(img_info, 0, img_flags.data(), img_flags.size() * 4); G.put_flush(); for (auto it = frame_tex.begin(); it != frame_tex.end();) it = it->second.used + 3 < swapped ? frame_tex.erase(it) : std::next(it);
}
// The sky of this frame, or the one of the package again. The GPU must be idle.
void Scene::frame_world(const FrameData &d) {
  bool own = d.j.has("world"); if (!own && world_base) return; u64 z = mem_tex; sky_tex.clear(); load_world(own ? d.j["world"] : j["world"]); env_rule(); G.put_flush(); files.clear(); mem_tex = z; world_base = !own;
}
void Scene::load_world(const Json &w) {
  auto &r = j["render"]; cb.light_flags = 0; std::vector<float> cdf; u32 cw = 512, ch = 256; env_differ = views_differ(w);
  if (w.has("env")) {
    auto &e = w["env"]; u32 W = e["w"].u(), H = e["h"].u(); const float *p = (const float *)file(e["file"].str(), 0, u64(W) * H * 12); const bool clamps = r["clamp_direct"].f() > 0 || r["clamp_indirect"].f() > 0, same = (env_differ || clamps) && w.has("mis");   /* with a limit the size of a sample decides how much is cut off, and that depends on the probabilities of the map */ const bool own = same && w["mis"].has("file"); if (same) cw = w["mis"]["w"].u(), ch = w["mis"]["h"].u(); if (!own) { cw = std::min(cw, W); ch = std::min(ch, H); }   /* a map of its own can be finer than the picture */ cb.env_tex_w = W; cb.env_tex_h = H;
    auto up = [&](const float *q, u32 a, u32 b, Com<ID3D12Resource> &t, u32 slot) {      // half floats, unless something is brighter than they can hold (the sun in a photographed sky)
      std::atomic<bool> bright{false}; parallel(b, 16, [&](i64 y0, i64 y1) { const float *s = q + u64(y0) * a * 3, *e = q + u64(y1) * a * 3; for (; s < e; s++) if (fabsf(*s) > 65504.f) { bright = true; break; } }); const bool full = bright; t = make_tex(a, b, full ? DXGI_FORMAT_R32G32B32A32_FLOAT : DXGI_FORMAT_R16G16B16A16_FLOAT, mem_tex);
      G.put_texture(t.Get(), 0, a, b, full ? 16 : 8, [=](u32 y, u8 *d) {
        const float *s = q + u64(y) * a * 3; float *f = (float *)d; u16 *o_ = (u16 *)d;
        for (u32 x = 0; x < a; x++) { alignas(16) float v[4] = {s[x * 3], s[x * 3 + 1], s[x * 3 + 2], 1}; if (full) memcpy(f + x * 4, v, 16); else _mm_storel_epi64((__m128i *)(o_ + x * 4), _mm_cvtps_ph(_mm_load_ps(v), 0)); }
      });
      tex_srv(slot, t.Get());
    };
    { std::atomic<bool> bad{false}; parallel(H, 16, [&](i64 y0, i64 y1) { for (u64 i = u64(y0) * W * 3, n = u64(y1) * W * 3; i < n; i++) if (!std::isfinite(p[i])) { bad = true; break; } }); if (bad) fail("the environment map has non finite values"); }      // checked here: the importance map below may come from another file
    up(p, W, H, env_tex, H_ENV);
    if (w.has("env_horizon")) { auto &z = w["env_horizon"]; u32 a = z["w"].u(), b = z["h"].u(); up((const float *)file(z["file"].str(), 0, u64(a) * b * 12), a, b, env_hor, H_ENVHOR); cb.hor_min = z["elev_min"].f(); cb.hor_max = z["elev_max"].f(); cb.light_flags |= 4; }
    // Cycles does not sample a world of one colour; next to a sun disc in the sky the map gets one sample in five
    bool plain = true; auto even = [&](const float *p, u64 n) { for (u64 i = 3; plain && i < n; i++) plain = fabsf(p[i] - p[i % 3]) <= 1e-5f * fabsf(p[i % 3]); }; even(p, u64(W) * H * 3);
    if (w.has("rays")) for (auto &m : w["maps"].a) if (m.has("env")) even((const float *)file(m["env"]["file"].str(), 0, u64(W) * H * 12), u64(W) * H * 3);
    cb.env_share = plain || !w.get("sampled", true) ? 0.f : w.has("sun") ? .2f : 1.f;
    if (w.has("rays")) {   // the world looks different for some kinds of rays: more maps, and which one each kind sees
      cb.light_flags |= 32; std::vector<SkyRec> sk(1 + w["maps"].size()), of(w["rays"].size()); auto v3 = [](const Json &a) { return hy::float3{a[0].f(), a[1].f(), a[2].f()}; }; u32 slot = H_WORLDTEX;
      for (size_t i = 0; i < sk.size(); i++) {
        const Json &m = i ? w["maps"][i - 1] : w; SkyRec &k = sk[i]; k = SkyRec{}; if (m.has("sun")) { k.sun_bottom = v3(m["sun"]["radiance_bottom"]); k.sun_top = v3(m["sun"]["radiance_top"]); }
        if (!i) { k.tex = H_ENV; k.hor = w.has("env_horizon") ? H_ENVHOR : 0; continue; } if (!m.has("env")) continue;
        auto add = [&](const char *n) { auto &z = m[n]; u32 a = z["w"].u(), b = z["h"].u(); sky_tex.emplace_back(); up((const float *)file(z["file"].str(), 0, u64(a) * b * 12), a, b, sky_tex.back(), slot); return slot++; };
        k.tex = add("env"); if (m.has("env_horizon")) k.hor = add("env_horizon");
      }
      for (size_t i = 0; i < of.size(); i++) of[i] = sk.at(w["rays"][i].u()); skies = G.buffer(of.size() * sizeof(SkyRec), L"skies", false); G.put(skies, 0, of.data(), of.size() * sizeof(SkyRec)); G.srv_struct(H_WORLDS, skies, sizeof(SkyRec));
    }
    // importance map: mean luminance per cell times the solid angle. If the picture depends on it (same), the one of Cycles: its size, its points, nothing added
    if (same && w["mis"].has("file")) { W = cw; H = ch; p = (const float *)file(w["mis"]["file"].str(), 0, u64(W) * H * 12); }
    std::vector<double> c(size_t(cw) * ch, 0); double tot = 0;
    parallel(ch, 4, [&](i64 a, i64 b) { for (i64 y = a; y < b; y++) for (u32 x = 0; x < cw; x++) { u32 x0 = u32(u64(x) * W / cw), x1 = std::max(x0 + 1, u32(u64(x + 1) * W / cw)), y0 = u32(u64(y) * H / ch), y1 = std::max(y0 + 1, u32(u64(y + 1) * H / ch)); double s = 0; for (u32 v = y0; v < y1; v++) for (u32 u = x0; u < x1; u++) { const float *q = p + (u64(v) * W + u) * 3; s += fabs((double)q[0]) + fabs((double)q[1]) + fabs((double)q[2]); }   /* Cycles: average(fabs(colour)), so a picture with negative texels is fine */ c[y * cw + x] = s / ((x1 - x0) * (y1 - y0)) * sin(3.14159265358979 * (y + .5) / ch); } });
    for (double v : c) { if (!std::isfinite(v)) fail("the environment map has non finite values"); tot += v; } cb.env_energy = float(tot / (3. * cw * ch) * 3.14159265358979 * 3.14159265358979 / 2);   // average radiance times pi
    cb.env_energy *= (float)fabs(w.get("estimate", 1.));      /* Cycles: average(fabs(strength)) in the light tree */      // of the shader, see hayate_world.py
    if (w.has("sun")) {      // as in LightManager::device_update_background() and SkyTextureNode::get_sun_average_radiance(): the mean of X, Y and Z in the middle of the disc. There it does not have the strength of the world yet and the estimate brings that in; here it has it
      const Json &s = w["sun"]; const double D = 2. * s["angular_radius"].f(), deg = 3.14159265358979 / 180, k[3] = {.2148211, .3973068, .4009722}; double m = 0; for (int i = 0; i < 3; i++) m += k[i] * .5 * (s["radiance_bottom"][i].f() + s["radiance_top"][i].f());
      const double f = D < .8 * deg ? 1 : D < deg ? 1 - (D - .8 * deg) / deg : .8 - .35 * (D - deg) / (89 * deg); if (m > 0) cb.env_energy = float(.8 * cb.env_energy + .2 * 3.14159265358979 * m * D * D * f);
    }
    if (tot > 0) { double floor_ = same ? 0. : 0.02 * tot / c.size(); double T = tot;      // the rows on all threads, the sums in the same order as before: the same numbers to the bit
      if (floor_ > 0) { parallel(ch, 16, [&](i64 a, i64 b) { for (i64 y = a; y < b; y++) { const double f = floor_ * sin(3.14159265358979 * (y + .5) / ch); for (u32 x = 0; x < cw; x++) c[y * cw + x] += f; } }); T = 0; for (double v : c) T += v; }
      cdf.assign((ch + 1) + size_t(ch) * (cw + 1), 0); std::vector<double> rows(ch);
      parallel(ch, 8, [&](i64 a_, i64 b_) { for (i64 y = a_; y < b_; y++) { double row = 0, a = 0; for (u32 x = 0; x < cw; x++) row += c[y * cw + x]; rows[y] = row; float *q = &cdf[(ch + 1) + size_t(y) * (cw + 1)]; for (u32 x = 0; x < cw; x++) { q[x] = float(row > 0 ? a / row : double(x) / cw); a += c[y * cw + x]; } q[cw] = 1; /* a black row: never picked, but env_pdf() reads it for rays that leave there */ } });
      double m = 0; for (u32 y = 0; y < ch; y++) { cdf[y] = float(m / T); m += rows[y]; } cdf[ch] = 1; cb.light_flags |= 1; }
  }
  // guide tables: for u in [i/n, (i+1)/n) the cell lies in guide[i] .. guide[i+1], which replaces most of the binary search (same result)
  if (!cdf.empty()) { size_t base = cdf.size(); cdf.resize(base + (ch + 1) + size_t(ch) * (cw + 1)); auto guide = [&](const float *c, u32 n, float *g) { u32 k = 0; for (u32 i = 0; i <= n; i++) { float u = float(i) / n; while (k + 1 < n && c[k + 1] <= u) k++; memcpy(g + i, &k, 4); } }; guide(&cdf[0], ch, &cdf[base]); parallel(ch, 8, [&](i64 a, i64 b) { for (i64 y = a; y < b; y++) guide(&cdf[(ch + 1) + size_t(y) * (cw + 1)], cw, &cdf[base + (ch + 1) + size_t(y) * (cw + 1)]); }); }
  if (cdf.empty()) cdf.assign(4, 0); cb.env_w = cw; cb.env_h = ch; env_cdf = G.buffer(cdf.size() * 4, L"env cdf", false); G.put(env_cdf, 0, cdf.data(), cdf.size() * 4); G.srv_struct(H_ENVCDF, env_cdf, 4);
  if (w.has("sun")) {
    auto &s = w["sun"]; auto v3 = [](const Json &a) { return hy::float3{a[0].f(), a[1].f(), a[2].f()}; }; hy::float3 d = v3(s["dir"]); float l = sqrtf(d.x * d.x + d.y * d.y + d.z * d.z); cb.sun_dir = {d.x / l, d.y / l, d.z / l}; cb.sun_radius = s["angular_radius"].f(); cb.sun_bottom = v3(s["radiance_bottom"]); cb.sun_top = v3(s["radiance_top"]); cb.sun_limb = (float)s.get("limb", 0); cb.sun_horizon = (float)s.get("horizon", -2);
    double hs = sin(cb.sun_radius * .5), omc = 2 * hs * hs; cb.sun_one_minus_cos = (float)omc; cb.sun_pdf = float(1 / (2 * 3.14159265358979 * omc)); cb.light_flags |= 2;
  }
  cb.world_volume = ST_NONE; if (w.has("volume") && !o.clay) { cb.world_volume = w["volume"].u(); if (cb.world_volume >= mats.size() || !mats[cb.world_volume].volume) fail("the volume of the world is not a material with a volume"); if (mats[cb.world_volume].vary) fail("the volume of the world varies in space"); has_volume = true; }
  rayvis = r.has("ray_visibility") && r["ray_visibility"].boolean();
  auto &b = r["bounces"]; /* Cycles adds one: 0 bounces still has direct light */ cb.max_bounce = b["total"].u() + 1; cb.max_diffuse = b["diffuse"].u() + 1; cb.max_glossy = b["glossy"].u() + 1; cb.max_transmission = b["transmission"].u() + 1; cb.max_transparent = b["transparent"].u(); /* not for this one */ cb.max_volume = b.has("volume") ? b["volume"].u() + 1 : 1; if (cb.max_bounce > 200 || cb.max_transparent > 200) fail("more than 200 bounces are not supported");
  if (!r.get("light_tree", true)) cb.light_flags |= 64;
  cb.clamp_direct = r["clamp_direct"].f() * 3; cb.clamp_indirect = r["clamp_indirect"].f() * 3; float th = (float)r.get("light_sampling_threshold", .01); cb.light_threshold_inv = th > 0 ? 1 / th : 0; cb.widen_scale = o.widen >= 0 ? o.widen : std::clamp((float)r.get("blur_glossy", 0), 0.f, 1.f); if (r.get("shadow_terminator_shading_offset", 0) != 0) fail("shadow terminator shading offset is not supported");
  if (r.has("cycles")) { auto &c = r["cycles"]; if (c.get("min_light_bounces", 0) != 0 || c.get("min_transparent_bounces", 0) != 0) fail("min bounces other than 0 are not supported"); }
  // Sobol byte tables (dims 0-3) with reversed bits, and the pixel filter
  u32 dir[4][32]; for (int i = 0; i < 32; i++) dir[0][i] = 1u << (31 - i);
  struct P { u32 s, a, m[3]; } ps[3] = {{1, 0, {1, 0, 0}}, {2, 1, {1, 3, 0}}, {3, 1, {1, 3, 1}}};
  for (int d = 0; d < 3; d++) { auto &q = ps[d]; for (u32 i = 0; i < 32; i++) { if (i < q.s) dir[d + 1][i] = q.m[i] << (31 - i); else { u32 v = dir[d + 1][i - q.s]; v ^= v >> q.s; for (u32 k = 1; k < q.s; k++) if ((q.a >> (q.s - 1 - k)) & 1) v ^= dir[d + 1][i - k]; dir[d + 1][i] = v; } } }
  auto rev = [](u32 v) { u32 r_ = 0; for (int i = 0; i < 32; i++) if (v >> i & 1) r_ |= 1u << (31 - i); return r_; };
  std::vector<u32> tb(4096); for (int d = 0; d < 4; d++) for (int k = 0; k < 4; k++) for (int v = 0; v < 256; v++) { u32 x = 0; for (int i = 0; i < 8; i++) if (v >> i & 1) x ^= dir[d][k * 8 + i]; tb[d * 1024 + k * 256 + v] = rev(x); }
  sobol = G.buffer(tb.size() * 4, L"sobol", false); G.put(sobol, 0, tb.data(), tb.size() * 4); G.srv_struct(H_SOBOL, sobol, 4);
  std::string ft = r["filter"].str(); double fw = r["filter_width"].num(); auto fn = [&](double x) -> double { // same shapes as Cycles scene/film.cpp
    if (ft == "BOX") return 1; if (ft == "GAUSSIAN") { double v = x * 6 / fw; return exp(-2 * v * v); } if (ft == "BLACKMAN_HARRIS") { double v = 2 * 3.14159265358979 * (x / fw + .5); return .35875 - .48829 * cos(v) + .14128 * cos(2 * v) - .01168 * cos(3 * v); } fail("pixel filter '%s' is not supported", ft.c_str()); };
  if (ft == "GAUSSIAN") fw *= 3; if (ft == "BLACKMAN_HARRIS") fw *= 2;
  // inverse CDF as util_cdf_inverted() builds it: N is even, so the last entry stays 0
  const int N = 1024; std::vector<double> c(N + 1, 0); double rg = fw * .5; for (int i = 0; i < N; i++) c[i + 1] = c[i] + fabs(fn((i + .5) / (N - 1) * rg)); for (double &v : c) v /= c[N]; std::vector<float> tab(N, 0.f); const int H = (N - 1) / 2;
  for (int i = 0; i <= H; i++) { double x = i / (double)H; int k = int(std::upper_bound(c.begin(), c.end(), x) - c.begin()); double t = 0; if (k < N) t = (x - c[k]) / (c[k + 1] - c[k]); else k = N; double y = (k + t) / (N - 1) * 2 * rg; tab[H + i] = float(.5 * (1 + y)); tab[H - i] = float(.5 * (1 - y)); }
  if (r.has("shutter")) { auto &t = r["shutter"]; if (t.size() != SHUTTER_N) fail("the table of the shutter must have %d entries", SHUTTER_N); shutter = true; for (auto &x : t.a) tab.push_back(x.f()); }
  if (r.has("rolling")) rolling = r["rolling"].f(); cb.rolling = rolling;
  filter = G.buffer(tab.size() * 4, L"filter", false); G.put(filter, 0, tab.data(), tab.size() * 4); G.srv_struct(H_FILTER, filter, 4); cb.filter_n = N; G.put_flush();
}
void Scene::tables() {
  std::vector<u32> bd, st, mf; mesh_rec.resize(meshes.size()); std::map<std::pair<u32, std::vector<u32>>, u32> seen;
  for (size_t i = 0; i < meshes.size(); i++) {
    Mesh &m = meshes[i]; MeshRec &r = mesh_rec[i]; auto off = [&](const char *n) { auto f = m.streams.find(n); return f == m.streams.end() ? ST_NONE : f->second.off; };
    r = {}; r.geo = m.geo; r.pos = m.pos[0]; r.idx = off("idx"); r.mat = off("mat"); r.nrm = off("nrm"); r.island = off("island"); r.bind = u32(bd.size() / 2); r.flags = m.dynamic ? MESH_DYNAMIC : 0; r.pos_prev = m.pos[0]; r.pos_next = m.pos[0]; r.nslots = (u32)m.mats.size(); r.kind = m.kind | m.split << 4 | m.quads << 8; if (!m.kind) r.kind = 0;
    for (int k : m.mats) { Material &q = mats[k]; bd.push_back(k); bd.push_back(u32(st.size() / 2)); m.first_stream.push_back(u32(st.size() / 2)); auto add = [&](const std::string &n) { auto f = m.streams.find(n); st.push_back(f == m.streams.end() ? ST_NONE : f->second.off); st.push_back(f == m.streams.end() ? 0 : f->second.kind); }; for (auto &n : q.attrs) add(n); for (auto &n : q.uvs) add(n); for (auto &n : q.tangents) add(n); }
  }
  for (auto &m : mats) mf.push_back(m.flags); if (st.empty()) st.assign(2, ST_NONE); if (mf.empty()) mf.push_back(0); if (bd.empty()) bd.assign(2, 0); cb.nmat = (u32)mats.size(); cb.has_semi = has_semi;
  bind = G.buffer(bd.size() * 4, L"bind", false); stream = G.buffer(st.size() * 4, L"streams", false); matflag = G.buffer(mf.size() * 4, L"material flags", false); mesh_buf = G.buffer(std::max<size_t>(mesh_rec.size(), 1) * sizeof(MeshRec), L"meshes", false);
  G.put(bind, 0, bd.data(), bd.size() * 4); G.put(stream, 0, st.data(), st.size() * 4); G.put(matflag, 0, mf.data(), mf.size() * 4); G.put(mesh_buf, 0, mesh_rec.data(), mesh_rec.size() * sizeof(MeshRec)); G.srv_struct(H_BIND, bind, 8); G.srv_struct(H_STREAM, stream, 8); G.srv_struct(H_MATFLAG, matflag, 4); G.srv_struct(H_MESH, mesh_buf, sizeof(MeshRec)); G.put_flush();
}
D3D12_RAYTRACING_GEOMETRY_DESC Scene::geometry(Mesh &m, D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC &t, D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC &l) {
  if (m.kind) { D3D12_RAYTRACING_GEOMETRY_DESC d{}; d.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS; d.AABBs.AABBCount = m.nbox(); d.AABBs.AABBs = {m.boxes.va(), 24}; return d; }
  t = {}; t.IndexFormat = DXGI_FORMAT_R32_UINT; t.VertexFormat = DXGI_FORMAT_R32G32B32_FLOAT; t.IndexCount = m.nt * 3; t.VertexCount = m.nv; auto g = geo[m.geo].va(); t.IndexBuffer = g + m.streams["idx"].off; t.VertexBuffer = {g + m.pos[0], 12};
  D3D12_RAYTRACING_GEOMETRY_DESC d{}; d.Flags = m.opaque ? D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE : D3D12_RAYTRACING_GEOMETRY_FLAG_NONE; if (m.volume) d.Flags |= D3D12_RAYTRACING_GEOMETRY_FLAG_NO_DUPLICATE_ANYHIT_INVOCATION;
  if (m.omm_index) { l = {}; l.OpacityMicromapIndexBuffer = {m.omm_index.va(), 4}; l.OpacityMicromapIndexFormat = DXGI_FORMAT_R32_UINT; l.OpacityMicromapArray = m.omm ? m.omm.va() : 0; d.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_OMM_TRIANGLES; d.OmmTriangles = {&t, &l}; }
  else { d.Type = D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES; d.Triangles = t; } return d;
}
void Scene::build_blas(bool cut_pass) {
  const auto AS = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE; std::vector<u32> todo; for (u32 i = 0; i < meshes.size(); i++) if (meshes[i].nt && (!meshes[i].opaque) == cut_pass) todo.push_back(i); if (todo.empty()) return;
  if (cut_pass && o.omm) bake_omm(todo);
  std::sort(todo.begin(), todo.end(), [&](u32 a, u32 b) { return meshes[a].nt > meshes[b].nt; }); size_t at = 0;
  while (at < todo.size()) {
    struct Item { u32 m; D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC t; D3D12_RAYTRACING_GEOMETRY_OMM_LINKAGE_DESC l; D3D12_RAYTRACING_GEOMETRY_DESC g; D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in; D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pi; u64 ro, so; }; std::deque<Item> it; u64 rs = 0, ss = 0;
    while (at < todo.size()) {
      Mesh &m = meshes[todo[at]]; it.emplace_back(); Item &x = it.back(); x.m = todo[at]; x.g = geometry(m, x.t, x.l); x.in = {}; x.in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL; x.in.NumDescs = 1; x.in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; x.in.pGeometryDescs = &x.g;
      x.in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE | (m.dynamic ? D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE : D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION); if (m.omm_index) x.in.Flags |= D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_DISABLE_OMMS;
      G.dev->GetRaytracingAccelerationStructurePrebuildInfo(&x.in, &x.pi); m.scratch = x.pi.ScratchDataSizeInBytes; m.update_scratch = x.pi.UpdateScratchDataSizeInBytes;
      u64 r = m.dynamic ? 0 : (x.pi.ResultDataMaxSizeInBytes + 255) & ~255ull, s = (x.pi.ScratchDataSizeInBytes + 255) & ~255ull; if (it.size() > 1 && (rs + r > (600ull << 20) || ss + s > (300ull << 20))) { it.pop_back(); break; } x.ro = rs; x.so = ss; rs += r; ss += s; at++;
    }
    Buffer res = rs ? G.buffer(rs, L"BLAS build", true, AS) : Buffer{}, scr = G.buffer(ss, L"BLAS scratch"), sz = G.buffer(it.size() * 8, L"sizes"), rb = G.readback(it.size() * 8, L"sizes readback"); auto &L = G.begin(); auto *c = L.c.Get(); u32 k = 0;
    for (auto &x : it) {
      Mesh &m = meshes[x.m]; if (m.dynamic) { m.blas_dyn = G.buffer(x.pi.ResultDataMaxSizeInBytes, L"dynamic BLAS", true, AS); m.blas = m.blas_dyn.va(); m.blas_size = x.pi.ResultDataMaxSizeInBytes; mem_blas += m.blas_size; }
      D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC d{}; d.Inputs = x.in; d.DestAccelerationStructureData = m.dynamic ? m.blas : res.va() + x.ro; d.ScratchAccelerationStructureData = scr.va() + x.so; D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC pd{sz.va() + 8 * k, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE}; c->BuildRaytracingAccelerationStructure(&d, m.dynamic ? 0 : 1, m.dynamic ? nullptr : &pd); k++;
    }
    G.uav_barrier(c); G.transition(c, sz, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); c->CopyBufferRegion(rb.r.Get(), 0, sz.r.Get(), 0, it.size() * 8); G.wait(G.submit(L)); u64 total = 0; std::vector<u64> co; k = 0;
    for (auto &x : it) { u64 s = ((u64 *)rb.map)[k++]; if (meshes[x.m].dynamic) s = 0; else { if (!s) fail("BLAS build of %s returned size 0", meshes[x.m].name.c_str()); meshes[x.m].blas_size = s; } co.push_back(total); total += (s + 255) & ~255ull; }
    if (total) { Buffer h = G.buffer(total, L"BLAS", true, AS); auto &L2 = G.begin(); k = 0; for (auto &x : it) { Mesh &m = meshes[x.m]; if (!m.dynamic) { m.blas = h.va() + co[k]; L2.c->CopyRaytracingAccelerationStructure(m.blas, res.va() + x.ro, D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT); } k++; } G.uav_barrier(L2.c.Get()); G.wait(G.submit(L2)); blas_heaps.push_back(h); mem_blas += total; }
  }
}
void Scene::bake_omm(std::vector<u32> &ms) {
  // Every distinct cutout triangle (same material, same attribute values) gets one micromap; the index buffer refers to it.
  double t0 = now(); struct Tri { u32 mesh, prim, mat, first; }; u64 n_omm = 0, n_tri = 0, unknown = 0, states = 0; Com<ID3D12PipelineState> pso; std::vector<Gpu::Job> jb(1); jb[0].file = "omm.hlsl"; jb[0].defs = common_defs(false); jb[0].defs.push_back("OMM_SAMPLES=6"); jb[0].out = &pso; jb[0].label = "omm bake"; if (has_cut) { jb[0].defs.push_back("HY_CUTOUT_FILE=\"cutout.hlsli\""); jb[0].extra_key = read_text(mat_dir + "/cutout.hlsli"); G.compile(jb); }
  FrameCB fc = cb; Buffer ucb = G.upload(sizeof(FrameCB) + 256, L"bake cb"); memcpy(ucb.map, &fc, sizeof fc); auto &jm = j["meshes"];
  for (u32 mi : ms) { if (meshes[mi].kind) continue;
    Mesh &m = meshes[mi]; if (!m.cut && !m.semi) continue; const u16 *ts = m.streams.count("mat") ? (const u16 *)file(jm[mi]["streams"]["mat"]["file"].str(), m.streams["mat"].src, u64(m.nt) * 2) : nullptr; std::vector<int> index(m.nt); std::vector<std::vector<Tri>> lv(13); std::vector<std::vector<u32>> owner(13);
    const u32 *idx = (const u32 *)file(jm[mi]["streams"]["idx"]["file"].str(), m.streams["idx"].src, u64(m.nt) * 12);
    auto fixed = [&](const Material &q) { return q.cut_static && !(m.dynamic && std::count(q.cut_streams.begin(), q.cut_streams.end(), "attr:pointiness")); };      // it changes with the shape of the mesh
    struct Src { const u8 *p; u32 bytes, dom; bool uv; }; std::vector<std::vector<Src>> src(m.mats.size()); std::vector<int> texels(m.mats.size(), 0);
    for (size_t s = 0; s < m.mats.size(); s++) { Material &q = mats[m.mats[s]]; if (!(q.flags & MF_CUTOUT) || !fixed(q)) continue; std::vector<std::string> ns = q.cut_streams; for (auto &n : ns) { auto f = m.streams.find(n); if (f == m.streams.end()) continue; auto &d = jm[mi]["streams"][n]; u32 dom = f->second.kind >> 8; u64 e = dom == ST_POINT ? m.nv : dom == ST_TRI ? m.nt : u64(m.nt) * 3; src[s].push_back({file(d["file"].str(), f->second.src, e * f->second.bytes), f->second.bytes, dom, n.rfind("uv:", 0) == 0}); }
      for (int k : q.cut_images) texels[s] = std::max(texels[s], std::max(j["images"][k]["w"].i(), j["images"][k]["h"].i())); if (!texels[s]) texels[s] = 1024; }
    std::unordered_map<u64, u32> seen; std::vector<u64> key; std::vector<u8> level(m.nt, 0); std::vector<u64> hk(m.nt, 0);
    parallel(m.nt, 65536, [&](i64 a, i64 b) { for (i64 t = a; t < b; t++) { u32 s = ts ? ts[t] : 0; Material &q = mats[m.mats[s]]; if (!(q.flags & MF_CUTOUT)) { index[t] = (q.flags & MF_SEMI) ? -4 : -2; continue; } if (!fixed(q)) { index[t] = -4; continue; } u64 h = 1469598103934665603ull + m.mats[s]; float uvs[6] = {0}; bool got = false;
      for (auto &c : src[s]) for (int k = 0; k < 3; k++) { u64 e = c.dom == ST_POINT ? idx[t * 3 + k] : c.dom == ST_TRI ? t : t * 3 + k; h = hash64(c.p + e * c.bytes, c.bytes, h); if (c.uv && !got) memcpy(uvs + 2 * k, c.p + e * c.bytes, 8); if (c.uv && k == 2) got = true; }
      float ex = 0; for (int k = 0; k < 3; k++) { int n = (k + 1) % 3; ex = std::max(ex, hypotf(uvs[2 * n] - uvs[2 * k], uvs[2 * n + 1] - uvs[2 * k + 1])); } float tx = ex * texels[s]; int l = got ? (int)ceilf(log2f(std::max(tx, 1.f) / 3.f)) : 4; level[t] = (u8)std::clamp(l, 2, o.omm_level); hk[t] = h; index[t] = 0; } });   // about 3 texels per micro triangle
    u32 count = 0; for (u32 t = 0; t < m.nt; t++) { if (index[t] < 0) continue; n_tri++; auto r = seen.try_emplace(hk[t], count); if (r.second) { u32 s = ts ? ts[t] : 0; lv[level[t]].push_back({mi, t, 0, s}); owner[level[t]].push_back(count++); } index[t] = (int)r.first->second; }
    std::vector<int> map(count); std::vector<Tri> list; std::vector<D3D12_RAYTRACING_OPACITY_MICROMAP_DESC> desc; std::vector<D3D12_RAYTRACING_OPACITY_MICROMAP_HISTOGRAM_ENTRY> hist; u64 bytes = 0; struct Run { u32 first, count, level; u64 off; }; std::vector<Run> runs;
    for (int l = 12; l >= 2; l--) if (!lv[l].empty()) { runs.push_back({(u32)list.size(), (u32)lv[l].size(), (u32)l, bytes}); hist.push_back({(u32)lv[l].size(), (u32)l, D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_4_STATE}); for (size_t k = 0; k < lv[l].size(); k++) { map[owner[l][k]] = (int)list.size(); Tri q = lv[l][k]; q.mat = m.mats[q.first]; q.first = 0; list.push_back(q); D3D12_RAYTRACING_OPACITY_MICROMAP_DESC d; d.ByteOffset = (u32)bytes; d.SubdivisionLevel = l; d.Format = D3D12_RAYTRACING_OPACITY_MICROMAP_FORMAT_OC1_4_STATE; desc.push_back(d); bytes += 1ull << (2 * l - 2); } }
    n_omm += count; if (bytes >= (2000ull << 20)) fail("mesh %s: micromaps need %.0f MB, lower --omm-level", m.name.c_str(), bytes / 1e6);
    if (count) {
      // first stream of (mesh, material slot), as written by tables()
      { size_t w = 0; for (int l = 12; l >= 2; l--) for (auto &q : lv[l]) list[w++].first = m.first_stream[q.first]; }
      Buffer data = G.buffer(bytes, L"omm data"), tl = G.buffer(list.size() * 16, L"omm tris", false), ds = G.buffer(desc.size() * 8, L"omm descs", false); G.put(tl, 0, list.data(), list.size() * 16); G.put(ds, 0, desc.data(), desc.size() * 8); G.put_flush(); G.srv_struct(H_OMMTRI, tl, 16); G.uav_raw(U_OMM, data);
      for (auto &r : runs) { u32 words = 1u << (2 * r.level - 4); u32 per = std::max<u32>(1, (64u << 20) / (words * 16 * 28)); for (u32 a = 0; a < r.count; a += per) { u32 k = std::min(per, r.count - a); auto &L = G.begin(); L.c->SetPipelineState(pso.Get()); L.c->SetComputeRootConstantBufferView(1, ucb.va()); u32 pc[4] = {r.first + a, k, r.level, u32(r.off + (u64(a) << (2 * r.level - 2)))}; L.c->SetComputeRoot32BitConstants(0, 4, pc, 0); u64 g = (u64(k) * words + 63) / 64; L.c->Dispatch((UINT)std::min<u64>(g, 65535), (UINT)((g + 65534) / 65535), 1); G.wait(G.submit(L)); } }
      D3D12_RAYTRACING_OPACITY_MICROMAP_ARRAY_DESC ad{}; ad.NumOmmHistogramEntries = (UINT)hist.size(); ad.pOmmHistogram = hist.data(); ad.InputBuffer = data.va(); ad.PerOmmDescs = {ds.va(), 8}; D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in{}; in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_OPACITY_MICROMAP_ARRAY; in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE; in.NumDescs = 1; in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; in.pOpacityMicromapArrayDesc = &ad;
      D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pi{}; G.dev->GetRaytracingAccelerationStructurePrebuildInfo(&in, &pi); if (!pi.ResultDataMaxSizeInBytes) fail("the driver does not build opacity micromaps (use --no-omm)"); m.omm = G.buffer(pi.ResultDataMaxSizeInBytes, L"OMM", true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE); mem_omm += pi.ResultDataMaxSizeInBytes; Buffer sc = G.buffer(pi.ScratchDataSizeInBytes, L"omm scratch");
      if (o.stats) { Buffer rb = G.readback(bytes, L"omm rb"); auto &L = G.begin(); L.c->CopyBufferRegion(rb.r.Get(), 0, data.r.Get(), 0, bytes); G.wait(G.submit(L)); std::atomic<u64> un{0}; parallel(bytes / 4, 1 << 20, [&](i64 a, i64 b) { u64 q = 0; for (i64 i = a; i < b; i++) q += _mm_popcnt_u32(((u32 *)rb.map)[i] & 0xaaaaaaaau); un += q; }); unknown += un; states += bytes * 4; }
      auto &L = G.begin(); D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC d{}; d.Inputs = in; d.DestAccelerationStructureData = m.omm.va(); d.ScratchAccelerationStructureData = sc.va(); L.c->BuildRaytracingAccelerationStructure(&d, 0, nullptr); G.uav_barrier(L.c.Get()); G.wait(G.submit(L));
    }
    for (auto &v : index) if (v >= 0) v = map[v]; m.omm_index = G.buffer(u64(m.nt) * 4, L"omm index", false); mem_omm += u64(m.nt) * 4; G.put(m.omm_index, 0, index.data(), u64(m.nt) * 4); G.put_flush();
  }
  LOG("[omm] %.2fM cutout triangles, %.2fM distinct micromaps, %.1f MB, %.2f s%s", n_tri / 1e6, n_omm / 1e6, mem_omm / 1e6, now() - t0, states ? fmt(", %.1f%% of the micro triangles unknown", 100.0 * unknown / states).c_str() : "");
}
void Scene::build_local() {
  // one single-instance TLAS per mesh that bevel / local AO rays may enter (rays are traced in object space)
  std::vector<u32> &v = local_list; for (u32 i = 0; i < meshes.size(); i++) if ((meshes[i].local || motion) && meshes[i].nt) v.push_back(i); if (v.empty()) return;
  D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS in{}; in.Type = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL; in.Flags = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE; in.NumDescs = 1; in.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY; D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO pi{}; G.dev->GetRaytracingAccelerationStructurePrebuildInfo(&in, &pi);
  u64 rs = local_rs = (pi.ResultDataMaxSizeInBytes + 255) & ~255ull, ss = local_ss = (pi.ScratchDataSizeInBytes + 255) & ~255ull; auto &de = local_de; de.resize(v.size()); if (v.size() > 39000) fail("%zu meshes are too many for Ambient Occlusion, Bevel, subsurface scattering or motion blur", v.size());
  for (size_t i = 0; i < v.size(); i++) { auto &d = de[i]; d = {}; d.Transform[0][0] = d.Transform[1][1] = d.Transform[2][2] = 1; d.InstanceMask = 255; d.AccelerationStructure = meshes[v[i]].blas; if (meshes[v[i]].omm_index) d.Flags = D3D12_RAYTRACING_INSTANCE_FLAG_DISABLE_OMMS; }
  local_desc = G.buffer(de.size() * sizeof(de[0]), L"local instances", false); G.put(local_desc, 0, de.data(), de.size() * sizeof(de[0])); G.put_flush(); local_tlas = G.buffer(rs * v.size(), L"local TLAS", true, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE); Buffer sc = G.buffer(ss * v.size(), L"local scratch"); mem_blas += rs * v.size();
  auto &L = G.begin(); for (size_t i = 0; i < v.size(); i++) { D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC d{}; d.Inputs = in; d.Inputs.InstanceDescs = local_desc.va() + i * sizeof(de[0]); d.DestAccelerationStructureData = local_tlas.va() + i * rs; d.ScratchAccelerationStructureData = sc.va() + i * ss; L.c->BuildRaytracingAccelerationStructure(&d, 0, nullptr); G.srv_tlas(H_LOCAL + v[i], d.DestAccelerationStructureData); } G.uav_barrier(L.c.Get()); G.wait(G.submit(L));
}
// ---- displacement: the material's Displacement output moves the vertices (kernel/bake/bake.h, scene/mesh_displace.cpp of Cycles) ----
double inst_record(const u8 *q, InstRec &r) {   // record of the exporter -> InstRec with the inverse matrix; returns the determinant
  memcpy(&r.mesh, q, 4); memcpy(&r.hidden, q + 128, 4); memcpy(&r.random, q + 8, 4); memcpy(&r.color, q + 12, 16); memcpy(r.o2w, q + 28, 48); memcpy(&r.pad, q + 124, 4);
  double m[3][4]; for (int k = 0; k < 3; k++) for (int c = 0; c < 4; c++) m[k][c] = ((float *)&r.o2w[k])[c]; double D = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]); double v[3][4] = {}; if (D != 0) { double e = 1 / D; v[0][0] = (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * e; v[0][1] = (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * e; v[0][2] = (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * e; v[1][0] = (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * e; v[1][1] = (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * e; v[1][2] = (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * e; v[2][0] = (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * e; v[2][1] = (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * e; v[2][2] = (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * e; for (int k = 0; k < 3; k++) v[k][3] = -(v[k][0] * m[0][3] + v[k][1] * m[1][3] + v[k][2] * m[2][3]); }
  for (int k = 0; k < 3; k++) r.w2o[k] = {(float)v[k][0], (float)v[k][1], (float)v[k][2], (float)v[k][3]}; return D;
}
void frame_camera(FrameCB &c, const Camera &cam) {
  // rows of world -> camera: which axis of the Blender camera, and its sign. Panoramas look along +X with Z up, mirror balls along -Y (blender_camera_matrix())
  static const int ax[3][3] = {{0, 1, 2}, {2, 0, 1}, {0, 2, 1}}; static const float sgn[3][3] = {{1, 1, -1}, {-1, -1, 1}, {1, 1, 1}}; const int u = cam.type < 2 ? 0 : cam.type == 4 ? 2 : 1;
  c.cam_type = cam.type; memcpy(&c.lens_a, cam.lens, 32); c.zoom_open = cam.zoom[0]; c.zoom_close = cam.zoom[1]; const float *M = cam.center; for (int k = 0; k < 3; k++) { float sg = sgn[u][k]; float *q = (float *)&c.w2c[k]; for (int r = 0; r < 3; r++) q[r] = sg * M[r * 4 + ax[u][k]]; q[3] = -(q[0] * M[3] + q[1] * M[7] + q[2] * M[11]); } c.cam_pos = {M[3], M[7], M[11], 1};
}
std::unique_ptr<Moved> Scene::move_mesh(u32 mi, const float *pos, const int16_t *nrm, const float *dnrm, const std::function<const u8 *(const std::string &)> &stream, const FrameData &d) {
  Mesh &m = meshes[mi]; auto r = std::make_unique<Moved>(); auto bytes = [](const auto &v) { const u8 *p = (const u8 *)v.data(); return std::vector<u8>(p, p + v.size() * sizeof(v[0])); };
  if (m.move && !m.move->order.empty()) {
    auto &v = *m.move; const u8 *first = nullptr; for (u32 i = 0; i < d.ninst && !first; i++) { u32 k; memcpy(&k, d.bin->p + u64(i) * 136, 4); if (k == mi) first = d.bin->p + u64(i) * 136; }
    std::vector<float> off(u64(m.nv) * 3, 0.f);
    if (first) {   // Cycles evaluates a mesh on the first object that uses it
      u32 n = (u32)v.order.size(); Buffer bp = G.upload(u64(m.nv) * 12 + 16, L"displace positions"), bl = G.upload(u64(n) * sizeof(DispVertex), L"displace list"), bi = G.upload(sizeof(InstRec), L"displace instance"), bv = G.upload(std::max<u64>(d.values.size() * 4, 16), L"displace values"), cbuf = G.upload(sizeof(FrameCB) + 256, L"displace constants"), out = G.buffer(u64(n) * 12, L"displace offsets"), rb = G.readback(u64(n) * 12, L"displace offsets");
      memcpy(bp.map, pos, u64(m.nv) * 12); DispVertex *l = (DispVertex *)bl.map; for (u32 i = 0; i < n; i++) { u32 k = v.order[i]; l[i] = {{dnrm[3 * k], dnrm[3 * k + 1], dnrm[3 * k + 2]}, v.vtx[k]}; } InstRec I; inst_record(first, I); memcpy(bi.map, &I, sizeof I); if (!d.values.empty()) memcpy(bv.map, d.values.data(), d.values.size() * 4); FrameCB c = cb; frame_camera(c, d.cam); memcpy(cbuf.map, &c, sizeof c);
      G.srv_raw(H_DPOS, bp); G.srv_struct(H_DLIST, bl, sizeof(DispVertex)); G.srv_struct(H_DINST, bi, sizeof(InstRec)); G.srv_struct(H_DVALUES, bv, 16); G.uav_raw(U_DOUT, out);
      for (auto &q : v.parts) { auto &L = G.begin(); auto *c_ = L.c.Get(); c_->SetPipelineState(p_disp[q.mat].Get()); c_->SetComputeRootConstantBufferView(1, cbuf.va()); u32 pc[4] = {q.first, q.count, mi, 0}; c_->SetComputeRoot32BitConstants(0, 4, pc, 0); u32 g = (q.count + 63) / 64; c_->Dispatch(std::min(g, 65535u), (g + 65534) / 65535, 1); G.uav_barrier(c_); G.wait(G.submit(L)); }
      { auto &L = G.begin(); G.transition(L.c.Get(), out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE); L.c->CopyBufferRegion(rb.r.Get(), 0, out.r.Get(), 0, u64(n) * 12); G.wait(G.submit(L)); } const float *q = (const float *)rb.map; for (u32 i = 0; i < n; i++) memcpy(&off[3 * u64(v.order[i])], q + 3 * u64(i), 12);
    }
    mesh_move(v, pos, nrm, off.data(), r->pos, r->nrm);
  }
  for (auto &n : m.derived) { auto &o_ = r->streams[n]; if (n == "attr:*position") o_.assign((const u8 *)pos, (const u8 *)pos + u64(m.nv) * 12); else if (n == "tan:*normal") { std::vector<int16_t> t; mesh_original_normals(nrm, m.nt, t); o_ = bytes(t); } else if (!r->pos.empty()) { std::vector<int16_t> t; mesh_tangents(*m.move, r->pos.data(), r->nrm.data(), m.move->uv[n.substr(15)].data(), t); o_ = bytes(t); } else { const u8 *p = stream("tan:" + n.substr(15)); o_.assign(p, p + u64(m.nt) * 24); } }
  return r;
}
void Scene::displace_static() {
  double t0 = now(); bool any = false; for (auto &m : meshes) any |= m.move || !m.derived.empty(); if (!any) return;
  p_disp.resize(mats.size()); std::vector<Gpu::Job> jb; std::vector<u8> in(mats.size(), 0); for (auto &m : meshes) if (m.move) for (auto &q : m.move->parts) if (!in[q.mat]) { in[q.mat] = 1; auto &t = mats[q.mat]; Gpu::Job k; k.file = "displace.hlsl"; k.defs = common_defs(false); for (auto &x : {"HY_MATERIAL_FILE=\"" + t.file + "\"", std::string("HY_DISPLACE=1"), fmt("HY_NATTR=%zu", t.attrs.size()), fmt("HY_NUV=%zu", t.uvs.size())}) k.defs.push_back(x); k.extra_key = read_text(mat_dir + "/" + t.file); k.out = &p_disp[q.mat]; k.label = "displacement of " + t.name; jb.push_back(k); }
  if (!jb.empty()) { if (std::find(G.include_dirs.begin(), G.include_dirs.end(), mat_dir) == G.include_dirs.end()) G.include_dirs.push_back(mat_dir); G.compile(jb); }
  std::unique_ptr<FrameData> d; auto &jm = j["meshes"]; size_t n = 0;
  for (u32 i = 0; i < meshes.size(); i++) {
    Mesh &m = meshes[i]; if (m.dynamic || (!m.move && m.derived.empty())) continue; if (!d) d = load_frame(o.f0); auto src = [&](const std::string &s) { auto &q = jm[i]["streams"][s.c_str()]; return file(q["file"].str(), q["offset"].u64_(), 0); };
    auto r = move_mesh(i, (const float *)src("pos"), (const int16_t *)src("nrm"), m.move ? (const float *)src("dnrm") : nullptr, src, *d); auto &g = geo[m.geo]; if (!r->pos.empty()) { m.set_bounds(r->pos.data()); G.put(g, m.pos[0], r->pos.data(), r->pos.size() * 4); G.put(g, m.streams["nrm"].off, r->nrm.data(), r->nrm.size() * 2); n++; } for (auto &s : r->streams) G.put(g, m.streams[s.first].off, s.second.data(), s.second.size()); G.put_flush();
  }
  if (n) LOG("[scene] vertices of %zu meshes displaced, %.2f s", n, now() - t0);
}
void Scene::displace_frame(FrameData &d) {
  for (auto &y : d.dyn) { Mesh &m = meshes[y.mesh]; if (y.moved || (!m.move && m.derived.empty())) continue;
    if (m.move) for (auto &t : y.tan) if (t.first.rfind("attr:", 0) == 0) { auto &s = m.streams[t.first]; G.flush(); G.put(geo[m.geo], s.off, t.second, u64(m.nv) * s.bytes); G.put_flush(); }      // the displacement may read it
    y.moved = move_mesh(y.mesh, (const float *)y.pos, (const int16_t *)y.nrm, (const float *)y.dnrm, [&](const std::string &s) { for (auto &t : y.tan) if (t.first == s) return t.second; fail("mesh %s: no stream %s", m.name.c_str(), s.c_str()); }, d); if (!y.moved->pos.empty()) {
    if (!y.steps.empty()) { std::vector<float> off(y.moved->pos); const float *b = (const float *)y.pos; for (u64 i = 0; i < off.size(); i++) off[i] -= b[i];   // every step moves by the same amount and gets its own normals
      for (auto &q : y.steps) { auto &z = y.moved->steps.emplace_back(); auto &n = y.moved->step_nrm.emplace_back(); mesh_move(*m.move, (const float *)q.first, (const int16_t *)q.second, off.data(), z, n); q = {(const u8 *)z.data(), (const u8 *)n.data()}; } }
    y.pos = (const u8 *)y.moved->pos.data(); y.nrm = (const u8 *)y.moved->nrm.data(); } for (auto &s : y.moved->streams) y.tan.push_back({s.first, s.second.data()}); }
}
