// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Surface shading of one material (specialised PSO). Compiled once per material with -D HY_MATERIAL_FILE.
// ENTRY 0: main path: emission, next event estimation, BSDF sampling. ENTRY 1: transparency for shadow rays.
// HY_CACHE 1: surface values from the material cache, hits without an entry go to the miss queue. 2: works on that queue and fills the cache.
/* Path logic follows Cycles kernel/integrator/{shade_surface,path_state,intersect_closest}.h, light/sample.h
 * SPDX-FileCopyrightText: 2011-2022 Blender Foundation, SPDX-License-Identifier: Apache-2.0 */
#ifndef HY_CACHE
#define HY_CACHE 0
#endif
#if HY_CACHE
#define HY_CACHE_PART
#endif
#include HY_MATERIAL_FILE
#include "engine.hlsli"
#if HY_CACHE
#include "cache.hlsli"
#endif
#include "light.hlsli"
#if HY_LAMPS
#include "lamps.hlsli"
#endif
#include "film.hlsli"
#include "rt_nodes.hlsli"
#if HY_VOLUME
#include "vol.hlsli"
bool has_volume(uint mat) { return (mat_flags(mat) & MF_VOLUME) != 0; }
uint crossing(ShadeCtx c) { return vs_entry(c.inst, tri_slot(c.prim), !c.backfacing); }
#endif

float3 smooth_offset(ShadeCtx c, float3 Ng) {   // shadow_ray_smooth_surface_offset()
  float3 V[3], N[3]; tri_verts(g_mesh.pos, V[0], V[1], V[2]); uint b = g_prim * 3u; N[0] = load_nrm(b); N[1] = load_nrm(b + 1u); N[2] = load_nrm(b + 2u);
  float u = 1.0f - c.bary.x - c.bary.y, v = c.bary.x, w = c.bary.y;
  float3 P = V[0] * u + V[1] * v + V[2] * w, n = hy_transform_dir(c.o2w, N[0] * u + N[1] * v + N[2] * w);
  float a = dot(N[2] - N[0], V[0] - V[2]), bb = dot(N[2] - N[1], V[1] - V[2]), cc = dot(N[1] - N[0], V[1] - V[0]);
  float h = a * u * (u - 1) + (a + bb + cc) * u * v + bb * v * (v - 1);
  if (dot(n, Ng) > 0) {
    float h0 = max(max(dot(V[1] - V[0], N[0]), dot(V[2] - V[0], N[0])), 0.0f), h1 = max(max(dot(V[0] - V[1], N[1]), dot(V[2] - V[1], N[1])), 0.0f), h2 = max(max(dot(V[0] - V[2], N[2]), dot(V[1] - V[2], N[2])), 0.0f);
    h0 = max(dot(V[0] - P, N[0]) + h0, 0.0f); h1 = max(dot(V[1] - P, N[1]) + h1, 0.0f); h2 = max(dot(V[2] - P, N[2]) + h2, 0.0f);
    h = max(min(min(h0, h1), h2), h * 0.5f);
  }
  else {
    float h0 = max(max(dot(V[0] - V[1], N[0]), dot(V[0] - V[2], N[0])), 0.0f), h1 = max(max(dot(V[1] - V[0], N[1]), dot(V[1] - V[2], N[1])), 0.0f), h2 = max(max(dot(V[2] - V[0], N[2]), dot(V[2] - V[1], N[2])), 0.0f);
    h0 = max(dot(P - V[0], N[0]) + h0, 0.0f); h1 = max(dot(P - V[1], N[1]) + h1, 0.0f); h2 = max(dot(P - V[2], N[2]) + h2, 0.0f);
    h = min(-min(min(h0, h1), h2), h * 0.5f);
  }
  return n * h;
}
// integrate_surface_ray_offset(): where rounding could take the ray past the edge of its own triangle, to a neighbour, Cycles starts it 256 to 512 steps of a float off the surface: 8 to 16 mm a kilometre from the origin
float3 ray_start(ShadeCtx c, float3 P, float3 D) {
#if HY_HAIR
  if (mesh_kind()) return P;
#endif
  const float3 O = hy_transform_point(c.w2o, P), d = hy_transform_dir(c.w2o, D); float3 a, b, e; tri_verts(g_mesh.pos, a, b, e);
  precise float3 v0 = a - O, v1 = b - O, v2 = e - O, e0 = v2 - v0, e1 = v0 - v1, e2 = v1 - v2;
  precise float U = dot(cross(v2 + v0, e0), d), V = dot(cross(v0 + v1, e1), d), W = dot(cross(v1 + v2, e2), d), eps = 1.1920929e-7f * abs(U + V + W);
  if (min(U, min(V, W)) >= eps || max(U, max(V, W)) <= -eps) return P;
  const int3 n = int3(256.0f * c.Ng); const float3 q = asfloat(asint(P) + select(P < 0.0f, -n, n));
  return select(abs(P) < 1.0f / 32.0f, P + c.Ng / 65536.0f, q);
}
float3 shadow_origin(ShadeCtx c, float3 L, out bool sees_self) {   // shadow_ray_offset()
  sees_self = false;
#if HY_HAIR
  if (mesh_kind()) return c.P;
#endif
  float3 P = c.P; const float cut = HY_TERMINATOR_OFFSET;
  float NL = dot(c.N, L); bool tr = NL < 0.0f; NL = abs(NL); float3 Ng = tr ? -c.Ng : c.Ng; float NgL = dot(Ng, L);
  if (cut > 0.0f && !tri_flat(g_prim)) {   // only for smooth faces: a flat one never blocks its own rays
    float am = NL < cut ? clamp(2.0f - (NgL + NL) / cut, 0.0f, 1.0f) : clamp(1.0f - NgL / cut, 0.0f, 1.0f);
    if (am > 0.0f) { P += smooth_offset(c, Ng) * am; sees_self = !(NgL > 0.0f); }      // behind the horizon of the face the ray is meant to end at this triangle
  }
  return sees_self ? P : ray_start(c, P, L);
}
void aov_hit(uint slot, ShadeCtx c) {   // position and object of the first visible surface, majority vote over the samples
  RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV]; AovRec a = aov[slot];
  uint o = c.inst;   // array position = stable instance id
  if (a.obj == o && a.votes + uint(a.n) > 0) { a.votes++; a.n += 1; a.pos += c.P; }
  else if (a.votes == 0) { a.obj = o; a.votes = 1; a.n = 1; a.pos = c.P; a.inst = c.inst; a.prim = c.prim; a.u = c.bary.x; a.v = c.bary.y; }
  else a.votes--;
  aov[slot] = a;
}

#if ENTRY == 0
#if HY_SSS
// subsurface_bounce(): the path goes on below the surface, walk.hlsl takes it from here
void sss_enter(uint slot, ShadeCtx c, PathRec p, uint fl, inout RWStructuredBuffer<uint> key) {
  SssRec s; s.N = c.N; s.aniso = hy_sss.energy_scale; s.radius = hy_sss.f0; s.albedo = hy_sss.fb; s.pad = 0;
  s.flags = (hy_sss_type == HY_CL_BSSRDF_BURLEY ? SSS_DISK : 0u) | (hy_sss_type == HY_CL_BSSRDF_WALK ? 0u : SSS_LEGACY) | (c.backfacing ? SSS_BACK : 0u);
  float3 wo = -c.Ng; key[slot] = KEY_DEAD;
  if (hy_sss_type == HY_CL_BSSRDF_BURLEY) s.N = c.Ng; else if (!hy_sss_entry(hy_sss_type, hy_sss, c.I, rng2(1u << 20), wo) || dot(c.Ng, wo) >= 0.0f) return;
  RWStructuredBuffer<SssRec> sb = ResourceDescriptorHeap[U_SSS]; sb[slot] = s; RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY]; ray[slot * 2] = float4(c.P, 0.0f); ray[slot * 2 + 1] = float4(normalize(wo), HY_FLT_MAX);
  p.dP = c.dP; p.dD = 0.0f; p.b1 = c.transparent_bounce | ((c.vis & ~HY_VIS_CAMERA) << 8) | ((fl | PF_SSS) << 16); RWStructuredBuffer<PathRec> pb = ResourceDescriptorHeap[U_PATH]; pb[slot] = p;
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], wq = ResourceDescriptorHeap[U_WALKQ]; uint i; InterlockedAdd(cnt[CNT_WALK], 1u, i); wq[i] = slot;
}
#endif
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  if (id.x >= P.b) return;
  RWStructuredBuffer<uint> sorted = ResourceDescriptorHeap[HY_CACHE == 2 ? U_MISSQ : U_SORTED], key = ResourceDescriptorHeap[U_KEY]; uint slot = sorted[P.a + id.x];
  RWStructuredBuffer<float4> ray = ResourceDescriptorHeap[U_RAY]; RWStructuredBuffer<PathRec> pb = ResourceDescriptorHeap[U_PATH]; RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_HIT];
  PathRec p = pb[slot]; HitRec h = hb[slot]; float4 r0 = ray[slot * 2], r1 = ray[slot * 2 + 1];
  uint fl = p.b1 >> 16, k = p.sample - 1; motion_time(slot, k);
#if HY_HAIR
  g_ray_O = r0.xyz;
#endif
  ShadeCtx c; fill_ctx(c, h.inst, h.prim, float2(h.u, h.v), h.t, r1.xyz, p.dP, p.dD);
  self_store(slot, h.inst);
  uint2 bn = tri_binding(h.prim);
#if HY_SHARED
  bind_material(bn); bind_params(bn.x);
#else
  g_streams = bn.y;
#endif
  c.bounce = p.b0 & 255u; c.diffuse_bounce = (p.b0 >> 8) & 255u; c.glossy_bounce = (p.b0 >> 16) & 255u; c.transmission_bounce = p.b0 >> 24;
  c.transparent_bounce = p.b1 & 255u; c.vis = (p.b1 >> 8) & 255u; c.path_flags = fl & 7u; c.min_ray_pdf = p.min_pdf;
  rng_setup(slot, k); g_dim = (c.bounce + c.transparent_bounce + 1u) * DIM_BOUNCE;
  if ((fl & PF_FEATURES)) c.path_flags |= HY_PATH_WANT_FEATURES;

#if HY_SSS
  const bool out_ = (fl & PF_SSS) != 0; fl &= ~PF_SSS; if (out_) g_dim += DIM_BOUNCE / 2;   // the same bounce count as at the way in, other random numbers
#else
  const bool out_ = false;
#endif
  // Russian roulette (path_state_continuation_probability); emission of the surface is still added
  float prob = 1.0f; bool stop = (fl & PF_TERM_NEXT) != 0;
  if (!out_) prob = rr_prob(fl, (fl & PF_TRANSPARENT) ? c.transparent_bounce : c.bounce, p.thr);
  if (!stop && prob < 1.0f && rng1(DIM_TERMINATE) >= prob) stop = true;
#if HY_VOLUME
  if (!out_) { RWStructuredBuffer<VolRec> vb = ResourceDescriptorHeap[U_VREC]; prob = vb[slot].prob; stop = prob < 0.0f; if (stop) prob = 1.0f; }     // volume.hlsl decided that before the light was absorbed
#endif
#if !HY_EMISSIVE
#if HY_ALPHA
  if (stop && !(fl & PF_FEATURES) && ((fl & PF_AWAY) || !(fl & PF_TERM_NEXT))) { key[slot] = KEY_DEAD; return; }
#else
  if (stop && !(fl & PF_FEATURES)) { key[slot] = KEY_DEAD; return; }
#endif
#endif
#if HY_ALPHA
  // Cycles drops a path that Russian roulette ends before it looks at the surface, unless that shines. One that is at the limit for transparent surfaces is shaded once more
#if HY_VOLUME
  const bool drop = stop && !(fl & PF_TERM_NEXT);
#else
  const bool drop = prob < 1.0f && rng1(DIM_TERMINATE) >= prob;
#endif
  const bool seen = !(fl & PF_AWAY) && !out_ && (HY_EMISSIVE || !drop); bool only_clear = false;
#else
  const bool only_clear = false;
#endif
  Surface s;
#if HY_CATCHER
  // The second pass has to find the same as the first, so what the camera sees and the catchers are always evaluated in full
  const uint kind_ = object_kind(h.inst); const bool again = (F.flags & FF_CATCH_PASS) != 0;
#define HY_EXACT || !(fl & PF_AWAY) || (kind_ & INST_CATCHER)
#else
#define HY_EXACT
#endif
#if HY_CACHE
  CacheKey ck; bool cached = cache_key(c, p, bn.x, ck); if (false HY_EXACT) cached = false; HyStatic y; uint w[HY_STATIC_WORDS]; uint rh = hash_hp(g_seed ^ hash_hp(g_sample * 64u + g_dim));
#endif
#if HY_CACHE == 1
  bool found = false; [branch] if (cached && u2f(rh) >= (c.bounce > 0 ? F.cache_p2 : F.cache_p1)) found = cache_read(ck, w);
  [branch] if (!found) { RWStructuredBuffer<uint> mn = ResourceDescriptorHeap[U_MISSN], mq = ResourceDescriptorHeap[U_MISSQ]; mq[mn[F.nmat + bn.x] + count_key(mn, 0, bn.x)] = slot; }
#ifdef HY_CACHE_STATS
  { RWStructuredBuffer<uint> st = ResourceDescriptorHeap[U_MISSN]; uint why = found ? 0u : !cached ? 3u : u2f(rh) < (c.bounce > 0 ? F.cache_p2 : F.cache_p1) ? 1u : 2u; InterlockedAdd(st[2u * F.nmat + bn.x * 8u + why + (c.bounce > 0 ? 4u : 0u)], 1u); }
#endif
  if (!found) return;
  hy_static_unpack(c, w, y); material_live(c, y, s);
#elif HY_CACHE == 2
  material_static(c, y);
  if (cached) { hy_static_pack(c, y, u2f(hash_hp(rh)), w); cache_write(ck, w); }
  material_live(c, y, s);
#else
  material_eval(c, s);
#endif
#if HY_CATCHER
  if (seen && !(fl & PF_CATCHER) && (kind_ & (INST_CATCHER | INST_HOLDOUT)) == INST_CATCHER) {      // integrator_split_shadow_catcher()
    fl |= PF_CATCHER;
    if (!again) { film_catch(slot, g_sample & 1u, float4(0, 0, 0, 1)); film_catch(slot, 4u, float4(F.flags & FF_CATCH_OVER ? film_clamp(p.thr * sky_seen(r1.xyz), -1) : 0.0f, avg3(p.thr))); }
#if HY_VOLUME
    else { VStack st; [unroll] for (uint i = 0; i < VS_N; i++) st.e[i] = VS_NONE; vs_store(slot, st); }
#endif
  }
#endif
#if HY_ALPHA
  if (seen) {      // integrate_surface_holdout()
    StructuredBuffer<InstRec> ib = ResourceDescriptorHeap[H_INST]; float3 hole = 0.0f;
    if (ib[h.inst].hidden & INST_HOLDOUT) { hole = 1.0f - s.transparency; s.emission = 0.0f; only_clear = true; }      // only what is transparent stays of it
#ifdef HY_HOLDOUT
    else hole = s.holdout;
#endif
    if (any(hole != 0.0f)) film_clear(slot, avg3(hole * p.thr), fl);
    if (all(hole == 1.0f)) { key[slot] = KEY_DEAD; return; }
  }
#endif
#if HY_EMISSIVE
  if (!out_ && any(s.emission != 0.0f)) film_add(slot, k, film_clamp(p.thr * s.emission, int(c.bounce) - 1), fl);
#endif
  if ((F.flags & FF_AOV) && !out_) {
    if (!(fl & PF_AOV_DONE) && avg3(s.transparency) < 0.5f) { aov_hit(slot, c); fl |= PF_AOV_DONE; }
    if (fl & PF_FEATURES) {
      RWStructuredBuffer<AovRec> aov = ResourceDescriptorHeap[U_AOV]; float3 ft = unpack_f11(p.fthr);
      if (s.feature_weight > 0.0f) {
        float3 al = s.albedo * s.feature_weight * ft, no = s.normal * s.feature_weight * avg3(ft);
        if (all(isfinite(al))) aov[slot].albedo += al; if (all(isfinite(no))) aov[slot].normal += no;
      }
      float3 q = s.specular_albedo * (1.0f - s.feature_weight) + s.transparency;
      if (max3(abs(q)) > 1e-4f) p.fthr = pack_f11(ft * q); else fl &= ~PF_FEATURES;
    }
  }
  if (stop) { key[slot] = KEY_DEAD; return; }
  p.thr /= prob;
#if HY_SSS
  if (out_) hy_sss_exit(s, c);
#endif

  float3 wi, f; float pdf, rough; uint label;
#if HY_LAMPS
  float tag = HY_FLT_MAX;
#else
  const float tag = HY_FLT_MAX;
#endif
  if ((fl & PF_TERM_AFTER_TR) || only_clear) {      // no closures any more, only straight on
    if (!(max3(s.transparency) > 0.0f)) { key[slot] = KEY_DEAD; return; }
    f = s.transparency; pdf = 1.0f; label = HY_LABEL_TRANSMIT | HY_LABEL_TRANSPARENT; wi = r1.xyz; rough = 0;
  }
  else {
#if HY_SLOTS > 0
    // Next event estimation: one candidate for the sun and one for the environment, one of them gets the shadow ray
#if HY_LAMPS
    // How often Cycles would pick the map here and not a lamp. Only the MIS weights below that depend on Cycles' own sampling need it.
    float pick_ = 1.0f; uint pick8 = 256u; bool through = false; [unroll] for (uint j = 0; j < HY_SLOTS; j++) through |= (hy_cl_transmits(hy_cl_types[j]) || hy_cl_base(hy_cl_types[j]) == HY_CL_TRANSLUCENT || hy_cl_hair_transmits(hy_cl_types[j])) && any(s.cl[j].weight != 0.0f);
    tag = F.light_flags & 16u ? lamp_tag(c.N, through) : HY_FLT_MAX; float3 Nt; bool tt; const bool as_cycles = lamp_untag(tag, Nt, tt); if (!as_cycles) { Nt = c.N; tt = through; }
    const bool env_too = (F.nlamp || (F.light_flags & 128u)) && (F.light_flags & 1u); Tree tree = (Tree)0; if (as_cycles || env_too) tree = tree_at(c.P, Nt, tt, as_cycles);
    if (env_too) {
      pick_ = tree_prob(tree, -1); if (F.light_flags & 16u) { pick8 = uint(pick_ * 255.0f + 0.5f); pick_ = pick8 / 255.0f; }
    }
    const float sunpick = F.light_flags & 16u ? pick_ : 1.0f; float share = F.env_share * pick_, emis = F.env_mis * sunpick;
#else
    const float sunpick = 1.0f; float share = F.env_share, emis = F.env_mis;
#endif
    float3 ul = rng3(DIM_LIGHT), Le = 0, Ls = 0, De = 0, Ds = 0, g; float q, rs;
    if (F.light_flags & 1u) {
      float pe; float2 euv; De = env_sample(ul.xy, pe, euv);
      if (pe > 0.0f) { bsdf_eval(s, c, De, g, q, rs); if (any(g > 0.0f)) {
        // Light from behind the face, where c.N still sees it, is something no BSDF sample can find: Cycles only counts it with the weight of its own light sampling
        bool lone = mesh_kind() == 0 && dot(c.N, De) * dot(c.Ng, De) < 0.0f;
        Le = g * env_radiance_uv(euv) * (power_heuristic(pe * (lone ? share : emis), q) / pe);
#ifdef HY_GLASS
        if (!lone) Le += hy_lone * env_radiance_uv(euv) * ((power_heuristic(pe * share, q) - power_heuristic(pe * emis, q)) / pe);   // the same for refraction without a facet
#endif
        } }
    }
    if (F.light_flags & 2u) {
      Ds = sun_sample(ul.xy); bsdf_eval(s, c, Ds, g, q, rs); if (any(g > 0.0f)) Ls = g * sun_radiance(Ds) * (power_heuristic(sun_mis(sunpick), q) / F.sun_pdf);
    }
#if HY_LAMPS
    // third candidate: one lamp
    float3 Ll = 0, Dl = 0, Pl = 0; float ql = 0.0f, tl = HY_FLT_MAX; bool lamp_shadow = true;
    if (F.nlamp) {
      float prob; int i = lamp_pick(c.P, rng1(DIM_LAMP), prob);
      if (i >= 0) {
        LampRec l = lamp_get(i); float3 E; float pl;
#if HY_CATCHER
        if (again && !(l.flags & LF_CATCHER)) {} else
#endif
        if (c.bounce <= l.max_bounces && lamp_sample(l, c.P, rng2(DIM_LAMP_UV), Pl, Dl, tl, E, pl) && pl > 0.0f) {
          Surface se = s;   // closures that the lamp is invisible to contribute nothing, the pdf stays
#if HY_SLOTS > 0
          [unroll] for (uint j = 0; j < HY_SLOTS; j++) if (hy_cl_is_hair(hy_cl_types[j]) ? !(l.flags & (hy_cl_types[j] == HY_CL_HAIR_TRANSMIT ? LF_TRANSMIT : LF_GLOSSY)) : hy_cl_is_diffuse(hy_cl_types[j]) ? !(l.flags & LF_DIFFUSE) : hy_cl_is_ggx(hy_cl_types[j]) && !(l.flags & (!hy_cl_transmits(hy_cl_types[j]) ? LF_GLOSSY : hy_cl_base(hy_cl_types[j]) == HY_CL_GGX_GLASS ? LF_GLOSSY | LF_TRANSMIT : LF_TRANSMIT))) se.cl[j].weight = 0;
#endif
          bsdf_eval(se, c, Dl, g, q, rs);
          if (any(g > 0.0f)) {      // lone: as for the map above
            bool lone = mesh_kind() == 0 && dot(c.N, Dl) * dot(c.Ng, Dl) < 0.0f;
            const float qt = as_cycles ? tree_prob(tree, i) : 0.0f; ql = F.light_flags & 512u ? 0.0f : qt; float pc = !lamp_mis(l) ? 0.0f : as_cycles ? pl * qt : lone ? pl * tree_pick(i, c.P, c.N, through) : pl * prob; pl *= prob;
            Ll = g * E * ((lamp_mis(l) ? power_heuristic(pc, q) : 1.0f) / pl);
          }
          lamp_shadow = (l.flags & LF_SHADOW) != 0;
        }
      }
    }
    Ll = select(isnan(Ll), 0.0f, Ll * p.thr);
#endif
    Le = select(isnan(Le), 0.0f, Le * p.thr); Ls = select(isnan(Ls), 0.0f, Ls * p.thr);      // no max(): a world with values below 0 takes light away, in Cycles too
    const int depth_ = int(c.bounce);
#if HY_LAMPS
    const float qw = pick_;
#else
    const float qw = 1.0f;
#endif
    const float qe = F.env_share * qw, qs = (1.0f - (F.light_flags & 1u ? F.env_share : 0.0f)) * qw;
    float ae = sum3(abs(clamp_expect(Le, qe, depth_))), as_ = sum3(abs(clamp_expect(Ls, qs, depth_))), at = ae + as_;      // chosen by size, the sign stays in L
#if HY_LAMPS
    float al = sum3(abs(clamp_expect(Ll, ql, depth_))); at += al;
#endif
#if HY_CATCHER
    if (again && !(fl & PF_CATCHER)) at = 0.0f;
#endif
    if (at > 0.0f && isfinite(at)) {
      float ps = as_ / at; bool sun = ul.z < ps; float3 L = sun ? Ls / ps : Le / (1.0f - ps), D = sun ? Ds : De; float w = sun ? qs / ps : qe / (1.0f - ps);
#if HY_LAMPS
      float pa = al / at; bool lamp = ul.z >= 1.0f - pa || !(sun || ae > 0.0f);      // rounding can leave a gap between the two
      if (!sun) { L = Le / (ae / at); w = qe / (ae / at); } if (lamp) { L = Ll / pa; D = Dl; w = ql / pa; }
#endif
      // weak contributions are dropped at random, without bias
      const uint code = w > 0.0f ? clamp_code(w) : 128u;
      float keep = F.light_threshold_inv > 0.0f ? min(max3(abs(film_clamp_light(L, depth_, code))) * F.light_threshold_inv, 1.0f) : 1.0f;
      if (keep >= 1.0f || rng1(DIM_LIGHT_TERM) < keep) {
        RWStructuredBuffer<ShadowRec> sb = ResourceDescriptorHeap[U_SHADOW]; ShadowRec sr;
        bool sees; sr.P = shadow_origin(c, D, sees); sr.tmin = asfloat(sees ? SEES_SELF : 0u); sr.D = D; sr.tbounce = c.transparent_bounce; sr.L = L / keep; sr.pad = c.bounce; const uint code_ = keep < 1.0f ? clamp_code(w / keep) : code; sr.tbounce |= code_ << 24;
#if HY_LAMPS
        float tmax = HY_FLT_MAX; if (lamp && tl < HY_FLT_MAX) { float3 v = Pl - sr.P; tmax = length(v); sr.D = v / tmax; }
        sr.tbounce |= c.bounce << 16; sr.pad = asuint(tmax);
        if (lamp && !lamp_shadow) film_add(slot, k, film_clamp_light(sr.L, depth_, code_), fl); else {
#endif
#if HY_CATCHER
        if (fl & PF_CATCHER) sr.tbounce |= SHADOW_CATCHER;
#endif
        sb[slot] = sr;
#if HY_VOLUME
        VStack st = vs_load(slot); if (dot(c.N, D) < 0.0f && has_volume(bn.x)) vs_cross(st, crossing(c)); vs_store(F.nslots + slot, st);
#endif
        RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], sq = ResourceDescriptorHeap[U_SQUEUE]; uint i; InterlockedAdd(cnt[CNT_SHADOW], 1u, i); sq[i] = slot;
#if HY_LAMPS
        }
#endif
      }
    }
#endif
    if (!bsdf_sample(s, c, rng3(DIM_BSDF), wi, f, pdf, label, rough) || !(pdf > 0.0f) || !(max3(f) > 0.0f)) { key[slot] = KEY_DEAD; return; }
#if HY_LAMPS && HY_SLOTS > 0
    if (pick8 < 256u && !(label & HY_LABEL_TRANSPARENT)) p.goal = (p.goal & 0xffffffu) | (pick8 << 24);      // belongs to mis_pdf: a ray that only passes through keeps the one of the last scattering
#endif
  }
  p.thr *= f / pdf;
  if (!all(isfinite(p.thr))) { RWStructuredBuffer<uint> n = ResourceDescriptorHeap[U_COUNT]; InterlockedAdd(n[CNT_BAD], 1u); key[slot] = KEY_DEAD; return; }

#if HY_CATCHER
  if (again && !(fl & PF_CATCHER) && !(label & HY_LABEL_TRANSPARENT) && (!(label & HY_LABEL_TRANSMIT) || (label & (HY_LABEL_DIFFUSE | HY_LABEL_SUBSURFACE)) || !(hy_sampled_rough <= F.clear_alpha2))) { key[slot] = KEY_DEAD; return; }      // it can not see a shadow catcher any more
#endif
#if HY_SSS
#if HY_HAIR
  if ((label & HY_LABEL_SUBSURFACE) && mesh_kind()) { key[slot] = KEY_DEAD; return; }      // no inside to walk through
#endif
  if (label & HY_LABEL_SUBSURFACE) { sss_enter(slot, c, p, fl, key); return; }
#endif

#if HY_VOLUME
  if ((label & HY_LABEL_TRANSMIT) && has_volume(bn.x)) { VStack st = vs_load(slot); vs_cross(st, crossing(c)); vs_store(slot, st); }
#endif

  // path_state_next()
  uint b = c.bounce, db = c.diffuse_bounce, gb = c.glossy_bounce, tb = c.transmission_bounce, trb = c.transparent_bounce, vis = c.vis;
  if (label & HY_LABEL_TRANSPARENT) {
    trb++; fl |= PF_TRANSPARENT; if (trb >= F.max_transparent) fl |= PF_TERM_NEXT;
    ray[slot * 2].w = next_t(h.t);
  }
  else {
    b++; if (b >= F.max_bounce) fl |= PF_TERM_AFTER_TR;
    fl &= ~(PF_REFLECT | PF_SINGULAR | PF_TRANSPARENT | PF_MIS_SKIP); vis = 0;
    if (label & HY_LABEL_REFLECT) {
      fl |= PF_REFLECT;
      if (label & HY_LABEL_DIFFUSE) { db++; if (db >= F.max_diffuse) fl |= PF_TERM_AFTER_TR; } else { gb++; if (gb >= F.max_glossy) fl |= PF_TERM_AFTER_TR; }
    }
    else { vis |= HY_VIS_TRANSMIT; tb++; if (tb >= F.max_transmission) fl |= PF_TERM_AFTER_TR; }
    if (label & HY_LABEL_DIFFUSE) vis |= HY_VIS_DIFFUSE; else vis |= HY_VIS_GLOSSY;
    if (label & HY_LABEL_SINGULAR) fl |= PF_SINGULAR | PF_MIS_SKIP;
#if HY_ALPHA
    if (!(label & HY_LABEL_TRANSMIT) || (label & HY_LABEL_DIFFUSE) || !(hy_sampled_rough <= F.clear_alpha2)) fl |= PF_AWAY;
#endif
    p.mis_pdf = pdf; p.min_pdf = min(p.min_pdf, pdf);
    wi = normalize(wi);
    ray[slot * 2] = float4(ray_start(c, c.P, wi), 0.0f); ray[slot * 2 + 1] = float4(wi, tag);
    p.dP = c.dP; p.dD = max(p.dD, F.widen_scale * sqrt(rough));
  }
  p.b0 = b | (db << 8) | (gb << 16) | (tb << 24); p.b1 = trb | (vis << 8) | (fl << 16);
  // Russian roulette of the next hit, decided now: trace.hlsl can drop the path without sorting and shading it
  float np = rr_prob(fl, (fl & PF_TRANSPARENT) ? trb : b, p.thr);
#if HY_ALPHA
  bool ends = ((fl & PF_TERM_NEXT) && (fl & PF_AWAY)) ||      // at the limit a holdout still counts
#else
  bool ends = (fl & PF_TERM_NEXT) ||
#endif
              (np < 1.0f && rng1_at(g_sample, (b + trb + 1u) * DIM_BOUNCE + DIM_TERMINATE) >= np);
#if HY_VOLUME
  ends = false;     // volumes on the way may still add something
#endif
  pb[slot] = p; key[slot] = ends && !(fl & PF_FEATURES) ? KEY_LIVE_STOP : KEY_LIVE;
}
#else
// Shadow ray stopped at this semi transparent surface: attenuate and continue behind it.
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  const uint at = queue_index(id); if (at >= P.b) return;
  RWStructuredBuffer<uint> sorted = ResourceDescriptorHeap[U_SORTED]; uint slot = sorted[P.a + at];
  RWStructuredBuffer<ShadowRec> sb = ResourceDescriptorHeap[U_SHADOW]; ShadowRec sr = sb[slot]; RWStructuredBuffer<HitRec> hb = ResourceDescriptorHeap[U_SHIT]; HitRec h = hb[slot];
#if HY_VOLUME
  const uint rec = slot, bit = slot >= F.nslots ? KEY_NOWAIT2 : KEY_NOWAIT; slot %= F.nslots;
#endif
  RWStructuredBuffer<PathRec> pb = ResourceDescriptorHeap[U_PATH]; PathRec p = pb[slot];
#if HY_LAMPS
  const uint code = sr.tbounce & 0xff000000u; uint depth = (sr.tbounce >> 16) & 255u; sr.tbounce &= 0xffffu;
#else
  const uint code = sr.tbounce & 0xff000000u; uint depth = sr.pad; sr.tbounce &= 0xffffu;
#endif
#if HY_CATCHER
  const uint caught = sr.tbounce & SHADOW_CATCHER; sr.tbounce &= ~SHADOW_CATCHER;
#endif
#if HY_VOLUME
  RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; uint kv; InterlockedOr(key[slot], bit, kv);
#else
  RWStructuredBuffer<uint> key = ResourceDescriptorHeap[U_KEY]; uint kv = key[slot]; key[slot] = kv | KEY_NOWAIT;   // free unless the ray is queued again
#endif
  sr.tbounce++; if (sr.tbounce > F.max_transparent) return;
#if HY_HAIR
  g_ray_O = sr.P;
#endif
  motion_time(slot, p.sample - 1); ShadeCtx c; fill_ctx(c, h.inst, h.prim, float2(h.u, h.v), h.t, sr.D, 0, 0); g_streams = tri_binding(h.prim).y;
  c.vis = HY_VIS_SHADOW; c.bounce = depth; c.transparent_bounce = sr.tbounce; c.min_ray_pdf = HY_FLT_MAX;
  c.diffuse_bounce = (p.b0 >> 8) & 255u; c.glossy_bounce = (p.b0 >> 16) & 255u; c.transmission_bounce = p.b0 >> 24;
  rng_setup(slot, p.sample - 1); g_dim = (depth + sr.tbounce + 1u) * DIM_BOUNCE;
#if HY_HAIR
  [branch] if (mesh_kind() && mesh_kind() != HY_KIND_POINT) {      // the material at both keys, grey, linear in between
    float a = 0.0f; [loop] for (uint e = 0; e < 2; e++) { hair_ctx_key(c, float(e)); a += saturate(avg3(material_transparency(c))) * (e ? h.u : 1.0f - h.u); } sr.L *= a;
  } else
#endif
  sr.L *= material_transparency(c); sr.tmin = asfloat(asuint(next_t(h.t)) | (asuint(sr.tmin) & SEES_SELF));
#if HY_LAMPS
  sr.tbounce |= depth << 16;
#endif
  sr.tbounce |= code;
#if HY_CATCHER
  sr.tbounce |= caught;
#endif
  if (!(max3(abs(sr.L)) > 0.0f)) return;      // light below 0 (a world below 0) goes on too
#if HY_VOLUME
  if (has_volume(tri_binding(h.prim).x)) { VStack st = vs_load(F.nslots + rec); vs_cross(st, crossing(c)); vs_store(F.nslots + rec, st); }
  sb[rec] = sr; InterlockedAnd(key[slot], ~bit, kv); slot = rec;
#else
  sb[slot] = sr; key[slot] = kv & ~KEY_NOWAIT;
#endif
  RWStructuredBuffer<uint> cnt = ResourceDescriptorHeap[U_COUNT], sq = ResourceDescriptorHeap[U_SQUEUE]; uint i; InterlockedAdd(cnt[CNT_SHADOW], 1u, i); sq[i] = slot;
}
#endif
