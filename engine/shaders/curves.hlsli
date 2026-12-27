// SPDX-FileCopyrightText: 2009-2021 Intel Corporation
// SPDX-FileCopyrightText: 2011-2026 Blender Foundation
// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Hair: curves and point clouds (HY_HAIR, only in packages that need it).
/* Ported from Cycles kernel/geom/curve_intersect.h (adapted there from Embree), curve.h and point_intersect.h.
 * A curve is a row of keys (position, radius) with a Catmull-Rom spline through them. In the acceleration structure every segment
 * between two keys is one box or several, each around a part of it. The number of a primitive is that of its segment; g_vi is
 * (first key, curve, 1: first segment of the curve | 2: last one). A point is a segment with one key.
 * As in Cycles, a ray that starts on a curve does not see this curve at all: nothing is moved off the surface. */
#ifndef HY_CURVES_HLSLI
#define HY_CURVES_HLSLI
static uint2 g_self = uint2(ST_NONE, 0);      // instance and curve the ray starts on
static uint2 g_last = uint2(ST_NONE, 0);      // of a shadow ray: instance and segment that has dimmed it last. A segment counts once, also if several of its boxes report a hit
void self_load(uint slot) { RWStructuredBuffer<uint2> b = ResourceDescriptorHeap[U_SELF]; g_self = b[slot]; }
void self_store(uint slot, uint inst) { RWStructuredBuffer<uint2> b = ResourceDescriptorHeap[U_SELF]; b[slot] = mesh_kind() ? uint2(inst, g_vi.y) : uint2(ST_NONE, 0); }      // after load_tri()

float4 hair_key_at(uint base, uint i) { return asfloat(GEO.Load4(base + i * 16u)); }
float4 hair_key(uint i) {
#if HY_MOTION
  if (g_def != ST_NONE) return motion_key(i);
#endif
  return hair_key_at(g_mesh.pos, i);
}
void hair_keys(out float4 c[4]) {
  c[1] = hair_key(g_vi.x); c[2] = hair_key(g_vi.x + 1u); if (g_vi.z & 1u) c[0] = c[1]; else c[0] = hair_key(g_vi.x - 1u); if (g_vi.z & 2u) c[3] = c[2]; else c[3] = hair_key(g_vi.x + 2u);
}
float4 cr_eval(float4 c[4], float u) {
  float t = u, s = 1.0f - u; return 0.5f * (c[0] * (-t * s * s) + c[1] * (2.0f + t * t * (3.0f * t - 5.0f)) + c[2] * (2.0f + s * s * (3.0f * s - 5.0f)) + c[3] * (-s * t * t));
}
float4 cr_deriv(float4 c[4], float u) {
  float t = u, s = 1.0f - u;
  return 0.5f * (c[0] * (-s * s + 2.0f * s * t) + c[1] * (2.0f * t * (3.0f * t - 5.0f) + 3.0f * t * t) + c[2] * (2.0f * s * (3.0f * t + 2.0f) - 3.0f * s * s) + c[3] * (-2.0f * s * t + t * t));
}
float4 cr_deriv2(float4 c[4], float u) { return c[0] * (-3.0f * u + 2.0f) + c[1] * (9.0f * u - 5.0f) + c[2] * (-9.0f * u + 4.0f) + c[3] * (3.0f * u - 1.0f); }

/* ---- ribbons: strips that face the ray, drawn as quads between points of the spline ---- */
bool ribbon_quad(float tmin, float tmax, float3 va, float3 vb, float3 vc, float3 vd, out float u, out float v, out float t) {
  u = v = t = 0.0f; float3 edb = vb - vd; bool first = vd.x * edb.y - vd.y * edb.x <= 0.0f;
  float3 v0 = first ? va : vc, v1 = first ? vb : vd, v2 = first ? vd : vb, e0 = v2 - v0, e1 = v0 - v1;
  float U = v0.x * e0.y - v0.y * e0.x, V = v1.x * e1.y - v1.y * e1.x; if (!(max(U, V) <= 0.0f)) return false;
  float3 Ng = cross(e1, e0); float den = Ng.z, r = 1.0f / den; t = r * dot(v0, Ng); if (!(t >= tmin && t <= tmax) || !(den != 0.0f)) return false;
  u = U * r; v = V * r; if (!first) { u = 1.0f - u; v = 1.0f - v; } return true;
}
bool ribbon_hit(float3 P, float3 D, float tmin, float tmax, uint N, uint from, uint to, float4 c[4], out float t, out float2 uv) {
  t = 0.0f; uv = 0.0f; float inv = rsqrt(dot(D, D)); float3 d = D * inv, x0 = float3(0, d.z, -d.y), x1 = float3(-d.z, 0, d.x), X = normalize(dot(x0, x0) > dot(x1, x1) ? x0 : x1), Y = normalize(cross(d, X)), Z = d * inv;
  [unroll] for (uint k = 0; k < 4; k++) { float3 q = c[k].xyz - P; c[k].xyz = float3(dot(X, q), dot(Y, q), dot(Z, q)); }
  float4 mx = max(max(abs(c[0]), abs(c[1])), max(abs(c[2]), abs(c[3]))); float eps = 4.0f * 1.1920929e-7f * max(max(mx.x, mx.y), max(mx.z, mx.w)), h = 1.0f / float(N);
  float4 p0 = cr_eval(c, from * h); float3 d0 = cr_deriv(c, from * h).xyz; if (max3(abs(d0)) < eps) d0 = (from ? p0 - cr_eval(c, (from - 1u) * h) : cr_eval(c, h) - p0).xyz;
  float2 w0 = normalize(float2(d0.y, -d0.x)) * p0.w;
  for (uint i = from; i < to; i++) {
    float u = i * h; float4 p1 = cr_eval(c, u + h); float3 d1 = cr_deriv(c, u + h).xyz; if (max3(abs(d1)) < eps) d1 = (p1 - p0).xyz;
    float2 w1 = normalize(float2(d1.y, -d1.x)) * p1.w, dp = p1.xy - p0.xy; float num = dp.x * p0.y - dp.y * p0.x, r = max(p0.w, p1.w);
    if (num * num <= r * r * dot(dp, dp)) {
      float a, b, s; if (ribbon_quad(tmin, tmax, float3(p0.xy + w0, p0.z), float3(p1.xy + w1, p1.z), float3(p1.xy - w1, p1.z), float3(p0.xy - w0, p0.z), a, b, s) && s > 2.0f * lerp(p0.w, p1.w, a) * inv) { t = s; uv = float2(u + a * h, 2.0f * b - 1.0f); return true; }
    }
    p0 = p1; w0 = w1;
  }
  return false;
}

/* ---- thick curves: bounding cylinders, then Newton steps for the point on the surface of the swept sphere ---- */
float line_dist2(float3 a, float3 b) { float3 n = cross(a, b); return dot(n, n) / dot(b, b); }
bool cylinder(float3 a, float3 b, float r, float3 D, out float2 t, out float2 u) {
  t = float2(HY_FLT_MAX, -HY_FLT_MAX); u = 0.0f; float rl = 1.0f / length(b - a); float3 dP = (b - a) * rl; float dd = dot(D, D), od = -dot(D, a), oo = dot(a, a), dz = dot(dP, D), oz = -dot(dP, a);
  float A = dd - dz * dz, B = 2.0f * (od - dz * oz), C = oo - oz * oz - r * r, E = B * B - 4.0f * A * C; if (!(E >= 0.0f)) return false;
  if (abs(A) < 16.0f * 1.1920929e-7f * max(abs(dd), abs(dz * dz))) { t = float2(-HY_FLT_MAX, HY_FLT_MAX); return C <= 0.0f; }
  float Q = sqrt(E), k = 1.0f / (2.0f * A); t = float2((-B - Q) * k, (-B + Q) * k); u = (t * dz + oz) * rl; return true;
}
float2 half_plane(float3 P, float3 N, float3 D) { float DN = dot(D, N); bool e = abs(DN) < 1e-18f; float t = dot(P, N) / DN; return float2(e || DN < 0.0f ? -HY_FLT_MAX : t, e || DN > 0.0f ? HY_FLT_MAX : t); }
bool thick_newton(float3 D, float tmin, inout float tmax, float dt, float4 c[4], float u, float t, inout float hu) {
  const float FE = 16.0f * 1.1920929e-7f; float ld = length(D); float4 lo = min(min(c[0], c[1]), min(c[2], c[3])), hi = max(min(c[0], c[1]), max(c[2], c[3])), ab = max(abs(lo), abs(hi)); float perr = FE * max(ab.x, max(ab.y, max(ab.z, ab.w)));
  for (int i = 0; i < 5; i++) {
    float3 Q = D * t; float qerr = FE * ld * t; float4 P4 = cr_eval(c, u), d4 = cr_deriv(c, u); float3 d1 = d4.xyz, d2 = cr_deriv2(c, u).xyz, R = Q - P4.xyz; float lr = length(R), rerr = max(qerr, perr), pp = dot(d1, d1), l1 = sqrt(pp);
    float3 T = d1 / l1, dT = (pp * d2 - dot(d1, d2) * d1) / (pp * l1); float f = dot(R, T), ferr = lr * perr + rerr + perr / l1 * (1.0f + lr), fu = -dot(d1, T) + dot(R, dT), ft = dot(D, T);
    float K = dot(R, R) - f * f, Ku = -dot(R, d1) - f * fu, Kt = dot(R, D) - f * ft, rk = rsqrt(K), g = sqrt(K) - P4.w, gerr = rerr + ferr + FE * hi.w, gu = Ku * rk - d4.w, gt = Kt * rk, inv = 1.0f / (fu * gt - gu * ft);
    u -= (gt * f - ft * g) * inv; t -= (-gu * f + fu * g) * inv;
    if (abs(f) < ferr && abs(g) < gerr) {
      t += dt; if (!(t >= tmin && t <= tmax) || !(u >= 0.0f && u <= 1.0f)) return false;
      float3 n = normalize(Q - P4.xyz); if (dot(D, cross(cross(d1, n), d4.w * n + d1)) > 0.0f) return false;      // only from outside
      tmax = t; hu = u; return true;
    }
  }
  return false;
}
// part, level: which of the 2^level pieces of the segment, Cycles gets there by halving
bool thick_hit(float3 P, float3 D, float tmin, float tmax, uint part, uint level, float4 c[4], out float t, out float2 uv) {
  float dt = dot(0.25f * (c[0] + c[1] + c[2] + c[3]).xyz - P, D) / dot(D, D); float3 ref = P + D * dt; [unroll] for (uint k = 0; k < 4; k++) c[k].xyz -= ref;
  bool found = false; float hu = 0.0f; uint depth = level, at = part << 1, end = at + 2u;      // at: piece of the next level
  // the way through the binary tree is the number of the piece: no stack needed
  [loop] while (at != end) {
    float h = 1.0f / float(2u << depth), a = float(at) * h, b = a + h, ds = h * (1.0f / 3.0f); float4 P0 = cr_eval(c, a), d0 = ds * cr_deriv(c, a), P3 = cr_eval(c, b), d3 = ds * cr_deriv(c, b), P1 = P0 + d0, P2 = P3 - d3;
    float mr = sqrt(max(line_dist2(d0.xyz, (P3 - P0).xyz), line_dist2(d3.xyz, (P3 - P0).xyz))), ro = (1.0f + 2.0f * 1.1920929e-7f) * (max(max(P0.w, P1.w), max(P2.w, P3.w)) + mr), ri = max(0.0f, (1.0f - 2.0f * 1.1920929e-7f) * (min(min(P0.w, P1.w), min(P2.w, P3.w)) - mr));
    float2 to, uo, ti, ui; bool down = false;
    if (cylinder(P0.xyz, P3.xyz, ro, D, to, uo)) {
      float2 h0 = half_plane(P0.xyz, d0.xyz, D), h1 = half_plane(P3.xyz, -d3.xyz, D), tp = float2(max(max(tmin - dt, to.x), max(h0.x, h1.x)), min(min(tmax - dt, to.y), min(h0.y, h1.y)));
      if (tp.x <= tp.y) {
        cylinder(P0.xyz, P3.xyz, ri, D, ti, ui); float2 a0 = float2(tp.x, min(tp.y, ti.x)), a1 = float2(max(tp.x, ti.y), tp.y); bool v0 = a0.x - a0.y < 0.001f, v1 = a1.x - a1.y < 0.001f;
        if (depth >= 4u) {
          uint i = at & 1u; float u0 = float(at >> 1) * 2.0f * h; uo = u0 + 2.0f * h * (0.5f * float(i) + saturate(uo)) * (1.0f / 3.0f);      // the start value as Cycles makes it
          if (v0) found = thick_newton(D, tmin, tmax, dt, c, uo.x, a0.x, hu) || found;
          if (v1 && a1.x + dt >= tmin && a1.x + dt <= tmax) found = thick_newton(D, tmin, tmax, dt, c, uo.y, a1.y, hu) || found;
        }
        else down = v0 || (v1 && a1.x + dt >= tmin && a1.x + dt <= tmax);
      }
    }
    if (down) { depth++; at <<= 1; end <<= 1; }
    else { at++; while (depth > level && !(at & 1u)) { depth--; at >>= 1; end >>= 1; } }
  }
  t = tmax; uv = float2(hu, 0.0f); return found;
}

/* ---- straight thick curves: cones with spheres at the keys ---- */
bool cone_hit(float3 P, float3 D, float tmin, float tmax, float4 c[4], out float t, out float2 uv) {
  float dt = dot(0.5f * (c[1] + c[2]).xyz - P, D) / dot(D, D); float3 ref = P + D * dt; [unroll] for (uint k = 0; k < 4; k++) c[k].xyz -= ref;
  t = HY_FLT_MAX; uv = 0.0f; float r0 = c[1].w, r1 = c[2].w, dr = r1 - r0; float3 P0 = c[1].xyz, P1 = c[2].xyz, dP = P1 - P0;
  float dd = dot(D, D), od = -dot(D, P0), oo = dot(P0, P0), dz = dot(dP, D), oz = -dot(dP, P0), pp = dot(dP, dP), yp = oz + r0 * dr, g = pp - dr * dr;
  float A = g * dd - dz * dz, B = 2.0f * (g * od - dz * yp), C = g * oo - oz * oz - r0 * r0 * pp - 2.0f * r0 * dr * oz, E = B * B - 4.0f * A * C; if (!(E >= 0.0f) || abs(A) < 1e-18f) return false;
  float a = (-B - sqrt(E)) / (2.0f * A), y0 = yp + a * dz; if (y0 > -1.1920929e-7f && y0 <= g && g > 0.0f) { t = a; uv.x = saturate(y0 / g); }
  { // sphere at the end; not where the next cone begins
    float od1 = -dot(P1, D), h2 = od1 * od1 - dd * (dot(P1, P1) - r1 * r1);
    if (h2 >= 0.0f) { float s = (-od1 - sqrt(h2)) / dd; if (s <= t && yp + s * dz > g && !(dot(s * D - P1, c[3].xyz - P1) > -(r1 * (c[3].w - r1)))) { t = s; uv.x = 1.0f; } }
  }
  if (all(c[0].xyz == c[1].xyz)) { float h2 = od * od - dd * (oo - r0 * r0); if (h2 >= 0.0f) { float s = (-od - sqrt(h2)) / dd; if (s <= t && yp + s * dz < 0.0f) { t = s; uv.x = 0.0f; } } }
  if (t == HY_FLT_MAX) return false; t += dt; return t >= tmin && t <= tmax;
}
bool point_hit(float3 P, float3 D, float tmin, float tmax, float4 c, out float t) {
  float k = 1.0f / dot(D, D); float3 q = c.xyz - P; float m = dot(q, D) * k; float3 s = q - m * D; float l2 = dot(s, s), r2 = c.w * c.w; t = 0.0f; if (!(l2 <= r2)) return false; t = m - sqrt((r2 - l2) * k); return t >= tmin && t <= tmax;
}

// Box number `box` of a mesh of curves against a ray in object space. prim: its segment, loaded with load_tri().
bool hair_candidate(uint inst, uint mesh, uint box, float3 P, float3 D, float tmin, float tmax, out float t, out float2 uv, out uint prim) {
  StructuredBuffer<MeshRec> mb = ResourceDescriptorHeap[H_MESH]; const uint kind = mb[mesh].kind, split = (kind >> 4) & 15u; const uint parts = 1u << split; prim = box >> split; load_tri(mesh, prim); t = 0.0f; uv = 0.0f;
  if ((inst == g_self.x && g_vi.y == g_self.y) || (inst == g_last.x && prim == g_last.y)) return false;
  bool hit;
  if ((kind & 15u) == HY_KIND_POINT) hit = point_hit(P, D, tmin, tmax, hair_key(g_vi.x), t);
  else {
    float4 c[4]; hair_keys(c); const uint part = box & (parts - 1u), k = kind & 15u;
    [branch] if (k == HY_KIND_RIBBON) { const uint N = kind >> 8, n = N >> split; hit = ribbon_hit(P, D, tmin, tmax, N, part * n, (part + 1u) * n, c, t, uv); }
    else if (k == HY_KIND_THICK) hit = thick_hit(P, D, tmin, tmax, part, split, c, t, uv);
    else hit = cone_hit(P, D, tmin, tmax, c, t, uv);
  }
  return hit;
}

// Attribute of the keys that only elliptical hair closures read
float3 hair_normal(float u) { if (g_mesh.nrm == ST_NONE) return 0.0f; const uint a = g_mesh.nrm + g_vi.x * 12u; return lerp(asfloat(GEO.Load3(a)), asfloat(GEO.Load3(a + 12u)), u); }
/* ---- shading context, curve_shader_setup() and point_shader_setup() ---- */
void hair_ctx(inout ShadeCtx c, float t, float3 D) {      // c.P: on the ray
  const uint kind = g_mesh.kind & 15u; c.kind = kind; c.backfacing = false; const float s = length(hy_transform_dir(c.o2w, 0.57735027f));      // how the object scales a radius
  if (kind == HY_KIND_POINT) {
    const float4 k = hair_key(g_vi.x); c.point_position = hy_transform_point(c.o2w, k.xyz); c.point_radius = k.w * s; c.bary = 0.0f; c.Ng = c.N = normalize(c.P - c.point_position); return;
  }
  float4 k[4]; hair_keys(k); const float u = c.bary.x; const float3 Pl = hy_transform_point(c.w2o, c.P), Dl = normalize(hy_transform_dir(c.w2o, D)); float3 N;
  float3 du = (kind == HY_KIND_LINEAR ? k[2] - k[1] : cr_deriv(k, u)).xyz;
  if (kind == HY_KIND_RIBBON) { const float3 T = normalize(du), B = normalize(cross(T, -Dl)); c.curve_v = c.bary.y; N = normalize(c.curve_v * B - sqrt(max(1.0f - c.curve_v * c.curve_v, 0.0f)) * normalize(cross(T, B))); }
  else { const float3 q = Pl - (kind == HY_KIND_LINEAR ? lerp(k[1], k[2], u) : cr_eval(k, u)).xyz; N = any(q != 0.0f) ? normalize(q) : normalize(hy_transform_dir_transposed(c.o2w, c.I)); }
  c.bary.y = 0.0f; c.N = normalize(hy_transform_dir_transposed(c.w2o, N)); c.dPdu = hy_transform_dir(c.o2w, du); c.Ng = kind == HY_KIND_RIBBON ? c.I : c.N; c.dPdv = cross(c.dPdu, c.Ng);
  c.curve_radius = lerp(k[1].w, k[2].w, u); c.curve_thickness = 2.0f * c.curve_radius * s; c.curve_normal = hair_normal(u);
}
// For the shadow of a curve Cycles looks at the material once per key, from the side: shader_setup_from_curve()
void hair_ctx_key(inout ShadeCtx c, float u) {
  float4 k[4]; hair_keys(k); c.bary = float2(u, 0.0f); c.curve_v = 0.0f; c.P = hy_transform_point(c.o2w, cr_eval(k, u).xyz); c.dPdu = hy_transform_dir(c.o2w, cr_deriv(k, u).xyz);
  const float3 w = normalize(cross(float3(0, 1, 0), c.dPdu)); c.I = c.N = c.Ng = w; c.dPdv = cross(c.dPdu, w); c.ray_length = 0.0f; c.dP = c.dI = 0.0f; c.dPdx = c.dPdy = 0.0f;
  c.curve_radius = lerp(k[1].w, k[2].w, u); c.curve_thickness = 2.0f * c.curve_radius * length(hy_transform_dir(c.o2w, 0.57735027f)); c.curve_normal = hair_normal(u);
}
#endif
