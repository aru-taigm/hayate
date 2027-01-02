// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Sliding-window accumulation of demodulated illumination. All images are raw buffers, row major. See temporal.h for the pipeline.
#include "../../engine/shaders/lens.hlsli"
cbuffer C : register(b0) {
  uint W, H; int Dir; uint Flags;                    // Dir: +1 / -1 = direction of this step in time
  row_major float4x4 PN, PM;                         // world -> pixel of the output frame n and of the neighbour m
  row_major float3x4 R;                              // cs_pack: world -> camera rotation. otherwise: pixel -> world direction of frame n (sky)
  float Fpx, Ap, FdN, FdM;                           // pixels per unit tangent, aperture radius, focus distances
  float Eps, Fall, D0, Rel;                          // demodulation epsilon, statistical test: falloff, free zone, relative floor
  float Abs, PosTol, NrmK, AlbK;
  float PRel, PAbs, SigF, Cubic;                     // post filter tolerances, sigma factor, cubic kernel parameter (0 = bilinear, .5 = Catmull-Rom)
  uint GeoMode, Patch, Base, FrameK, Whiten, WMode, Feat; float MixK, Inner; uint KindN, KindM, pad; float4 LensN[2], LensM[2], PlaceN, PlaceM;                 // Kind .. Place: lenses of both frames, see hayate_denoise.h. GeoMode 0: object id + position, 1: position only, 2: neither. Base: byte offset step of the OIDN workspace
};
#define SKY 0xffffffffu
uint ix(int2 p) { return uint(p.y) * W + uint(p.x); }
float3 h3(uint2 v) { return f16tof32(uint3(v.x & 0xffff, v.x >> 16, v.y & 0xffff)); }
float hw(uint2 v) { return f16tof32(v.y >> 16); }
uint2 ph(float4 v) { v = min(v, 65504.); uint4 u = f32tof16(v); return uint2(u.x | (u.y << 16), u.z | (u.w << 16)); }
float lum(float3 c) { return dot(c, float3(.2126, .7152, .0722)); }
float2 octe(float3 n) { n /= max(abs(n.x) + abs(n.y) + abs(n.z), 1e-9); if (n.z < 0) n.xy = (1 - abs(n.yx)) * float2(n.x >= 0 ? 1 : -1, n.y >= 0 ? 1 : -1); return n.xy; }
float3 octd(float2 e) { float3 n = float3(e, 1 - abs(e.x) - abs(e.y)); if (n.z < 0) n.xy = (1 - abs(n.yx)) * float2(n.x >= 0 ? 1 : -1, n.y >= 0 ? 1 : -1); return normalize(n); }
uint po(float3 n) { int2 i = int2(round(clamp(octe(n), -1, 1) * 32767)); return (uint(i.x) & 0xffff) | (uint(i.y) << 16); }
float3 uo(uint v) { return octd(max(float2(int(v << 16) >> 16, int(v) >> 16) / 32767., -1)); }

// ---------------- pack: engine buffers -> ring slot + OIDN workspace
#ifdef PACK
RWByteAddressBuffer iA : register(u0), iB : register(u1), iAl : register(u2), iN : register(u3), iP : register(u4), iO : register(u5), iDp : register(u6), iDn : register(u7), oG : register(u8), oI : register(u9), oX : register(u10), ws : register(u11), cnt : register(u12);
[numthreads(8, 8, 1)] void main(uint2 p : SV_DispatchThreadID) {
  if (any(p >= uint2(W, H))) return; uint i = ix(p); float3 a = h3(iA.Load2(i * 8)), b = h3(iB.Load2(i * 8)), al = h3(iAl.Load2(i * 8)), n = h3(iN.Load2(i * 8)); uint4 g = uint4(iP.Load3(i * 12), iO.Load(i * 4)); float3 dp = h3(iDp.Load2(i * 8)), dn = h3(iDn.Load2(i * 8));
  bool bad = !all(isfinite(a)) || !all(isfinite(b)) || !all(isfinite(al)) || !all(isfinite(n)) || (g.w != SKY && !all(isfinite(asfloat(g.xyz)))); if (bad) { cnt.InterlockedAdd(0, 1); a = b = 0; if (!all(isfinite(al))) al = 0; if (!all(isfinite(n))) n = 0; g.xyz = 0; g.w = SKY; dp = dn = 0; }
  a = max(a, 0); b = max(b, 0); al = max(al, 0); float3 k = 1 / (al + Eps); oG.Store4(i * 16, g); const float ns = max(hw(iA.Load2(i * 8)), 1); uint2 u = ph(float4(al, min(length(n), 1))), d0 = ph(float4(dp, dn.x)), d1 = ph(float4(dn.yz, 0, 0));
  float3 A = a * k, B = b * k; oI.Store4(i * 16, uint4(ph(float4(A, B.x)), ph(float4(B.yz, ns, 0)))); oX.Store2(i * 24, u); oX.Store4(i * 24 + 8, uint4(po(n), d0, d1.x));
  ws.Store2(i * 8, ph(float4(a, 0))); ws.Store2(Base + i * 8, ph(float4(b, 0))); ws.Store2(2 * Base + i * 8, ph(float4(al, 0))); ws.Store2(3 * Base + i * 8, ph(float4(mul((float3x3)R, n), 0))); ws.Store2(4 * Base + i * 8, ph(float4(lerp(a, b, Rel), 0)));      // Rel = share of B in the mean
}
#endif

// ---------------- guide: per-frame denoised halves -> illumination guide + its own error estimate, clean features
#ifdef GUIDE
RWByteAddressBuffer ws : register(u0), oD : register(u1), oC : register(u2), oI : register(u3);
[numthreads(8, 8, 1)] void main(uint2 p : SV_DispatchThreadID) {
  if (any(p >= uint2(W, H))) return; uint i = ix(p); float3 al = max(h3(ws.Load2(2 * Base + i * 8)), 0), n = h3(ws.Load2(3 * Base + i * 8)), A = 0, B = 0; float v = 0, s = 0, rv = 0;
  [unroll] for (int y = -2; y <= 2; ++y) [unroll] for (int x = -2; x <= 2; ++x) {
    int2 q = clamp(int2(p) + int2(x, y), 0, int2(W, H) - 1); uint j = ix(q); float3 k = 1 / (max(h3(ws.Load2(2 * Base + j * 8)), 0) + Eps), a = h3(ws.Load2(5 * Base + j * 8)) * k, b = h3(ws.Load2(6 * Base + j * 8)) * k; float w = exp(-.35 * (x * x + y * y)); float3 d = a - b; v += w * dot(d, d) / 3; s += w; d = (max(h3(ws.Load2(j * 8)), 0) - max(h3(ws.Load2(Base + j * 8)), 0)) * k; rv += w * dot(d, d) / 3; if (!x && !y) { A = a; B = b; }
  }
  if (Flags & 4) { float3 k = 1 / (al + Eps), a = max(h3(ws.Load2(i * 8)), 0) * k, b = max(h3(ws.Load2(Base + i * 8)), 0) * k; oI.Store4(i * 16, uint4(ph(float4(a, b.x)), ph(float4(b.yz, f16tof32(oI.Load(i * 16 + 12) & 0xffff), sqrt(rv / s) * .5)))); }      // w: sd of the raw frame. demodulate by the clean albedo
  oD.Store2(i * 8, ph(float4(lerp(A, B, Rel), sqrt(v / s) * .5))); oC.Store4(i * 16, uint4(ph(float4(al, n.x)), ph(float4(n.yz, 0, 0))));      // sd of the mean of two halves = |A-B|/2
}
#endif

// ---------------- one step of the window, part 1: move the expected surface point to frame m and resample what is seen there (POST: the denoised illumination instead of the two noisy halves)
// The film filter (Blackman-Harris 1.5 px) makes the picture band limited, so a cubic kernel moves it by a fraction of a pixel almost without loss; bilinear would blur away the fine light (measured, docs/notes-denoise.md).
#if defined(WARP) || defined(POST)
RWByteAddressBuffer gN : register(u0), xN : register(u1), dN : register(u2), gM : register(u3), xM : register(u4), dM : register(u5), iM : register(u6), st : register(u7), oW : register(u8), iN : register(u9), oF : register(u10), cN : register(u11);
bool in_(int2 q) { return all(q >= 0) && all(q < int2(W, H)); }
float3 pr(row_major float4x4 m, uint kind, float4 a, float4 b, float4 pl, float3 P) {      // place in the picture and depth
  float4 q = float4(P, 1);
  if (kind >= 2u) { float3 d = mul(m, q).xyz; return float3((lens_place(kind, a, b, d) - pl.yw) / pl.xz, length(d)); }
  if (kind == LENS_ORTHOGRAPHIC) return float3(dot(m[0], q), dot(m[1], q), dot(m[2], q));
  float w = dot(m[3], q); return float3(float2(dot(m[0], q), dot(m[1], q)) / w, w);
}
float3 dirN(float2 c) { return lens_direction(KindN, LensN[0], LensN[1], c * PlaceN.xz + PlaceN.yw); }      // of a panorama
float3 sky_dir(float2 c) { return KindN >= 2u ? mul(dirN(c), (float3x3)PN) : KindN == LENS_ORTHOGRAPHIC ? PN[2].xyz : mul((float3x3)R, float3(c, 1)); }
float3 mv(RWByteAddressBuffer x, uint i) { if (Dir < 0) return h3(x.Load2(i * 24 + 12)); uint3 v = uint3(x.Load2(i * 24 + 16), 0); return f16tof32(uint3(v.x >> 16, v.y & 0xffff, v.y >> 16)); }
float4 cub(float t) { float a = -Cubic, t2 = t * t, t3 = t2 * t; return float4(a * (t3 - 2 * t2 + t), (a + 2) * t3 - (a + 3) * t2 + 1, -(a + 2) * t3 + (2 * a + 3) * t2 - a * t, a * (t2 - t3)); }
[numthreads(8, 8, 1)] void main(uint2 p : SV_DispatchThreadID) {
  if (any(p >= uint2(W, H))) return; uint i = ix(p); uint4 g = gN.Load4(i * 16); float3 P = asfloat(g.xyz), E; bool sky = g.w == SKY; uint f; float2 c = float2(p) + .5, u;
  if (FrameK == 1) { E = sky ? sky_dir(c) : P + mv(xN, i); f = sky && all(E == 0) ? 0 : 1; if (!sky) { float3 z = h3(xN.Load2(i * 24 + 12)); uint2 v = xN.Load2(i * 24 + 16); float3 y = f16tof32(uint3(v.x >> 16, v.y & 0xffff, v.y >> 16)); if (any(z != 0) || any(y != 0)) f = 3; } }
  else { uint4 s = st.Load4(i * 16); E = asfloat(s.xyz); f = s.w; }
#ifndef POST
  if (Feat) oF.Store4(i * 16, 0);
#endif
  if (!(f & 1)) { oW.Store4(i * 16, 0); return; }
  float Wm; if (!sky) { float3 v = pr(PM, KindM, LensM[0], LensM[1], PlaceM, E); Wm = v.z; u = c + v.xy - pr(PN, KindN, LensN[0], LensN[1], PlaceN, P).xy; }
  else if (KindM == LENS_ORTHOGRAPHIC) { Wm = KindN == KindM ? 1 : 0; u = c; }      // one direction everywhere; whether it is the same one is seen from the light
  else if (KindM >= 2u) { Wm = 1; u = (lens_place(KindM, LensM[0], LensM[1], mul((float3x3)PM, E)) - PlaceM.yw) / PlaceM.xz; }
  else { Wm = dot(PM[3].xyz, E); u = float2(dot(PM[0].xyz, E), dot(PM[1].xyz, E)) / Wm; }
  if (!(Wm > 0) || !all(u >= 0) || !all(u < float2(W, H))) { st.Store4(i * 16, uint4(asuint(E), 0)); oW.Store4(i * 16, 0); return; }
  float pix = KindN == LENS_ORTHOGRAPHIC ? 1 / Fpx : KindN >= 2u ? Wm * length(dirN(c + .5) - dirN(c - .5)) * .7071 : Wm / Fpx;      // size of a pixel there
  float tol = PosTol * (pix + Ap * abs(Wm - FdM) / max(FdM, 1e-3)); float3 N = uo(xN.Load(i * 24 + 8)), al = h3(xN.Load2(i * 24)); float2 b = u - .5, fr = frac(b); int2 q0 = int2(floor(b)); float4 cx = cub(fr.x), cy = cub(fr.y);
  float3 A1 = 0, B1 = 0, G1 = 0, A3 = 0, B3 = 0, G3 = 0, adv = 0; float bw = 0, cnt = 0; float3 bA = 0, bB = 0; float w1 = 0, w3 = 0, s1 = 0, s3 = 0, v3 = 0, n3 = 0, best = 1e30; float3 Fa1 = 0, Fn1 = 0, Fa3 = 0, Fn3 = 0; bool hit = false;
  for (int y = -1; y < 3; ++y) for (int x = -1; x < 3; ++x) {
    int2 q = q0 + int2(x, y); bool inner = x >= 0 && x < 2 && y >= 0 && y < 2; float k3 = cx[x + 1] * cy[y + 1], k1 = inner ? (x ? fr.x : 1 - fr.x) * (y ? fr.y : 1 - fr.y) : 0; n3 += abs(k3); if (!in_(q)) continue;
    uint j = ix(q); uint4 k = gM.Load4(j * 16); bool same = k.w == g.w; float3 r = asfloat(k.xyz) - E; float dist = sky ? 0 : length(r); if (inner && same && dist < best) { best = dist; hit = true; if (!sky) adv = mv(xM, j); }
    if (sky != (k.w == SKY) || (GeoMode == 0 && !same)) continue; float v = 1;
    if (GeoMode < 2 && !sky) { float pl = dot(N, r); v *= exp(-pl * pl / (tol * tol)) * exp(-dist * dist / (16 * tol * tol)); }
    uint2 xa = xM.Load2(j * 24); float3 am = h3(xa), nm = uo(xM.Load(j * 24 + 8)), da = am - al; float ra = sqrt(dot(da, da) / 3) / (max(lum(al), lum(am)) + .03); v *= exp(-AlbK * AlbK * ra * ra); if (!sky) v *= saturate(1 - NrmK * (1 - dot(N, nm))); if (v < 1e-3) continue;
#ifdef POST
    float3 a = h3(dM.Load2(j * 8)), bb = 0, d = a; float sg = 0;
#else
    uint4 l = iM.Load4(j * 16); float3 a = h3(l.xy), bb = f16tof32(uint3(l.y >> 16, l.z & 0xffff, l.z >> 16)); uint2 e = dM.Load2(j * 8); float3 d = h3(e); float sg = hw(e);
#endif
    float z = k1 * v; if (z > bw) { bw = z; bA = a - d; bB = bb - d; } A1 += z * a; B1 += z * bb; G1 += z * d; s1 += z * sg; w1 += z; z = k3 * v; A3 += z * a; B3 += z * bb; G3 += z * d; s3 += z * sg; w3 += z; v3 += abs(k3) * v;
#ifndef POST
    cnt += k1 * v * f16tof32(l.w & 0xffff);
    nm *= hw(xa); Fa1 += k1 * v * am; Fn1 += k1 * v * nm; Fa3 += k3 * v * am; Fn3 += k3 * v * nm;
#endif
  }
  if (f & 2) { if (hit && best < 8 * tol + .02) E += adv; else f = 0; } st.Store4(i * 16, uint4(asuint(E), f));          // moving surface that got lost: stop following it
  if (w1 < .02) { oW.Store4(i * 16, 0); return; }
  const float w0 = w1; float W1 = 1;
  float t = Cubic > 0 ? saturate((v3 / n3 - .7) * 5) : 0; float3 A = A1 / w1, B = B1 / w1, G = G1 / w1; float sv = s1 / w1; if (t > 0) { A = lerp(A, A3 / w3, t); B = lerp(B, B3 / w3, t); G = lerp(G, G3 / w3, t); }      // cubic only where (nearly) all 16 taps show the same surface
#ifndef POST
  if (Feat) { float3 fa = lerp(Fa1 / w1, t > 0 ? Fa3 / w3 : 0, t), fn = lerp(Fn1 / w1, t > 0 ? Fn3 / w3 : 0, t); oF.Store4(i * 16, uint4(ph(float4(max(fa, 0), min(w1, 1))), ph(float4(fn, 0)))); }      // raw features: they do not depend on the light, so the light test does not apply to them
  if (Whiten) { A = bA + G; B = bB + G; }                 // noise from ONE pixel (stays white, OIDN needs that), the picture itself (guide) resampled with the cubic kernel
#endif
  uint2 dn = dN.Load2(i * 8); float3 C = h3(dn), e = C - G; float L = .5 * lum(C + max(G, 0)), q;
#ifdef POST
  q = PRel * L + PAbs; q *= q;
#else
  float su = hw(dn), z = Rel * L + Abs; q = SigF * SigF * (su * su + sv * sv) + z * z;
#endif
  float d2 = dot(e, e) / 3 / q;
#ifndef POST
  if (MixK > 0 && !sky) {                                 // mixed pixels: the resampled neighbour must show the same blend of surfaces as this pixel, else its light (demodulated with another albedo) is not ours
    float3 a0 = h3(cN.Load2(i * 16)), a1 = lerp(Fa1 / w1, t > 0 ? Fa3 / w3 : 0, t), n0 = N * hw(xN.Load2(i * 24)), n1 = lerp(Fn1 / w1, t > 0 ? Fn3 / w3 : 0, t); a1 -= a0; n1 -= n0; float ra = dot(a1, a1) / 3 / pow(lum(a0) + .03, 2);
    w1 *= exp(-MixK * MixK * (ra + .25 * dot(n1, n1)));
  }
#endif
#ifndef POST
  if (WMode) { float rs = f16tof32(iN.Load(i * 16 + 12) >> 16); d2 = (dot(e, e) / 3 - SigF * SigF * (su * su + sv * sv)) / (rs * rs + z * z); }      // squared bias in units of the raw noise variance of one frame
#endif
#ifndef POST
  // Adaptive sampling: a place with r times as many samples as this pixel has 1/r of its noise, so it counts r times as much. The squared bias is then measured against that smaller noise: w = r / (1 + Fall * r * bias) in the next step.
  if (Flags & 8) { const float r = clamp(cnt / w0 / max(f16tof32(iN.Load(i * 16 + 12) & 0xffff), 1), .0625, 16); w1 = min(w1, 1) * r; if (WMode) d2 *= r; W1 = 16; }
#endif
  uint2 a2 = ph(float4(A, B.x)), b2 = ph(float4(B.yz, min(w1, W1), clamp(d2, -60000., 60000.))); oW.Store4(i * 16, uint4(a2, b2));
}
#endif

// ---------------- part 2: smooth the test over a small patch, add up
#ifdef GATHER
RWByteAddressBuffer iW : register(u0), acc : register(u1), iF : register(u2), aF : register(u3);
[numthreads(8, 8, 1)] void main(uint2 p : SV_DispatchThreadID) {
  if (any(p >= uint2(W, H))) return; uint i = ix(p); if (Feat) { uint4 z = iF.Load4(i * 16); float g = hw(z.xy); if (g > 0) { aF.Store4(i * 32, asuint(asfloat(aF.Load4(i * 32)) + g * float4(h3(z.xy), 1))); aF.Store3(i * 32 + 16, asuint(asfloat(aF.Load3(i * 32 + 16)) + g * h3(z.zw))); } }
  uint4 c = iW.Load4(i * 16); float w = f16tof32(c.w & 0xffff); if (w <= 0) return; int r = int(Patch); float s = 0, n = 0, sg = max(.5 * r, .5);
  for (int y = -r; y <= r; ++y) for (int x = -r; x <= r; ++x) { int2 q = int2(p) + int2(x, y); if (any(q < 0) || any(q >= int2(W, H))) continue; uint t = iW.Load(ix(q) * 16 + 12); float a = f16tof32(t & 0xffff) * exp(-(x * x + y * y) / (2 * sg * sg)); s += a * f16tof32(t >> 16); n += a; }
  float bias = s / n; if (Inner > 0 && !(Flags & 2)) { s = n = 0; for (int y1 = -1; y1 <= 1; ++y1) for (int x1 = -1; x1 <= 1; ++x1) { int2 q = int2(p) + int2(x1, y1); if (any(q < 0) || any(q >= int2(W, H))) continue; uint t = iW.Load(ix(q) * 16 + 12); float a = f16tof32(t & 0xffff) * exp(-2. * (x1 * x1 + y1 * y1)); s += a * f16tof32(t >> 16); n += a; } bias = max(bias, Inner * s / n); }      // a thin edge must not hide in the mean of the big patch
  w *= WMode && !(Flags & 2) ? 1 / (1 + Fall * max(bias - D0, 0)) : exp(-Fall * max(bias - D0, 0)); if (w < 1e-3) return; float4 sA = asfloat(acc.Load4(i * 32)), sB = asfloat(acc.Load4(i * 32 + 16)); float3 A = h3(c.xy), B = f16tof32(uint3(c.y >> 16, c.z & 0xffff, c.z >> 16));
  sA += w * float4(A, 1); sB += float4(w * B, w * w); acc.Store4(i * 32, asuint(sA)); acc.Store4(i * 32 + 16, asuint(sB));
}
#endif

// ---------------- start values and results
#ifdef BEGIN
RWByteAddressBuffer iN : register(u0), acc : register(u1), xN : register(u2), aF : register(u3);
[numthreads(8, 8, 1)] void main(uint2 p : SV_DispatchThreadID) {
  if (any(p >= uint2(W, H))) return; uint i = ix(p);
  if (Flags & 2) { float3 e = h3(iN.Load2(i * 8)); acc.Store4(i * 32, asuint(float4(e, 1))); acc.Store4(i * 32 + 16, asuint(float4(0, 0, 0, 1))); return; }
  if (Feat) { uint2 z = xN.Load2(i * 24); aF.Store4(i * 32, asuint(float4(h3(z), 1))); aF.Store4(i * 32 + 16, asuint(float4(uo(xN.Load(i * 24 + 8)) * hw(z), 0))); }
  uint4 l = iN.Load4(i * 16); acc.Store4(i * 32, asuint(float4(h3(l.xy), 1))); acc.Store4(i * 32 + 16, asuint(float4(f16tof32(uint3(l.y >> 16, l.z & 0xffff, l.z >> 16)), 1)));
}
#endif
#ifdef RESOLVE
RWByteAddressBuffer acc : register(u0), xN : register(u1), cN : register(u2), ws : register(u3), oE : register(u4), oV : register(u5), aF : register(u6);
[numthreads(8, 8, 1)] void main(uint2 p : SV_DispatchThreadID) {
  if (any(p >= uint2(W, H))) return; uint i = ix(p); float4 a = asfloat(acc.Load4(i * 32)), b = asfloat(acc.Load4(i * 32 + 16)); uint4 c = cN.Load4(i * 16); float3 clean = h3(c.xy);
  if (Flags & 2) { float3 e = a.xyz / a.w; oE.Store2(i * 8, ph(float4(max(e * (clean + Eps), 0), a.w * a.w / b.w))); return; }      // post stage: final colour, w = effective number of frames
  float3 l = lerp(a.xyz, b.xyz, Rel) / a.w, al = Flags & 4 ? clean : h3(xN.Load2(i * 24)); ws.Store2(i * 8, ph(float4(l * (al + Eps), 0))); ws.Store2(2 * Base + i * 8, ph(float4(clean, 0))); ws.Store2(3 * Base + i * 8, ph(float4(f16tof32(c.y >> 16), f16tof32(c.z & 0xffff), f16tof32(c.z >> 16), 0)));
  if (Feat) { float4 z = asfloat(aF.Load4(i * 32)); ws.Store2(2 * Base + i * 8, ph(float4(z.xyz / z.w, 0))); ws.Store2(3 * Base + i * 8, ph(float4(mul((float3x3)R, asfloat(aF.Load3(i * 32 + 16)) / z.w), 0))); }      // R = world -> camera here; the features go through the OIDN prefilter again
  oV.Store2(i * 8, ph(float4(l * (al + Eps), a.w * a.w / b.w)));                                                                 // accumulated, not yet spatially denoised
}
#endif
#ifdef ILLUM
RWByteAddressBuffer ws : register(u0), cN : register(u1), oE : register(u2), iG : register(u3);                 // denoised colour -> illumination for the post stage
[numthreads(8, 8, 1)] void main(uint2 p : SV_DispatchThreadID) {
  if (any(p >= uint2(W, H))) return; uint i = ix(p);
  if (Feat > 1) { float3 a = max(h3(ws.Load2(2 * Base + i * 8)), 0), n = h3(ws.Load2(3 * Base + i * 8)); cN.Store4(i * 16, uint4(ph(float4(a, n.x)), ph(float4(n.yz, 0, 0)))); }      // the better features stay with the frame
  oE.Store2(i * 8, ph(float4(max(h3(ws.Load2(5 * Base + i * 8)), 0) / (h3(cN.Load2(i * 16)) + Eps), hw(iG.Load2(i * 8)) * SigF))); }
#endif
