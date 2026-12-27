// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// Material cache: what a surface looks like at a point, without everything that depends on the ray, in a world space hash table.
// A cell is a cube (side: a power of two just below cache_q1 pixels, or cache_q2 lobe widths after a bounce) of one instance and one side.
// It holds the values one real path vertex found at its own hit point. A share of the hits (cache_p1/p2) is always evaluated in full and
// replaces the entry, so the mean over time is the mean of the material, normal, AO and bevel over the cell: no filtering of
// roughness or normals, only a shift by less than a cell. Entry 16 bytes: tag (28 bit) | age (4 bit), 3 words; longer ones take 2 lines.
// The material number is a plain part of the tag: two cells of one material may be mixed up once in a while (harmless), but words of another material would be garbage (seen as green sparks).
// The four words of a line are not written in one go: lines of two writers can mix (2 % of the reads were such mixtures). So the hash part of the tag is stored xor a checksum of the words; a mixture does not match and is evaluated again.
#ifndef HY_CACHE_HLSLI
#define HY_CACHE_HLSLI
struct CacheKey { uint bucket, tag, tag2; };
uint4 pcg4d(uint4 v) { v = v * 1664525u + 1013904223u; v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z; v ^= v >> 16u; v.x += v.y * v.w; v.y += v.z * v.x; v.z += v.x * v.y; v.w += v.y * v.z; return v; }
// false: this instance is not cached
bool cache_key(ShadeCtx c, PathRec p, uint mat, out CacheKey k) {
  k = (CacheKey)0; uint ik = rd(H_INSTKEY, c.inst); if (ik == 0) return false;
  float s = c.dP * F.cache_q1; uint lp = 0;
  if (c.bounce > 0) { s = max(s, F.cache_q2 * c.ray_length * rsqrt(max(p.mis_pdf, 0.05f))); lp = (uint)(clamp(floor(log2(max(c.dP, 1e-7f))), -24.0f, 7.0f) + 25.0f); }
  int lv = clamp((int)floor(log2(max(s, 1e-7f))), -20, -2); int3 cell = (int3)floor(c.P * exp2(float(-lv)));
  float3 a = abs(c.Ng); uint ax = a.x >= a.y && a.x >= a.z ? 0u : a.y >= a.z ? 1u : 2u; if (c.Ng[ax] < 0.0f) ax += 3u;
  uint w = (uint)(lv + 32) | (lp << 6) | (ax << 11) | (c.backfacing ? 1u << 14 : 0u);
#if HY_USES_BEVEL
  if (c.min_ray_pdf >= 8.0f) w |= 1u << 15;
#endif
  uint4 h = pcg4d(uint4((uint3)cell, w | (mat << 16))); h = pcg4d(h ^ uint4(ik, rd(H_MATKEY, mat), asuint(c.island), 0u));
  k.bucket = h.x % F.cache_buckets; uint mm = F.nmat > 1u ? (2u << firstbithigh(F.nmat - 1u)) - 1u : 0u; k.tag = 0x8000000u | (h.y & 0x7ffffffu & ~mm) | (mat & mm); k.tag2 = 0x8000000u | (h.z & 0x7ffffffu & ~mm) | (mat & mm); return true;
}
uint cache_x(uint4 l) {   // first word of a line without its checksum = tag << 4 | age
  uint h = l.y * 0x9E3779B1u ^ (l.z * 0x85EBCA6Bu + 0x1234567u) ^ (l.w * 0xC2B2AE35u + 0x89ABCDu); h ^= h >> 15; h *= 0x2C1B3C6Du; h ^= h >> 13;
  uint mm = F.nmat > 1u ? (2u << firstbithigh(F.nmat - 1u)) - 1u : 0u; return l.x ^ (h & ((0x7ffffffu & ~mm) << 4));
}
#define CACHE_LINES ((HY_STATIC_WORDS + 2) / 3)
bool cache_read(CacheKey k, out uint w[HY_STATIC_WORDS]) {
  RWStructuredBuffer<uint4> t = ResourceDescriptorHeap[U_CACHE]; uint b = k.bucket * 4u, i; [unroll] for (i = 0; i < HY_STATIC_WORDS; i++) w[i] = 0;
#if HY_STATIC_WORDS <= 3
  uint4 l = t[b]; if ((cache_x(l) >> 4) != k.tag) { l = t[b + 1u]; if ((cache_x(l) >> 4) != k.tag) { l = t[b + 2u]; if ((cache_x(l) >> 4) != k.tag) { l = t[b + 3u]; if ((cache_x(l) >> 4) != k.tag) return false; } } }
  [unroll] for (i = 0; i < HY_STATIC_WORDS; i++) w[i] = l[i + 1];
#else
  uint4 l = t[b]; if ((cache_x(l) >> 4) != k.tag) { b += 2u; l = t[b]; if ((cache_x(l) >> 4) != k.tag) return false; }
  uint4 m = t[b + 1u]; if ((cache_x(m) >> 4) != k.tag2) return false;
  [unroll] for (i = 0; i < HY_STATIC_WORDS; i++) w[i] = i < 3 ? l[i + 1] : m[i - 2];
#endif
  return true;
}
// Same key, else empty, else the entry that was written longest ago (busy entries are rewritten often, so this is close to least recently used).
void cache_write(CacheKey k, uint w[HY_STATIC_WORDS]) {
  RWStructuredBuffer<uint4> t = ResourceDescriptorHeap[U_CACHE]; uint b = k.bucket * 4u, best = 0, score = 0, step = HY_STATIC_WORDS <= 3 ? 1u : 2u, i;
  for (i = 0; i < 4u; i += step) {
    uint x = cache_x(t[b + i]), q = (x >> 4) == k.tag ? 1000u : (t[b + i].x == 0u ? 500u : 1u + ((F.cache_age - x) & 15u)); if (q > score) { score = q; best = i; }
  }
  uint4 l = uint4((k.tag << 4) | F.cache_age, 0, 0, 0); [unroll] for (i = 0; i < min(HY_STATIC_WORDS, 3); i++) l[i + 1] = w[i]; l.x = cache_x(l); t[b + best] = l;
#if HY_STATIC_WORDS > 3
  l = uint4((k.tag2 << 4) | F.cache_age, 0, 0, 0); [unroll] for (i = 3; i < HY_STATIC_WORDS; i++) l[i - 2] = w[i]; l.x = cache_x(l); t[b + best + 1u] = l;
#endif
}
#endif
