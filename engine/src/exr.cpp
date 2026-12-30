// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
// OpenEXR writer: scan lines, half RGB or RGBA, ZIP (own deflate) or uncompressed.
#include "util.h"
namespace {
struct Bits { std::vector<u8> &o; u64 b = 0; int n = 0; void put(u32 v, int k) { b |= u64(v) << n; n += k; while (n >= 8) { o.push_back(u8(b)); b >>= 8; n -= 8; } } void end() { if (n) { o.push_back(u8(b)); b = 0; n = 0; } } };
// length limited Huffman code lengths (heuristic: halve the counts until the depth fits)
void lengths(std::vector<u32> f, int maxlen, std::vector<u8> &len) {
  int n = (int)f.size(); len.assign(n, 0); for (;;) {
    std::vector<std::pair<u64, int>> h; std::vector<int> par; std::vector<int> leaf; for (int i = 0; i < n; i++) if (f[i]) { h.push_back({f[i], (int)leaf.size()}); leaf.push_back(i); } if (h.empty()) return; if (h.size() == 1) { len[leaf[0]] = 1; return; }
    int m = (int)leaf.size(); par.assign(2 * m, -1); auto gt = [](auto &a, auto &b) { return a > b; }; std::make_heap(h.begin(), h.end(), gt); int nx = m; while (h.size() > 1) { std::pop_heap(h.begin(), h.end(), gt); auto a = h.back(); h.pop_back(); std::pop_heap(h.begin(), h.end(), gt); auto b = h.back(); h.pop_back(); par[a.second] = par[b.second] = nx; h.push_back({a.first + b.first, nx++}); std::push_heap(h.begin(), h.end(), gt); }
    int mx = 0; for (int i = 0; i < m; i++) { int d = 0; for (int k = i; par[k] >= 0; k = par[k]) d++; len[leaf[i]] = (u8)d; mx = std::max(mx, d); } if (mx <= maxlen) return; for (auto &x : f) if (x) x = x / 2 + 1; }
}
void codes(const std::vector<u8> &len, std::vector<u16> &c) { u32 cnt[16] = {}, nx[16] = {}; for (u8 l : len) cnt[l]++; cnt[0] = 0; u32 k = 0; for (int i = 1; i < 16; i++) { k = (k + cnt[i - 1]) << 1; nx[i] = k; } c.assign(len.size(), 0); for (size_t i = 0; i < len.size(); i++) if (len[i]) { u32 v = nx[len[i]]++, r = 0; for (int b = 0; b < len[i]; b++) if (v >> b & 1) r |= 1u << (len[i] - 1 - b); c[i] = (u16)r; } }
const u16 LB[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258}, DB[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const u8 LE[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0}, DE[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
void zlib(const u8 *s, int n, std::vector<u8> &o) {
  o.push_back(0x78); o.push_back(0x01); Bits w{o}; std::vector<int> head(1 << 15, -1), prev(n); struct Sym { u16 l, d; }; std::vector<Sym> sy; auto H = [&](int i) { u32 v; memcpy(&v, s + i, 4); return (v & 0xffffff) * 0x9E3779B1u >> 17; }; int i = 0;
  auto flush = [&](bool last) {
    std::vector<u32> fl(286, 0), fd(30, 0); auto ls = [&](int l) { int k = int(std::upper_bound(LB, LB + 29, l) - LB) - 1; return k; }; auto dsy = [&](int d) { return int(std::upper_bound(DB, DB + 30, d) - DB) - 1; }; for (auto &x : sy) if (x.d) { fl[257 + ls(x.l)]++; fd[dsy(x.d)]++; } else fl[x.l]++; fl[256] = 1; if (std::all_of(fd.begin(), fd.end(), [](u32 v) { return !v; })) fd[0] = 1;
    std::vector<u8> ll, dl, cl; std::vector<u16> lc, dc, cc; lengths(fl, 15, ll); lengths(fd, 15, dl); codes(ll, lc); codes(dl, dc); int nl = 286, nd = 30; while (nl > 257 && !ll[nl - 1]) nl--; while (nd > 1 && !dl[nd - 1]) nd--;
    std::vector<u8> all(ll.begin(), ll.begin() + nl); all.insert(all.end(), dl.begin(), dl.begin() + nd); std::vector<std::pair<u8, u8>> r; for (size_t k = 0; k < all.size();) { size_t e = k; while (e < all.size() && all[e] == all[k]) e++; int run = int(e - k); u8 v = all[k]; k = e; if (!v) { while (run >= 11) { int q = std::min(run, 138); r.push_back({18, u8(q - 11)}); run -= q; } if (run >= 3) { r.push_back({17, u8(run - 3)}); run = 0; } } else { r.push_back({v, 0}); run--; while (run >= 3) { int q = std::min(run, 6); r.push_back({16, u8(q - 3)}); run -= q; } } while (run-- > 0) r.push_back({v, 0}); }
    std::vector<u32> fc(19, 0); for (auto &x : r) fc[x.first]++; lengths(fc, 7, cl); codes(cl, cc); static const u8 ord[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15}; int nc = 19; while (nc > 4 && !cl[ord[nc - 1]]) nc--; w.put(last, 1); w.put(2, 2); w.put(nl - 257, 5); w.put(nd - 1, 5); w.put(nc - 4, 4); for (int k = 0; k < nc; k++) w.put(cl[ord[k]], 3); for (auto &x : r) { w.put(cc[x.first], cl[x.first]); if (x.first == 16) w.put(x.second, 2); if (x.first == 17) w.put(x.second, 3); if (x.first == 18) w.put(x.second, 7); }
    for (auto &x : sy) if (x.d) { int a = ls(x.l), b = dsy(x.d); w.put(lc[257 + a], ll[257 + a]); w.put(x.l - LB[a], LE[a]); w.put(dc[b], dl[b]); w.put(x.d - DB[b], DE[b]); } else w.put(lc[x.l], ll[x.l]); w.put(lc[256], ll[256]); sy.clear(); };
  while (i < n) { int bl = 0, bd = 0; if (i + 4 <= n) { u32 h = H(i); int c = head[h]; for (int t = 0; t < 8 && c >= 0 && i - c <= 32768; t++, c = prev[c]) { int l = 0, m = std::min(258, n - i); while (l < m && s[c + l] == s[i + l]) l++; if (l > bl) { bl = l; bd = i - c; } } prev[i] = head[h]; head[h] = i; }
    if (bl >= 4) { sy.push_back({(u16)bl, (u16)bd}); for (int k = 1; k < bl; k++) if (i + k + 4 <= n) { u32 h = H(i + k); prev[i + k] = head[h]; head[h] = i + k; } i += bl; } else sy.push_back({s[i++], 0}); if (sy.size() >= 60000 && i < n) flush(false); }
  flush(true); w.end(); u32 a = 1, b = 0; for (int k = 0; k < n; k++) { a = (a + s[k]) % 65521; b = (b + a) % 65521; } u32 ad = b << 16 | a; for (int k = 3; k >= 0; k--) o.push_back(u8(ad >> (8 * k)));
}
}
void write_exr(const std::string &path, int w, int h, const u16 *px, int stride, bool zip, bool alpha) {
  const int nc = alpha ? 4 : 3;
  std::vector<u8> o; auto put = [&](const void *d, size_t n) { o.insert(o.end(), (const u8 *)d, (const u8 *)d + n); }; auto i32 = [&](int v) { put(&v, 4); }; auto f32 = [&](float v) { put(&v, 4); }; auto str = [&](const char *s) { put(s, strlen(s) + 1); }; auto attr = [&](const char *n, const char *t, int sz) { str(n); str(t); i32(sz); };
  i32(20000630); i32(2); attr("channels", "chlist", 18 * nc + 1); for (const char *c : {"A", "B", "G", "R"}) { if (*c == 'A' && !alpha) continue; str(c); i32(1); i32(0); i32(1); i32(1); } o.push_back(0); attr("compression", "compression", 1); o.push_back(zip ? 3 : 0); for (const char *n : {"dataWindow", "displayWindow"}) { attr(n, "box2i", 16); i32(0); i32(0); i32(w - 1); i32(h - 1); } attr("lineOrder", "lineOrder", 1); o.push_back(0); attr("pixelAspectRatio", "float", 4); f32(1); attr("screenWindowCenter", "v2f", 8); f32(0); f32(0); attr("screenWindowWidth", "float", 4); f32(1); o.push_back(0);
  int bl = zip ? 16 : 1, nb = (h + bl - 1) / bl; std::vector<std::vector<u8>> blocks(nb);
  parallel(nb, zip ? 1 : 64, [&](i64 a, i64 b) { std::vector<u8> raw, t; for (i64 k = a; k < b; k++) {
    int y0 = int(k) * bl, y1 = std::min(h, y0 + bl); raw.resize(size_t(y1 - y0) * w * nc * 2); u16 *q = (u16 *)raw.data(); for (int y = y0; y < y1; y++) for (int c = nc - 1; c >= 0; c--) for (int x = 0; x < w; x++) *q++ = px[(size_t(y) * w + x) * stride + c]; auto &r = blocks[k]; int hd[2] = {y0, (int)raw.size()}; r.assign((u8 *)hd, (u8 *)hd + 8);
    if (zip) { t.resize(raw.size()); size_t n = raw.size(), m = (n + 1) / 2; for (size_t i = 0; i < n; i++) t[(i & 1 ? m : 0) + i / 2] = raw[i]; int p = t[0]; for (size_t i = 1; i < n; i++) { int d = int(t[i]) - p + 128; p = t[i]; t[i] = u8(d); } std::vector<u8> z; z.reserve(n); zlib(t.data(), (int)n, z); if (z.size() < n) { int s = (int)z.size(); memcpy(&r[4], &s, 4); r.insert(r.end(), z.begin(), z.end()); continue; } }
    r.insert(r.end(), raw.begin(), raw.end()); } });
  u64 off = o.size() + u64(nb) * 8; for (auto &b : blocks) { put(&off, 8); off += b.size(); } for (auto &b : blocks) put(b.data(), b.size()); write_file(path, o.data(), o.size());
}
