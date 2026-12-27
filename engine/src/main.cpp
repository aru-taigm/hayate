// SPDX-FileCopyrightText: 2026 Hayate authors
// SPDX-License-Identifier: Apache-2.0
#include "render.h"
#include <shellapi.h>
static const char *USAGE = R"(hayate render --pkg DIR --frames 1-10[,20] --out DIR --spp N
  [--size WxH] [--crop l r b t] [--mat DIR] [--dump-aov DIR] [--stats] [--debug] [--consume] [--no-omm] [--omm-level N]
  [--seed N] [--sample-frame N] [--clay] [--no-cutout] [--no-zip] [--slots N] [--batch-ms N] [--wait SECONDS]
  --crop: fractions, left right bottom top, like the Cycles render border.  --consume: delete frames of the package after use.
  --warp: run on the CPU with the Windows software device (slow, for tests without the GPU; no micromaps).
  --serial COST: materials above this cost never overlap on the GPU (faster: big shaders evict each other from the instruction cache).
  --no-share: one shader per material even where only numbers differ (same picture, slower).
  --no-cache, --cache-mb N, --cache-cell PIXELS, --cache-cell2 LOBE_FRACTION, --cache-refresh P, --cache-refresh2 P, --no-cache-moving: material cache.
  --adaptive LEAST-MOST: noisy places get more samples, quiet ones fewer; --spp is the mean (for example --spp 112 --adaptive 48-256).
  --sample-frame N: use the sample sequence of frame N for every frame.
  --denoise none|oidn|temporal  [--window N] [--dn-set name=value] [--oidn DIR] [--dn-overlap]
    oidn: every frame alone, like Cycles.  temporal: uses N frames on each side (needs consecutive frames, a frame is written N frames later).
    The GPU denoises between two frames (--dn-overlap: beside the next frame, slower because the driver switches between CUDA and D3D12); --out gets the denoised frames, --dump-aov still writes the noisy layers.)";
int main(int argc, char **argv) {
  SetConsoleOutputCP(CP_UTF8); Options o; std::vector<int> frames; std::vector<std::string> a; { int n; LPWSTR *w = CommandLineToArgvW(GetCommandLineW(), &n); for (int i = 1; i < n; i++) a.push_back(narrow(w[i])); LocalFree(w); } (void)argc; (void)argv;
  try {
    if (a.empty() || a[0] != "render") { puts(USAGE); return 2; } size_t i = 1; auto val = [&]() -> std::string { if (i + 1 >= a.size()) fail("%s needs a value", a[i].c_str()); return a[++i]; }; auto num = [&] { std::string s = val(); char *e; double v = strtod(s.c_str(), &e); if (*e || s.empty()) fail("'%s' is not a number", s.c_str()); return v; };
    for (; i < a.size(); i++) { const std::string &k = a[i];
      if (k == "--pkg") o.pkg = val(); else if (k == "--mat") o.mat = val(); else if (k == "--out") o.out = val(); else if (k == "--spp") o.spp = (int)num(); else if (k == "--size") { std::string s = val(); if (sscanf(s.c_str(), "%dx%d", &o.w, &o.h) != 2) fail("--size WxH"); }
      else if (k == "--frames") { std::string s = val(); size_t p = 0; while (p < s.size()) { size_t e = s.find(',', p); if (e == s.npos) e = s.size(); std::string q = s.substr(p, e - p); int x, y; int r = sscanf(q.c_str(), "%d-%d", &x, &y); if (r < 1) fail("bad frame list '%s'", s.c_str()); if (r == 1) y = x; for (int f = x; f <= y; f++) frames.push_back(f); p = e + 1; } }
      else if (k == "--crop") { o.crop = true; o.cl = (float)num(); o.cr = (float)num(); o.cb = (float)num(); o.ct = (float)num(); } else if (k == "--dump-aov") { o.aov = val(); o.aov_on = true; } else if (k == "--stats") o.stats = true; else if (k == "--stats-mat") o.stats = o.stats_mat = true; else if (k == "--debug") o.debug = true; else if (k == "--warp") o.warp = true, o.omm = false; else if (k == "--consume") o.consume = true; else if (k == "--no-omm") o.omm = false; else if (k == "--omm-level") o.omm_level = std::clamp((int)num(), 2, 12); else if (k == "--seed") o.seed = (int)num(); else if (k == "--sample-frame") o.spf_offset = (int)num();
      else if (k == "--clay") o.clay = true; else if (k == "--no-cutout") o.no_cutout = true; else if (k == "--no-zip") o.zip = false; else if (k == "--slots") o.slots = (int)num(); else if (k == "--widen") o.widen = (float)num(); else if (k == "--batch-ms") o.batch_ms = (int)num(); else if (k == "--serial") o.serial = (float)num(); else if (k == "--no-share") o.share = false; else if (k == "--no-cache") o.cache_mb = 0; else if (k == "--cache-mb") o.cache_mb = (int)num(); else if (k == "--cache-cell") o.cache_q1 = (float)num(); else if (k == "--cache-cell2") o.cache_q2 = (float)num(); else if (k == "--cache-refresh") o.cache_p1 = (float)num(); else if (k == "--cache-refresh2") o.cache_p2 = (float)num(); else if (k == "--no-cache-moving") o.cache_moving = false; else if (k == "--wait") o.wait = num(); else if (k == "--denoise") { o.denoise = val(); if (o.denoise != "none") o.aov_on = true; } else if (k == "--dn-set") o.dn_set.push_back(val()); else if (k == "--adaptive") { std::string s = val(); if (sscanf(s.c_str(), "%d-%d", &o.amin, &o.amax) != 2 || o.amin < 8 || o.amin % 2 || o.amax <= o.amin) fail("--adaptive LEAST-MOST, for example 48-256"); } else if (k == "--dn-overlap") o.dn_overlap = true; else if (k == "--oidn") o.oidn_dir = val(); else if (k == "--window") o.window = (int)num(); else fail("unknown option %s\n%s", k.c_str(), USAGE); }
    if (o.pkg.empty() || frames.empty() || (o.out.empty() && o.aov.empty())) fail("--pkg, --frames and --out are required\n%s", USAGE); if (o.spp < 1 || o.spp > 65536) fail("--spp must be 1 to 65536"); if (o.amin && (o.spp <= o.amin || o.spp >= o.amax)) fail("--spp must be between the two numbers of --adaptive");
    wchar_t ep[1024]; GetModuleFileNameW(0, ep, 1024); std::string ex = narrow(ep); for (char &c : ex) if (c == '\\') c = '/'; ex = ex.substr(0, ex.rfind('/')); G.shader_dir = ex + "/shaders"; G.common_dir = ex + "/../shaders"; G.cache_dir = ex + "/cache"; double t0 = now(); G.init(o.debug, o.warp); LOG("[gpu] %s%s", narrow(G.name).c_str(), o.debug ? ", debug layer on" : "");
    if (!o.out.empty()) make_dirs(o.out); if (!o.aov.empty()) make_dirs(o.aov); Scene S(o); S.mat_dir = !o.mat.empty() ? o.mat : exists(o.pkg + "/mat/materials_meta.json") ? o.pkg + "/mat" : o.pkg; G.include_dirs = {S.mat_dir}; S.load(); Renderer R(o, S); R.init(); double t1 = now();
    // a loader thread reads the next frames while the GPU works
    std::mutex m; std::condition_variable cv; std::deque<std::unique_ptr<FrameData>> q; std::exception_ptr err; bool stop = false; std::thread th([&] { try { for (int f : frames) { auto d = S.load_frame(f); std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return q.size() < 3 || stop; }); if (stop) return; q.push_back(std::move(d)); cv.notify_all(); } } catch (...) { std::lock_guard<std::mutex> l(m); err = std::current_exception(); cv.notify_all(); } });
    auto next = [&](size_t k) -> FrameData * { if (k >= frames.size()) return nullptr; std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return err || q.size() >= 2 || (k == 0 && q.size() >= 1); }); if (q.size() < (k == 0 ? 1u : 2u)) std::rethrow_exception(err); return k == 0 ? q[0].get() : q[1].get(); };
    size_t popped = 0; std::future<bool> pre;    // pre: upload of the following frame, prepared during this one
    auto at = [&](size_t k) -> FrameData * { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return err || stop || q.size() > k - popped; }); return !stop && q.size() > k - popped ? q[k - popped].get() : nullptr; };
    auto follows = [&](size_t k) { return o.aov_on && k + 1 < frames.size() && frames[k + 1] == frames[k] + 1; };
    try { for (size_t k = 0; k < frames.size(); k++) { FrameData *d; { std::unique_lock<std::mutex> l(m); cv.wait(l, [&] { return err || !q.empty(); }); if (q.empty()) std::rethrow_exception(err); d = q[0].get(); } FrameData *nx = o.aov_on && k + 1 < frames.size() && frames[k + 1] == frames[k] + 1 ? next(k + 1) : nullptr;
        if (pre.valid()) pre.get();
        R.render(*d, nx, [&] { if (k + 1 < frames.size()) pre = std::async(std::launch::async, [&, k] { FrameData *a = at(k + 1), *b = a && follows(k + 1) ? at(k + 2) : nullptr; return a && (b || !follows(k + 1)) && R.prepare_ahead(*a, b); }); });
        std::unique_ptr<FrameData> old; { std::lock_guard<std::mutex> l(m); old = std::move(q.front()); q.pop_front(); popped++; cv.notify_all(); } std::string b = old->base; old.reset(); if (o.consume) { DeleteFileW(widen(b + ".json").c_str()); DeleteFileW(widen(b + ".bin").c_str()); } } R.finish(); }
    catch (...) { { std::lock_guard<std::mutex> l(m); stop = true; o.wait = 0; cv.notify_all(); } th.join(); throw; }
    th.join(); G.flush(); LOG("[done] %d frames, %.3f s/frame, start-up %.2f s, total %.2f s", R.frames, (now() - t1) / std::max(R.frames, 1), t1 - t0, now() - t0); if (o.debug) { G.check_messages(); }
  } catch (std::exception &e) { fflush(stdout); if (G.info) G.check_messages(); fprintf(stderr, "ERROR: %s\n", e.what()); fflush(stderr); TerminateProcess(GetCurrentProcess(), 1); }
  return 0;
}
