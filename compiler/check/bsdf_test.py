# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Closure tests against Cycles: material_eval + bsdf_eval with a hard sun (exact), denoising features, and the reflected
radiance of a smooth environment estimated with bsdf_sample and, independently, with bsdf_eval on uniform directions.
  blender -b --factory-startup -P bsdf_test_blend.py -- out/compiler/bsdf
  python bsdf_test.py out/compiler/bsdf [--warp] [--samples N]"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, '..'))
import compile_materials as cm
from node_test import dxc, run, F
sys.setrecursionlimit(20000)
MAIN = '''
#include HY_MATERIAL_FILE
#include "test_engine.hlsli"
uint hash(uint x) { x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16); }
uint pcg(inout uint s) { s = s * 747796405u + 2891336453u; const uint w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
float rnd(inout uint s) { return (float)(pcg(s) >> 8) * (1.0f / 16777216.0f); }
float3 env(float3 d) { return 0.5f + 0.5f * d; }
/* Cycles' environment pdf (mean radiance) and power heuristic: light sampling uses bsdf_eval, bsdf hits use bsdf_sample. */
float env_pdf(float3 d) { return (0.5f + 0.5f * (d.x + d.y + d.z) / 3.0f) / (2.0f * HY_PI); }
float heur(float p, float q) { return p * p / (p * p + q * q); }
[RootSignature("SRV(t0), SRV(t1), UAV(u0)")]
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID)
{
  const uint n = asuint(g_const(12).x), first = asuint(g_const(12).y), px = id.x;
  ShadeCtx c = load_ctx(px);
  c.path_flags = HY_PATH_WANT_FEATURES;
  Surface s;
  material_eval(c, s);
  float3 f;
  float pdf, r;
  bsdf_eval(s, c, g_const(11).xyz, f, pdf, r);
#ifdef HY_HUANG_DECL   /* the integration over the width uses random numbers: average them, as Cycles does with its samples */
  for (uint k = 1; k < 64; k++) {
    c.rng = k;
    float3 f2;
    bsdf_eval(s, c, g_const(11).xyz, f2, pdf, r);
    f += (f2 - f) / (k + 1);
  }
  c.rng = 0;
#endif
  const uint o = px * 120u;
  u_out.Store3(o, asuint(s.emission + f * g_const(11).w));
  u_out.Store3(o + 12u, asuint(s.albedo * s.feature_weight + s.emission)); /* the engine adds the emission part */
  u_out.Store3(o + 24u, asuint(s.normal * s.feature_weight));
  float3 mis = 0.0f, a = 0.0f, a2 = 0.0f, b = 0.0f, dev = 0.0f;
  uint seed = hash(px + 0x9e3779b9u);
  for (uint i = 0; i < n; i++) {
    float3 u, wi;
    seed = hash(seed ^ (i * 0x2545f491u + 1u));
    u.x = (i + rnd(seed)) / (float)n;            /* a little stratification */
    u.y = rnd(seed);
    u.z = rnd(seed);
    uint l;
    if (bsdf_sample(s, c, u, wi, f, pdf, l, r)) {
      const float3 v = f / pdf * env(wi);
      a += v;
      mis += v * ((l & (HY_LABEL_SINGULAR | HY_LABEL_TRANSPARENT)) ? 1.0f : heur(pdf, env_pdf(wi)));
      a2 += v * v;
      float3 f2;
      float p2, r2;
      if (!(l & HY_LABEL_SINGULAR)) {
        bsdf_eval(s, c, wi, f2, p2, r2);
        dev = max(dev, float3(abs(p2 - pdf) / pdf, hy_max3(abs(f2 - f)) / max(hy_max3(f), 1e-6f), 0));
      }
    }
    const float z = 1.0f - 2.0f * (i + rnd(seed)) / (float)n, phi = HY_2PI * rnd(seed), q = sqrt(max(1.0f - z * z, 0.0f));
    wi = float3(q * cos(phi), q * sin(phi), z);
    bsdf_eval(s, c, wi, f, pdf, r);
    b += f * (4.0f * HY_PI) * env(wi);
    mis += f * (4.0f * HY_PI) * env(wi) * heur(env_pdf(wi), pdf);
  }
  u_out.Store3(o + 36u, asuint(s.emission + a / n));
  u_out.Store3(o + 48u, asuint(max(a2 / n - (a / n) * (a / n), 0.0f)));
  u_out.Store3(o + 60u, asuint(s.emission + b / n));
  u_out.Store3(o + 72u, asuint(dev));
  u_out.Store3(o + 84u, asuint(s.specular_albedo));
  u_out.Store3(o + 96u, asuint(s.feature_roughness.xxx));
  u_out.Store3(o + 108u, asuint(s.emission + mis / n));
}
'''


def worst(x): return 100 * x[np.abs(x).argmax()]


def main():
    d = os.path.abspath(sys.argv[1]); warp = '--warp' in sys.argv; n = int(sys.argv[sys.argv.index('--samples') + 1]) if '--samples' in sys.argv else 512
    J = json.load(open(os.path.join(d, 'cases.json'))); out = []
    opt = dict(values=[], rgb_to_y=[0.2126390, 0.7151687, 0.0721923], caustics_reflective=1, blur_glossy=0, bump_correction={})
    np.zeros(24 * 16 * 8, F).tofile(os.path.join(d, 'img.bin')); open(os.path.join(d, 'main.hlsl'), 'w').write(MAIN)
    print('%-38s %-19s %-9s %-9s %-9s %-9s | env, mean over the sphere (Cycles %d spp)   MIS     sampled  evaluated  z(sampled)' % ('case', 'sun max / mean err', 'albedo', 'normal', 'specalb', 'rough', J['spp']))
    for k, c in enumerate(J['cases']):
        if '--only' in sys.argv and not any(a in c['name'] for a in sys.argv[sys.argv.index('--only') + 1].split(',')): continue
        V = np.load(os.path.join(d, 'c%02d.npy' % k)); m = V.shape[1]; K = np.zeros((32, 4), F); K[0:3, :3] = K[3:6, :3] = K[6:9, :3] = np.eye(3); L = np.array(c['sun'], F); K[11] = [*L, J['sun_strength']]; ns = n // 8 if 'huang' in c['name'] else n; K[12, 0] = np.array([ns], 'u4').view(F)[0]      # Huang: a dispatch must end before the driver resets
        R = np.zeros((m, 38, 4), F); R[:, 0, :3], R[:, 0, 3], R[:, 1, :3], R[:, 2, :3], R[:, 3, :3] = V[0], J['dP'], V[1], V[2], V[3]
        R[:, 2, 3] = c.get('backface', False)
        src, meta = cm.compile_one(k, c['name'], c['tree'], opt)[:2]; fn = os.path.join(d, 'c%02d' % k)
        if meta['attrs'] == ['attr:generated'] and not c['sheet']:        # the ball has radius 1: generated = object position / 2 + .5
            o2 = np.array(c['w2o'], F); K[3:6] = o2; R[:, 12:15, :3] = (V[0] @ o2[:, :3].T + o2[:, 3])[:, None] * .5 + .5
        if 'tris' in c:      # hair: dPdu and dPdv are edges of the triangle under the pixel
            tri = np.array(c['tris']); a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]; d00, d01, d11 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
            q = V[0][:, None] - a; d20, d21 = (q * e1).sum(2), (q * e2).sum(2); u, v = (d11 * d20 - d01 * d21) / (d00 * d11 - d01 * d01), (d00 * d21 - d01 * d20) / (d00 * d11 - d01 * d01)
            R[:, 6:9, :3] = tri[np.argmin(np.maximum(0, -np.minimum(np.minimum(u, v), 1 - u - v)), 1)]
        np.concatenate([K.ravel(), R.ravel()]).tofile(os.path.join(d, 'rec.bin'))
        open(fn + '.hlsl', 'w', newline='\n').write(src); dxc(os.path.join(d, 'main.hlsl'), fn + '.dxil', ['HY_MATERIAL_FILE="c%02d.hlsl"' % k])
        run(fn + '.dxil', fn + '.out', m * 120, m, [os.path.join(d, 'rec.bin'), os.path.join(d, 'img.bin')], warp)
        o = np.fromfile(fn + '.out', F).reshape(m, 10, 3).astype(float); lit = np.ones(m, bool) if c['sheet'] else (V[2] @ L > .08) | (V[2] @ L < -.08) & (np.abs(V[5]).sum(1) > 0); e = np.abs(o[:, 0] - V[5])[lit].max(1); ea, en = np.abs(o[:, 1] - V[6]).max(), np.abs(o[:, 2] - V[7]).max()
        ins = np.ones(m, bool) if c['sheet'] else V[11][:, 0] > .999; V[10] += (1 - V[11][:, :1]) * (.5 - .5 * V[3]) * (1 if c['sheet'] else 0); ref, a, u = V[10][ins].mean(0), o[ins, 3].mean(0), o[ins, 5].mean(0); se = np.sqrt(o[ins, 4].mean(0) / ins.sum() * (1 / ns + 1 / J['spp'])); es, er = np.abs(o[:, 7] - V[8]).max(), np.abs(o[:, 8] - V[9]).max(); mi = o[ins, 9].mean(0); z = np.abs((a - ref) / np.maximum(se, 1e-12)).max()
        r = dict(name=c['name'], sun_max=e.max(), sun_mean=e.mean(), sun_ref_max=float(V[5][lit].max()), albedo=ea, normal=en, specular_albedo=es, roughness=er, env_cycles=ref.tolist(), env_sampled=a.tolist(), env_uniform=u.tolist(), env_mis=mi.tolist(), z=float(z), pdf_dev=float(o[:, 6, 0].max()), f_dev=float(o[:, 6, 1].max())); out.append(r)
        if c['name'].startswith('hair'):     # relative to the brightest pixel, and of the mean over the pixels (Huang integrates with random numbers)
            r.update(sun_rel=float(e.max() / max(V[5][lit].max(), 1e-30)), sun_mean_rel=float(o[:, 0][lit].mean() / max(V[5][lit].mean(), 1e-30) - 1) if V[5][lit].max() > 0 else 0.0)
            print('  hair: sun max %.1e of the brightest pixel %.3g, mean over the pixels %+.2f%%' % (r['sun_rel'], r['sun_ref_max'], 100 * r['sun_mean_rel']), flush=True)
        print('%-38s %.1e / %.1e   %.1e   %.1e   %.1e   %.1e | %s  %+.2f%%  %+.2f%%  %+.2f%%  %.1f   sample-vs-eval pdf %.0e f %.0e' % (c['name'], e.max(), e.mean(), ea, en, es, er, np.round(ref, 4), worst(mi / ref - 1), worst(a / ref - 1), worst(u / ref - 1), z, r['pdf_dev'], r['f_dev']), flush=True)
    json.dump(out, open(os.path.join(d, 'bsdf_errors.json'), 'w'), indent=0, default=float)


main()
