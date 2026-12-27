# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""hy_cutout() must agree with material_transparency() for every binary cutout material of a compiled package compiled without the
binary shortcut (random hits, random images).
  python cutout_test.py SOURCE DIR [--warp]      SOURCE is what DIR was compiled from"""
import json, os, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H); sys.path.insert(0, os.path.join(H, '..'))
from node_test import dxc, run, F
import compile_materials as cm
MAIN = '''
#include HY_MATERIAL_FILE
#include "../cutout.hlsli"
#define hy_tex hy_tex_n
#include "test_engine.hlsli"
#undef hy_tex
float4 hy_tex(uint image, float2 uv, uint extension, uint interpolation) { return hy_tex_n(image % 8u, uv, extension, interpolation); }
[RootSignature("SRV(t0), SRV(t1), UAV(u0)")]
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID)
{
  ShadeCtx c = load_ctx(id.x);
  const uint cut = hy_cutout(MAT, c) ? 1u : 0u;
  u_out.Store4(id.x * 16u, uint4(asuint(material_transparency(c)), cut));
}
'''


def main():
    mats, opt = cm.load(sys.argv[1]); opt['no_cutout'] = 1; d = os.path.abspath(sys.argv[2]); w = os.path.join(d, 'cutout_test'); os.makedirs(w, exist_ok=True); g = np.random.default_rng(1); m = 65536; bad = 0
    K = np.zeros((32, 4), F); K[0:3, :3] = K[3:6, :3] = K[6:9, :3] = np.eye(3); K[9] = K[10] = .5
    R = g.random((m, 38, 4), F); R[:, 0, :3] = R[:, 0, :3] * 8 - 4; R[:, 0, 3] = 1e-3
    N = g.normal(size=(m, 3)); N /= np.linalg.norm(N, axis=1)[:, None]; I = g.normal(size=(m, 3)); I /= np.linalg.norm(I, axis=1)[:, None]; I *= np.sign((I * N).sum(1))[:, None]
    R[:, 1, :3] = R[:, 2, :3] = N; R[:, 3, :3] = I; R[:, 2, 3] = 0; b = R[:, 4, :2]; b[b.sum(1) > 1] = 1 - b[b.sum(1) > 1]; R[:, 24:30, :2] *= 3
    np.concatenate([K.ravel(), R.ravel()]).tofile(os.path.join(w, 'rec.bin')); g.random((8, 16, 24, 4), F).tofile(os.path.join(w, 'img.bin')); open(os.path.join(w, 'main.hlsl'), 'w').write(MAIN)
    ref = [cm.compile_one(i, n, t, opt)[0] for i, (n, t) in enumerate(mats)]     # all of them: probe.json numbers its images in this order
    for x in json.load(open(os.path.join(d, 'materials_meta.json')))['materials']:
        if x['cutout']['kind'] != 'binary': continue
        f = os.path.join(w, 'm%03d' % x['index']); open(f + '.hlsl', 'w', newline='\n').write(ref[x['index']]); dxc(os.path.join(w, 'main.hlsl'), f + '.dxil', ['HY_MATERIAL_FILE="m%03d.hlsl"' % x['index'], 'MAT=%du' % x['index']])
        run(f + '.dxil', f + '.out', m * 16, m, [os.path.join(w, 'rec.bin'), os.path.join(w, 'img.bin')], '--warp' in sys.argv)
        o = np.fromfile(f + '.out', F).reshape(m, 4); t = o[:, :3]; hit = o[:, 3].view('u4') == 1
        q = np.isin(t, (0, 1)).all(1) & (t[:, 0] == t[:, 1]) & (t[:, 0] == t[:, 2]); n = int((hit != (t[:, 0] == 0)).sum() + (~q).sum()); bad += n
        print('%-26s solid %5.1f %%   not 0/1: %d   mismatches: %d of %d' % (x['name'], 100 * hit.mean(), (~q).sum(), n, m), flush=True)
    print('total mismatches', bad); sys.exit(bad > 0)


main()
