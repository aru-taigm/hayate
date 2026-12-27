# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Compares the shader library and the compiler with Cycles node by node.
  blender -b --factory-startup -P node_test_blend.py -- out/compiler/node
  python node_test.py out/compiler/node [--warp]          (--warp: on the CPU)"""
import glob, json, os, subprocess, sys
import numpy as np
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, '..'))
import compile_materials as cm
from ir import Stmt, emit
sys.setrecursionlimit(20000)
DXC = max(glob.glob(r'C:\Program Files (x86)\Windows Kits\10\bin\10.0.*\x64\dxc.exe'), default='dxc')      # the newest SDK
F = np.float32


def dxc(src, out, defs=()):
    r = subprocess.run([DXC, '-nologo', '-T', 'cs_6_8', '-E', 'main', '-O3', '-HV', '2021', '-I', os.path.join(H, '..', '..', 'shaders'), '-I', H, *sum((['-D', d] for d in defs), []), '-Fo', out, src], capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode: sys.exit('dxc failed: ' + src + '\n' + r.stderr[:4000])


def run(dxil, out, nbytes, n, inputs, warp):
    e = dict(os.environ, D3D_WARP='1') if warp else None
    r = subprocess.run([os.path.join(H, 'd3drun.exe'), dxil, out, str(nbytes), str(n), '1', '1', *inputs], capture_output=True, text=True, env=e)
    if r.returncode: sys.exit('d3drun failed: ' + r.stderr)
    return r.stderr.strip()


def records(d, V):
    """Shading points -> records of test_engine.hlsli. V: base AOVs [P, N, Ng, I, parametric]."""
    G = np.load(os.path.join(d, 'geo.npz')); n = V.shape[1]; P = V[0].astype(float); tri = G['tri']
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]; nn = np.cross(e1, e2); nn /= np.linalg.norm(nn, axis=1)[:, None]
    # the triangle of every pixel: smallest violation of the barycentric test plus distance to the plane
    d00, d01, d11 = (e1*e1).sum(1), (e1*e2).sum(1), (e2*e2).sum(1); det = d00*d11 - d01*d01; T = np.empty(n, int); B = np.empty((n, 2))
    for i in range(n):
        q = P[i] - a; d20, d21 = (q*e1).sum(1), (q*e2).sum(1); u = (d11*d20 - d01*d21)/det; v = (d00*d21 - d01*d20)/det
        T[i] = np.argmin(np.maximum(0, -np.minimum(np.minimum(u, v), 1-u-v)) + np.abs((q*nn).sum(1))*50 + (np.abs((nn*V[2, i]).sum(1)) < .99)*10); B[i] = u[T[i]], v[T[i]]
    k = np.zeros((32, 4), F); k[0:3], k[3:6] = G['o2w'], G['w2o']; cam = G['cam'].copy(); cam[:, 2] *= -1; k[6:9] = np.linalg.inv(cam)[:3]; k[9] = G['color']; k[10, 0] = G['random']; k[16:16+len(G['img_srgb']), 0] = G['img_srgb']
    R = np.zeros((n, 38, 4), F); R[:, 0, :3], R[:, 0, 3] = V[0], G['dP']; R[:, 1, :3] = V[1]; R[:, 2, :3], R[:, 3, :3] = V[2], V[3]
    zc = (np.c_[P, np.ones(n)] @ np.linalg.inv(cam).T)[:, 2]; R[:, 1, 3] = zc - G['clip']      # orthographic: rays start on the near plane
    par = V[4]; R[:, 4, 0] = par[:, 1]; R[:, 4, 1] = 1 - par[:, 0] - par[:, 1]
    print('triangle lookup: max |bary - parametric| = %.2e' % np.abs(np.c_[R[:, 4, 0], R[:, 4, 1]] - B).max())
    R[:, 6:9, :3], R[:, 9:12, :3] = G['tri'][T], G['nrm'][T]; R[:, 12:15, :3] = G['gen'][T]; R[:, 15:18, :3] = G['f1'][T][..., None]; R[:, 12:24, 3] = 1; R[:, 18:21, :3] = G['v3'][T]; R[:, 21:24] = G['col'][T]
    R[:, 24:27, :3], R[:, 27:30, :3], R[:, 30:33] = G['uv1'][T], G['uv2'][T], G['tan'][T]; R[:, 33:36] = G['bcol'][T]
    k.tofile(os.path.join(d, 'k.bin')); np.concatenate([k.ravel(), R.ravel()]).astype(F).tofile(os.path.join(d, 'rec.bin')); G['images'].astype(F).tofile(os.path.join(d, 'img.bin'))
    return n


def gen(tests, path):
    attrs, uvs, tans, decls, src = ['attr:generated', 'attr:f1', 'attr:v3', 'attr:col', 'attr:bcol'], ['uv:UVMap', 'uv:UV2'], ['tan:UVMap'], [], []
    opt = dict(values=[], rgb_to_y=[0.2126390, 0.7151687, 0.0721923], caustics_reflective=1, blur_glossy=0, bump_correction={})
    hair = False
    for i, t in enumerate(tests):
        m = cm.Mat(0, t['name'], t['tree'], opt); m.attrs, m.uvs, m.tangents, m.decls = attrs, uvs, tans, decls
        s, u = m.slot, m.uv
        # active render layers; the curve attributes ('*...') are not on a mesh: a slot that reads 0
        m.slot = lambda T, n, s=s: 5 if str(n).startswith('attr:*') else s(T, {'uv:': 'uv:UVMap', 'attr:': 'attr:col', 'tan:': 'tan:UVMap'}.get(n, n) if isinstance(n, str) else n)
        first = ''
        if t.get('disp'): src.append('void d%d(inout ShadeCtx c)\n{\n%s}\n' % (i, m.bump_code()[0])); first = '  d%d(c);\n' % i
        e = m.inp(m.nodes[t['root']], 'Color', 'v', None)
        hair |= bool(m.flags & cm.HAIR_FLAGS)
        src.append('float3 t%d(ShadeCtx c)\n{\n%s%s}\n' % (i, first, emit(m.ir, [Stmt('return {0};', (e,))])))
    assert (len(attrs), len(uvs), len(tans)) == (5, 2, 1), (attrs, uvs, tans)
    h = ('#define HY_HAIR 1\n' if hair else '') + '#define HY_MAX_CLOSURES 0\n#define HY_CAUSTICS_REFLECTIVE 1\n#define HY_FILTER_GLOSSY 0.0f\n#include "hayate_common.hlsli"\n#include "nodes.hlsli"\n#include "closures.hlsli"\n#include "test_engine.hlsli"\n'
    h += ''.join(cm.ramp_decl(i, x) for i, x in enumerate(decls)) + '\n'.join(src)
    h += '\n[RootSignature("SRV(t0), SRV(t1), UAV(u0)")]\n[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID)\n{\n  const ShadeCtx c = load_ctx(id.x);\n  const uint o = id.x * %du;\n' % (len(tests) * 12)
    h += ''.join('  u_out.Store3(o + %du, asuint(t%d(c)));\n' % (i * 12, i) for i in range(len(tests))) + '}\n'
    open(path, 'w', newline='\n').write(h)


def main():
    d = os.path.abspath(sys.argv[1]); warp = '--warp' in sys.argv; rows = []
    for f in sorted(glob.glob(os.path.join(d, 'b??.json'))):
        b = f[:-5]; tests = json.load(open(f)); V = np.load(b + '.npy'); n = records(d, V[:5]); ref = V[5:]
        gen(tests, b + '.hlsl'); dxc(b + '.hlsl', b + '.dxil')
        print(os.path.basename(b), run(b + '.dxil', b + '.out', n * len(tests) * 12, n, [os.path.join(d, 'rec.bin'), os.path.join(d, 'img.bin')], warp), flush=True)
        o = np.fromfile(b + '.out', F).reshape(n, len(tests), 3).transpose(1, 0, 2)
        for t, a, r in zip(tests, o, ref):
            both = ~(np.isfinite(a) | np.isfinite(r)); e = np.where(both, 0, np.abs(a - r)).max(1); e = np.where(np.isfinite(e), e, np.inf); rows.append((t['name'], e.max(), np.percentile(e, 99), e.mean(), np.abs(np.nan_to_num(r)).max(), r.std()))
    json.dump([dict(zip(('name', 'max', 'p99', 'mean', 'ref_max', 'ref_std'), map(lambda x: x if isinstance(x, str) else float(x), r))) for r in rows], open(os.path.join(d, 'node_errors.json'), 'w'), indent=0)
    bad = [r for r in rows if not (r[1] <= 1e-3 * max(1, r[4]) or r[2] <= 1e-4 * max(1, r[4]))]
    if '-v' in sys.argv:
        for r in rows: print('%-44s max %.2e  p99 %.2e  mean %.2e  (|ref| max %.3g, std %.3g)' % r)
    print(len(rows), 'tests,', len(bad), 'over tolerance')
    for r in bad: print('  %-44s max %.2e  p99 %.2e  mean %.2e  (|ref| max %.3g, std %.3g)' % r)


if __name__ == '__main__': main()
