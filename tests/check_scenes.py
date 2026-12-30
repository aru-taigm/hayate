# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Renders the small test scenes with Hayate and compares them with their Cycles references. Make the scenes first (tests/scenes/make_scenes.py).
  BLENDER_PYTHON check_scenes.py [names] [--spp 256] [--warp]
BLENDER_PYTHON is the python.exe inside Blender's own folder (it has numpy and OpenImageIO). --warp renders on the CPU: slow, but needs no graphics card.
Passes when the mean colour of the picture and of its 32 px tiles agrees with Cycles: whole picture within 0.5 %, tiles within what noise allows (scenes in WORST: every tile). An alpha channel is compared too: mean within .002, 8 px tiles within .02."""
import sys, os, re, glob, subprocess
sys.dont_write_bytecode = True
import numpy as np, OpenImageIO as oiio
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); A = sys.argv[1:]
spp = int(A[A.index('--spp')+1]) if '--spp' in A else 256; warp = '--warp' in A
REF = {}
for p in sorted(glob.glob(os.path.join(HERE, 'scenes', 'ref_*_*.exr'))): m = re.match(r'ref_(\w+)_(\d+)\.exr', os.path.basename(p)); REF.setdefault(m[1], []).append(int(m[2]))
ask = [a for i, a in enumerate(A) if a[0] != '-' and A[i-1:i] != ['--spp']]; names = ask or list(REF)
if set(ask)-set(REF): sys.exit(f'no reference for {sorted(set(ask)-set(REF))}: run tests/scenes/make_scenes.py first')
if not names: sys.exit('no references: run tests/scenes/make_scenes.py first')


MORE = {'sky_large': 16, 'clear_glass': 8}      # times as many samples, for scenes with more noise
WORST = {'lamps_sky': .011, 'covers': .008}   # largest tile, for scenes whose subject is a small difference

def read(p):
    i = oiio.ImageInput.open(p)
    if not i: raise SystemExit(f'cannot read {p}')
    a = np.asarray(i.read_image(format='float')).astype('f8'); i.close(); return a

def tiles(a, n=32): h, w = a.shape[0]//n*n, a.shape[1]//n*n; return a[:h, :w].mean(-1).reshape(h//n, n, w//n, n).mean((1, 3))


bad = 0
for n in names:
    out = os.path.join(ROOT, 'out', 'tests', n); fr = REF[n]
    cmd = [sys.executable, os.path.join(ROOT, 'hayate_render.py'), os.path.join(HERE, 'scenes', f'test_{n}.blend'), '--out', out, '--frames', ','.join(map(str, fr)), '--spp', str(spp*MORE.get(n, 1)), '--denoise', 'none', '--overwrite']
    r = subprocess.run(cmd+(['--engine-arg=--warp'] if warp else []), capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode: bad += 1; print(f'{n}: FAILED\n{(r.stdout+r.stderr)[-3000:]}'); continue
    for f in fr:
        x, g = read(f'{out}/{f:04d}.exr'), read(os.path.join(HERE, 'scenes', f'ref_{n}_{f:04d}.exr'))
        if x.shape != g.shape: bad += 1; print(f'{n} {f}: size {x.shape}, reference {g.shape}'); continue
        x, xa, g, ga = x[..., :3], x[..., 3:], g[..., :3], g[..., 3:]; mean = x.mean((0, 1))/g.mean((0, 1))-1; tx, tg = tiles(x), tiles(g); e = np.abs(tx-tg)/(tg+.02*tg.mean())
        ok = np.isfinite(x).all() and np.abs(mean).max() < .005 and np.percentile(e, 95) < .03 and e.max() < WORST.get(n, 9); alpha = ''
        if ga.size: d = tiles(xa, 8)-tiles(ga, 8); m = xa.mean()-ga.mean(); ok &= abs(m) < .002 and np.abs(d).max() < .02; alpha = f'   alpha: mean {m:+.4f}, worst {np.abs(d).max():.3f}'
        bad += not ok
        print(f'{n:10} {f}: mean colour '+' '.join(f'{100*v:+.2f}%' for v in mean)+f'   tiles: median {100*np.median(e):.2f}%, worst {100*e.max():.1f}%{alpha}   '+('ok' if ok else 'DIFFERENT'), flush=True)
print('all ok' if not bad else f'{bad} problem(s)'); sys.exit(bool(bad))
