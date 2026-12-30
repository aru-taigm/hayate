# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Renders the small test scenes with Hayate and compares them with their Cycles references. Make the scenes first (tests/scenes/make_scenes.py).
  BLENDER_PYTHON check_scenes.py [names] [--spp 256] [--warp] [--denoise temporal|oidn | --repeat]
BLENDER_PYTHON is the python.exe inside Blender's own folder (it has numpy and OpenImageIO). --warp renders on the CPU: slow, but needs no graphics card.
Passes when the mean colour of the picture and of its 32 px tiles agrees with Cycles: whole picture within 0.5 %, tiles within what noise allows (scenes in WORST: every tile). An alpha channel is compared too: mean within .002, 8 px tiles within .02.
--denoise renders with a quarter of the samples, once with and once without that denoiser. Passes when the denoised picture is at least 15 % closer to Cycles as the eye sees it, and no more than 2 % off in its mean colour.
--repeat renders twice without the material cache. Passes when both pictures are equal, bit by bit."""
import sys, os, re, glob, subprocess
sys.dont_write_bytecode = True
import numpy as np, OpenImageIO as oiio
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); A = sys.argv[1:]
spp = int(A[A.index('--spp')+1]) if '--spp' in A else 256; warp = '--warp' in A; den = A[A.index('--denoise')+1] if '--denoise' in A else ''
REF = {}
for p in sorted(glob.glob(os.path.join(HERE, 'scenes', 'ref_*_*.exr'))): m = re.match(r'ref_(\w+)_(\d+)\.exr', os.path.basename(p)); REF.setdefault(m[1], []).append(int(m[2]))
ask = [a for i, a in enumerate(A) if a[0] != '-' and A[i-1:i] not in (['--spp'], ['--denoise'])]; names = ask or list(REF)
if set(ask)-set(REF): sys.exit(f'no reference for {sorted(set(ask)-set(REF))}: run tests/scenes/make_scenes.py first')
if not names: sys.exit('no references: run tests/scenes/make_scenes.py first')


MORE = {'sky_large': 16, 'clear_glass': 4, 'mixed': 4}      # times as many samples, for scenes with more noise
WORST = {'lamps_sky': .011, 'covers': .008}   # largest tile, for scenes whose subject is a small difference

def read(p):
    i = oiio.ImageInput.open(p)
    if not i: raise SystemExit(f'cannot read {p}')
    a = np.asarray(i.read_image(format='float')).astype('f8'); i.close(); return a

def tiles(a, n=32): h, w = a.shape[0]//n*n, a.shape[1]//n*n; return a[:h, :w].mean(-1).reshape(h//n, n, w//n, n).mean((1, 3))


def render(n, fr, out, spp, denoise, *more):
    cmd = [sys.executable, os.path.join(ROOT, 'hayate_render.py'), os.path.join(HERE, 'scenes', f'test_{n}.blend'), '--out', out, '--frames', ','.join(map(str, fr)), '--spp', str(spp), '--denoise', denoise, '--overwrite']
    r = subprocess.run(cmd+(['--engine-arg=--warp'] if warp else [])+list(more), capture_output=True, text=True, encoding='utf-8', errors='replace'); return '' if not r.returncode else (r.stdout+r.stderr)[-3000:]


bad = 0
for n in names if den else ():
    out = os.path.join(ROOT, 'out', 'tests', n); fr = REF[n]; e = render(n, fr, out+'_noisy', spp//4, 'none') or render(n, fr, out, spp//4, den); eye = lambda a: np.clip(a[..., :3]*.8/top, 0, 1)**(1/2.2)
    if e: bad += 1; print(f'{n}: FAILED\n{e}'); continue
    for f in fr:
        x, y, g = read(f'{out}/{f:04d}.exr'), read(f'{out}_noisy/{f:04d}.exr'), read(os.path.join(HERE, 'scenes', f'ref_{n}_{f:04d}.exr')); top = np.percentile(g[..., :3].max(-1), 95); a, b = (np.sqrt(((eye(q)-eye(g))**2).mean()) for q in (x, y))
        mean = x[..., :3].mean()/g[..., :3].mean()-1; ok = np.isfinite(x).all() and a < b*.85 and abs(mean) < .02; bad += not ok; print(f'{n:10} {f}: {den}: error {a:.4f}, without {b:.4f}   mean colour {100*mean:+.2f}%   '+('ok' if ok else 'DIFFERENT'), flush=True)
for n in names if '--repeat' in A else ():
    out = os.path.join(ROOT, 'out', 'tests', n+'_twice'); fr = REF[n]
    for s in (1, spp//4):
        e = render(n, fr, out+'_a', s, 'none', '--engine-arg=--no-cache') or render(n, fr, out+'_b', s, 'none', '--engine-arg=--no-cache')
        if e: bad += 1; print(f'{n}: FAILED\n{e}'); break
        for f in fr:
            x, y = (read(f'{out}{k}/{f:04d}.exr') for k in ('_a', '_b')); d = (x != y).any(-1); ok = not d.any(); bad += not ok; yx = np.argwhere(d); show = '; '.join(f'{b},{a}: '+' '.join(f'{v:.4g}' for v in x[a, b, :3])+' / '+' '.join(f'{v:.4g}' for v in y[a, b, :3]) for a, b in yx[::max(len(yx)//5, 1)][:5])
            print(f'{n:10} {f}: twice, {s} samples: {100*d.mean():.2f}% of the pixels differ, mean colour {100*(y[..., :3].mean()/x[..., :3].mean()-1):+.3f}%, to Cycles {100*(x[..., :3].mean()/read(os.path.join(HERE, 'scenes', f'ref_{n}_{f:04d}.exr'))[..., :3].mean()-1):+.2f}%   '+('ok' if ok else f'DIFFERENT   {show}'), flush=True)
for n in () if den or '--repeat' in A else names:
    out = os.path.join(ROOT, 'out', 'tests', n); fr = REF[n]
    e = render(n, fr, out, spp*MORE.get(n, 1), 'none')
    if e: bad += 1; print(f'{n}: FAILED\n{e}'); continue
    for f in fr:
        x, g = read(f'{out}/{f:04d}.exr'), read(os.path.join(HERE, 'scenes', f'ref_{n}_{f:04d}.exr'))
        if x.shape != g.shape: bad += 1; print(f'{n} {f}: size {x.shape}, reference {g.shape}'); continue
        x, xa, g, ga = x[..., :3], x[..., 3:], g[..., :3], g[..., 3:]; mean = x.mean((0, 1))/g.mean((0, 1))-1; tx, tg = tiles(x), tiles(g); e = np.abs(tx-tg)/(tg+.02*tg.mean())
        ok = np.isfinite(x).all() and np.abs(mean).max() < .005 and np.percentile(e, 95) < .03 and e.max() < WORST.get(n, 9); alpha = ''
        if ga.size: d = tiles(xa, 8)-tiles(ga, 8); m = xa.mean()-ga.mean(); ok &= abs(m) < .002 and np.abs(d).max() < .02; alpha = f'   alpha: mean {m:+.4f}, worst {np.abs(d).max():.3f}'
        bad += not ok
        print(f'{n:10} {f}: mean colour '+' '.join(f'{100*v:+.2f}%' for v in mean)+f'   tiles: median {100*np.median(e):.2f}%, worst {100*e.max():.1f}%{alpha}   '+('ok' if ok else 'DIFFERENT'), flush=True)
print('all ok' if not bad else f'{bad} problem(s)'); sys.exit(bool(bad))
