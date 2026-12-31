# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Renders the small test scenes with Hayate and compares them with their Cycles references. Make the scenes first (tests/scenes/make_scenes.py).
  BLENDER_PYTHON check_scenes.py [names] [--spp 256] [--warp] [--denoise temporal|oidn | --repeat]
BLENDER_PYTHON is the python.exe inside Blender's own folder (it has numpy and OpenImageIO). --warp renders on the CPU: slow, but needs no graphics card.
Passes when the mean colour of the picture and of its 32 px tiles agrees with Cycles: whole picture within 0.5 % (or without the four pixels that differ most: one of them can be a thousand times as bright as the rest), tiles within what noise allows (scenes in WORST: every tile), also every channel of a tile by itself and the difference as the eye sees it, see by_tile(). An alpha channel is compared too: mean within .002, 8 px tiles within .02. Light that the engine had to drop because it was no finite number fails too, see dropped().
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


MORE = {'sky_large': 16, 'clear_glass': 4, 'clear_glass_clamped': 4, 'mixed': 4, 'glass': 4, **dict.fromkeys(('catch_clear', 'catch_film', 'catch_apart', 'catch_many', 'catch_moves', 'catch_edges', 'catch_edges_sky', 'catch_haze', 'catch_none'), 16)}      # times as many samples, for scenes with more noise. Shadow catchers: a noisy shadow is cut off at 1 and comes out too dark, in Cycles too
SURE = 6      # standard errors: what is further off is no noise
LINES = {'world_fog': 25}   # surplus of pixels on one side, see lines(): more than 10 only where the noise of Cycles is a few bright dots. Noise stays below 9; the wrong edges of one pixel that the scene catch_film once had: 10.3
KNOWN = {'fog_clamped': (.10, 4.5, 14)}   # a known difference that is allowed (beyond noise, colour difference there, lines), a little above what was measured (9.1 %, 3.93, 12.7, all in the fog next to the bulb): with a limit Cycles cuts off light in volumes by its own samples (null scattering, shade_volume.h), Hayate by its own; mean +.3 %, the tile next to a lamp seen in fog +7 %. See docs/DESIGN.md, Known differences
WORST = {'lamps_sky': .011, 'covers': .008}   # largest tile, for scenes whose subject is a small difference

def read(p):
    i = oiio.ImageInput.open(p)
    if not i: raise SystemExit(f'cannot read {p}')
    r, k = {}, 0
    while i.seek_subimage(k, 0): a = np.asarray(i.read_image(k, 0, 0, i.spec(k, 0).nchannels, 'float')).astype('f8'); a = a.reshape(*a.shape[:2], -1); r.update({re.sub(r'^ViewLayer\.(Combined\.)?', '', c): a[..., j] for j, c in enumerate(i.spec(k, 0).channelnames)}); k += 1
    i.close(); return np.stack([r[c] for c in ('R', 'G', 'B', 'A', 'Shadow Catcher.R', 'Shadow Catcher.G', 'Shadow Catcher.B') if c in r], -1)      # colour, alpha, shadow pass

def cut(a, n=32):
    """Tiles of n x n pixels: row, y, column, x, channel. The last ones overlap where the size is no multiple of n, so that every pixel is in one."""
    i, j = (np.array([*range(0, s-n+1, n)]+([s-n] if s % n else []))[:, None]+np.arange(n) for s in a.shape[:2]); return a[i[:, :, None, None], j[None, None]]
def tiles(a, n=32): return cut(a, n).mean((1, 3, 4))
def level(g): return max(np.minimum(g, np.percentile(g, 99.9)).mean(), 1e-9)      # brightness of a picture, whatever a few very bright pixels do
def lines(x, g, n=32):
    """Thin lines, like a wrong edge one pixel wide, are too few pixels to show in the mean of a tile. Counts in every tile the pixels that differ far more than most of the tile does: noise puts them on both sides alike, a wrong line on one. Returns the surplus / its standard error"""
    d = cut((x-g).mean(-1, keepdims=True), n)[..., 0]; b = tiles(g, n)[:, None, :, None]+.02*level(g); far = 6*np.median(np.abs(d), (1, 3), keepdims=True)+.03*b; p, q = ((s*d > far).sum((1, 3)) for s in (1, -1)); return (p-q)/np.sqrt(np.maximum(p+q, 1))


def lab(c):
    """Linear Rec. 709 (white = 1) -> CIELAB with white point D65."""
    c = c @ np.array([[.4124564, .3575761, .1804375], [.2126729, .7151522, .0721750], [.0193339, .1191920, .9503041]]).T/(.95047, 1., 1.08883); f = np.where(c > 216/24389, np.cbrt(np.maximum(c, 0)), (24389/27*c+16)/116); return np.stack([116*f[..., 1]-16, 500*(f[..., 0]-f[..., 1]), 200*(f[..., 1]-f[..., 2])], -1)
def delta_e(p, q):
    """CIEDE2000 of CIELAB colours (Sharma, Wu, Dalal 2005): 1 is about what the eye can just tell apart."""
    (L1, a1, b1), (L2, a2, b2) = (np.moveaxis(v, -1, 0) for v in (p, q)); C = (np.hypot(a1, b1)+np.hypot(a2, b2))/2; G = 1.5-.5*np.sqrt(C**7/(C**7+25.**7)); a1, a2 = G*a1, G*a2; C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2); h1, h2 = (np.degrees(np.arctan2(b, a)) % 360 for a, b in ((a1, b1), (a2, b2)))
    grey = C1*C2 == 0; dh = np.where(grey, 0, (h2-h1+180) % 360-180); H = np.where(grey, h1+h2, h1+dh/2); L, C = (L1+L2)/2, (C1+C2)/2; dH = 2*np.sqrt(C1*C2)*np.sin(np.radians(dh/2)); cos = lambda x: np.cos(np.radians(x))
    T = 1-.17*cos(H-30)+.24*cos(2*H)+.32*cos(3*H+6)-.20*cos(4*H-63); SL = 1+.015*(L-50)**2/np.sqrt(20+(L-50)**2); SC, SH = 1+.045*C, 1+.015*C*T; RT = -np.sin(np.radians(60*np.exp(-(((H % 360)-275)/25)**2)))*2*np.sqrt(C**7/(C**7+25.**7)); l, c, h = (L2-L1)/SL, (C2-C1)/SC, dH/SH; return np.sqrt(l*l+c*c+h*h+RT*c*h)
def by_tile(x, g, n=32):
    """Every colour channel of every tile by itself, so that a shift of hue shows that leaves the brightness alone. Returns
    e   relative error. The divisor is at least a tenth of the brightness of the tile, plus 2 % of that of the picture: the blue of a red wall says nothing
    z   error / its standard error, from how much the pixels of the tile scatter: two pictures of Cycles with other seeds stay below 4.5 in all scenes
    d   CIEDE2000 of the tile means as on a screen: exposed so that 95 % of the picture is below .8, cut off at 1, Rec. 709 -> XYZ (D65) -> CIELAB. No view transform like AgX: that would hide shifts in bright places"""
    tx, tg = (cut(a, n).mean((1, 3)) for a in (x, g)); m = level(g); k = .8/max(np.percentile(g.max(-1), 95), m)
    e = np.abs(tx-tg)/(np.maximum(tg, .1*tg.mean(-1, keepdims=True))+.02*m); z = np.abs(tx-tg)/(cut(x-g, n).std((1, 3))/n+1e-4*m); return e, z, delta_e(lab(np.clip(tg*k, 0, 1)), lab(np.clip(tx*k, 0, 1)))

def render(n, fr, out, spp, denoise, *more):
    cmd = [sys.executable, os.path.join(ROOT, 'hayate_render.py'), os.path.join(HERE, 'scenes', f'test_{n}.blend'), '--out', out, '--frames', ','.join(map(str, fr)), '--spp', str(spp), '--denoise', denoise, '--overwrite']
    r = subprocess.run(cmd+(['--engine-arg=--warp'] if warp else [])+list(more), capture_output=True, text=True, encoding='utf-8', errors='replace'); return '' if not r.returncode else (r.stdout+r.stderr)[-3000:]
def dropped(out):
    """Contributions of the last render that were infinite or no numbers, by frame. The engine leaves them out: the picture stays clean, but light is missing."""
    s = open(os.path.join(out, 'hayate_render.log'), encoding='utf-8', errors='replace').read(); return {int(f): int(n) for f, n in re.findall(r'\[warn\] frame (-?\d+): (\d+) non finite contributions', s[s.rfind(' ---- '):])}


bad = 0
for n in names if den else ():
    out = os.path.join(ROOT, 'out', 'tests', n); fr = REF[n]; e = render(n, fr, out+'_noisy', spp//4, 'none') or render(n, fr, out, spp//4, den); over = n.startswith('catch'); eye = lambda a: np.clip((a[..., :3]+(.4*top*(1-a[..., 3:4])*(a[..., 4:] if a.shape[2] > 4 else 1) if over else 0))*.8/top, 0, 1)**(1/2.2)      # shadow catchers: over grey, so that the shadow counts
    if e: bad += 1; print(f'{n}: FAILED\n{e}'); continue
    for f in fr:
        x, y, g = read(f'{out}/{f:04d}.exr'), read(f'{out}_noisy/{f:04d}.exr'), read(os.path.join(HERE, 'scenes', f'ref_{n}_{f:04d}.exr')); top = np.percentile(g[..., :3].max(-1), 95) or g[..., :3].max(); a, b = (np.sqrt(((eye(q)-eye(g))**2).mean()) for q in (x, y))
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
    lost = dropped(out)
    for f in fr:
        x, g = read(f'{out}/{f:04d}.exr'), read(os.path.join(HERE, 'scenes', f'ref_{n}_{f:04d}.exr'))
        if x.shape != g.shape: bad += 1; print(f'{n} {f}: size {x.shape}, reference {g.shape}'); continue
        x, xa, xs, g, ga, gs = x[..., :3], x[..., 3:4], x[..., 4:], g[..., :3], g[..., 3:4], g[..., 4:]; few = np.abs(x-g).max(-1); few = (few <= np.partition(few.ravel(), -5)[-5])[..., None]; mean, rest = (a.mean((0, 1))/b.mean((0, 1))-1 for a, b in ((x, g), (x*few, g*few))); tx, tg = tiles(x), tiles(g); e = np.abs(tx-tg)/(tg+.02*level(g)); thin = lines(x, g, 64); c, z, eye = by_tile(x, g); sure = np.where(z > SURE, c, 0)
        ok = np.isfinite(x).all() and min(np.abs(mean).max(), np.abs(rest).max()) < .005 and np.percentile(e, 95) < .03 and e.max() < WORST.get(n, 9) and np.percentile(c, 95) < .03 and sure.max() < KNOWN.get(n, (.02,))[0] and np.percentile(eye, 95) < .5 and eye[(z > SURE).any(-1)].max(initial=0) < KNOWN.get(n, (0, 1.))[1] and np.abs(thin).max() < KNOWN.get(n, (0, 0, LINES.get(n, 10)))[2]; alpha = ''
        if ga.size: d = tiles(xa, 8)-tiles(ga, 8); m = xa.mean()-ga.mean(); ok &= abs(m) < .002 and np.abs(d).max() < .04 and (np.abs(d) < np.maximum(.02, SURE/8*cut(xa-ga, 8).std((1, 3))[..., 0])).all(); alpha = f'   alpha: mean {m:+.4f}, worst {np.abs(d).max():.3f}'
        if gs.size: d = tiles(xs, 16)-tiles(gs, 16); m = np.abs((xs-gs).mean((0, 1))).max(); ok &= m < .002 and np.abs(d).max() < .02; alpha += f'   shadow pass: mean {m:.4f}, worst {np.abs(d).max():.3f}'
        ok &= f not in lost; bad += not ok
        print(f'{n:10} {f}: mean colour '+' '.join(f'{100*v:+.2f}%' for v in mean)+f'   tiles: median {100*np.median(e):.2f}%, worst {100*e.max():.1f}%, one channel {100*c.max():.1f}% ({100*sure.max():.1f}% beyond noise)   colour difference: 95% below {np.percentile(eye, 95):.2f}, worst {eye.max():.2f}{alpha}   lines {thin.max():+.1f} {thin.min():+.1f}   '+(f'dropped {lost[f]}   ' if f in lost else '')+('ok' if ok else 'DIFFERENT'), flush=True)
print('all ok' if not bad else f'{bad} problem(s)'); sys.exit(bool(bad))
