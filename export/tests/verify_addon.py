# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Add-on, headless, with the real engine: register from path, render a still and compare it with hayate_render.py, animations, a crop,
the pass Shadow Catcher with a transparent film, and a refused scene.
  blender -b --factory-startup -P verify_addon.py -- ANIM.blend CATCH.blend OUTDIR
ANIM: a scene with frames 1 to 4 (tests/scenes test_instances.blend); CATCH: one with a shadow catcher (test_catch_apart.blend).
(HAYATE_ENGINE / HAYATE_EXPORT_ARGS are read by the add-on.) Exit code 1 if a check fails."""
import bpy, sys, os, shutil, subprocess, time, numpy as np
sys.dont_write_bytecode = True; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import hayate_addon as A
import OpenImageIO as oiio
blend, catch, OUT = sys.argv[sys.argv.index('--')+1:][:3]; shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT); BAD = []
def ok(n, c, *x): print('[addon]', 'ok ' if c else 'BAD', n, *x, flush=True); c or BAD.append(n)
def read(p):
    i = oiio.ImageInput.open(p)
    if not i: return None, []
    names = list(i.spec().channelnames); a = np.asarray(i.read_image(format='float')); i.close(); return a, names
def prepare(src, name, **k):
    bpy.ops.wm.open_mainfile(filepath=src); s = bpy.context.scene; s.render.engine = 'HAYATE'; s.hayate.samples = 8
    for n, v in k.items(): setattr(s.hayate, n, v)
    s.render.image_settings.file_format = 'OPEN_EXR'; s.render.image_settings.color_depth = '32'; bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/{name}.blend'); return s
def tiles(a, n=32):      # means of n x n tiles; the last row and column take what is left over
    ys, xs = list(range(0, a.shape[0], n)), list(range(0, a.shape[1], n)); return np.array([[a[y:y+n, x:x+n, :3].mean((0, 1)) for x in xs] for y in ys])
def good(a): return a is not None and np.isfinite(a).all()
A.register()
SEEN = []; _rp = A.read_picture
def spy(p, w, h):
    r = _rp(p, w, h); i = oiio.ImageInput.open(p); sh = r[1]; SEEN.append((os.path.basename(p), list(i.spec().channelnames) if i else None, sh is not None and np.isfinite(sh).all() and sh.min() >= 0, None if sh is None else (float(sh.min()), float(sh.max())))); i and i.close(); return r      # the pass: finite and not below 0; above 1 is allowed (more light on the catcher than without the object)
A.read_picture = spy

# a still, and the same frame from the command line: the add-on must hand the engine the same scene and settings
s = prepare(blend, 'still', samples=256, denoise='none'); s.frame_set(3); bpy.ops.wm.save_mainfile(); s.render.filepath = OUT+'/still.exr'; t = time.time(); bpy.ops.render.render(write_still=True)
a, _ = read(OUT+'/still.exr'); W, H = s.render.resolution_x*s.render.resolution_percentage//100, s.render.resolution_y*s.render.resolution_percentage//100
ok('still', good(a) and a.shape[:2] == (H, W) and a[..., :3].mean() > .02, None if a is None else a.shape, f'{time.time()-t:.0f}s')
r = subprocess.run([sys.executable, os.path.join(ROOT, 'hayate_render.py'), OUT+'/still.blend', '--out', OUT+'/cli', '--frames', '3', '--spp', '256', '--denoise', 'none', '--overwrite'], capture_output=True, text=True, encoding='utf-8', errors='replace')
b, _ = read(OUT+'/cli/0003.exr')
if r.returncode == 0 and good(a) and good(b) and a.shape[:2] == b.shape[:2]:      # Blender writes RGBA, the engine RGB
    m = abs(a[..., :3].mean()/b[..., :3].mean()-1); ta, tb = tiles(a), tiles(b); q = np.abs(ta-tb).max(-1)/np.maximum(tb.max(-1), .05*tb.mean()); flip = np.abs(tiles(a[::-1])-tb).max(-1).mean() < np.abs(ta-tb).max(-1).mean()
    ok('still = command line', m < .005 and q.max() < .05 and not flip, f'mean {100*m:.3f}%  worst tile {100*q.max():.2f}%', 'upside down' if flip else '')
else: ok('still = command line', False, r.returncode, r.stdout[-400:], r.stderr[-400:])

# a crop of the frame
s = prepare(blend, 'full2', samples=64, denoise='none'); s.frame_set(2); bpy.ops.wm.save_mainfile(); s.render.filepath = OUT+'/full2.exr'; bpy.ops.render.render(write_still=True); f2, _ = read(OUT+'/full2.exr')
s = prepare(blend, 'crop', samples=64, denoise='none'); s.frame_set(2); r_ = s.render; r_.use_border = r_.use_crop_to_border = True; r_.border_min_x, r_.border_max_x, r_.border_min_y, r_.border_max_y = .25, .75, .1, .6; bpy.ops.wm.save_mainfile(); r_.filepath = OUT+'/crop.exr'; bpy.ops.render.render(write_still=True)
a, _ = read(OUT+'/crop.exr'); sz = good(a) and abs(a.shape[1]-W//2) <= 1 and abs(a.shape[0]-H//2) <= 1
if sz and good(f2):      # the border is counted from the bottom, the rows of the file from the top
    y0, x0 = round(H*(1-.6)), round(W*.25); g = f2[y0:y0+a.shape[0], x0:x0+a.shape[1]]; m = abs(a[..., :3].mean()/g[..., :3].mean()-1); flip = abs(a[::-1, :, :3].mean(1).mean(-1)-g[..., :3].mean(1).mean(-1)).mean() < abs(a[..., :3].mean(1).mean(-1)-g[..., :3].mean(1).mean(-1)).mean()
    ok('crop', m < .03 and not flip, a.shape, f'mean {100*m:.2f}% against the same part of the whole frame', 'upside down' if flip else '')
else: ok('crop', False, None if a is None else a.shape)

# an animation with the denoiser that uses the frames around
s = prepare(blend, 'anim', denoise='temporal'); s.frame_start, s.frame_end = 1, 4; bpy.ops.wm.save_mainfile(); s.render.filepath = OUT+'/a_'; t = time.time(); bpy.ops.render.render(animation=True)
L = [read(f'{OUT}/a_{f:04d}.exr')[0] for f in range(1, 5) if os.path.exists(f'{OUT}/a_{f:04d}.exr')]; ok('animation', len(L) == 4 and all(map(good, L)) and all(np.abs(L[i]-L[i+1]).mean() > 1e-4 for i in range(3)), len(L), f'{time.time()-t:.0f}s')
ok('session closed', not A.S.get('ses'))

# the same animation with the samples spread over the picture: no error, and the same brightness as without
M = {}
for n, ad in (('even', False), ('spread', True)):
    s = prepare(blend, n, denoise='temporal', samples=32, adaptive=ad); s.frame_start, s.frame_end = 1, 2; bpy.ops.wm.save_mainfile(); s.render.filepath = f'{OUT}/{n}_'; bpy.ops.render.render(animation=True); M[n] = [read(f'{OUT}/{n}_{f:04d}.exr')[0] for f in (1, 2)]
e = all(map(good, M['even']+M['spread'])) and max(abs(x[..., :3].mean()/y[..., :3].mean()-1) for x, y in zip(M['spread'], M['even'])); ok('samples spread', e is not False and 0 < e < .01, f'mean {100*e:.3f}%')

# shadow catcher as a pass of its own, transparent film: Blender gets the pass, the picture its alpha
s = prepare(catch, 'catch', samples=64, denoise='none'); bpy.context.view_layer.cycles.use_pass_shadow_catcher = True; s.render.film_transparent = True; i_ = s.render.image_settings; i_.media_type = 'MULTI_LAYER_IMAGE'; i_.file_format = 'OPEN_EXR_MULTILAYER'; bpy.ops.wm.save_mainfile(); s.render.filepath = OUT+'/catch.exr'
SEEN.clear(); bpy.ops.render.render(write_still=True); a, names = read(OUT+'/catch.exr'); low = [n.lower() for n in names]
sc = [i for i, n in enumerate(low) if 'shadow' in n]; al = [i for i, n in enumerate(low) if n.endswith('combined.a') or n == 'a']
# Blender 5.2 leaves the pass out of a file written with write_still, Cycles' own too (printed below); so the check is that the engine wrote it and the add-on put it into the render result without an error
ok('shadow catcher pass', len(SEEN) == 1 and SEEN[-1][2] and not A.S.get('error'), 'engine file:', SEEN[-1:], 'file from Blender:', names)
ok('transparent film', good(a) and len(al) == 1 and a[..., al[0]].min() < .5 and a[..., al[0]].max() > .5, None if a is None or not al else (a[..., al[0]].min(), a[..., al[0]].max()))
c_ = bpy.context.scene; c_.render.engine = 'CYCLES'; c_.cycles.samples = 4; c_.cycles.device = 'CPU'; c_.render.filepath = OUT+'/catch_cycles.exr'; bpy.ops.render.render(write_still=True); print('[addon] info: the same file from Cycles has', read(OUT+'/catch_cycles.exr')[1], flush=True)

# what the engine refuses ends as an error in Japanese
s = prepare(blend, 'refused'); s.render.use_multiview = True; bpy.ops.wm.save_mainfile(); s.render.filepath = OUT+'/refused.exr'
try: bpy.ops.render.render(write_still=True)
except RuntimeError as e: print('[addon] op error', str(e)[:200])
ok('refused in Japanese', 'ステレオ' in A.S.get('error', ''), A.S.get('error', '')[:200])
ok('session closed at the end', not A.S.get('ses')); A.unregister(); ok('unregister', not hasattr(bpy.types.Scene, 'hayate'))
print('[addon]', 'all passed' if not BAD else f'FAILED: {BAD}', flush=True); sys.exit(1 if BAD else 0)
