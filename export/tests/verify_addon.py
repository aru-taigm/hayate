# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Add-on, headless: register from path, render a still, an animation and a refused scene.  blender -b --factory-startup -P verify_addon.py -- ANIM.blend OUTDIR
(HAYATE_ENGINE / HAYATE_EXPORT_ARGS are read by the add-on.)"""
import bpy, sys, os, shutil, time, numpy as np
sys.dont_write_bytecode = True; ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path.insert(0, ROOT)
import hayate_addon as A
blend, OUT = sys.argv[sys.argv.index('--')+1:][:2]; shutil.rmtree(OUT, ignore_errors=True); os.makedirs(OUT)
def ok(n, c, *x): print('[addon]', 'ok ' if c else 'BAD', n, *x, flush=True)
def pixels(p): i = bpy.data.images.load(p); a = np.array(i.pixels[:], 'f4').reshape(i.size[1], i.size[0], 4); bpy.data.images.remove(i); return a
def prepare(name, **k):
    bpy.ops.wm.open_mainfile(filepath=blend); s = bpy.context.scene; s.render.engine = 'HAYATE'; s.hayate.samples = 8
    for n, v in k.items(): setattr(s.hayate, n, v)
    s.render.image_settings.file_format = 'OPEN_EXR'; bpy.ops.wm.save_as_mainfile(filepath=f'{OUT}/{name}.blend'); return s
A.register()
s = prepare('still'); s.frame_set(3); s.render.filepath = OUT+'/still.exr'; t = time.time(); bpy.ops.render.render(write_still=True)
a = pixels(OUT+'/still.exr') if os.path.exists(OUT+'/still.exr') else np.zeros((1, 1, 4)); ok('still', a.shape[:2] == (240, 320) and a[..., :3].mean() > .05, a.shape, 'mean', a[..., :3].mean(0).mean(0), f'{time.time()-t:.0f}s')
s = prepare('anim'); s.frame_start, s.frame_end = 1, 4; bpy.ops.wm.save_mainfile(); s.render.filepath = OUT+'/a_'; t = time.time(); bpy.ops.render.render(animation=True)
L = [pixels(f'{OUT}/a_{f:04d}.exr') for f in range(1, 5) if os.path.exists(f'{OUT}/a_{f:04d}.exr')]; ok('animation', len(L) == 4 and all(np.abs(L[i]-L[i+1]).mean() > 1e-4 for i in range(3)), len(L), f'{time.time()-t:.0f}s')
ok('session closed', not A.S.get('ses'))
s = prepare('lamp'); l = bpy.data.objects.new('l', bpy.data.lights.new('l', 'POINT')); s.collection.objects.link(l); bpy.ops.wm.save_mainfile(); s.render.filepath = OUT+'/lamp.exr'
try: bpy.ops.render.render(write_still=True)
except RuntimeError as e: print('[addon] op error', str(e)[:200])
ok('lamp refused in Japanese', 'ランプ' in A.S.get('error', ''), A.S.get('error', '')[:200])
A.unregister(); ok('unregister', True)
