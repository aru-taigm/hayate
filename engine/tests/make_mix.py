# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Engine test scene: semi transparent surfaces, bevel, AO, thin lens with blades, a deforming mesh, camera motion blur.
  blender -b --factory-startup -P make_mix.py -- [--spp N]      writes test_mix.blend and ref_mix_000N.exr next to this file"""
import bpy, os, sys, math, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); src = open(os.path.join(HERE, '..', '..', 'tests', 'scenes', 'make_scenes.py'), encoding='utf-8').read()
__file__ = os.path.join(HERE, 'make_mix.py'); exec(compile(src[:src.index('S = dict(')], 'make_scenes', 'exec'))
s = reset(); c = cam(s, (0, -6, 2.2), (0, 0, .7), 40, (5.6, .8)); g = M('ground'); obj(s, 'plane', prim('plane', size=30), mat=g.end(g.pbr(Base_Color=(.35, .33, .30, 1), Roughness=.8).outputs[0]))
def mix(q, a, b, f): m = q.n('MixShader', {0: f}); q.nt.links.new(a.outputs[0], m.inputs[1]); q.nt.links.new(b.outputs[0], m.inputs[2]); return m.outputs[0]
q = M('ghost'); me = prim('uv_sphere', radius=.6, segments=32, ring_count=16); shade(me, True); obj(s, 'ghost', me, (-1.5, 0, .7), mat=q.end(mix(q, q.n('BsdfTransparent'), q.pbr(Base_Color=(.7, .2, .1, 1), Roughness=.4), .45)))
q = M('tint'); mt = q.end(q.n('BsdfTransparent', {'Color': (.75, .9, .55, 1)}).outputs[0]); me = prim('plane', size=.9)
for i in range(5): obj(s, f'pane{i}', me, (-.2, -.8+.25*i, .5), (math.pi/2, 0, .2*i), mat=mt)
q = M('bevel'); bv = q.n('Bevel', {'Radius': .08}, samples=4); obj(s, 'cube', prim('cube', size=.9), (1.1, .3, .45), (0, 0, .5), mat=q.end(q.pbr(Base_Color=(.5, .5, .55, 1), Roughness=.35, Metallic=1., Normal=bv.outputs[0]).outputs[0]))
q = M('dirt'); ao = q.n('AmbientOcclusion', {'Distance': .4}, samples=6); al = q.n('AmbientOcclusion', {'Distance': .3}, samples=6, only_local=True, inside=True); mx = q.n('Mix', data_type='RGBA', blend_type='MULTIPLY'); mx.inputs[0].default_value = 1; q.nt.links.new(ao.outputs['Color'], mx.inputs[6]); q.nt.links.new(al.outputs['Color'], mx.inputs[7])
me = prim('monkey', size=.8); shade(me, True); obj(s, 'monkey', me, (2.1, -.9, .45), (0, 0, .4), mat=q.end(q.pbr(Base_Color=mx.outputs[2], Roughness=.7).outputs[0]))
q = M('cloth'); n = 40; X, Y = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n)); v = np.stack([X, Y, 0*X], -1).reshape(-1, 3); f = [(j*n+i, j*n+i+1, j*n+n+i+1, j*n+n+i) for j in range(n-1) for i in range(n-1)]; me = bpy.data.meshes.new('cloth'); me.from_pydata(v.tolist(), [], f); shade(me, True); o = obj(s, 'cloth', me, (.3, 1.6, 1.1), (1.1, 0, .2), mat=q.end(q.pbr(Base_Color=(.1, .3, .5, 1), Roughness=.6).outputs[0]))
o.cycles.use_motion_blur = o.cycles.use_deform_motion = False; o.shape_key_add(name='Basis')
for k in range(3):
    w = o.shape_key_add(name=f'w{k}'); z = .18*np.sin(X*5+k*1.3)*np.cos(Y*4-k*.9); w.data.foreach_set('co', np.stack([X, Y, z], -1).astype('f').ravel()); [(setattr(w, 'value', float(t == k+1)), w.keyframe_insert('value', frame=t)) for t in (1, 2, 3)]
s.render.use_motion_blur = True; s.render.motion_blur_shutter = .5; c.keyframe_insert('location', frame=1); c.location.x += .12; c.keyframe_insert('location', frame=4)
s.cycles.samples = SPP; s.frame_start, s.frame_end = 1, 3; bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, 'test_mix.blend'))
k = s.cycles; k.use_adaptive_sampling = False; k.use_denoising = False; i = s.render.image_settings; i.media_type = 'IMAGE'; i.file_format = 'OPEN_EXR'; i.color_mode = 'RGB'; i.color_depth = '32'; s.render.use_file_extension = False
for f in (1, 2): t = time.time(); s.frame_set(f); s.render.filepath = os.path.join(HERE, f'ref_mix_{f:04d}.exr'); bpy.ops.render.render(write_still=True); print('[ref]', f, f'{time.time()-t:.1f}s', flush=True)
