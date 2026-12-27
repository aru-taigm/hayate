# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""A small animated scene for the driver and the add-on: a bending plant with an image cutout, a moving cube, a camera move, a sky.  blender -b --factory-startup -P make_anim.py -- OUT.blend
The plant deforms inside the shutter, so render it with --allow-object-motion."""
import bpy, sys, os, math, numpy as np
OUT = sys.argv[sys.argv.index('--')+1]; bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.engine = 'CYCLES'; s.cycles.device = 'CPU'; r = s.render; r.resolution_x, r.resolution_y = 320, 240; s.frame_start, s.frame_end = 1, 24; r.fps = 24; r.use_motion_blur = True; r.motion_blur_shutter = .4
c = s.cycles; c.max_bounces = 6; c.sample_clamp_indirect = 4
def mat(name, col, rough=.6):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = m.node_tree.nodes['Principled BSDF']; b.inputs['Base Color'].default_value = (*col, 1); b.inputs['Roughness'].default_value = rough; return m
ops = bpy.ops.mesh; ops.primitive_plane_add(size=12); bpy.context.object.data.materials.append(mat('floor', (.35, .33, .3)))
ops.primitive_cube_add(size=.8, location=(-1.2, .4, .4)); q = bpy.context.object; q.name = 'cube'; q.data.materials.append(mat('red', (.6, .1, .08), .3))
im = bpy.data.images.new('leaf', 128, 128, alpha=True); y, x = np.mgrid[0:128, 0:128]/127.; a = (np.abs(x-.5) < .45*np.sin(np.pi*y)).astype('f'); px = np.stack([.12+.1*np.sin(40*x), .35+.2*y, .06+0*x, a], -1).astype('f'); im.pixels.foreach_set(px.ravel()); im.pack()
m = mat('leaf', (0, 0, 0)); t = m.node_tree; n = t.nodes.new('ShaderNodeTexImage'); n.image = im; b = t.nodes['Principled BSDF']; tr = t.nodes.new('ShaderNodeBsdfTransparent'); mx = t.nodes.new('ShaderNodeMixShader'); g = t.nodes.new('ShaderNodeMath'); g.operation = 'GREATER_THAN'; g.inputs[1].default_value = .42; L = t.links.new; L(n.outputs[0], b.inputs['Base Color']); L(n.outputs[1], g.inputs[0]); L(g.outputs[0], mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(b.outputs[0], mx.inputs[2]); L(mx.outputs[0], t.nodes['Material Output'].inputs[0])
rg = np.random.default_rng(1); V, F, U = [], [], []
for i in range(160):
    p = np.array([rg.normal(0, .35), rg.normal(0, .35), rg.uniform(.2, 1.8)]); u = rg.normal(size=3); u /= np.linalg.norm(u); v = np.cross(u, rg.normal(size=3)); v /= np.linalg.norm(v); k = len(V); V += [tuple(p+.12*(a*u+b*v)) for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; F.append((k, k+1, k+2, k+3)); U += [(0, 0), (1, 0), (1, 1), (0, 1)]
me = bpy.data.meshes.new('plant'); me.from_pydata(V, [], F); me.uv_layers.new(name='UVMap').uv.foreach_set('vector', np.array(U, 'f').ravel()); me.materials.append(m); o = bpy.data.objects.new('plant', me); s.collection.objects.link(o); o.location = (.6, 0, 0); o.shape_key_add(name='B'); k = o.shape_key_add(name='bend'); co = np.array(V); co[:, 0] += .35*co[:, 2]**2; k.data.foreach_set('co', co.astype('f').ravel()); [(setattr(k, 'value', math.sin(f*.4)), k.keyframe_insert('value', frame=f)) for f in range(1, 25)]; k.slider_min = -1
w = s.world = bpy.data.worlds.new('w'); w.use_nodes = True; b = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); b.inputs[0].default_value = (.5, .7, 1, 1)
s.camera = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); s.collection.objects.link(s.camera); z = s.camera; z.data.lens = 35; z.rotation_euler = (math.radians(80), 0, 0)
for f, x in ((1, -.5), (24, .5)): z.location = (x, -5, 1.6); z.keyframe_insert('location', frame=f)
bpy.ops.wm.save_as_mainfile(filepath=OUT); print('saved', OUT)
