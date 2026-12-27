# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Exported sky + sun against Cycles: radiance seen by a camera, and irradiance on diffuse planes.  blender -b FILE.blend -P verify_world.py -- OUTDIR   (or --factory-startup for a built-in sky)"""
import bpy, sys, os, math, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True
import hayate_export as H, hayate_world as W
OUT = sys.argv[sys.argv.index('--')+1]; os.makedirs(OUT, exist_ok=True)
class A: env_width = 4096; no_world_check = True
class Ex: out = OUT; a = A; world_tree = None
def sky(elev, rot, alt=60., size=.0095):
    w = bpy.data.worlds.new('w'); w.use_nodes = True; t = w.node_tree; t.nodes.clear(); o = t.nodes.new('ShaderNodeOutputWorld'); b = t.nodes.new('ShaderNodeBackground'); k = t.nodes.new('ShaderNodeTexSky'); t.links.new(k.outputs[0], b.inputs[0]); t.links.new(b.outputs[0], o.inputs[0]); b.inputs[1].default_value = .1; k.sky_type = 'MULTIPLE_SCATTERING'; k.sun_elevation, k.sun_rotation, k.altitude, k.sun_size = elev, rot, alt, size; return w
def plane(w, n, spp):
    """Mean radiance / albedo * pi of a diffuse plane with normal n under world w, from Cycles."""
    st = W.Stage(w, os.path.join(OUT, '_p.exr')); s = st.s; s.cycles.samples = spp; s.cycles.max_bounces = 1; me = bpy.data.meshes.new('p'); me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)]); m = bpy.data.materials.new('p'); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); b = t.nodes.new('ShaderNodeBsdfDiffuse'); b.inputs[0].default_value = (.5, .5, .5, 1); t.links.new(b.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs[0]); me.materials.append(m)
    M = W.look(-np.asarray(n, 'f8')); o = bpy.data.objects.new('p', me); o.matrix_world = W.Matrix(M); s.collection.objects.link(o); C = M.copy(); C[:3, 3] = np.asarray(n)/np.linalg.norm(n)*1.0; a = st.persp(C, .5, 64, 64); st.close(); bpy.data.objects.remove(o); return a.reshape(-1, 3).mean(0)/.5*math.pi
def irradiance(env, sun, n):
    n = np.asarray(n, 'f8')/np.linalg.norm(n); h, w = env.shape[:2]; d = W.pano_dirs(w, h); el = (np.arange(h)+.5)/h*math.pi-math.pi/2; sa = (2*math.pi/w)*(np.sin(el+math.pi/2/h)-np.sin(el-math.pi/2/h)); c = np.maximum(d@n, 0)*sa[:, None]; E = (env*c[..., None]).sum((0, 1), dtype='f8')
    if sun: E = E+np.array(sun['irradiance_normal'])*max(0, float(np.dot(sun['dir'], n)))
    return E
cases = [('scene', bpy.context.scene.world)] if bpy.data.filepath else [('high sun', sky(.995, .14)), ('low sun', sky(.12, 3.6)), ('sun on the horizon', sky(.0, 5., 60.)), ('sea level', sky(.4, 1., 0.))]
for nm, w in cases:
    r = W.export(Ex, w); env = np.fromfile(OUT+'/env.bin', 'f4').reshape(2048, 4096, 3); sun = r['sun']; st = W.Stage(w, OUT+'/_q.exr'); node = next((n for n in w.node_tree.nodes if n.type == 'TEX_SKY'), None); print('[world]', nm, 'sun', sun and {k: np.round(v, 5).tolist() for k, v in sun.items()}, 'check', {k: {a: float(f'{b:.2g}') for a, b in v.items()} for k, v in W.check(st, env, sun, node).items()}, flush=True)
    hz = np.fromfile(OUT+'/env_horizon.bin', 'f4').reshape(512, 4096, 3); la = r['env_horizon']['elev_max']; m = W.look((.3, -1, .0)); a = st.persp(m, math.radians(1.2), 512, 512); q = W.persp_dirs(m, math.radians(1.2), 512, 512); st.close(); b0 = W.env_eval(env, q); el = np.arcsin(q[..., 2]); u = (.5-np.arctan2(q[..., 1], q[..., 0])/(2*math.pi))*4096-.5; v = (el+la)/(2*la)*512-.5; i, j = np.floor(u).astype(int), np.floor(v).astype(int); fu, fv = (u-i)[..., None], (v-j)[..., None]; b1 = (hz[j, i % 4096]*(1-fu)+hz[j, (i+1) % 4096]*fu)*(1-fv)+(hz[j+1, i % 4096]*(1-fu)+hz[j+1, (i+1) % 4096]*fu)*fv
    rel = lambda b: np.abs(a-b).max(-1)/np.maximum(a.max(-1), 1e-9)
    print('[world]', nm, 'horizon 1.2 deg close-up: largest / mean relative error  env map', f'{rel(b0).max():.3f} / {rel(b0).mean():.4f}', ' strip', f'{rel(b1).max():.3f} / {rel(b1).mean():.4f}', flush=True)
    for n in ((0, 0, 1), (.6, -.5, .6), (-1, .3, .05)): c = plane(w, n, 4096); e = irradiance(env, sun, n); print('[world]', nm, 'plane', n, 'Cycles', np.round(c, 5), 'package', np.round(e, 5), 'rel', np.round(e/c-1, 5), flush=True)
