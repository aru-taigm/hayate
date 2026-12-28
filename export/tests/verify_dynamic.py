# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Per-frame export against a fresh static export of the same frame, and the refusals.  blender -b --factory-startup -P verify_dynamic.py -- OUTDIR"""
import bpy, sys, os, json, math, shutil, threading, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True
import hayate_export as H
OUT = sys.argv[sys.argv.index('--')+1]; os.makedirs(OUT, exist_ok=True)

def mat(name, value=None):
    """Uses UV tangents (Normal Map), Pointiness and, if asked, an animated Value node."""
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); L = t.links.new; b = t.nodes.new('ShaderNodeBsdfPrincipled'); n = t.nodes.new('ShaderNodeNormalMap'); n.uv_map = 'UVMap'; n.inputs[1].default_value = (.6, .4, .9, 1); L(n.outputs[0], b.inputs['Normal']); L(t.nodes.new('ShaderNodeNewGeometry').outputs['Pointiness'], b.inputs['Specular IOR Level']); L(b.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs[0])
    if value: v = t.nodes.new('ShaderNodeValue'); v.name = 'wave'; L(v.outputs[0], b.inputs['Roughness']); [(setattr(v.outputs[0], 'default_value', x), v.outputs[0].keyframe_insert('default_value', frame=f)) for f, x in value]
    return m
def scene():
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.engine = 'CYCLES'; s.cycles.device = 'CPU'; A = mat('plain'); B = mat('animated', [(1, .1), (8, .9)]); ops = bpy.ops.mesh
    def fin(name, m=A, x=0): o = bpy.context.object; o.name = o.data.name = name; o.location.x = x; o.data.polygons.foreach_set('use_smooth', [True]*len(o.data.polygons)); o.data.materials.append(m); return o
    ops.primitive_monkey_add(); fin('still', B, -3)
    ops.primitive_uv_sphere_add(); o = fin('early', A, 0); o.shape_key_add(name='B'); k = o.shape_key_add(name='k'); [setattr(p, 'co', p.co*1.4+p.co.yzx*.3) for p in list(k.data)[::3]]; [(setattr(k, 'value', v), k.keyframe_insert('value', frame=f)) for f, v in ((1, 0), (8, 1))]
    ops.primitive_monkey_add(); o = fin('late', A, 3); o.shape_key_add(name='B'); k = o.shape_key_add(name='k'); [setattr(p, 'co', p.co*1.2) for p in list(k.data)[::2]]; [(setattr(k, 'value', v), k.keyframe_insert('value', frame=f)) for f, v in ((1, 0), (4, 0), (5, .5), (6, 0), (8, 0))]   # moves on frame 5 only
    ops.primitive_cylinder_add(vertices=24, depth=3); o = fin('bones', A, 6); ops.select_all if 0 else None; bpy.ops.object.armature_add(location=(6, 0, -1.5)); r = bpy.context.object; bpy.ops.object.mode_set(mode='EDIT'); e = r.data.edit_bones; e[0].tail = (0, 0, 1.5); q = e.new('top'); q.head = (0, 0, 1.5); q.tail = (0, 0, 3); q.parent = e[0]; bpy.ops.object.mode_set(mode='OBJECT'); g = o.vertex_groups.new(name='top'); g.add([v.index for v in o.data.vertices if v.co.z > 0], 1, 'REPLACE'); m = o.modifiers.new('a', 'ARMATURE'); m.object = r; p = r.pose.bones['top']; p.rotation_mode = 'XYZ'; [(setattr(p, 'rotation_euler', (v, 0, 0)), p.keyframe_insert('rotation_euler', frame=f)) for f, v in ((1, 0), (8, 1))]
    ops.primitive_torus_add(); o = fin('moving', A, 9); [(setattr(o.location, 'z', v), o.keyframe_insert('location', frame=f)) for f, v in ((1, 0), (8, 2))]
    s.camera = bpy.data.objects.new('c', bpy.data.cameras.new('c')); s.collection.objects.link(s.camera); s.camera.location = (3, -14, 0); s.camera.rotation_euler = (math.pi/2, 0, 0); s.render.use_motion_blur = False; return s
def oct(a): p = a[:, :2].astype('f8')/32767; z = 1-np.abs(p[:, 0])-np.abs(p[:, 1]); q = np.maximum(-z, 0); v = np.stack([p[:, 0]-np.copysign(q, p[:, 0]), p[:, 1]-np.copysign(q, p[:, 1]), z], -1); return v/np.linalg.norm(v, axis=-1, keepdims=True)
FMT = {'f32': ('f4', 1), 'u32x3': ('u4', 3), 'f32x3': ('f4', 3), 'snorm16x2': ('i2', 2), 'snorm16x4': ('i2', 4)}
def streams(d, f=None):
    """{mesh: {pos, nrm, tan}} at frame f (dynamic streams replace the static ones)."""
    J = json.load(open(d+'/scene.json', encoding='utf-8')); geo = open(d+'/geometry.bin', 'rb').read(); R = {}
    for i, m in enumerate(J['meshes']):
        n = dict(idx=(m['ntris'], 'idx'), pos=(m['nverts'], 'pos'), nrm=(m['ntris']*3, 'nrm'), tan=(m['ntris']*3, 'tan:UVMap'), point=(m['nverts'], 'attr:pointiness')); q = {}
        for k, (c, s) in n.items():
            if s not in m['streams']: continue
            t, w = FMT[m['streams'][s]['format']]; c = c if m['streams'][s]['domain'] != 'TRI' else m['ntris']; q[k] = np.frombuffer(geo, t, c*w, m['streams'][s]['offset']).reshape(c, w)
        R[m['name']] = q
    if f is None: return R, J
    F = json.load(open(f'{d}/frames/{f:04d}.json', encoding='utf-8')); b = open(f'{d}/frames/{f:04d}.bin', 'rb').read()
    for e in F['dynamic']:
        m = J['meshes'][e['mesh']]; q = R[m['name']]; q['pos'] = np.frombuffer(b, 'f4', m['nverts']*3, e['pos']).reshape(-1, 3); q['nrm'] = np.frombuffer(b, 'i2', m['ntris']*6, e['nrm']).reshape(-1, 2)
        for u, off in e.get('attr', {}).items(): q['point'] = np.frombuffer(b, 'f4', m['nverts'], off).reshape(-1, 1)
        for u, off in e.get('tan', {}).items(): q['tan'] = np.frombuffer(b, 'i2', m['ntris']*12, off).reshape(-1, 4)
    return R, F
def ok(name, c, *x): print('[dyn]', 'ok ' if c else 'BAD', name, *x, flush=True)
def refused(name, text, args):
    try: H.run(args); ok(name, False, 'was not refused')
    except H.Unsupported as e: ok(name, text in str(e), '->', str(e)[:160])

s = scene(); base = ['--no-world-check']; A = OUT+'/a'; H.run(['--out', A, '--frames', '1-8', '--probe', '0', *base]); J = json.load(open(A+'/scene.json')); dyn = sorted(m['name'] for m in J['meshes'] if m['dynamic']); ok('deforming meshes found without probe or hints', dyn == ['bones', 'early', 'late'], dyn)
for f in (1, 5, 8):
    s.frame_set(f); B = f'{OUT}/s{f}'; H.run(['--out', B, '--static-only', *base]); a, F = streams(A, f); b, _ = streams(B); w = {}
    fl = {}; near = [0]
    for m in b:
        same = (a[m]['idx'] == b[m]['idx']).all(1); hot = np.zeros(len(a[m]['pos']), bool); hot[a[m]['idx'][~same]] = True; c = np.repeat(same, 3) & ~hot[a[m]['idx'].ravel()]; near[0] += int((np.repeat(same, 3) & ~c).sum()); fl[m] = int((~same).sum()); w['pos'] = max(w.get('pos', 0), float(np.abs(a[m]['pos']-b[m]['pos']).max())); w['point'] = max(w.get('point', 0), float(np.abs(a[m]['point']-b[m]['point']).max()))
        for k in ('nrm', 'tan'):
            d = np.degrees(2*np.arcsin(np.minimum(np.linalg.norm(oct(a[m][k])-oct(b[m][k]), axis=1)/2, 1)))[c]; w[k] = max(w.get(k, 0), float(d.max())); w[k+' p99'] = max(w.get(k+' p99', 0), float(np.quantile(d, .99)))
        w['sign'] = w.get('sign', 0)+int((a[m]['tan'][c, 2] != b[m]['tan'][c, 2]).sum())
    ok(f'frame {f} equals a fresh static export', w['pos'] == 0 and w['point'] == 0 and w['nrm'] < .01 and w['tan'] < .02 and w['sign'] == 0, 'largest difference (m, degrees)', {k: float(f'{v:.3g}') for k, v in w.items()}, 'triangles split differently (left out, with the corners around them)', fl, near[0], 'value', F['values'])
P = [np.fromfile(f'{A}/frames/{f:04d}.bin', H.INST, json.load(open(f'{A}/frames/{f:04d}.json'))['instances']['count']) for f in (3, 4)]; ok('previous transforms', np.array_equal(P[1]['prev'], P[0]['tfm']) and not np.array_equal(P[1]['prev'], P[1]['tfm']))
C = OUT+'/p'; H.run(['--out', C, '--frames', '1-8', '--ahead', '0', *base]); ok('probe finds the ones that move at both ends', all(m['dynamic'] for m in json.load(open(C+'/scene.json'))['meshes'] if m['name'] in ('early', 'bones')))
seen = []; most = [0]; stop = [False]; D = OUT+'/ring'; shutil.rmtree(D, ignore_errors=True)
def consumer():
    while not stop[0]:
        q = sorted(x for x in (os.listdir(D+'/frames') if os.path.isdir(D+'/frames') else []) if x.endswith('.json')); most[0] = max(most[0], len(q))
        if q: time.sleep(.05); json.load(open(f'{D}/frames/{q[0]}')); seen.append(int(q[0][:4])); os.remove(f'{D}/frames/{q[0]}'); os.remove(f'{D}/frames/{q[0][:4]}.bin')
        time.sleep(.002)
t = threading.Thread(target=consumer); t.start(); H.run(['--out', D, '--frames', '1-8', '--ahead', '2', '--dynamic', 'late', *base]); time.sleep(.6); stop[0] = True; t.join(); ok('ring of 2', seen == list(range(1, 9)) and most[0] <= 2, seen, 'most frames waiting', most[0])
refused('ring: mesh that deforms late and was not announced', 'start to deform', ['--out', OUT+'/r2', '--frames', '1-8', '--ahead', '50', '--probe', '0', *base])
def late_uv(sc, dg=None):
    if sc.name[:2] != '__' and sc.frame_current == 3: bpy.data.meshes['still'].uv_layers[0].uv[0].vector = (.123, .4)
def swap(sc, dg=None):
    if sc.name[:2] != '__': bpy.data.objects['moving'].data = bpy.data.meshes['still' if sc.frame_current == 3 else 'moving']
bpy.app.handlers.frame_change_post.append(swap); W1 = OUT+'/swap'; H.run(['--out', W1, '--frames', '1-4', *base]); bpy.app.handlers.frame_change_post.clear(); N = [m['name'] for m in json.load(open(W1+'/scene.json'))['meshes']]
def shown(f): F = json.load(open(f'{W1}/frames/{f:04d}.json')); return sorted(N[k] for k in np.fromfile(f'{W1}/frames/{f:04d}.bin', H.INST, F['instances']['count'])['mesh'])
ok('object that gets another mesh for one frame', shown(3).count('still') == 2 and 'moving' not in shown(3) and all(shown(f).count('still') == 1 and 'moving' in shown(f) for f in (1, 2, 4)), shown(3)); o = bpy.data.objects['moving']; [(setattr(o, 'hide_render', v), o.keyframe_insert('hide_render', frame=f)) for f, v in ((1, False), (3, True), (4, False))]; H.run(['--out', W1, '--frames', '1-4', *base]); ok('object hidden on one frame', [('moving' in shown(f)) for f in (1, 2, 3, 4)] == [True, True, False, True], [shown(f) for f in (1, 2, 3, 4)])
s = scene(); L = {}
for nm, x, keys in (('ghost', 12, ((1, True), (4, False))), ('rig', 15, ((1, False), (2, True), (4, False)))):       # hidden at first; hidden in the viewport and the render together, and it deforms
    bpy.ops.mesh.primitive_cone_add(location=(x, 0, 0)); o = bpy.context.object; o.name = o.data.name = nm; o.data.materials.append(bpy.data.materials['plain'])
    if nm == 'rig': o.shape_key_add(name='B'); k = o.shape_key_add(name='k'); k.data[0].co *= 2; [(setattr(k, 'value', v), k.keyframe_insert('value', frame=f)) for f, v in ((1, 0), (5, 1))]
    for p in ('hide_render', 'hide_viewport') if nm == 'rig' else ('hide_render',): [(setattr(o, p, v), o.keyframe_insert(p, frame=f)) for f, v in keys]
W1 = OUT+'/vis'; H.run(['--out', W1, '--frames', '1-5', *base]); N = [m['name'] for m in json.load(open(W1+'/scene.json'))['meshes']]; ok('objects that appear later', [('ghost' in shown(f), 'rig' in shown(f)) for f in range(1, 6)] == [(False, True), (False, False), (False, False), (True, True), (True, True)], [shown(f) for f in range(1, 6)])
s = scene()
bpy.app.handlers.frame_change_post.append(late_uv); refused('UVs that change', 'UVMap', ['--out', OUT+'/r3', '--frames', '1-4', '--probe', '0', *base]); bpy.app.handlers.frame_change_post.clear()
s = scene(); b = next(n for n in bpy.data.materials['plain'].node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); [(setattr(b.inputs['Metallic'], 'default_value', v), b.inputs['Metallic'].keyframe_insert('default_value', frame=f)) for f, v in ((1, 0), (8, 1))]; refused('animated socket that is not a Value node', 'animated', ['--out', OUT+'/r4', '--frames', '1-3', *base])
s = scene(); m = bpy.data.objects['still'].modifiers.new('b', 'BUILD'); m.frame_start = 1; m.frame_duration = 8; refused('topology that changes', '', ['--out', OUT+'/r5', '--frames', '2-4', *base])
# ---- motion blur: the steps in a frame against the scene at that time
def steps(d, f):
    """{mesh name: transforms of the steps}, {mesh name: positions of the steps}"""
    J = json.load(open(d+'/scene.json', encoding='utf-8')); F = json.load(open(f'{d}/frames/{f:04d}.json', encoding='utf-8')); b = open(f'{d}/frames/{f:04d}.bin', 'rb').read(); I = np.frombuffer(b, H.INST, F['instances']['count']); T = {}; S = {}
    for q in F.get('motion', []):
        for i, r in enumerate(np.frombuffer(b, 'u4', q['count'], q['rows'])): T[J['meshes'][I[r]['mesh']]['name']] = np.frombuffer(b, 'f4', q['steps']*12, q['tfm']+i*q['steps']*48).reshape(-1, 3, 4)
    for e in F['dynamic']:
        if 'steps' in e: S[J['meshes'][e['mesh']]['name']] = [np.frombuffer(b, 'f4', J['meshes'][e['mesh']]['nverts']*3, p).reshape(-1, 3) for p, _ in e['steps']]
    return T, S, J
def blurred(): s = scene(); s.render.use_motion_blur = True; s.render.motion_blur_shutter = .8; return s
s = blurred(); bpy.data.objects['moving'].cycles.motion_steps = 2; bpy.data.objects['late'].cycles.use_deform_motion = False; M = OUT+'/m1'; H.run(['--out', M, '--frames', '2-6', *base]); w = [0, 0]
for f in (2, 6):
    T, S, J = steps(M, f); ok(f'frame {f}: what moves', set(T) == {'moving'} and len(T['moving']) == 5 and set(S) >= {'early', 'bones'} and 'late' not in S and J['motion'] is True, sorted(T), sorted(S))
    for n, V in [*T.items(), *S.items()]:
        for j, v in enumerate(V):
            q = f+(j/(len(V)-1)-.5)*.8; s.frame_set(math.floor(q), subframe=q-math.floor(q)); e = bpy.data.objects[n].evaluated_get(bpy.context.evaluated_depsgraph_get())
            if n in T: w[0] = max(w[0], float(np.abs(v-np.array(e.matrix_world)[:3]).max()))
            else: x = np.empty(len(e.data.vertices)*3, 'f'); e.data.vertices.foreach_get('co', x); w[1] = max(w[1], float(np.abs(v.ravel()-x).max()))
ok('steps equal the scene at that time', w[0] < 1e-6 and w[1] < 1e-6, 'largest difference (m)', w)
s = blurred(); [x.animation_data_clear() for x in s.objects]; [x.shape_key_clear() for x in s.objects if x.name in ('early', 'late')]; bpy.data.objects['bones'].modifiers.clear(); o = bpy.data.objects['moving']; [(setattr(o.location, 'z', v), o.keyframe_insert('location', frame=f)) for f, v in ((4, 0), (8, 2))]
M = OUT+'/m2'; H.run(['--out', M, '--frames', '1-8', '--probe', '0', *base]); Q = [steps(M, f) for f in (2, 5)]; ok('object that starts to move later', not Q[0][0] and set(Q[1][0]) == {'moving'} and Q[1][2]['motion'] is True)
refused('ring: object that starts to move later and was not announced', '*motion*', ['--out', OUT+'/r8', '--frames', '1-8', '--ahead', '50', '--probe', '0', *base])
M = OUT+'/m3'; H.run(['--out', M, '--frames', '5', '--allow-object-motion', *base]); Q = steps(M, 5); ok('--allow-object-motion leaves the blur out', not Q[0] and not Q[1] and 'motion' not in Q[2])
hook = OUT+'/hook.py'; open(hook, 'w').write('def set_frame(f): pass\n'); refused('hook and objects that move', 'move inside the shutter', ['--out', OUT+'/r6', '--frames', '5', '--hook', hook, *base])
s = scene(); m = bpy.data.objects['still'].modifiers.new('d', 'SUBSURF'); m.use_adaptive_subdivision = True; refused('Pointiness with adaptive subdivision', 'Pointiness with adaptive subdivision', ['--out', OUT+'/r9', '--frames', '2', *base])
s = scene(); s.render.film_transparent = True; refused('transparent film', 'Transparent', ['--out', OUT+'/r7', '--frames', '2', *base])
