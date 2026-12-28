# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Exported streams against real Cycles renders. A scene of awkward meshes shows one quantity at a time as emission (1 sample at the pixel centre, CPU);
the same picture is computed from the package alone (ray cast + interpolation in numpy).   blender -b --factory-startup -P verify_package.py -- OUTDIR"""
import bpy, sys, os, json, math, numpy as np, time
from mathutils.bvhtree import BVHTree
from mathutils import Vector
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True
import hayate_export as H, hayate_world as W
OUT = sys.argv[sys.argv.index('--')+1]; os.makedirs(OUT, exist_ok=True); N = 384; g = np.random.default_rng(1)

SCATTER = []
def build():
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.engine = 'CYCLES'; s.world = None; obs = []
    def add(o, x, y): o.location = (x*2.4, 0, y*2.4); o.rotation_euler = tuple(g.uniform(-.6, .6, 3)); obs.append(o); return o
    def prim(op, name, **k): getattr(bpy.ops.mesh, 'primitive_'+op+'_add')(**k); o = bpy.context.object; o.name = name; return o
    def smooth(o, k): o.data.polygons.foreach_set('use_smooth', np.asarray(k, bool)); o.data.update()
    a = prim('uv_sphere', 'smooth', segments=24, ring_count=12); smooth(a, np.ones(len(a.data.polygons))); add(a, -2, 1)
    a = prim('uv_sphere', 'mixed flat smooth', segments=16, ring_count=8); smooth(a, g.random(len(a.data.polygons)) > .4); add(a, -1, 1)
    a = prim('monkey', '猿 sharp edges'); smooth(a, np.ones(len(a.data.polygons))); a.data.edges.foreach_set('use_edge_sharp', g.random(len(a.data.edges)) > .8); a.data.update(); add(a, 0, 1)
    a = prim('monkey', 'custom normals'); smooth(a, np.ones(len(a.data.polygons))); n = np.array([v.normal[:] for v in a.data.vertices])+g.normal(size=(len(a.data.vertices), 3))*.35; a.data.normals_split_custom_set_from_vertices((n/np.linalg.norm(n, axis=1)[:, None]).tolist()); add(a, 1, 1)
    a = prim('grid', 'non planar flat', x_subdivisions=8, y_subdivisions=8, size=2); co = np.array([v.co[:] for v in a.data.vertices]); co[:, 2] += g.normal(size=len(co))*.18; a.data.vertices.foreach_set('co', co.astype('f').ravel()); a.data.update(); add(a, 2, 1); a.rotation_euler = (1.2, .2, .1)
    v, f = [], []                                                             # loose pieces, edges in random order
    for i in range(40):
        b = len(v); p = g.uniform(-.9, .9, 3); z = g.uniform(.06, .2); v += [tuple(p+z*np.array([x, y, w])) for x in (-1, 1) for y in (-1, 1) for w in (-1, 1)]; f += [tuple(b+j for j in q) for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    pv = g.permutation(len(v)); inv = np.argsort(pv); v2 = [v[i] for i in pv]; f2 = [tuple(int(inv[j]) for j in f[i]) for i in g.permutation(len(f))]; me = bpy.data.meshes.new('islands'); me.from_pydata(v2, [], f2); me.uv_layers.new(name='UVMap').uv.foreach_set('vector', g.random(len(me.loops)*2).astype('f')); a = bpy.data.objects.new('islands', me); s.collection.objects.link(a); add(a, -2, 0)
    a = bpy.data.objects.new('negative.001', bpy.data.objects['猿 sharp edges'].data); s.collection.objects.link(a); add(a, -1, 0); a.scale = (-1, .8, 1.1)
    a = prim('cube', 'subsurf', size=1.6); smooth(a, np.ones(6)); m = a.modifiers.new('s', 'SUBSURF'); m.levels, m.render_levels = 1, 3; add(a, 0, 0)
    c = bpy.data.curves.new('curve', 'CURVE'); c.dimensions = '3D'; c.bevel_depth = .18; c.use_fill_caps = True; sp = c.splines.new('BEZIER'); sp.bezier_points.add(2)
    for i, p in enumerate(sp.bezier_points): p.co = (i-1, 0, .6*(-1)**i); p.handle_left_type = p.handle_right_type = 'AUTO'
    a = bpy.data.objects.new('curve', c); s.collection.objects.link(a); add(a, 1, 0)
    v, f = [], []                                                             # vertices in the same or nearly the same place; two pyramids tip to tip, whose normals cancel out
    for i in range(6):
        for j in range(6):
            b = len(v); z = lambda x, y: .25*math.sin(x*1.7)*math.cos(y*2.1); v += [(x*.3-.9+g.uniform(-1, 1)*1e-4*(i > 2), y*.3-.9, z(x, y)) for x, y in ((i, j), (i+1, j), (i+1, j+1), (i, j+1))]; f.append((b, b+1, b+2, b+3))
    for z in (.25, -.25): b = len(v); v += [(0, 0, .7), *((x, y, .7+z) for x, y in ((-.4, -.3), (.4, -.3), (.4, .3), (-.4, .3)))]; f += [(b, b+1+i, b+1+(i+1) % 4) if z < 0 else (b, b+1+(i+1) % 4, b+1+i) for i in range(4)]
    me = bpy.data.meshes.new('doubles'); me.from_pydata(v, [(0, 40), (7, 90)], f); a = bpy.data.objects.new('doubles', me); s.collection.objects.link(a); add(a, -3, 1)
    co = bpy.data.collections.new('col'); q = prim('torus', 'in collection', major_radius=.45, minor_radius=.2, major_segments=16, minor_segments=8); [x.objects.unlink(q) for x in q.users_collection]; co.objects.link(q); smooth(q, np.ones(len(q.data.polygons))); obs.append(q)
    for i in range(2): e = bpy.data.objects.new(f'empty{i}', None); e.instance_type = 'COLLECTION'; e.instance_collection = co; e.location = (4.4+i*1.0, 0, -.5+i); e.rotation_euler = (1.1, i, 0); s.collection.objects.link(e)
    c = bpy.data.curves.new('text', 'FONT'); c.body = 'Ab'; c.extrude = .15; c.size = 1.6; a = bpy.data.objects.new('text', c); s.collection.objects.link(a); add(a, 3, 1); a.rotation_euler = (1.4, 0, .2)
    G = bpy.data.node_groups.new('scatter', 'GeometryNodeTree'); G.interface.new_socket('G', in_out='INPUT', socket_type='NodeSocketGeometry'); G.interface.new_socket('G', in_out='OUTPUT', socket_type='NodeSocketGeometry'); gn = G.nodes.new; gi, go, ip, cb, sm = gn('NodeGroupInput'), gn('NodeGroupOutput'), gn('GeometryNodeInstanceOnPoints'), gn('GeometryNodeMeshIcoSphere'), gn('GeometryNodeSetMaterial'); cb.inputs['Radius'].default_value = .22; cb.inputs['Subdivisions'].default_value = 2
    G.links.new(gi.outputs[0], ip.inputs['Points']); G.links.new(cb.outputs[0], sm.inputs[0]); G.links.new(sm.outputs[0], ip.inputs['Instance']); G.links.new(ip.outputs[0], go.inputs[0]); a = prim('cube', 'scatter', size=1.4); add(a, 3, 0); a.modifiers.new('g', 'NODES').node_group = G; SCATTER.append(sm)
    for o in obs:
        o.color = (*g.random(3), 1)
        if o.type == 'MESH':
            me = o.data
            if 'fv' not in me.attributes: me.attributes.new('fv', 'FLOAT', 'POINT').data.foreach_set('value', g.random(len(me.vertices)).astype('f')); me.attributes.new('pointiness', 'FLOAT', 'POINT').data.foreach_set('value', g.random(len(me.vertices)).astype('f')); me.attributes.new('ff', 'FLOAT_VECTOR', 'FACE').data.foreach_set('vector', g.random(len(me.polygons)*3).astype('f')); ca = me.color_attributes.new('bc', 'BYTE_COLOR', 'CORNER'); ca.data.foreach_set('color_srgb', g.random(len(me.loops)*4).astype('f')); me.color_attributes.render_color_index = 0
    cd = bpy.data.cameras.new('c'); cam = bpy.data.objects.new('c', cd); s.collection.objects.link(cam); s.camera = cam; cam.location = (1.2, -14, 1.2); cam.rotation_euler = (math.pi/2, 0, 0); cd.lens = 32; r = s.render; r.resolution_x, r.resolution_y, r.resolution_percentage = N, N//2, 100
    c = s.cycles; c.device = 'CPU'; c.samples = 1; c.use_adaptive_sampling = False; c.use_denoising = False; c.pixel_filter_type = 'BLACKMAN_HARRIS'; c.filter_width = .01; i = r.image_settings; i.media_type = 'IMAGE'; i.file_format = 'OPEN_EXR'; i.color_mode = 'RGB'; i.color_depth = '32'; r.use_file_extension = False; r.use_motion_blur = False; return obs

def material(k):
    m = bpy.data.materials.new('p_'+k); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); L = t.links.new; n = lambda x, **q: (lambda y: ([setattr(y, a, b) for a, b in q.items()], y)[1])(t.nodes.new('ShaderNode'+x)); o = n('OutputMaterial'); e = n('Emission'); L(e.outputs[0], o.inputs[0])
    half = lambda s: (lambda a: (L(s, a.inputs[0]), setattr(a.inputs[1], 'default_value', (.5,)*3), setattr(a.inputs[2], 'default_value', (.5,)*3), a.outputs[0])[-1])(n('VectorMath', operation='MULTIPLY_ADD'))
    if k == 'normal': s = half(n('NewGeometry').outputs['Normal'])
    elif k == 'true_normal': s = half(n('NewGeometry').outputs['True Normal'])
    elif k == 'uv': s = n('UVMap', uv_map='UVMap').outputs[0]
    elif k == 'uv_default': s = n('TexCoord').outputs['UV']
    elif k == 'tangent': s = half(n('Tangent', direction_type='UV_MAP', uv_map='UVMap').outputs[0])
    elif k == 'normal_map': q = n('NormalMap', uv_map='UVMap'); q.inputs['Color'].default_value = (.8, .35, .85, 1); s = half(q.outputs[0])
    elif k == 'island': s = n('NewGeometry').outputs['Random Per Island']
    elif k == 'pointiness': s = n('NewGeometry').outputs['Pointiness']
    elif k == 'pointiness_name': s = n('Attribute', attribute_name='pointiness').outputs['Color']      # Cycles' own one, whatever the mesh has
    elif k == 'obj_random': s = n('ObjectInfo').outputs['Random']
    elif k == 'obj_color': s = n('ObjectInfo').outputs['Color']
    elif k == 'generated': s = n('TexCoord').outputs['Generated']
    elif k == 'object': s = half(n('TexCoord').outputs['Object']); s.node.inputs[1].default_value = (.125,)*3
    elif k in ('fv', 'ff'): s = n('Attribute', attribute_name=k).outputs['Color']
    elif k == 'bc': s = n('VertexColor', layer_name='').outputs['Color']
    L(s, e.inputs[0]); return m
PROBES = ['normal', 'true_normal', 'uv', 'uv_default', 'tangent', 'normal_map', 'island', 'pointiness', 'pointiness_name', 'obj_random', 'obj_color', 'object', 'fv', 'ff', 'bc', 'generated']

def oct(a): p = a.astype('f8')/32767; z = 1-np.abs(p[..., 0])-np.abs(p[..., 1]); t = np.maximum(-z, 0); x = p[..., 0]-np.copysign(t, p[..., 0]); y = p[..., 1]-np.copysign(t, p[..., 1]); v = np.stack([x, y, z], -1); return v/np.linalg.norm(v, axis=-1, keepdims=True)
nrm = lambda v: v/np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-30)
class Pkg:
    F = {'f32x3': ('f4', 3), 'u32x3': ('u4', 3), 'u16': ('u2', 1), 'f32': ('f4', 1), 'f32x2': ('f4', 2), 'f32x4': ('f4', 4), 'snorm16x2': ('i2', 2), 'snorm16x4': ('i2', 4)}
    def __init__(o, d, f):
        o.d = d; o.J = json.load(open(d+'/scene.json', encoding='utf-8')); o.fr = json.load(open(f'{d}/frames/{f:04d}.json', encoding='utf-8')); o.I = np.fromfile(f'{d}/frames/{f:04d}.bin', H.INST, o.fr['instances']['count']); o.geo = open(d+'/geometry.bin', 'rb').read()
    def st(o, m, k):
        M = o.J['meshes'][m]; s = M['streams'].get(k)
        if s is None: return None
        t, c = o.F[s['format']]; n = {'POINT': M['nverts'], 'TRI': M['ntris'], 'CORNER': M['ntris']*3}[s['domain']]; a = np.frombuffer(o.geo, t, n*c, s['offset']).reshape(n, c); return a, s['domain']

def picture(P, k):
    """The Cycles picture of quantity k, from the package only."""
    J, c = P.J, P.fr['cam']; w, h = J['render']['w'], J['render']['h']; m = np.array(c['samples'][len(c['samples'])//2]['m']).reshape(4, 4); l, r, b, t = c['viewplane']; X, Y = np.meshgrid(l+(r-l)*(np.arange(w)+.5)/w, b+(t-b)*(np.arange(h)+.5)/h); D = nrm(np.stack([X, Y, -np.ones_like(X)], -1)@m[:3, :3].T); O = Vector(m[:3, 3]); V, T, own = [], [], []; nv = 0
    for ii, i in enumerate(P.I): A = i['tfm'].reshape(3, 4).astype('f8'); p = P.st(i['mesh'], 'pos')[0]@A[:, :3].T+A[:, 3]; q = P.st(i['mesh'], 'idx')[0].astype('i8'); V.append(p); T.append(q+nv); own.append(np.c_[np.full(len(q), ii), np.arange(len(q))]); nv += len(p)
    V, T, own = np.vstack(V), np.vstack(T), np.vstack(own); B = BVHTree.FromPolygons(V.tolist(), T.tolist(), all_triangles=True); hit = np.full((h, w), -1); loc = np.zeros((h, w, 3))
    for y in range(h):
        for x in range(w):
            q = B.ray_cast(O, Vector(D[y, x]))
            if q[2] is not None: hit[y, x] = q[2]; loc[y, x] = q[0]
    out = np.zeros((h, w, 3)); Z = np.argwhere(hit >= 0)
    for ii in np.unique(own[hit[hit >= 0], 0]):
        z = Z[own[hit[Z[:, 0], Z[:, 1]], 0] == ii]; pr = own[hit[z[:, 0], z[:, 1]], 1]; I = P.I[ii]; me = I['mesh']; A = I['tfm'].reshape(3, 4).astype('f8'); NM = np.linalg.inv(A[:, :3]).T; idx = P.st(me, 'idx')[0]; pos = P.st(me, 'pos')[0].astype('f8'); po = (loc[z[:, 0], z[:, 1]]-A[:, 3])@np.linalg.inv(A[:, :3]).T; a, b_, c_ = (pos[idx[pr, j]] for j in range(3)); e1, e2, ep = b_-a, c_-a, po-a; d11, d12, d22, dp1, dp2 = (e1*e1).sum(-1), (e1*e2).sum(-1), (e2*e2).sum(-1), (ep*e1).sum(-1), (ep*e2).sum(-1); de = d11*d22-d12*d12; u = (d22*dp1-d12*dp2)/de; v = (d11*dp2-d12*dp1)/de; W3 = np.stack([1-u-v, u, v], -1)
        def get(k):
            s = P.st(me, k)
            if s is None: return None
            q, dom = s
            if k == 'nrm': q = q.copy(); fl = (q[1::3] == -32768).all(1); q[1::3][fl] = q[::3][fl]   # the mark of a flat triangle
            q = oct(q) if k == 'nrm' else np.c_[oct(q[:, :2]), np.sign(q[:, 2])] if k[:4] == 'tan:' else q.astype('f8')
            if dom == 'TRI': return q[pr]
            return sum(W3[:, j:j+1]*(q[idx[pr, j]] if dom == 'POINT' else q[pr*3+j]) for j in range(3))
        rd = D[z[:, 0], z[:, 1]]; tn = nrm(np.cross(e1, e2)@NM.T); ng = np.where(((tn*rd).sum(-1) > 0)[:, None], -tn, tn); back = (tn*rd).sum(-1) > 0; no = get('nrm'); N = nrm(no@NM.T); N[back] *= -1
        G = lambda q, c: np.zeros((len(z), c)) if q is None else q
        if k == 'normal': o = N*.5+.5
        elif k == 'true_normal': o = ng*.5+.5
        elif k in ('uv', 'uv_default'): o = np.c_[G(get('uv:UVMap' if k == 'uv' else 'uv:'), 2), np.zeros(len(z))]
        elif k == 'tangent':
            ta = get('tan:UVMap')
            if ta is None: o = np.full((len(z), 3), .5)
            else: q = nrm(ta[:, :3]@NM.T); o = np.cross(N, nrm(np.cross(q, N)))*.5+.5
        elif k == 'normal_map':
            ta = get('tan:UVMap'); cc = 2*np.array([.8, .35, .85])-1
            if ta is None: q = N
            else: n1 = nrm(no); q = nrm(nrm(cc[0]*ta[:, :3]+cc[1]*ta[:, 3:]*np.cross(n1, ta[:, :3])+cc[2]*n1)@NM.T); q[back] *= -1  # Cycles 5.2 normalises the normal here, not the tangent
            o = q*.5+.5
        elif k == 'island': o = np.repeat(get('island'), 3, 1)
        elif k[:10] == 'pointiness': o = np.repeat(get('attr:pointiness'), 3, 1)
        elif k == 'obj_random': o = np.full((len(z), 3), I['random'])
        elif k == 'obj_color': o = np.repeat(I['color'][None, :3], len(z), 0)
        elif k == 'generated': o = get('attr:generated')
        elif k == 'object': o = po*.125+.5
        elif k == 'bc': o = G(get('attr:'), 4)[:, :3]
        else: o = G(get('attr:'+k), 3 if k == 'ff' else 1); o = np.repeat(o, 3, 1) if o.shape[1] == 1 else o
        out[z[:, 0], z[:, 1]] = o
    return np.maximum(out, 0), hit, own

def blender_tan(me, u, tris, nt):
    me.calc_tangents(uvmap=u); n = len(me.loops); T = np.empty(n*3, 'f'); s = np.empty(n, 'f'); me.loops.foreach_get('tangent', T); me.loops.foreach_get('bitangent_sign', s); T = T.reshape(-1, 3); a = np.abs(T).sum(1, keepdims=True); q = T[:, :2]/a; z = T[:, 2] < 0; f = (1-np.abs(q[:, ::-1]))*np.where(q >= 0, 1, -1); q[z] = f[z]; o = np.zeros((n, 4), 'i2'); o[:, :2] = np.rint(q*32767); o[:, 2] = np.where(s > 0, 32767, -32767); return o[H.view(tris, 'i4', nt*3)].ravel()
if '--blender-tan' in sys.argv: sys.argv.remove('--blender-tan'); H.TAN = blender_tan
obs = build(); s = bpy.context.scene; bad = 0; bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, 'verify.blend'))
for k in sys.argv[sys.argv.index('--')+2:] or PROBES:
    m = material(k)
    if k == 'generated':                                                    # not exportable for these, see README
        for o in [o for o in obs if o.type != 'MESH' or o.modifiers]: obs.remove(o); bpy.data.objects.remove(o); SCATTER.clear()
    for o in obs: d = o.data; d.materials.clear(); d.materials.append(m)
    if SCATTER: SCATTER[0].inputs['Material'].default_value = m
    d = os.path.join(OUT, 'pkg_'+k); s.cycles.samples = 1; s.render.filepath = os.path.join(OUT, k+'.exr'); bpy.ops.render.render(write_still=True); ref = W.read_exr(s.render.filepath)
    H.run(['--out', d, '--frames', '1']); P = Pkg(d, 1); mine, hit, own = picture(P, k); e = np.abs(mine-ref).max(-1); names = [J['name'] for J in P.J['meshes']]; msg = []
    for ii in range(len(P.I)):
        z = (hit >= 0) & (own[np.maximum(hit, 0), 0] == ii)
        if z.sum() > 20: q = e[z]; msg.append((names[P.I[ii]['mesh']], int(z.sum()), float(np.median(q)), float((q > .004).mean())))
    w = [x for x in msg if x[2] > 1e-3 or x[3] > .02]; bad += len(w); print('[verify]', k, 'ok' if not w else 'BAD', f'median {np.median(e[hit >= 0]):.2e}  p99 {np.quantile(e[hit >= 0], .99):.2e}  pixels>.004 {(e[hit >= 0] > .004).mean():.4f}', *w, flush=True)
print('[verify] BAD groups:', bad, flush=True)
