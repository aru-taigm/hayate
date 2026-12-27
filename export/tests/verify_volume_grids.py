# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""volume_grids.py against known data and against Cycles (CPU).  blender -b --factory-startup -P verify_volume_grids.py -- ABS_OUT_DIR"""
import bpy, sys, os, math, time, shutil, traceback
import numpy as np
from mathutils import Matrix
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True
import volume_grids as VG
import openvdb
OUT = os.path.abspath(sys.argv[sys.argv.index('--')+1]); os.makedirs(OUT, exist_ok=True); os.chdir(OUT)          # the noise bake writes waveletNoiseTile.bin into the working directory
FAILS = []; RNG = np.random.default_rng(1)

def check(name, ok, detail=''):
    if not ok: FAILS.append(name)
    print(f'[vg] {"ok  " if ok else "FAIL"} {name}  {detail}', flush=True)

def clear():
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)

def link(o): bpy.context.scene.collection.objects.link(o); return o
def dg(): return bpy.context.evaluated_depsgraph_get()
def read(ob, **k): d = dg(); return VG.grids_of(ob.evaluated_get(d), d, **k)

def volume_object(path, name='v'):
    vo = bpy.data.volumes.new(name); vo.filepath = path; return link(bpy.data.objects.new(name, vo))


# ---------------------------------------------------------------- own sampling of a Grid
def trilinear(a, p):
    """a (nz, ny, nx[, c]) with values at integer coordinates, zero outside; p (n, 3) as x, y, z."""
    a = np.pad(a, ((2, 2),)*3+((0, 0),)*(a.ndim-3)); p = np.asarray(p, 'f8')+2
    hi = np.array(a.shape[2::-1])-2; p = np.clip(p, 0, hi); i = np.floor(p).astype(int); f = p-i; r = 0
    for c in range(8):
        d = (c & 1, c >> 1 & 1, c >> 2 & 1); w = np.prod([f[:, k] if d[k] else 1-f[:, k] for k in range(3)], 0)
        v = a[i[:, 2]+d[2], i[:, 1]+d[1], i[:, 0]+d[0]]; r = r+v*(w if v.ndim == 1 else w[:, None])
    return r

def apply(M, p): return p @ M[:3, :3].T+M[:3, 3]
def sample(g, p, data=None): return trilinear(g.data if data is None else data, apply(np.linalg.inv(g.index_to_object), p)-g.origin)


# ---------------------------------------------------------------- mesh checks
def closed(q):
    """Every directed edge is matched by the opposite one (leaf boxes that touch along an edge use it four times)."""
    e = np.concatenate([q[:, [i, (i+1) % 4]] for i in range(4)]).astype('i8'); n = int(q.max())+1
    return np.array_equal(np.sort(e[:, 0]*n+e[:, 1]), np.sort(e[:, 1]*n+e[:, 0]))

def volume(v, q):
    v = v.astype('f8')-v.mean(0); return sum(float(np.einsum('ij,ij->i', v[q[:, a]], np.cross(v[q[:, b]], v[q[:, c]])).sum()) for a, b, c in ((0, 1, 2), (0, 2, 3)))/6

def reference_cells(cells, p):
    """Brute force: cells (n, 3) active voxels -> (volume in cells of the leaf boxes clipped to the dilated bounding box, the dilated cells)."""
    base = cells.min(0)-p; A = np.zeros(np.ptp(cells, axis=0)+2*p+1, bool); c = cells-base
    for off in np.ndindex((2*p+1,)*3): A[tuple((c+np.subtract(off, p)).T)] = True
    D = np.argwhere(A)+base; leaves = np.unique(D//8, axis=0); a, b = D.min(0), D.max(0)+1
    return sum(int(np.prod(np.maximum(np.minimum(l*8+8, b)-np.maximum(l*8, a), 0))) for l in leaves), D

def inside(v, q, M, pts):
    """Crossing test in index space (all faces are axis aligned there). pts (n, 3) index coordinates."""
    V = apply(np.linalg.inv(M), v.astype('f8')); c = V[q]; fx = np.ptp(c[..., 0], 1) < 1e-3; c = c[fx]
    x = c[:, 0, 0]; lo = c.min(1); hi = c.max(1)
    return np.array([bool(((x > p[0]) & (lo[:, 1] <= p[1]) & (p[1] < hi[:, 1]) & (lo[:, 2] <= p[2]) & (p[2] < hi[:, 2])).sum() & 1) for p in pts])

def check_hull(tag, data, p, names=None):
    v, q = VG.hull(data, p, names); G = VG.used(data, names)
    cells = np.unique(np.concatenate([np.argwhere(g.active)[:, ::-1]+g.origin for g in G if g.data.size]), axis=0); M = G[0].index_to_object
    n, D = reference_cells(cells, p); vol = volume(v, q); want = n*abs(np.linalg.det(M[:3, :3]))
    pts = D[RNG.integers(0, len(D), 300)]+RNG.uniform(.02, .98, (300, 3))          # anywhere in a dilated voxel
    ok = closed(q) and v.dtype == np.float32 and q.dtype == np.int32 and abs(vol/want-1) < 1e-4 and inside(v, q, M, pts).all()
    check(f'{tag}: hull pad {p}', ok, f'{len(v)} verts {len(q)} quads, closed {closed(q)}, volume {vol:.4f} / leaf boxes {want:.4f}')


# ---------------------------------------------------------------- Cycles
def stage(res=128, samples=8):
    s = bpy.context.scene; s.render.engine = 'CYCLES'; c = s.cycles; c.device = 'CPU'; c.samples = samples; c.use_adaptive_sampling = False; c.use_denoising = False; c.filter_width = .01
    c.volume_biased = True; c.volume_step_rate = .25; c.volume_max_steps = 4096
    s.render.resolution_x = s.render.resolution_y = res; s.render.resolution_percentage = 100; s.render.film_transparent = True
    s.render.image_settings.file_format = 'OPEN_EXR'; s.render.image_settings.color_depth = '32'
    w = bpy.data.worlds.new('w'); s.world = w
    cam = bpy.data.cameras.new('c'); cam.type = 'ORTHO'; cam.clip_end = 1000; s.camera = link(bpy.data.objects.new('c', cam)); return s

def render(centre, size):
    """Looks down -Z; row 0 = bottom. -> (rgb image, world x, y of the pixel centres)"""
    s = bpy.context.scene; s.camera.data.ortho_scale = size; s.camera.matrix_world = Matrix.Translation((centre[0], centre[1], centre[2]+100))
    s.render.filepath = os.path.join(OUT, '_r.exr'); bpy.ops.render.render(write_still=True)
    im = bpy.data.images.load(s.render.filepath); n = im.size[0]; a = np.empty(n*n*4, 'f4'); im.pixels.foreach_get(a); bpy.data.images.remove(im)
    t = ((np.arange(n)+.5)/n-.5)*size; X, Y = np.meshgrid(centre[0]+t, centre[1]+t); return a.reshape(n, n, 4)[..., :3].astype('f8'), np.stack([X, Y], -1)

def material(attr, out='Fac', post=None, const=None):
    """Volume emission: strength = attribute (post: MAXIMUM of a component with 0), colour = attribute, or a constant thickness (max(attr, const))."""
    m = bpy.data.materials.new('m'); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); o = t.nodes.new('ShaderNodeOutputMaterial'); e = t.nodes.new('ShaderNodeEmission'); t.links.new(e.outputs[0], o.inputs['Volume'])
    if attr is None: e.inputs['Strength'].default_value = const; return m
    a = t.nodes.new('ShaderNodeAttribute'); a.attribute_name = attr
    def maximum(src, k): q = t.nodes.new('ShaderNodeMath'); q.operation = 'MAXIMUM'; q.inputs[1].default_value = k; t.links.new(src, q.inputs[0]); t.links.new(q.outputs[0], e.inputs['Strength'])
    if const is not None: maximum(a.outputs['Fac'], const)
    elif out == 'Color': t.links.new(a.outputs['Color'], e.inputs['Color'])
    elif post == 'z': x = t.nodes.new('ShaderNodeSeparateXYZ'); t.links.new(a.outputs['Vector'], x.inputs[0]); maximum(x.outputs['Z'], 0)
    else: t.links.new(a.outputs['Fac'], e.inputs['Strength'])
    return m

def assign(ob, m): ob.data.materials.clear(); ob.data.materials.append(m)

def integral(g, ob_world, xy, z0, z1, data=None, shift=0.0):
    """Line integral along world z of the grid (object matrix ob_world: translation and scale, or identity)."""
    data = g.data if data is None else data; W = np.linalg.inv(ob_world); A = np.linalg.inv(g.index_to_object)
    step = .25*min(np.linalg.norm(g.index_to_object[:3, :3], axis=0))*min(np.linalg.norm(ob_world[:3, :3], axis=0)); zs = np.arange(z0, z1, step)+step/2; P = xy.reshape(-1, 2); acc = 0
    for z in zs:
        q = np.column_stack([P, np.full(len(P), z)]); acc = acc+trilinear(data, apply(A, apply(W, q))-g.origin-shift)
    return (acc*step).reshape(xy.shape[:2]+data.shape[3:])

def compare(a, b, voxel_px):
    """Relative L1 difference and the distance of the two centroids in voxels."""
    yy, xx = np.mgrid[0:a.shape[0], 0:a.shape[1]]; c = lambda m: np.array([(m*xx).sum(), (m*yy).sum()])/m.sum()
    return float(np.abs(a-b).sum()/np.abs(b).sum()), float(np.linalg.norm(c(a)-c(b))/voxel_px)

def hull_mesh_image(v, q, matrix, centre, size, hide, strength=1.0):
    me = bpy.data.meshes.new('h'); me.from_pydata(v.tolist(), [], q.tolist()); ob = link(bpy.data.objects.new('h', me)); ob.matrix_world = matrix; me.materials.append(material(None, const=strength))
    hide.hide_render = True; a = render(centre, size)[0][..., 0]; hide.hide_render = False; bpy.data.objects.remove(ob); return a

def silhouettes(a, b):
    """Two thickness images: the mean absolute difference relative to the mean thickness, and the share of pixels that are covered in only one of them."""
    return float(np.abs(a-b).sum()/b.sum()), float(((a > 1e-4) != (b > 1e-4)).mean())


# ---------------------------------------------------------------- 1. a VDB file
def ball_vdb(path, M):
    c, r = np.array((5, -3, 20)), 13; lo = c-16; idx = np.stack(np.meshgrid(*[np.arange(33)]*3, indexing='ij'), -1)+lo; dist = np.linalg.norm(idx-c, axis=-1); p = apply(M, idx.astype('f8'))
    f = lambda p: 3+p@np.array((.2, .1, -.15)); fc = lambda p: np.stack([3+p@np.array(k) for k in ((.2, 0, 0), (0, .3, 0), (0, 0, .25))], -1)
    d = openvdb.FloatGrid(); d.name = 'density'; d.copyFromArray(np.where(dist <= r, f(p), 0).astype('f4'), ijk=tuple(int(x) for x in lo))
    second = openvdb.FloatGrid(); second.name = 'second'; second.copyFromArray(np.full((3, 4, 5), .7, 'f4'), ijk=(30, 4, 17))
    col = openvdb.Vec3SGrid(); col.name = 'color'; col.copyFromArray(np.where((dist <= r)[..., None], fc(p), 0).astype('f4'), ijk=tuple(int(x) for x in lo))
    for g in (d, second, col): g.transform = openvdb.createLinearTransform(M.T.tolist())
    openvdb.write(path, grids=[d, second, col]); return c, r, idx[dist <= r], f, fc

def rot(axis, a):
    return np.array(Matrix.Rotation(a, 4, axis))

def test_vdb():
    clear(); M = np.eye(4); M[:3, 3] = (1.5, -.7, .4); M = M @ rot('Z', .6) @ rot('X', -.35) @ np.diag((.11, .09, .13, 1))
    path = os.path.join(OUT, 'ball.vdb'); c, r, ball, f, fc = ball_vdb(path, M); ob = volume_object(path); t = time.time(); D = read(ob); t = time.time()-t
    g = D.grids; check('vdb: grids', set(g) == {'density', 'second', 'color'} and g['color'].channels == 3 and g['density'].channels == 1 and not D.has_velocity, f'{sorted(g)} {t:.3f} s')
    d = g['density']; check('vdb: origin and dims', d.origin == tuple(ball.min(0)) and d.dims == tuple(np.ptp(ball, axis=0)+1) and d.data.shape == d.dims[::-1] and g['second'].origin == (30, 4, 17) and g['second'].dims == (3, 4, 5) and g['color'].data.shape == d.dims[::-1]+(3,), f'{d.origin} {d.dims}')
    check('vdb: index_to_object', np.abs(d.index_to_object-M).max() < 1e-6, f'max diff {np.abs(d.index_to_object-M).max():.1e}')
    u = RNG.normal(size=(500, 3)); pi = c+u/np.linalg.norm(u, axis=1)[:, None]*RNG.uniform(0, r-1.8, (500, 1)); p = apply(M, pi)
    e1 = np.abs(sample(d, p)-f(p)).max(); e3 = np.abs(sample(g['color'], p)-fc(p)).max(); out = sample(d, apply(M, c+np.array([(r+3, 0, 0), (0, -r-3, 0)])))
    check('vdb: values at object space points', e1 < 1e-5 and e3 < 1e-5 and np.abs(out).max() == 0, f'max error {e1:.1e} colour {e3:.1e}')
    check('vdb: vmin / vmax', abs(d.vmax-d.data.max()) == 0 and d.vmin == 0.0, f'{d.vmin} {d.vmax:.4f}')
    for p_ in (0, 1, 2, 9): check_hull('vdb', D, p_)
    check_hull('vdb, one grid', D, 1, ['second'])
    Mm = M @ np.diag((-1, 1, 1, 1)); ball_vdb(os.path.join(OUT, 'mirror.vdb'), Mm); o2 = volume_object(os.path.join(OUT, 'mirror.vdb'), 'm'); v, q = VG.hull(read(o2), 1); check('vdb: mirrored transform, faces still outward', closed(q) and volume(v, q) > 0, f'signed volume {volume(v, q):.3f}')
    cg = openvdb.FloatGrid(); cg.name = 'density'; cg.copyFromArray(np.linspace(.01, .99, 50, dtype='f4').reshape(50, 1, 1)); openvdb.write(os.path.join(OUT, 'clip.vdb'), grids=[cg])
    co = volume_object(os.path.join(OUT, 'clip.vdb'), 'clip'); D1 = read(co); co.data.render.clipping = .5; co.data.update_tag(); D2 = read(co); x = D2.grids['density']
    check('vdb: clipping makes voxels inactive', D2.clipping == .5 and x.dims == (25, 1, 1) and x.origin == (25, 0, 0) and int(x.active.sum()) == 25 and x.vmin > .5 and VG.mark(D2) != VG.mark(D1), f'{D1.grids["density"].dims} at {D1.grids["density"].origin} -> {x.dims} at {x.origin}, clipping {D2.clipping}')
    only = read(ob, names={'density'}); check('vdb: names filter', sorted(only.grids) == ['density'])
    check('vdb: same input, same mark', VG.mark(read(ob)) == VG.mark(D))
    # grids with other transforms
    a = openvdb.FloatGrid(); a.name = 'a'; a.getAccessor().setValueOn((1, 2, 3), 1.0); b = openvdb.FloatGrid(); b.name = 'b'; b.getAccessor().setValueOn((1, 2, 3), 1.0); b.transform = openvdb.createLinearTransform(voxelSize=1.0); b.transform.postTranslate((20, 0, 0))
    openvdb.write(os.path.join(OUT, 'shift.vdb'), grids=[a, b]); v, q = VG.hull(read(volume_object(os.path.join(OUT, 'shift.vdb'), 's')), 1); check('vdb: transforms that differ by whole voxels are merged', closed(q) and v[:, 0].min() == 0 and v[:, 0].max() == 23, f'x {v[:, 0].min()}..{v[:, 0].max()}')
    b.transform.postTranslate((.5, 0, 0)); openvdb.write(os.path.join(OUT, 'half.vdb'), grids=[a, b])
    try: VG.hull(read(volume_object(os.path.join(OUT, 'half.vdb'), 'h')), 1); ok = False; msg = 'no error'
    except VG.UnsupportedVolume as ex: ok = True; msg = str(ex)
    check('vdb: other transforms are refused', ok, msg)
    lv = openvdb.createLevelSetSphere(1.0, voxelSize=.2); lv.name = 'density'; openvdb.write(os.path.join(OUT, 'level.vdb'), grids=[lv])
    try: read(volume_object(os.path.join(OUT, 'level.vdb'), 'l')); ok = False
    except VG.UnsupportedVolume: ok = True
    check('vdb: a level set (non-zero background) is refused', ok)
    mesh = bpy.data.meshes.new('e'); mo = link(bpy.data.objects.new('e', mesh)); check('plain mesh and empty -> None', read(mo) is None and read(link(bpy.data.objects.new('x', None))) is None)


def test_big():
    clear(); path = os.path.join(OUT, 'big.vdb'); a = RNG.uniform(.1, 1, (256, 256, 256)).astype('f4'); g = openvdb.FloatGrid(); g.name = 'density'; g.copyFromArray(a); openvdb.write(path, grids=[g]); ob = volume_object(path)
    t = time.time(); D = read(ob); t1 = time.time()-t; t = time.time(); v, q = VG.hull(D, 1); t2 = time.time()-t; t = time.time(); VG.mark(D); t3 = time.time()-t
    check('256^3: grids_of / hull / mark', D.grids['density'].dims == (256, 256, 256) and closed(q) and t1 < 5 and t2 < 2 and t3 < 2, f'{t1:.2f} s / {t2:.2f} s / {t3:.2f} s, {len(q)} quads'); bpy.data.objects.remove(ob); os.remove(path)


# ---------------------------------------------------------------- 2. sequence
def test_sequence():
    clear()
    for f in (1, 2, 3):
        g = openvdb.FloatGrid(); g.name = 'density'; g.copyFromArray(np.full((2+f, 3, 3), f/4, 'f4'), ijk=(f, 0, 0)); openvdb.write(os.path.join(OUT, f'seq_{f:04d}.vdb'), grids=[g])
    ob = volume_object(os.path.join(OUT, 'seq_0001.vdb')); vo = ob.data; vo.is_sequence = True; vo.frame_duration = 3; vo.frame_start = 1; vo.sequence_mode = 'CLIP'; s = bpy.context.scene; got = []
    for f in (1, 2, 3, 2):
        s.frame_set(f); D = read(ob); d = D.grids['density']; got.append((VG.mark(D), d.origin, d.dims, d.vmax))
    check('sequence: data follows the frame', [x[1:] for x in got[:3]] == [((f, 0, 0), (2+f, 3, 3), f/4) for f in (1, 2, 3)], f'{[x[1:] for x in got[:3]]}')
    check('sequence: marks differ between frames and repeat', len({x[0] for x in got[:3]}) == 3 and got[3][0] == got[1][0])
    s.frame_set(5); D = read(ob); v, q = VG.hull(D, 1); check('sequence: a frame outside the range is empty', not D.grids and len(v) == 0 and q.shape == (0, 4)); s.frame_set(1)


# ---------------------------------------------------------------- 3. geometry nodes
def volume_cube_tree():
    ng = bpy.data.node_groups.new('g', 'GeometryNodeTree'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N = ng.nodes.new; L = ng.links.new
    o = N('NodeGroupOutput'); vc = N('GeometryNodeVolumeCube'); pos = N('GeometryNodeInputPosition'); sep = N('ShaderNodeSeparateXYZ'); add = N('ShaderNodeMath'); add.operation = 'MULTIPLY_ADD'
    L(pos.outputs[0], sep.inputs[0]); L(sep.outputs['X'], add.inputs[0]); add.inputs[1].default_value = .25; add.inputs[2].default_value = 2.0; L(add.outputs[0], vc.inputs['Density']); L(vc.outputs[0], o.inputs[0])
    vc.inputs['Min'].default_value = (-1, -1, -1); vc.inputs['Max'].default_value = (1, 1, 1)
    for n in ('Resolution X', 'Resolution Y', 'Resolution Z'): vc.inputs[n].default_value = 17
    return ng

def test_nodes():
    clear(); ng = volume_cube_tree()
    for kind in ('mesh', 'volume object'):
        ob = link(bpy.data.objects.new(kind, bpy.data.meshes.new('m') if kind == 'mesh' else bpy.data.volumes.new('e'))); ob.modifiers.new('n', 'NODES').node_group = ng; D = read(ob); d = D.grids['density']
        p = RNG.uniform(-.99, .99, (300, 3)); e = np.abs(sample(d, p)-(2+.25*p[:, 0])).max()
        check(f'geometry nodes on a {kind}: values', e < 1e-5 and d.dims == (17, 17, 17), f'dims {d.dims} max error {e:.1e}'); check_hull(f'geometry nodes on a {kind}', D, 1)
        if kind == 'mesh':
            d_ = dg(); inst = [VG.grids_of(i.object, d_) for i in d_.object_instances if i.object.type == 'VOLUME']
            check('geometry nodes: the VOLUME instance of the depsgraph gives the same', len(inst) == 1 and VG.mark(inst[0]) == VG.mark(D))
        bpy.data.objects.remove(ob)


# ---------------------------------------------------------------- 4. smoke
EMITTER = (1.35, 1.85, 2.3)

def smoke_scene(tag, noise=False, adaptive=False, flow='BOTH', frames=8):
    clear(); s = bpy.context.scene; cache = os.path.join(OUT, 'cache_'+tag); shutil.rmtree(cache, ignore_errors=True)
    def cube(name, size, loc):
        bpy.ops.mesh.primitive_cube_add(size=size, location=loc); o = bpy.context.object; o.name = name; return o
    dom = cube('dom', 2, (1, 2, 3)); dom.scale = (1, 1, 1.5); em = cube('em', .4, EMITTER); em.hide_render = True
    fm = em.modifiers.new('f', 'FLUID'); fm.fluid_type = 'FLOW'; fl = fm.flow_settings; fl.flow_type = flow; fl.flow_behavior = 'INFLOW'; fl.smoke_color = (1, .5, .25)
    d = dom.modifiers.new('f', 'FLUID'); d.fluid_type = 'DOMAIN'; d = d.domain_settings; d.domain_type = 'GAS'; d.resolution_max = 32; d.cache_directory = cache; d.cache_type = 'ALL'; d.cache_frame_start = 1; d.cache_frame_end = frames; s.frame_start = 1; s.frame_end = frames
    d.use_noise = noise; d.noise_scale = 2; d.use_adaptive_domain = adaptive
    bpy.ops.object.select_all(action='DESELECT'); dom.select_set(True); bpy.context.view_layer.objects.active = dom; bpy.ops.fluid.bake_all(); bpy.context.view_layer.update(); return dom

def centre_of(g, ob_world):
    w = g.data.astype('f8'); zyx = [(w.sum(tuple(a for a in range(3) if a != k))*np.arange(w.shape[k])).sum()/w.sum() for k in range(3)]
    return apply(ob_world @ g.index_to_object, np.array(zyx[::-1])+g.origin)

def test_smoke(tag, **k):
    dom = smoke_scene(tag, **k); s = bpy.context.scene; W = np.array(dom.matrix_world); got = {}; marks = []
    for f in (2, 8):
        s.frame_set(f); d_ = dg(); e = dom.evaluated_get(d_); t = time.time(); D = VG.grids_of(e, d_); t = time.time()-t; marks.append(VG.mark(D)); got[f] = D
    D = got[8]; g = D.grids; fire = k.get('flow', 'BOTH') != 'SMOKE'; amp = 2 if k.get('noise') else 1
    check(f'{tag}: grids', set(g) == {'density', 'flame', 'color', 'velocity', 'heat', 'temperature'} and g['color'].channels == g['velocity'].channels == 3 and g['color'].premultiplied and D.has_velocity and (g['temperature'].vmax > 0) == fire == (g['flame'].vmax > 0), f'{t:.3f} s, density {g["density"].dims} max {g["density"].vmax:.3f}, temperature max {g["temperature"].vmax:.3f}')
    check(f'{tag}: frames differ', marks[0] != marks[1] and VG.mark(VG.grids_of(dom.evaluated_get(dg()), dg())) == marks[1])
    e = dom.evaluated_get(dg()); ds = e.modifiers['f'].domain_settings; res = np.array(ds.domain_resolution); co = np.array([v.co for v in e.data.vertices]); M = g['density'].index_to_object
    err = max(np.abs(apply(M, np.zeros(3)-.5)-co.min(0)).max(), np.abs(apply(M, res*amp-.5)-co.max(0)).max()); cell = np.array(ds.cell_size)
    check(f'{tag}: index_to_object maps the grid box to the domain box', err < 1e-5 and np.abs(np.diag(M)[:3]-cell/amp).max() < 1e-6 and np.abs(np.diag(g['velocity'].index_to_object)[:3]-cell).max() < 1e-6, f'resolution {tuple(res*amp)}, max error {err:.1e}')
    if not k.get('adaptive'): check(f'{tag}: that box is the whole domain', np.abs(co.min(0)+1).max() < 1e-6 and np.abs(co.max(0)-1).max() < 1e-6)
    c = centre_of(got[2].grids['density'], W); cw = cell*np.abs(np.diag(W)[:3]); off = (c-np.array(EMITTER))/cw
    check(f'{tag}: smoke starts at the emitter', abs(off[0]) < .5 and abs(off[1]) < .5 and -.5 < off[2] < 2, f'frame 2 centre {np.round(c, 3).tolist()}, emitter {EMITTER}, offset in voxels {np.round(off, 2).tolist()}')
    c8 = centre_of(g['density'], W); check(f'{tag}: and rises', c8[2] > c[2], f'frame 8 z {c8[2]:.3f}')
    for p in (1, 2): check_hull(tag, D, p, ['density', 'flame', 'color', 'temperature'])
    v, q = VG.hull(D, 1); check(f'{tag}: default hull (all but velocity) is closed', len(q) > 0 and closed(q) and volume(v, q) > 0)
    return dom, D


def cycles_smoke(tag, dom, D, names):
    stage(); W = np.array(dom.matrix_world); g = D.grids; centre = (1, 2, 3); size = 2.2; z0, z1 = 1.4, 4.6; vox = float(min(np.diag(g['density'].index_to_object)[:3]))*128/size
    for name in names:
        x = g[name]; data = x.data; kw = {}
        if name == 'velocity': data = np.maximum(x.data[..., 2], 0); kw = dict(post='z')
        if name == 'color':
            a = g['density']; full = np.zeros_like(a.data)
            # both arrays in the index box of the density
            o = np.subtract(x.origin, a.origin)[::-1]; C = np.zeros(a.data.shape+(3,), 'f4'); C[tuple(slice(i, i+n) for i, n in zip(o, x.data.shape[:3]))] = x.data
            data = np.where(a.data[..., None] > 1e-6, C/np.maximum(a.data[..., None], 1e-6), C); x = a; kw = dict(out='Color')
        assign(dom, material(name, **kw)); img, xy = render(centre, size); img = img if name == 'color' else img[..., 0]
        want = integral(x, W, xy, z0, z1, data=data); rel, dist = compare(img if name != 'color' else img.sum(-1), want if name != 'color' else want.sum(-1), vox)
        shifted = integral(x, W, xy, z0, z1, data=data, shift=.5); rel2, dist2 = compare(img if name != 'color' else img.sum(-1), shifted if name != 'color' else shifted.sum(-1), vox)
        check(f'{tag}: Cycles {name} = own grid', rel < .12 and dist < .15 and dist < dist2-.2, f'rel L1 {rel:.3f} centroid {dist:.3f} voxel (half a voxel shifted: {rel2:.3f} / {dist2:.3f})')
        if name == 'color':
            P = integral(g['density'], W, xy, z0, z1, data=np.where(a.data > 1e-6, 1.0, 0).astype('f4')); tot = img.sum((0, 1)); w2 = want.sum((0, 1))
            check(f'{tag}: colour is rgb/density, unpremultiplied', np.abs(tot/w2-1).max() < .05, f'Cycles / own per channel {np.round(tot/w2, 3).tolist()} (without the division they would be {np.round(tot/integral(a, W, xy, z0, z1, data=C).sum((0, 1)), 2).tolist()})')
    assign(dom, material('density', const=10.0)); img = render(centre, size)[0][..., 0]; v, q = VG.hull(D, 1, ['density']); mine = hull_mesh_image(v, q, dom.matrix_world, centre, size, dom, 10.0); diff, cover = silhouettes(img, mine)
    check(f'{tag}: Cycles bounding mesh = hull(1)', diff < .01 and cover < .005, f'thickness difference {diff:.4f}, pixels covered by only one {cover:.4f}')


def cycles_nested():
    """A noise smoke has two resolutions; the mesh depends on which grids the shader reads."""
    dom = smoke_scene('nested', noise=True); s = bpy.context.scene; s.frame_set(8); d_ = dg(); D = VG.grids_of(dom.evaluated_get(d_), d_); stage(samples=1); centre = (1, 2, 3); size = 2.2
    for names in (('density', 'heat'), ('density', 'velocity'), ('flame', 'heat'), ('temperature', 'heat'), ('density', 'temperature', 'velocity'), ('density', 'temperature', 'heat')):
        m = material(names[0], const=10.0); t = m.node_tree; prev = t.nodes['Math']
        for n in names[1:]:
            a = t.nodes.new('ShaderNodeAttribute'); a.attribute_name = n; x = t.nodes.new('ShaderNodeMath'); x.operation = 'MAXIMUM'; t.links.new(prev.outputs[0], x.inputs[0]); t.links.new(a.outputs['Fac'], x.inputs[1]); t.links.new(x.outputs[0], t.nodes['Emission'].inputs['Strength']); prev = x
        assign(dom, m); img = render(centre, size)[0][..., 0]; v, q = VG.hull(D, 1, names); mine = hull_mesh_image(v, q, dom.matrix_world, centre, size, dom, 10.0); diff, cover = silhouettes(img, mine)
        check(f'noise: Cycles bounding mesh of {"+".join(names)}', closed(q) and diff < .005 and cover < .005, f'thickness difference {diff:.4f}, pixels covered by only one {cover:.4f}')
    v, q = VG.hull(D, 1); w, r = VG.hull(D, 1, ['density', 'color', 'flame', 'temperature']); check('noise: default hull is that of the high resolution grids', np.array_equal(v, w) and np.array_equal(q, r))


def test_cycles_vdb():
    clear(); stage(samples=4)
    # sparse voxels over several leaves, holes included
    g = openvdb.FloatGrid(); g.name = 'density'; A = g.getAccessor()
    for q in ((0, 0, 0), (7, 7, 7), (15, 9, 12), (30, 2, 3), (3, 25, 1), (22, 23, 2), (23, 23, 30)): A.setValueOn(q, .5)
    g.fill((-12, 10, 0), (-5, 17, 7), .5, True); openvdb.write(os.path.join(OUT, 'sparse.vdb'), grids=[g]); ob = volume_object(os.path.join(OUT, 'sparse.vdb')); D = read(ob)
    for interp, pad in (('LINEAR', 1), ('CUBIC', 2)):
        m = material('density', const=1.0); m.cycles.volume_interpolation = interp; assign(ob, m); img = render((9, 9, 10), 48)[0][..., 0]
        v, q = VG.hull(D, pad); mine = hull_mesh_image(v, q, ob.matrix_world, (9, 9, 10), 48, ob); diff, cover = silhouettes(img, mine)
        check(f'Cycles bounding mesh of sparse voxels, {interp.lower()} = hull({pad})', diff < .01 and cover < .005, f'thickness difference {diff:.4f}, pixels covered by only one {cover:.4f}')
    bpy.data.objects.remove(ob); clear(); stage()
    # values: where Cycles puts voxel (i, j, k)
    z = np.indices((9, 8, 7)).astype('f4'); a = (.2+np.sin(z[0]*.9)*np.sin(z[1]*.7)*.15+.05*z[2]).astype('f4'); g = openvdb.FloatGrid(); g.name = 'density'; g.copyFromArray(a, ijk=(-2, 1, 3))
    g.transform = openvdb.createLinearTransform(voxelSize=.25); openvdb.write(os.path.join(OUT, 'values.vdb'), grids=[g]); ob = volume_object(os.path.join(OUT, 'values.vdb')); D = read(ob); x = D.grids['density']
    assign(ob, material('density')); img, xy = render((.5, 1.1, 1.4), 4); img = img[..., 0]; vox = .25*128/4
    want = integral(x, np.eye(4), xy, -.5, 3.5); rel, dist = compare(img, want, vox); rel2, dist2 = compare(img, integral(x, np.eye(4), xy, -.5, 3.5, shift=.5), vox)
    check('Cycles VDB values: voxel centres at integer index coordinates', rel < .08 and dist < .1 and dist < dist2-.3, f'rel L1 {rel:.3f} centroid {dist:.3f} voxel (half a voxel shifted: {rel2:.3f} / {dist2:.3f})')


def test_cycles_box():
    """Default (unbiased) volumes: the bounding mesh is a box, and velocities make it larger while the shutter is open."""
    v = RNG.normal(size=(20, 18, 30, 3))*(2., .5, 1.)+(3., 0, -1.); hot = np.zeros((20, 18, 30)); hot[3:9, 5:17, 2:20] = .5
    for i, (unit, scale, shutter, want) in enumerate((('SECOND', 1., 0., 0), ('SECOND', 1., .5, 1), ('SECOND', 6., .5, 1), ('SECOND', 6., 1., 1), ('FRAME', .4, .5, 1), ('SECOND', 400., 1., 1))):
        clear(); s = stage(samples=256); s.cycles.volume_biased = False; s.render.fps = 24; s.render.use_motion_blur = shutter > 0; s.render.motion_blur_shutter = shutter or .5
        d = openvdb.FloatGrid(); d.name = 'density'; d.copyFromArray(hot.astype('f4')); g = openvdb.Vec3SGrid(); g.name = 'velocity'; g.copyFromArray(v.astype('f4')); path = os.path.join(OUT, f'box{i}.vdb')
        for x in (d, g): x.transform = openvdb.createLinearTransform([[.1, 0, 0, 0], [0, .15, 0, 0], [0, 0, .12, 0], [0, 0, 0, 1]])
        openvdb.write(path, grids=[d, g]); ob = volume_object(path); ob.data.velocity_grid = 'velocity'; ob.data.velocity_unit = unit; ob.data.velocity_scale = scale; assign(ob, material('density', const=1.0))
        e = dg(); D = VG.grids_of(ob.evaluated_get(e), e, blur=dict(on=True, seconds=shutter/24) if shutter else None); c, blocks = VG.package(D, 1, ['density']); lo, hi = c.min(0), c.max(0)
        V = np.array([[(lo, hi)[k >> a & 1][a] for a in range(3)] for k in range(8)]); Q = np.array([(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)])
        mid = (1, 1.4, 1); img = render(mid, 9)[0][..., 0]; s.cycles.samples = 4; mine = hull_mesh_image(V, Q, ob.matrix_world, mid, 9, ob)
        cover = silhouettes(img, mine)[1]; thick = float(img.sum()/mine.sum()-1)          # one voxel more or less along the view would be 1.7 % or more
        check(f'Cycles box, velocity per {unit.lower()} times {scale}, shutter {shutter}', abs(thick) < .005 and cover < .005 and any(b['name'] == '*velocity' for b in blocks) == bool(want), f'size {np.round(hi-lo, 2).tolist()}, mean thickness {100*thick:+.2f} %, covered by only one {cover:.4f}')


def main():
    test_vdb(); test_big(); test_sequence(); test_nodes()
    dom, D = test_smoke('fire'); cycles_smoke('fire', dom, D, ['density', 'flame', 'temperature', 'heat', 'color', 'velocity'])
    dom, D = test_smoke('smoke_only', flow='SMOKE')
    dom, D = test_smoke('noise', noise=True); cycles_smoke('noise', dom, D, ['density', 'temperature', 'velocity'])
    dom, D = test_smoke('adaptive', adaptive=True); cycles_smoke('adaptive', dom, D, ['density'])
    cycles_nested(); test_cycles_vdb(); test_cycles_box()

try: main()
except Exception: traceback.print_exc(); FAILS.append('exception')
print('[vg] all ok' if not FAILS else f'[vg] FAILED: {FAILS}', flush=True)
if FAILS: sys.exit(1)
