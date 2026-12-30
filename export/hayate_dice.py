"""Adaptive subdivision (Subdivision Surface modifier with "Adaptive Subdivision"): the mesh is cut into triangles that are about one dicing step large on the screen, as Cycles does it.
Whether an edge is cut depends only on the edge, so the pieces always fit together. Catmull-Clark meshes are first subdivided by Blender (points on the limit surface) and cut further as flat patches."""
import ctypes, math, bpy, numpy as np
import hayate_export as H
P, I64 = ctypes.c_void_p, ctypes.c_int64
MOST = 12_000_000                    # triangles of all such meshes together; beyond, the steps get larger
SMOOTH_FACES = 1_500_000             # faces that Blender may make of one Catmull-Clark mesh

class Cam(ctypes.Structure): _fields_ = [('m', ctypes.c_float*12), ('right', ctypes.c_float*3), ('top', ctypes.c_float*3), ('angle', ctypes.c_float), ('off', ctypes.c_float), ('ortho', ctypes.c_int)]
F32, INT = ctypes.c_float, ctypes.c_int
for n, r, a in (('hy_dice_new', P, [P, P, I64, P, P, P, I64, P, I64, P, INT, F32, F32, INT, I64]), ('hy_dice_size', None, [P, P]), ('hy_dice_get', None, [P, P, P, P]), ('hy_dice_eval', None, [P, P, INT, INT, P]), ('hy_dice_free', None, [P])): f = getattr(H.D, n); f.restype = r; f.argtypes = a

def wanted(ob):
    """The adaptive modifier Cycles would use: only the last one counts."""
    m = ob.modifiers[-1] if len(ob.modifiers) else None; return m if m and m.type == 'SUBSURF' and m.show_render and m.use_adaptive_subdivision else None

def prepare(s, ob, m):
    """Settings of the modifier; switches it off (simple) or to a fixed fine level (Catmull-Clark)."""
    c = s.cycles; px = m.adaptive_space == 'PIXEL'; q = dict(rate=max(.1, m.adaptive_pixel_size*c.dicing_rate) if px else 0., length=0. if px else max(m.adaptive_object_edge_length*c.dicing_rate, 1e-5), levels=c.max_subdivisions)
    if m.subdivision_type == 'SIMPLE': m.show_viewport = False; return q
    n = sum(p.loop_total for p in ob.data.polygons) if ob.type == 'MESH' else 1000; k = 1
    while k < min(6, c.max_subdivisions) and n*4**k <= SMOOTH_FACES: k += 1
    m.show_viewport = True; m.use_adaptive_subdivision = False; m.levels = min(k, max(1, c.max_subdivisions)); q['levels'] = max(0, c.max_subdivisions-m.levels); return q

class Patches:
    """Triangles to start with, and how the values at the corners of the patches come from the mesh."""
    def __init__(o, me):
        n = len(me.polygons); st = np.empty(n, 'i4'); nl = np.empty(n, 'i4'); me.polygons.foreach_get('loop_start', st); me.polygons.foreach_get('loop_total', nl); o.st, o.nl = st, nl; o.cv = np.empty(len(me.loops), 'i4'); me.loops.foreach_get('vertex_index', o.cv); nv = len(me.vertices)
        big = np.flatnonzero(nl > 4); o.small = np.flatnonzero(nl <= 4); q = nl[o.small] == 4; o.quad = q; s = st[o.small]; o.loops = np.stack([s, s+1, s+2, np.where(q, s+3, s)], 1); V = o.cv[o.loops]; k = len(o.small)
        t = [np.stack([V[:, 0], V[:, 1], V[:, 2]], 1), V[q][:, [0, 2, 3]]]; u = [np.where(q[:, None], np.array([[0, 0, 1, 0, 1, 1]]), np.array([[0, 0, 1, 0, 0, 1]])), np.repeat(np.array([[0, 0, 1, 1, 0, 1]]), q.sum(), 0)]; p = [np.arange(k), np.flatnonzero(q)]; o.face = [o.small]; forced = {}; o.big = []; nx = nv
        for f in big:                                                        # one patch for every corner, as in Cycles: corner, middle of the edge, centre, middle of the edge before
            L = np.arange(st[f], st[f]+nl[f]); v = o.cv[L]; mid = []
            for a, b in zip(v, np.roll(v, -1)):
                e = (min(a, b), max(a, b))
                if e not in forced: forced[e] = nx; nx += 1
                mid.append(forced[e])
            c = nx; nx += 1; mid = np.array(mid); o.big.append((L, mid, c)); j = k+np.arange(len(L)); k += len(L); w = np.stack([v, mid, np.full(len(L), c), np.roll(mid, 1)], 1); t += [w[:, [0, 1, 2]], w[:, [0, 2, 3]]]; u += [np.repeat(np.array([[0, 0, 1, 0, 1, 1]]), len(L), 0), np.repeat(np.array([[0, 0, 1, 1, 0, 1]]), len(L), 0)]; p += [j, j]; o.face.append(np.full(len(L), f))
        o.tri = np.ascontiguousarray(np.concatenate(t), 'i4'); o.uv = np.ascontiguousarray(np.concatenate(u), 'f4'); o.patch = np.concatenate(p).astype('i4'); o.face = np.concatenate(o.face); o.nv = nx; o.forced = np.array([(a, b, m) for (a, b), m in forced.items()], 'i4').reshape(-1, 3); o.start = nv
    def corners(o, x):
        """x: values per loop -> values at the 4 corners of every patch."""
        x = np.asarray(x, 'f4').reshape(len(o.cv), -1); r = x[o.loops]; t = ~o.quad; r[t, 3] = r[t, 2]; r[t, 2] = r[t, 1]+r[t, 2]-r[t, 0]; L = [r]
        for l, _, _ in o.big: a = x[l]; m = (a+np.roll(a, -1, 0))*.5; L.append(np.stack([a, m, np.repeat(a.mean(0)[None], len(a), 0), np.roll(m, 1, 0)], 1))
        return np.ascontiguousarray(np.concatenate(L), 'f4')
    def points(o, co):
        r = np.zeros((o.nv, 3), 'f4'); r[:o.start] = co
        for l, m, c in o.big: a = co[o.cv[l]]; r[m] = (a+np.roll(a, -1, 0))*.5; r[c] = a.mean(0)
        return r

def cameras(ex, tfm):
    """What every camera of the animation sees of the object, at each of its places."""
    s = ex.s; c = s.cycles; r = s.render; cam = c.dicing_camera or s.camera; k = r.resolution_percentage/100; w, h = int(r.resolution_x*k), int(r.resolution_y*k); K = np.array(cam.evaluated_get(ex.dg).calc_matrix_camera(ex.dg, x=w, y=h, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)); per = cam.data.type != 'ORTHO'; zoom = ex.a.height/h if ex.a.height else 1
    if cam == s.camera: f = sorted(set(ex.all_frames)); f = f if len(f) <= 48 else [f[int(i)] for i in np.linspace(0, len(f)-1, 48)]; C = [ex.cam_matrix(x, 0.) for x in f]
    else: C = [ex.clean(cam.matrix_world)]
    L = []; ax, ay = 1/K[0, 0], 1/K[1, 1]
    for m in C:
        v = np.linalg.inv(m); v[2] *= -1
        for t in tfm: L.append((v@np.vstack([t.reshape(3, 4), [0, 0, 0, 1]]))[:3])
    if len(L) > 256: L.sort(key=lambda x: float(np.linalg.norm(x[:, 3]))); H.log('adaptive subdivision: only the 256 nearest places of an object count'); L = L[:256]
    A = (Cam*len(L))(); d = cam.data; kind, lens = H.lens_of(d, w*r.pixel_aspect_x, h*r.pixel_aspect_y)
    if kind > 1: a, b, e = (H.lens_direction(kind, lens, .5+d.shift_x+i/w, .5+d.shift_y-j/h) for i, j in ((0, 0), (1, 0), (0, 1))); pix = (np.linalg.norm(b-a)+np.linalg.norm(e-a))/2      # as Cycles: everywhere the size of the pixel in the middle
    for a, x in zip(A, L):
        sc = abs(np.linalg.det(x[:, :3]))**(1/3); a.m[:] = x.ravel(); a.angle = min(2*ax/w, 2*ay/h)/zoom/max(sc, 1e-12); a.off = max(c.offscreen_dicing_scale-1, 0); a.ortho = not per
        if kind > 1: a.angle = pix/zoom/max(sc, 1e-12); a.off = d.clip_start; a.ortho = 2; continue
        nx, ny = math.hypot(1, ax), math.hypot(1, ay); a.right[:] = (1/nx, 0, -ax/nx) if per else (1, ax, 0); a.top[:] = (1/ny, 0, -ay/ny) if per else (1, ay, 0)
    return A

class Diced:
    """A finely cut copy of a mesh of the scene."""
    def __init__(o, ex, name, me, q, tfm):
        o.q = q; o.p = Patches(me); o.rest = o.others(me); co = H.view(H.ptr(me.vertices), 'f4', len(me.vertices)*3).reshape(-1, 3); X = o.p.corners(co[o.p.cv]); V = o.p.points(co); C = cameras(ex, tfm); o.co = H.D.hy_hash(H.ptr(me.vertices), co.nbytes); more = 1.; left = max(MOST-ex.diced_tris, MOST//20)
        while True:
            o.h = H.D.hy_dice_new(H.cp(X), H.cp(V), len(V), H.cp(o.p.tri), H.cp(o.p.uv), H.cp(o.p.patch), len(o.p.patch), H.cp(o.p.forced), len(o.p.forced), ctypes.byref(C), len(C), q['rate']*more, q['length']*more, q['levels'], left)
            if o.h: break
            more *= 1.25
            if more > 1e4: raise H.Unsupported(f'{name}: adaptive subdivision makes too many triangles')
        n = (ctypes.c_int64*2)(); H.D.hy_dice_size(o.h, n); nv, nt = n[0], n[1]; ex.diced_tris += nt; pos = np.empty((nv, 3), 'f4'); tri = np.empty(nt*3, 'i4'); pat = np.empty(nt, 'i4'); H.D.hy_dice_get(o.h, H.cp(pos), H.cp(tri), H.cp(pat)); H.log(f'{name}: adaptive subdivision, {len(me.polygons)} faces -> {nt} triangles'+(f' (steps {more:.1f} times as large as asked for, to stay below {MOST//1000000} million)' if more > 1 else ''))
        new = o.me = bpy.data.meshes.new(name); new.vertices.add(nv); new.loops.add(nt*3); new.polygons.add(nt); H.view(H.ptr(new.vertices), 'f4', nv*3)[:] = pos.ravel(); new.loops.foreach_set('vertex_index', tri); new.polygons.foreach_set('loop_start', np.arange(0, nt*3, 3, dtype='i4')); face = o.p.face[pat]
        for x in me.materials: new.materials.append(x)
        o.copy(me, new, face); o.normals(me); new.update(calc_edges='island' in ex.need_edges); new.name = name
    def normals(o, me):
        m = me.normals_domain
        if m == 'FACE': return
        n = H.view(H.ptr(me.vertex_normals if m == 'POINT' else me.corner_normals), 'f4', len(me.vertices if m == 'POINT' else me.loops)*3).reshape(-1, 3); r = o.eval(n[o.p.cv] if m == 'POINT' else n, m == 'POINT').reshape(-1, 3); H.NORMALS[o.me.as_pointer()] = (m, (r/np.maximum(np.linalg.norm(r, axis=1), 1e-20)[:, None]).astype('f4').ravel())
    def others(o, me): return [(a.name, a.domain, a.data_type, H.D.hy_hash(H.ptr(a.data), len(a.data)*H.WIDTH[a.data_type])) for a in me.attributes if len(a.data) and a.data_type in H.WIDTH and a.name != 'position' and a.domain != 'EDGE']+[(len(me.vertices), len(me.loops), len(me.polygons))]
    def eval(o, x, per_vertex): X = o.p.corners(x); n = X.shape[2]; k = len(o.me.vertices) if per_vertex else len(o.me.loops); r = np.empty(k*n, 'f4'); H.D.hy_dice_eval(o.h, H.cp(X), n, per_vertex, H.cp(r)); return r
    def copy(o, me, new, face):
        for a in me.attributes:
            n = a.name; k = len(a.data)
            if n in ('position',) or n.startswith('.') or a.domain == 'EDGE' or a.data_type not in H.ATTR and n not in ('sharp_face', 'material_index'): continue
            if a.domain == 'FACE':
                p = 'color' if 'COLOR' in a.data_type else 'vector' if 'VECTOR' in a.data_type else 'value'; c = len(a.data[0].color) if p == 'color' else len(a.data[0].vector) if p == 'vector' else 1; v = np.empty(k*c, bool if a.data_type == 'BOOLEAN' else 'i4' if a.data_type in ('INT', 'INT8') else 'f4'); a.data.foreach_get(p, v)
                b = new.attributes.new(n, a.data_type, 'FACE'); b.data.foreach_set(p, v.reshape(k, c)[face].ravel()); continue
            f, c, _ = H.ATTR[a.data_type]; v = np.empty(k*c, 'f4'); a.data.foreach_get(f, v); v = v.reshape(k, c); vert = a.domain == 'POINT'; r = o.eval(v[o.p.cv] if vert else v, vert)
            if a.data_type == 'FLOAT2' and not vert: b = new.uv_layers.new(name=n, do_init=False).uv; b.foreach_set('vector', r); continue
            b = new.attributes.new(n, {1: 'FLOAT', 2: 'FLOAT2', 3: 'FLOAT_VECTOR', 4: 'FLOAT_COLOR'}[c], a.domain); b.data.foreach_set({1: 'value', 2: 'vector', 3: 'vector', 4: 'color'}[c], r)
        for u in me.uv_layers:
            if u.active_render and u.name in new.uv_layers: new.uv_layers[u.name].active_render = True
        i = me.color_attributes.render_color_index
        if 0 <= i < len(me.color_attributes): new.color_attributes.render_color_index = next((j for j, x in enumerate(new.color_attributes) if x.name == me.color_attributes[i].name), 0)
    def follow(o, me):
        """The mesh of the current frame: same cuts, new positions."""
        if o.others(me) != o.rest: raise H.Unsupported(f'mesh {o.me.name}: adaptive subdivision of a mesh whose faces or attributes change')
        h = H.D.hy_hash(H.ptr(me.vertices), len(me.vertices)*12)
        if h != o.co: o.co = h; co = H.view(H.ptr(me.vertices), 'f4', len(me.vertices)*3).reshape(-1, 3); H.view(H.ptr(o.me.vertices), 'f4', len(o.me.vertices)*3)[:] = o.eval(co[o.p.cv], True); o.me.update(); o.normals(me)
        return o.me
