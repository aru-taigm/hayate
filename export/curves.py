# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Hair for the package: particle hair, Curves objects, point clouds. The same keys, radii and attributes that Cycles gets (blender/curves.cpp, blender/pointcloud.cpp).
A geometry is a list of keys (x, y, z, radius) and of segments (first key, curve, 1: first segment of its curve | 2: last one); a point is a segment of its own."""
import bpy, numpy as np

class UnsupportedHair(RuntimeError): pass
SHAPE = {'RIBBONS': 'ribbon', 'THICK': 'thick', 'THICK_LINEAR': 'linear'}
FORMAT = {1: 'f32', 2: 'f32x2', 3: 'f32x3', 4: 'f32x4'}
KINDS = {'FLOAT': ('value', 1, 'f4'), 'INT': ('value', 1, 'i4'), 'INT8': ('value', 1, 'i1'), 'BOOLEAN': ('value', 1, '?'), 'FLOAT2': ('vector', 2, 'f4'), 'FLOAT_VECTOR': ('vector', 3, 'f4'), 'FLOAT_COLOR': ('color', 4, 'f4'), 'BYTE_COLOR': ('color', 4, 'f4'), 'QUATERNION': ('value', 4, 'f4'), 'FLOAT4': ('value', 4, 'f4')}

def hash_float(k):
    """hash_uint2_to_float(k, 0) of Cycles."""
    M = 0xffffffff; k = np.asarray(k, 'u8'); s = (0xdeadbeef+(2 << 2)+13) & M; a = (s+k) & M; b = np.full(k.shape, s, 'u8'); c = b.copy(); rot = lambda x, n: ((x << np.uint64(n)) | (x >> np.uint64(32-n))) & np.uint64(M)
    def step(x, y, n): return ((x ^ y)+np.uint64(M+1)-rot(y, n)) & np.uint64(M)
    c = step(c, b, 14); a = step(a, c, 11); b = step(b, a, 25); c = step(c, b, 16); a = step(a, c, 4); b = step(b, a, 14); c = step(c, b, 24); return c.astype('f4')*np.float32(1/4294967295.0)

def systems(ob):
    """Particle systems of an evaluated object that a render draws as strands: (modifier, system)."""
    return [(m, m.particle_system) for m in ob.modifiers if m.type == 'PARTICLE_SYSTEM' and m.show_render and m.particle_system and m.particle_system.settings.type == 'HAIR' and m.particle_system.settings.render_type == 'PATH']

class Strands:
    """keys (n, 4), seg (m, 3), mat (m,), streams {name: (array, format, domain)}"""
    kind = None; velocity = None
    def curve_streams(s, first, count, need):
        """What every curve has: place of the keys along it, length, random number."""
        P = s.keys[:, :3]; n = len(P); d = np.zeros(n, 'f4'); d[1:] = np.linalg.norm(P[1:]-P[:-1], axis=1); d[first[count > 0]] = 0; run = np.cumsum(d, dtype='f8'); at = np.repeat(np.arange(len(first)), count); base = run[np.minimum(first, max(n-1, 0))] if n else run; along = run-base[at]
        last = first+count-1; length = np.where(count > 0, along[np.maximum(last, 0)], 0) if n else np.zeros(len(first)); s.length = length
        if 'attr:*curve_intercept' in need: L = length[at]; s.streams['attr:*curve_intercept'] = (np.where(L > 0, along/np.where(L > 0, L, 1), 0).astype('f4'), 'f32', 'POINT')
        if 'attr:*curve_length' in need: s.streams['attr:*curve_length'] = (length[s.seg[:, 1]].astype('f4'), 'f32', 'TRI')
        if 'attr:*curve_random' in need: s.streams['attr:*curve_random'] = (hash_float(np.arange(len(first)))[s.seg[:, 1]], 'f32', 'TRI')
    def segments(s, first, count):
        m = np.maximum(count-1, 0); c = np.repeat(np.arange(len(first)), m); j = np.arange(m.sum())-np.repeat(np.cumsum(m)-m, m); s.seg = np.stack([first[c]+j, c, (j == 0)+2*(j == m[c]-1)], 1).astype('u4')

def read(a, name):
    if a.data_type not in KINDS: raise UnsupportedHair(f'attribute {name} of type {a.data_type}')
    f, c, dt = KINDS[a.data_type]; v = np.empty(len(a.data)*c, dt); a.data.foreach_get(f, v); return v.reshape(-1, c).astype('f4')

def velocity(D, n):
    a = D.attributes.get('velocity')
    if a is None or not n or a.domain != 'POINT' or a.data_type != 'FLOAT_VECTOR': return None
    v = np.empty(n*3, 'f4'); a.data.foreach_get('vector', v); return v.reshape(-1, 3)

def attributes(s, D, need, per_curve, missing):
    """Attributes of a Curves or PointCloud datablock that the materials read."""
    for q in sorted(need):
        if q in s.streams or q.startswith('attr:*') or q in ('island', 'nrm', 'attr:pointiness'): continue      # Cycles has no Pointiness here: 0
        if q == 'attr:generated': continue      # Cycles has none here and takes the position in the object, hy_generated()
        kind, nm = q.split(':', 1)
        if kind == 'tan': missing(q); continue
        if kind == 'uv': nm = nm or 'surface_uv_coordinate'
        a = D.attributes.get(nm) if nm else None
        if a is None: missing(q); continue
        v = read(a, nm); c = v.shape[1]
        if a.domain == 'POINT': s.streams[q] = (v, FORMAT[c], 'POINT')
        elif a.domain == 'CURVE': s.streams[q] = (v[per_curve], FORMAT[c], 'TRI')
        else: raise UnsupportedHair(f'attribute {nm} on {a.domain}')

def from_curves(D, need, shape, missing):
    s = Strands(); s.kind = SHAPE[shape]; s.streams = {}; n = len(D.points); nc = len(D.curves); off = np.zeros(nc+1, 'i4')
    if nc: D.curve_offset_data.foreach_get('value', off)
    first, count = off[:-1].astype('i8'), np.diff(off).astype('i8')
    t = D.attributes.get('curve_type'); t = read(t, 'curve_type')[:, 0].astype(int) if t is not None else np.zeros(nc, int)      # 0: Catmull Rom, 1: poly, 2: Bezier, 3: NURBS
    if (t == 1).any(): s.kind = 'linear'      # the whole object; Cycles takes the points of the other types for keys of a Catmull Rom spline
    P = np.empty(n*3, 'f4'); n and D.position_data.foreach_get('vector', P); r = D.attributes.get('radius'); s.keys = np.empty((n, 4), 'f4'); s.keys[:, :3] = P.reshape(-1, 3); s.keys[:, 3] = read(r, 'radius')[:, 0] if r is not None and r.domain == 'POINT' else .005
    s.segments(first, count); m = D.attributes.get('material_index'); s.mat = read(m, 'material_index')[:, 0].astype('i4')[s.seg[:, 1]] if m is not None and m.domain == 'CURVE' else np.zeros(len(s.seg), 'i4')
    s.curve_streams(first, count, need)
    if 'nrm' in need and n: v = np.empty(n*3, 'f4'); D.normals.foreach_get('vector', v); s.streams['nrm'] = (v.reshape(-1, 3), 'f32x3', 'POINT')
    attributes(s, D, need, s.seg[:, 1], missing); s.velocity = velocity(D, n); return s

def from_points(D, need, missing):
    s = Strands(); s.kind = 'points'; s.streams = {}; n = len(D.points); P = np.empty(n*3, 'f4'); n and D.attributes['position'].data.foreach_get('vector', P); r = D.attributes.get('radius'); s.keys = np.empty((n, 4), 'f4'); s.keys[:, :3] = P.reshape(-1, 3)
    s.keys[:, 3] = read(r, 'radius')[:, 0] if r is not None else .01; i = np.arange(n, dtype='u4'); s.seg = np.stack([i, i, np.full(n, 3, 'u4')], 1); m = D.attributes.get('material_index'); s.mat = read(m, 'material_index')[:, 0].astype('i4') if m is not None else np.zeros(n, 'i4')
    if 'attr:*point_random' in need: s.streams['attr:*point_random'] = (hash_float(i), 'f32', 'TRI')
    attributes(s, D, need, i, missing); s.velocity = velocity(D, n); return s

def from_particles(ob, need, shape, nslots, missing):
    """ObtainCacheParticleData() and ExportCurveSegments(): strands of all hair systems of an object, in its own space."""
    s = Strands(); s.kind = SHAPE[shape]; s.streams = {}; inv = np.array(ob.matrix_world.inverted(), 'f8'); me = ob.data; K = []; C = []; mat = []; uv = {}; lay = {}
    for q in sorted(need):
        if q in ('island', 'attr:generated', 'nrm', 'attr:pointiness') or q.startswith('attr:*'): continue
        kind, nm = q.split(':', 1)
        if kind == 'tan': missing(q); continue
        U = me.uv_layers; k = (next((i for i, l in enumerate(U) if l.active_render), None) if not nm else U.find(nm)) if len(U) else None
        if k is not None and k >= 0: lay[q] = ('uv', k); continue
        V = me.color_attributes; k = (V.render_color_index if not nm else next((i for i, a in enumerate(V) if a.name == nm), -1)) if kind == 'attr' and len(V) else -1
        if k >= 0: lay[q] = ('col', k)
        elif kind == 'attr' and nm in me.attributes and not nm.startswith('.'): raise UnsupportedHair(f'attribute {nm} of the emitter on its hair')
        else: missing(q)
    for q in lay: uv[q] = []
    for md, ps in systems(ob):
        p = ps.settings; parts = len(ps.particles); kids = len(ps.child_particles); lo = parts if p.child_type != 'NONE' and kids else 0; tot = parts+kids-lo; n = (1 << p.render_step)+1+(p.kink_extra_steps if p.kink == 'SPIRAL' else 0)
        if tot <= 0: continue
        h = ps.co_hair; co = np.array([h(ob, particle_no=i, step=j) for i in range(lo, lo+tot) for j in range(n)], 'f8').reshape(tot, n, 3)
        for j in range((1 << p.render_step)+1, n): z = (co[:, j] == 0).all(1) | ~np.isfinite(co[:, j]).all(1); co[z, j] = co[z, j-1]      # steps that a path does not have: Cycles keeps the key before
        co = (co@inv[:3, :3].T+inv[:3, 3]).astype('f4')
        d = np.concatenate([np.zeros((tot, 1), 'f4'), np.cumsum(np.linalg.norm(np.diff(co, axis=1), axis=2), 1)], 1); L = d[:, -1]; ok = L > 0; co, d, L = co[ok], d[ok], L[ok]; t = d/L[:, None]
        r = 1-t; f = p.shape
        if f != 0: r = np.where(r > 0, np.power(np.maximum(r, 1e-30), 1+f if f < 0 else 1/(1-f) if f < 1 else 0), 0 if f < 1 else 1)
        a, b = p.root_radius*p.radius_scale*.5, p.tip_radius*p.radius_scale*.5; r = r*(a-b)+b
        if p.use_close_tip: r[:, -1] = 0
        K.append(np.concatenate([co, r[:, :, None].astype('f4')], 2).reshape(-1, 4)); C.append(np.full(len(co), n)); mat.append(np.full(len(co), min(max(p.material-1, 0), nslots-1)))
        for q, (kind, k) in lay.items():
            P = ps.particles; g = (lambda i: ps.uv_on_emitter(md, particle=P[min(i, parts-1)], particle_no=i, uv_no=k)) if kind == 'uv' else (lambda i: ps.mcol_on_emitter(md, particle=P[min(i, parts-1)], particle_no=i, vcol_no=k))
            uv[q].append(np.array([g(i)[:] for i in np.flatnonzero(ok)+lo], 'f4').reshape(-1, 2 if kind == 'uv' else 3))
    if not K: s.keys = np.zeros((0, 4), 'f4'); s.seg = np.zeros((0, 3), 'u4'); s.mat = np.zeros(0, 'i4'); return s
    s.keys = np.concatenate(K); count = np.concatenate(C).astype('i8'); first = np.cumsum(count)-count; s.segments(first, count); s.mat = np.concatenate(mat)[s.seg[:, 1]].astype('i4'); s.curve_streams(first, count, need)
    for q, v in uv.items(): v = np.concatenate(v)[s.seg[:, 1]]; s.streams[q] = (v, FORMAT[v.shape[1]], 'TRI')
    if 'attr:generated' in need: z = np.array(me.texspace_size, 'f4'); lo = np.array(me.texspace_location, 'f4'); z = np.where(z != 0, .5/np.where(z != 0, z, 1), 0); s.streams['attr:generated'] = ((s.keys[first[s.seg[:, 1]], :3]*z-(lo*z-.5)).astype('f4'), 'f32x3', 'TRI')
    return s
