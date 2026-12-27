# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Voxel grids of an object as Blender Cycles sees them: Volume objects (.vdb files, sequences, geometry nodes) and gas (smoke / fire) fluid domains.
Velocity is raw (velocity_scale is not applied).

  grids_of(ob_eval, depsgraph, names=None) -> VolumeData or None
  hull(data, padding, names=None)          -> (verts float32 (n,3) object space, quads int32 (m,4) facing outward)
  mark(data)                               -> str, changes when anything in data does

Index space (same as OpenVDB and the Cycles kernel): the value data[k, j, i] of a grid sits AT integer index coordinate origin+(i, j, k), i.e. integer coordinates are voxel centres:
  p_object = index_to_object @ (ox+i, oy+j, oz+k, 1),   sample(p_object) = trilinear(data, inverse(index_to_object) @ p_object - origin), zero outside the array.
Cycles builds the bounding mesh with voxel ijk as the cell [ijk, ijk+1] of the same index space, not [ijk-.5, ijk+.5]; hull() does the same. Checked against Cycles 5.2.1 renders
(tests/verify_volume_grids.py). For smoke, Cycles puts the value of simulation cell ijk at the cell's centre; the transform of a smoke grid therefore starts half a
cell inside the domain box, and the box spans index coordinates -0.5 .. resolution-0.5."""
import os, math, hashlib, tempfile
import numpy as np

LEAF = 8                                   # voxels per edge of an OpenVDB leaf node
LIMIT = 1 << 30                            # floats in one dense grid
# name, channels, low resolution even with noise; in the order Cycles adds them (it matters for the mesh of a noise smoke, see topology())
SMOKE = (('density', 1, False), ('color', 4, False), ('flame', 1, False), ('heat', 1, True), ('temperature', 1, False), ('velocity', 3, True))


class UnsupportedVolume(Exception): pass


class Grid:
    """data: float32 (nz, ny, nx) or (nz, ny, nx, 3), the bounding box of the active voxels; dims = (nx, ny, nz), (0, 0, 0) if nothing is active (the attribute still exists and reads 0).
    active: bool (nz, ny, nx), what Cycles builds the mesh from. premultiplied: the smoke colour, rgb*density. Cycles divides by the density (not where it is <= 1e-6)
    after the lookup; its volume shaders look up one voxel, picked at random with the filter weights, so the division is effectively per voxel."""
    alpha = None                           # of premultiplied colours
    def __init__(o, name, data, active, offset, index_to_object, premultiplied=False):
        box = bounds(active)
        if box is None: lo, hi = (0, 0, 0), (0, 0, 0)
        else: lo, hi = box
        cut = tuple(slice(a, b) for a, b in zip(lo, hi))
        o.name = name; o.channels = 1 if data.ndim == 3 else 3; o.data = np.ascontiguousarray(data[cut], 'f4'); o.active = np.ascontiguousarray(active[cut])
        o.origin = tuple(int(offset[a]+lo[2-a]) if box else 0 for a in range(3)); o.dims = tuple(int(x) for x in o.data.shape[2::-1])
        o.index_to_object = np.array(index_to_object, 'f8'); o.premultiplied = premultiplied
        o.vmin, o.vmax = (float(o.data.min()), float(o.data.max())) if o.data.size else (0.0, 0.0)


class VolumeData:
    """grids: name -> Grid. clipping: voxels with |v| <= clipping are inactive. has_velocity: there is a velocity field (motion blur). nested: grids of a noise smoke, whose
    velocity and heat have the low resolution."""
    def __init__(o, grids, clipping, has_velocity, nested=False, speed=None):
        o.speed = speed        # with motion blur: name of the velocity grid and how far a velocity of 1 goes while the shutter is open
        o.grids = grids; o.clipping = float(clipping); o.has_velocity = bool(has_velocity); o.nested = nested


def bounds(mask):
    """((z0, y0, x0), (z1, y1, x1)) half open around the True voxels, or None."""
    lo, hi = [0]*3, [0]*3
    z = mask.any(2); a = (z.any(1), z.any(0), mask.any(0).any(0)) if mask.size else (np.zeros(0, bool),)*3
    for k, v in enumerate(a):
        q = np.flatnonzero(v)
        if not len(q): return None
        lo[k], hi[k] = int(q[0]), int(q[-1])+1
    return tuple(lo), tuple(hi)


def active_of(a, clipping):
    """openvdb::tools::deactivate against 0: a vector is inactive only if every component is within the tolerance."""
    return np.abs(a) > clipping if a.ndim == 3 else (np.abs(a) > clipping).any(3)


# ---------------------------------------------------------------- Volume objects
def openvdb_module():
    try: import openvdb
    except ImportError as e: raise UnsupportedVolume(f'the openvdb python module is not available ({e})')
    return openvdb


def read_vdb_grid(v, g, clipping, label):
    name = g.name; kind = g.valueTypeName
    if not g.transform.isLinear: raise UnsupportedVolume(f'{label}: grid {name} has a non-linear (frustum) transform')
    O = np.array(g.transform.indexToWorld((0, 0, 0))); M = np.eye(4); M[:3, 3] = O
    for c in range(3): M[:3, c] = np.array(g.transform.indexToWorld(tuple(int(i == c) for i in range(3))))-O
    vec = kind.startswith('vec3')
    if not vec and kind not in ('float', 'double', 'half', 'int32', 'int64', 'bool'): return None          # points, strings, masks: no attribute in Cycles
    if np.any(np.abs(np.array(g.background, 'f8')) > 0): raise UnsupportedVolume(f'{label}: grid {name} has a non-zero background (level set or similar)')
    if not g.activeVoxelCount(): dims = (0, 0, 0); lo = (0, 0, 0)
    else: lo, hi = g.evalActiveVoxelBoundingBox(); dims = tuple(b-a+1 for a, b in zip(lo, hi))
    shape = dims+((3,) if vec else ())
    if np.prod(shape, dtype='f8') > LIMIT: raise UnsupportedVolume(f'{label}: grid {name} spans {dims} voxels, too large for a dense array')
    a = np.zeros(shape, {'bool': bool, 'int32': 'i4', 'int64': 'i8'}.get(kind, 'f4') if not vec else 'f4')
    if a.size: g.copyToArray(a, ijk=tuple(lo))
    a = np.ascontiguousarray(a.transpose((2, 1, 0, 3) if vec else (2, 1, 0)), 'f4')                      # openvdb indexes [x, y, z] and writes only C-contiguous arrays
    # Python cannot ask for the value mask at speed: inactive voxels are taken to hold the background (0), so |v| > clipping is the active set.
    return Grid(name, a, active_of(a, clipping), lo, M)


def of_volume(vol, label, names, blur=None):
    v = openvdb_module(); g = vol.grids
    if not g.load(): raise UnsupportedVolume(f'{label}: cannot load the grids ({g.error_message})')
    clip = vol.render.clipping; out = {}
    has_vel = any(x.name in ('velocity', vol.velocity_grid, vol.velocity_x_grid) for x in g); speed = None
    if blur and has_vel:
        speed = next((x.name for x in g if x.name in ('velocity', vol.velocity_grid)), None)
        if speed is None: raise UnsupportedVolume(f'{label}: motion blur with a velocity that is split into three grids')
        if names is not None: names = [*names, speed]
        speed = speed, vol.velocity_scale*(1.0 if vol.velocity_unit == 'FRAME' else blur['seconds'] if blur['on'] else 0.0)          # per frame: Cycles ignores the shutter
    if len(g):
        # RNA gives no voxel values. Saving the evaluated grids covers files, sequences, packed files and grids that only exist in memory (geometry nodes) alike.
        with tempfile.TemporaryDirectory(prefix='hayate_vdb_') as tmp:
            path = os.path.join(tmp, 'grids.vdb')
            if not g.save(path): raise UnsupportedVolume(f'{label}: cannot save the grids to read their voxels ({g.error_message})')
            for x in v.readAll(path)[0]:
                if names is not None and x.name not in names: continue
                q = read_vdb_grid(v, x, clip, label)
                if q is not None: out[q.name] = q
    return VolumeData(out, clip, has_vel, speed=speed)


# ---------------------------------------------------------------- smoke and fire
def smoke_modifier(ob):
    for m in ob.modifiers:
        if m.type == 'FLUID' and m.fluid_type == 'DOMAIN' and m.domain_settings and m.domain_settings.domain_type == 'GAS' and (m.show_render or m.show_viewport): return m
    return None


def of_smoke(ob, mod, names, blur=None):
    """Cycles' BlenderSmokeLoader: the dense RNA grids, mapped onto the texture space of the evaluated mesh (the domain box; the smaller box with an adaptive domain).
    Values are what the simulation holds: temperature is flame_ignition + flame*(flame_max_temp - flame_ignition) where there is flame (the shader multiplies it with its Temperature), 0 elsewhere."""
    if not (mod.show_render and mod.show_viewport): raise UnsupportedVolume(f'{ob.name}: the fluid modifier is on for only one of viewport and render')
    d = mod.domain_settings; me = ob.data; clip = d.clipping; res = tuple(d.domain_resolution); amp = d.noise_scale if d.use_noise else 1
    size = np.array(me.texspace_size, 'f8'); lo = np.array(me.texspace_location, 'f8')-size; out = {}; cache = {}
    def read(name, ch, low):
        if name not in cache:
            prop = getattr(d, name+'_grid'); n = len(prop); r = tuple(x*(1 if low else amp) for x in res)
            if n and n != r[0]*r[1]*r[2]*ch: raise UnsupportedVolume(f'{ob.name}: {name} grid has {n} values, expected {r} x {ch}')
            a = np.zeros(r[2]*r[1]*r[0]*ch, 'f4')
            if n: prop.foreach_get(a)
            a = a.reshape((r[2], r[1], r[0])+((ch,) if ch > 1 else ()))                                    # x runs fastest
            M = np.eye(4); c = 2*size/np.maximum(r, 1); M[:3, :3] = np.diag(c); M[:3, 3] = lo+c/2                  # voxel centres
            cache[name] = a, M
        return cache[name]
    if blur and names is not None: names = [*names, 'velocity']
    for name, ch, low in SMOKE:
        if names is not None and name not in names: continue
        a, M = read(name, ch, low); act = active_of(a, clip)
        if name == 'color':                  # RGBA premultiplied by the density, which is also its alpha
            act = act | active_of(read('density', 1, False)[0], clip); w = np.where(act, a[..., 3], np.float32(0)); a = a[..., :3]
        a = np.where(act[..., None] if a.ndim == 4 else act, a, np.float32(0))                             # copyFromDense: within the tolerance = background
        g = out[name] = Grid(name, a, act, (0, 0, 0), M, premultiplied=name == 'color')
        if g.premultiplied: q = [slice(g.origin[2-k], g.origin[2-k]+g.data.shape[k]) for k in range(3)]; g.alpha = w[tuple(q)]
    return VolumeData(out, clip, True, nested=True, speed=('velocity', d.velocity_scale*(blur['seconds'] if blur['on'] else 0.0)) if blur else None)


# ---------------------------------------------------------------- entry
def grids_of(ob_eval, depsgraph=None, names=None, blur=None):
    """VolumeData of an evaluated Volume object, gas domain or mesh whose geometry nodes output a volume; None for anything else. names: read only these grids.
    blur: the scene has motion blur; dict(on: the object's own switch, seconds: how long the shutter is open)."""
    ob = ob_eval if ob_eval.is_evaluated or depsgraph is None else ob_eval.evaluated_get(depsgraph)
    if ob.type == 'VOLUME': return of_volume(ob.data, ob.name, names, blur)
    if ob.type != 'MESH': return None
    m = smoke_modifier(ob)
    if m: return of_smoke(ob, m, names, blur)
    if not any(x.type == 'NODES' for x in ob.modifiers): return None
    geo = ob.evaluated_geometry(); vol = geo.volume          # geo owns vol. The depsgraph also lists it as an extra instance of type VOLUME: take one of the two
    return of_volume(vol, ob.name, names, blur) if vol is not None and len(vol.grids) else None


# ---------------------------------------------------------------- bounding mesh
def used(data, names):
    """The grids in the order Cycles adds them. It builds the mesh only from grids that the shaders read (velocity: also for motion blur)."""
    order = [n for n, ch, low in SMOKE] if data.nested else []
    G = [data.grids[n] for n in sorted(data.grids, key=lambda n: (order.index(n) if n in order else len(order), n)) if names is None or n in names]
    if names is None:          # not velocity, and not the low resolution grids of a noise smoke (heat): no usual shader reads them
        fine = min((np.abs(np.diag(g.index_to_object)[:3]).prod() for g in G), default=0)
        G = [g for g in G if g.name != 'velocity' and not (data.nested and np.abs(np.diag(g.index_to_object)[:3]).prod() > 1.5*fine)]
    return G


def union(m, o, k, q):
    """Two masks (z, y, x) with origins (x, y, z) in one index space."""
    if not k.size: return m, o
    if not m.size: return k, q
    lo = np.minimum(o, q); hi = np.maximum(np.add(o, m.shape[::-1]), np.add(q, k.shape[::-1])); U = np.zeros(tuple((hi-lo)[::-1]), bool)
    for a, at in ((m, o), (k, q)): U[tuple(slice(i, i+n) for i, n in zip((np.array(at)-lo)[::-1], a.shape))] |= a
    return U, tuple(int(x) for x in lo)


def resample(m, o, s, t):
    """openvdb resampleToMatch of a mask with BoxSampler: target voxel j looks at source position p = s*j + t and is active if any of the eight voxels around p is."""
    o = list(o)
    for k in range(3):                                           # x, y, z; separable
        axis = 2-k; n = m.shape[axis]
        if not n: return m, tuple(o)
        j = np.arange(int(np.floor((o[k]-1-t[k])/s[k]))-1, int(np.ceil((o[k]+n-t[k])/s[k]))+2)
        f = np.floor(s[k]*j+t[k]+1e-4).astype(int)-o[k]
        pad = np.concatenate([m, np.zeros(m.shape[:axis]+(1,)+m.shape[axis+1:], bool)], axis)                    # index n = outside
        m = pad.take(np.where((f >= 0) & (f < n), f, n), axis) | pad.take(np.where((f+1 >= 0) & (f+1 < n), f+1, n), axis); o[k] = int(j[0])
    return m, tuple(o)


def topology(data, G):
    """Union of the active voxels -> (mask, origin, index_to_object). Grids of a noise smoke have two resolutions: like Cycles, what is there so far is resampled
    onto the lattice of each grid with another transform before that grid is added, so the last one decides the lattice."""
    m, o, M = G[0].active, G[0].origin, G[0].index_to_object
    for g in G[1:]:
        R = np.linalg.inv(M) @ g.index_to_object; t = R[:3, 3]; d = np.diag(R[:3, :3])
        diagonal = np.allclose(R[:3, :3], np.diag(d), atol=1e-4) and (d > 0).all()
        if diagonal and np.allclose(d, 1, atol=1e-4) and np.allclose(t, np.round(t), atol=1e-3):                   # whole voxels apart: exact
            m, o = union(m, o, g.active, tuple(int(a+b) for a, b in zip(g.origin, np.round(t))))
        elif diagonal and data.nested:
            m, o = union(*resample(m, o, d, t), g.active, g.origin); M = g.index_to_object
        else: raise UnsupportedVolume(f'grids {G[0].name} and {g.name} have different transforms')
    return m, o, M


def leaves(data, padding, names=None, whole=False):
    """What hull() is the boundary of: (filled bool (nz, ny, nx) of 8x8x8 leaves, index of the first leaf (x, y, z), first and end cell of the clipping box, index_to_object) or None."""
    G = used(data, names); p = int(padding)
    if p < 0: raise ValueError('padding < 0')
    if not G: return None
    mask, origin, M = topology(data, G)
    box = bounds(mask)
    if box is None: return None
    mask = mask[tuple(slice(a, b) for a, b in zip(*box))]; origin = np.add(origin, box[0][::-1])
    lo = origin-p; hi = origin+mask.shape[::-1]+p                                                                 # dilated cells [lo, hi), x y z
    first = lo//LEAF; n = -(-hi//LEAF)-first
    if np.prod((n*LEAF).astype('f8')) > 4.0*LIMIT: raise UnsupportedVolume('the grids span too many voxels')
    U = np.zeros(tuple(n[::-1]*LEAF), bool)
    U[tuple(slice(a, a+k) for a, k in zip((origin-first*LEAF)[::-1], mask.shape))] = mask
    if whole: return np.ones(tuple(n[::-1]), bool), first, lo, hi-1, M                                            # from the first dilated voxel to the last one: a voxel less than the cells
    # a leaf holds a dilated voxel iff its box grown by the padding holds an active one; reduce one axis at a time
    for axis in range(3): U = np.stack([U[(slice(None),)*axis+(slice(max(i*LEAF-p, 0), (i+1)*LEAF+p),)].any(axis) for i in range(n[2-axis])], axis)
    return U, first, lo, hi, M


def hull(data, padding, names=None):
    """The mesh of Cycles' VolumeMeshBuilder: union of the active voxels of the grids, dilated by `padding` voxels in all 26 directions (Cycles: 1 for linear, 2 for cubic
    interpolation); every 8x8x8 leaf that holds one is a box, clipped to the bounding box of the dilated voxels; only faces between a filled and an empty leaf.
    A cell (i, j, k) spans index coordinates [i, i+1]^3, so a vertex is index_to_object @ integer coordinate.
    names: the grids the shaders read (default: all but velocity; for a noise smoke only the high resolution ones). Extra padding for motion blur is not added."""
    L = leaves(data, padding, names)
    if L is None: return np.zeros((0, 3), 'f4'), np.zeros((0, 4), 'i4')
    U, first, lo, hi, M = L; n = np.array(U.shape[::-1])
    F = np.zeros(tuple(x+2 for x in U.shape), bool); F[1:-1, 1:-1, 1:-1] = U
    quads = []; flip = np.linalg.det(M[:3, :3]) < 0; step = np.array([1, n[0]+1, (n[0]+1)*(n[1]+1)], 'i8')           # lattice point numbers
    for a in range(3):                                                                                          # x, y, z
        ax = 2-a; u, v = (a+1) % 3, (a+2) % 3
        for side in (0, 1):
            here = [slice(1, -1)]*3; there = list(here); there[ax] = slice(2, None) if side else slice(0, -2)
            q = np.argwhere(F[tuple(here)] & ~F[tuple(there)])[:, ::-1].astype('i8')
            base = q @ step+side*step[a]
            c = np.stack([base, base+step[u], base+step[u]+step[v], base+step[v]], 1)                            # counter-clockwise seen from +a
            quads.append(c if side != flip else c[:, ::-1])
    Q = np.concatenate(quads); ids, Q = np.unique(Q, return_inverse=True)
    K = np.stack([ids % (n[0]+1), ids//(n[0]+1) % (n[1]+1), ids//((n[0]+1)*(n[1]+1))], 1)
    V = np.clip((K+first)*LEAF, lo, hi).astype('f8')          # outer leaf planes are pulled in to the bounding box of the dilated voxels, as Cycles does
    return (V @ M[:3, :3].T+M[:3, 3]).astype('f4'), Q.reshape(-1, 4).astype('i4')


# ---------------------------------------------------------------- for the package
def package(data, padding, names, biased=False):
    """What the renderer gets: (corners float32 (8,3) of a box around everything, blocks). The box replaces the mesh of Cycles; the block '' (bytes, one per leaf) says where that mesh is filled:
    everywhere, or only in the leaves that hold something if the scene asks for biased volumes (step sizes).
    A block: name, dims (x, y, z), m: 3x4 object space -> texture coordinates 0..1, format, channels, data. Colours are divided by their alpha per voxel, as a shader of Cycles that
    looks up one voxel at random does."""
    blocks = []; way = None
    if data.speed:
        g = data.grids.get(data.speed[0]); topo = [*names, data.speed[0]]; k = data.speed[1]
        if g is not None and g.data.size:
            if g.channels != 3: raise UnsupportedVolume(f'the velocity grid {g.name} is not made of vectors')
            v = g.data[g.active].astype('f8'); far = (np.abs(v.mean(0))+2.326*v.std(0))*k; voxel = np.linalg.norm(g.index_to_object[:3, :3], axis=0)      # 99% of a normal distribution stay below
            padding = max(padding, *(min(math.ceil(np.float32(a)/np.float32(b)), n//2) for a, b, n in zip(far, voxel, g.dims)))      # Cycles makes its mesh as much larger, up to half the size of the grid
            if k and np.abs(g.data).max() > 0: way = Grid('*velocity', g.data*np.float32(k), g.active, g.origin, g.index_to_object)
        L = leaves(data, padding, topo, not biased)
    else: L = leaves(data, padding, names, not biased)
    if L is None:                        # nothing there in this frame
        M = np.eye(4); lo = np.zeros(3); hi = np.ones(3)*1e-3; U = np.zeros((1, 1, 1), bool); T = np.eye(4)
    else:
        U, first, lo, hi, M = L; T = np.diag([*(1/(LEAF*np.array(U.shape[::-1], 'f8'))), 1]) @ shift(-first*LEAF) @ np.linalg.inv(M)
    blocks.append(dict(name='', dims=U.shape[::-1], m=T[:3], format='u8', channels=1, data=np.ascontiguousarray(U, 'u1')*np.uint8(255)))
    for g in [*(data.grids.get(x) for x in names), way]:
        if g is None: continue
        name = g.name
        a = g.data; d = g.dims
        if not a.size: a = np.zeros((1, 1, 1), 'f4'); d = (1, 1, 1)
        if max(d) > 2048: raise UnsupportedVolume(f'grid {name} has {max(d)} voxels along one side (at most 2048)')
        if g.channels == 3:
            q = np.ones(a.shape[:3]+(4,), 'f4'); q[..., :3] = a if a.ndim == 4 else 0
            if g.premultiplied:
                w = g.alpha if g.alpha.size else np.zeros((1, 1, 1), 'f4'); on = w > 1e-6; q[..., :3] = np.where(on[..., None], q[..., :3]/np.where(on, w, 1)[..., None], q[..., :3]); q[..., 3] = w
            a = q
        if not np.isfinite(a).all(): raise UnsupportedVolume(f'grid {name} holds values that are not finite')
        half = np.abs(a).max(initial=0) < 65000; T = np.diag([*(1/np.array(d, 'f8')), 1]) @ shift(.5-np.array(g.origin)) @ np.linalg.inv(g.index_to_object)          # the value of a voxel is at the centre of a texel
        blocks.append(dict(name=name, dims=d, m=T[:3], format='f16' if half else 'f32', channels=a.shape[3] if a.ndim == 4 else 1, alpha=bool(g.premultiplied), data=np.ascontiguousarray(a, 'f2' if half else 'f4')))
    c = np.array([[(hi if i >> k & 1 else lo)[k] for k in range(3)] for i in range(8)], 'f8')
    return (c @ M[:3, :3].T+M[:3, 3]).astype('f4'), blocks


def shift(v): M = np.eye(4); M[:3, 3] = v; return M


BOX = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))          # faces of package()'s box, outward


def names_read(tree):
    """Grid attributes that the volume shader of a material asks for."""
    out = next((x for x in tree['nodes'] if x['type'] == 'OUTPUT_MATERIAL'), None); src = {}
    for a, s, b, t in tree['links']: src.setdefault(b, []).append((a, t))
    todo = [a for a, t in src.get(out['name'], ()) if t == 'Volume'] if out else []; seen = set(); N = {x['name']: x for x in tree['nodes']}; R = []
    while todo:
        k = todo.pop()
        if k in seen or k not in N: continue
        seen.add(k); x = N[k]; todo += [a for a, t in src.get(k, ())]
        if x['type'] == 'PRINCIPLED_VOLUME': R += [x['ins'].get(q) for q in ('Density Attribute', 'Color Attribute', 'Temperature Attribute')]
        if x['type'] == 'ATTRIBUTE' and x['props'].get('attribute_type', 'GEOMETRY') == 'GEOMETRY': R.append(x['props'].get('attribute_name'))
    return sorted({q for q in R if q})


# ---------------------------------------------------------------- change detection
def mark(data):
    """Hash of everything in a VolumeData (None included), to see whether a frame differs from the one before."""
    h = hashlib.blake2b(digest_size=16)
    if data is None: return h.hexdigest()
    h.update(repr((data.clipping, data.has_velocity, data.nested)).encode())
    for n in sorted(data.grids):
        g = data.grids[n]; h.update(repr((n, g.origin, g.dims, g.channels, g.premultiplied)).encode()); h.update(g.index_to_object.tobytes())
        h.update(g.data); h.update(np.packbits(g.active))
    return h.hexdigest()
