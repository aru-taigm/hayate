# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Hayate exporter: any open Blender scene -> package (docs/DESIGN.md, Contract 1).
  blender -b file.blend -P hayate_export.py -- --out PKG --frames 1-10,20 [--hook module.py] [--ahead K] [--dynamic a,b] ...
Usage and all options: README.md. Never saves the .blend."""
import bpy, sys, os, re, json, time, ctypes, hashlib, argparse, importlib.util, traceback, math, threading
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import volume_grids as VG
import curves as HC
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
P, I64 = ctypes.c_void_p, ctypes.c_int64
VERSION = 1
sys.modules.setdefault('hayate_export', sys.modules[__name__])
INST = np.dtype([('mesh', '<u4'), ('object_index', '<u4'), ('random', '<f4'), ('color', '<f4', 4), ('tfm', '<f4', 12), ('prev', '<f4', 12), ('pad', '<u4', 3)])
assert INST.itemsize == 136


# Lenses other than the perspective one, numbers and values as in engine/shaders/lens.hlsli
LENS = dict(EQUIRECTANGULAR=2, EQUIANGULAR_CUBEMAP_FACE=3, MIRRORBALL=4, FISHEYE_EQUIDISTANT=5, FISHEYE_EQUISOLID=6, FISHEYE_LENS_POLYNOMIAL=7, CENTRAL_CYLINDRICAL=8)
def lens_of(d, w, h):
    """Number and the 8 values of the lens of a camera; w, h: the picture with its pixel aspect (blender_camera_sync())."""
    if d.type != 'PANO': return int(d.type == 'ORTHO'), [0.]*8
    k = LENS[d.panorama_type]; hor = d.sensor_fit == 'HORIZONTAL' or d.sensor_fit == 'AUTO' and w > h; z = d.sensor_height if d.sensor_fit == 'VERTICAL' else d.sensor_width; sen = [z, z*h/w] if hor else [z*w/h, z]
    v = {2: [d.longitude_min-d.longitude_max, -d.longitude_min, d.latitude_min-d.latitude_max, math.pi/2-d.latitude_min], 5: [d.fisheye_fov], 6: [d.fisheye_lens, d.fisheye_fov, *sen],
         7: [d.fisheye_polynomial_k1, d.fisheye_polynomial_k2, d.fisheye_polynomial_k3, d.fisheye_polynomial_k4, d.fisheye_polynomial_k0, d.fisheye_fov, *sen],
         8: [-d.central_cylindrical_range_u_min, -d.central_cylindrical_range_u_max, d.central_cylindrical_range_v_min/d.central_cylindrical_radius, d.central_cylindrical_range_v_max/d.central_cylindrical_radius]}.get(k, [])
    return k, [float(x) for x in v]+[0.]*(8-len(v))
def lens_direction(k, v, x, y):
    """lens.hlsli, for one place in the picture."""
    def fish(t, x, y, r): c = x/r if r else 0.; s = math.sqrt(max(1-c*c, 0))*(-1 if y < 0 else 1); return np.array([math.cos(t), -c*math.sin(t), s*math.sin(t)])
    if k == 2: p, t = v[0]*x+v[1], v[2]*y+v[3]; return np.array([math.sin(t)*math.cos(p), math.sin(t)*math.sin(p), math.cos(t)])
    if k == 3: q = np.array([1., math.tan((.5-x)*math.pi/2), math.tan((y-.5)*math.pi/2)]); return q/np.linalg.norm(q)
    if k == 4: a, b = 2*x-1, 2*y-1; n = np.array([a, -math.sqrt(max(1-a*a-b*b, 0)), b]); return -2*n[1]*n+[0, 1, 0]
    if k == 5: a, b = 2*x-1, 2*y-1; r = math.hypot(a, b); return fish(r*v[0]/2, a, b, r)
    if k == 6: a, b = (x-.5)*v[2], (y-.5)*v[3]; r = math.hypot(a, b); return fish(2*math.asin(min(r/(2*v[0]), 1)), a, b, r)
    if k == 7: a, b = (x-.5)*v[6], (y-.5)*v[7]; r = math.hypot(a, b); return fish(-(v[4]+v[0]*r+v[1]*r**2+v[2]*r**3+v[3]*r**4), a, b, r)
    t = v[0]+(v[1]-v[0])*x; q = np.array([math.cos(t), math.sin(t), v[2]+(v[3]-v[2])*y]); return q/np.linalg.norm(q)

class Unsupported(RuntimeError): pass
VISIBLE = dict(visible_camera=1, visible_transmission=2, visible_diffuse=4, visible_glossy=8, visible_volume_scatter=16, visible_shadow=96)      # HY_VIS_*
HOLDOUT = 256      # INST_HOLDOUT, in the same number
CATCHER = 512      # INST_CATCHER, the same
class LateDynamic(RuntimeError): pass
class Stale(RuntimeError): pass


WIDTH = dict(FLOAT=4, INT=4, INT8=1, BOOLEAN=1, FLOAT2=8, FLOAT_VECTOR=12, FLOAT_COLOR=16, BYTE_COLOR=4, QUATERNION=16, INT16_2D=4)      # bytes of an attribute's element
def log(*a): print('[export]', *a, flush=True)


# ---------------------------------------------------------------- native helper
class NormalSrc(ctypes.Structure):
    _fields_ = [('pos', P), ('cv', P), ('tris', P), ('tri_face', P), ('sharp', P), ('cn', P), ('vn', P), ('all_flat', ctypes.c_int)]

def load_dll():
    d = ctypes.CDLL(os.path.join(HERE, 'hyexp.dll')); N = ctypes.POINTER(NormalSrc)
    for n, r, a in (('hy_hash', ctypes.c_uint64, [P, I64]), ('hy_hash_many', None, [P, P, I64, P]), ('hy_islands', None, [P, I64, I64, P, P, I64, P]), ('hy_pointiness', None, [P, P, I64, P, I64, P]), ('hy_tri_index', None, [P, P, I64, P]), ('hy_tri_mat', I64, [P, P, I64, ctypes.c_int, P]), ('hy_tris_from_index', I64, [P, P, P, P, I64, P]),
                    ('hy_bounds', None, [P, I64, P]), ('hy_gather_corner', None, [P, I64, I64, P, I64, P]), ('hy_gather_face', None, [P, I64, I64, P, I64, P]), ('hy_normals', None, [N, I64, P]), ('hy_tan_new', P, [N, I64, P]), ('hy_tan_eval', None, [P, N, P]), ('hy_tan_free', None, [P]), ('hy_copy', None, [P, P, I64]), ('hy_hash_uint2', ctypes.c_uint32, [ctypes.c_uint32, ctypes.c_uint32])):
        f = getattr(d, n); f.restype = r; f.argtypes = a
    return d
D = load_dll(); TAN = None

def cp(a): return a.ctypes.data_as(P)

def ptr(coll):
    """Address of the C array behind a Blender collection of plain elements."""
    return coll[0].as_pointer() if len(coll) else None

def object_random(name):
    """Object Info > Random of a real object: hash_uint2(hash_string(name), 0) (util/hash.h). Instances use their own random id."""
    h = 0
    for c in name.encode('utf-8'): h = (h*37+c) & 0xFFFFFFFF
    return D.hy_hash_uint2(h, 0)

def uint_to_float(h): return float(np.float32(h)*np.float32(1.0/4294967295.0))


# ---------------------------------------------------------------- node trees
SKIP = {'name', 'label', 'location', 'location_absolute', 'width', 'height', 'color', 'select', 'show_options', 'show_preview', 'show_texture', 'hide', 'parent', 'dimensions', 'type', 'bl_idname', 'bl_label', 'bl_description', 'bl_icon', 'bl_static_type', 'bl_width_default', 'bl_width_min', 'bl_width_max', 'bl_height_default', 'bl_height_min', 'bl_height_max', 'use_custom_color', 'warning_propagation', 'mute'}

def plain(v): return list(v) if hasattr(v, '__len__') and not isinstance(v, str) else v

def props(x, skip=()):
    d = {}
    for p in x.bl_rna.properties:
        if p.identifier == 'rna_type' or p.type in ('POINTER', 'COLLECTION') or p.identifier in skip: continue
        try: d[p.identifier] = plain(getattr(x, p.identifier))
        except Exception: pass
    return {k: (sorted(v) if isinstance(v, set) else v) for k, v in d.items()}

SKIP_INS = ('SHADER', 'IMAGE', 'OBJECT', 'MATERIAL', 'COLLECTION', 'TEXTURE', 'GEOMETRY', 'MENU')
def sockval(s): return plain(s.default_value) if hasattr(s, 'default_value') else None

FOLD = {'VALUE', 'MATH', 'VECT_MATH', 'COMBXYZ', 'SEPXYZ', 'GAMMA', 'MIX', 'MIX_RGB', 'CURVE_RGB', 'CURVE_VEC', 'CURVE_FLOAT', 'VECTOR_ROTATE', 'MAP_RANGE', 'CLAMP', 'VALTORGB', 'BLACKBODY', 'RADIAL_TILING'}

class Tree:
    """Flattens a node tree (groups, reroutes, muted nodes) into the package form and keeps the animatable sockets."""
    def __init__(o, nt, outputs, name, img=None):
        o.name = name; o.nodes = {}; o.links = []; o.live = []; o.img = img; o.cache = {}; o.trees = {}; o.fixed = []; o.users = []; o.bands = []
        out = outputs(nt); o.active = out
        if out is None: o.tree = dict(nodes=[], links=[]); return
        o.visit((), out); o.fixed = o.moving(); o.tree = dict(nodes=list(o.nodes.values()), links=o.links)
    def moving(o):
        """Inputs with key frames or drivers become a node ANIM, whose value is in every frame. Returns what else is animated: [tree, path, value], which must keep its value."""
        P = {}; done = {}; o.trees[o.active.id_data.as_pointer()] = o.active.id_data
        for p, nt in o.trees.items(): P[p] = {c.data_path for c in action_curves(nt.animation_data)} if nt.animation_data else set()
        for j, (k, i, s, v) in enumerate(o.live):
            q = P.get(s.id_data.as_pointer()); n = o.nodes[k]
            if not q or s.path_from_id('default_value') not in q or isinstance(v, str) or (n['type'], i) == ('BSDF_HAIR_PRINCIPLED', 'Random') or n['type'] == 'NORMAL': continue
            if i is None:
                if n['type'] == 'VALUE' and not k.endswith('/const'): continue                 # these are read from the frame anyway
                a, = n['out_types']; n.update(type='ANIM', props={}, ins={}, in_types={}, outs={a: v})
            else:
                m = f'{k}/{i}/anim'; del n['ins'][i]; o.nodes[m] = dict(name=m, type='ANIM', mute=False, props={}, img=None, group=None, ins={}, in_types={}, outs={'Value': v}, out_types={'Value': n['in_types'][i]}); o.links.append([m, 'Value', k, i]); o.live[j] = (m, None, s, v)
        for k, n in o.bands[:]:      # a colour ramp with key frames has a new table in every frame
            q = n.path_from_id()+'.color_ramp.'; p = P[n.id_data.as_pointer()]; h = {c for c in p if c.startswith(q)}
            if h: o.nodes[k]['ramp_moves'] = True; done.setdefault(n.id_data.as_pointer(), set()).update(h)
            else: o.bands.remove((k, n))
        P = {p: q-done.get(p, set()) for p, q in P.items()}
        return [(o.trees[p], c, plain(o.trees[p].path_resolve(c))) for p, q in P.items() for c in sorted(q) if not c.endswith(('.default_value', '.location', '.width', '.height', '.hide', '.select', '.color', '.label')) and '.image_user.' not in c]
    @staticmethod
    def key(path, n): return '/'.join([g.name for g in path]+[n.name])
    def source(o, path, sock):
        """Follow a socket upstream to ('node', path, output socket, via) or, if it ends unlinked, (None, path, socket with the value, via).
        via: types of the sockets on the way, upstream first. Blender 5.2 inlines groups and muted nodes before Cycles sees them: a constant is converted at each of these sockets, a value that
        comes from a node is not (see link()). When the passed-through input of a muted node is not linked, the link disappears and the reader keeps its own value (tests/verify_tree.py)."""
        guard = 0; via = []; own = (path, sock, 0)
        while True:
            guard += 1
            if guard > 10000: raise Unsupported(f'{o.name}: link cycle')
            L = [l for l in sock.links if l.is_valid and not l.is_muted]
            if not L: path, sock, k = own; return None, path, sock, via[:k][::-1]
            s = L[0].from_socket; n = L[0].from_node
            if n.type == 'REROUTE': via.append(s.type); sock = n.inputs[0]; continue
            if n.type == 'GROUP_INPUT':
                g = path[-1]; path = path[:-1]; via.append(s.type); sock = next(i for i in g.inputs if i.identifier == s.identifier); own = (path, sock, len(via)); continue
            if n.mute:
                q = next((l.from_socket for l in n.internal_links if l.to_socket == s), None)
                if q is None: path, sock, k = own; return None, path, sock, via[:k][::-1]
                via += [s.type, q.type]; sock = q; continue
            if n.type == 'GROUP':
                go = next((x for x in n.node_tree.nodes if x.type == 'GROUP_OUTPUT' and x.is_active_output), None) if n.node_tree else None
                if go is None: raise Unsupported(f'{o.name}/{n.name}: group without a node tree or without an output')
                path = path+(n,); via.append(s.type); sock = next(i for i in go.inputs if i.identifier == s.identifier); own = (path, sock, len(via)); continue
            return 'node', path, s, via[::-1]
    def foldable(o, path, n):
        """Does Blender's inliner turn this node into a constant? (node types found by experiment)"""
        k = o.key(path, n)
        if k not in o.cache:
            o.cache[k] = False; r = n.type in FOLD
            for i in n.inputs if r else ():
                if i.enabled and i.is_linked:
                    kind, p2, s, _ = o.source(path, i)
                    if kind == 'node' and not o.foldable(p2, s.node): r = False; break
            o.cache[k] = r
        return o.cache[k]
    def visit(o, path, node):
        stack = [(path, node)]; k0 = o.key(path, node); o.make(path, node)
        while stack:
            path, n = stack.pop(); k = o.key(path, n)
            for i in n.inputs:
                if not i.is_linked or not i.enabled or (i.is_unavailable if hasattr(i, 'is_unavailable') else False): continue
                kind, p2, s, via = o.source(path, i)
                if kind == 'node':
                    m = s.node; mk = o.key(p2, m)
                    if mk not in o.nodes: o.make(p2, m); stack.append((p2, m))
                    o.link(mk, s.identifier, s.type, via if via and o.foldable(p2, m) else (), k, i)
                else: o.constant(k, i, s, via)
        return k0
    def link(o, a, out, ty, via, k, i):
        """Link a.out to input i of node k. A conversion in between (via) becomes a node that only changes the type."""
        F = {'VALUE': 'VALUE', 'RGBA': 'RGBA', 'VECTOR': 'VECTOR', 'SHADER': 'SHADER', 'ROTATION': 'VECTOR'}
        for j, T in enumerate(via):
            if T == ty or T == i.type and all(x == T for x in via[j:]): continue          # nothing to convert, or the last link does it
            if T == 'SHADER' or ty == 'SHADER' or T not in F: raise Unsupported(f'{o.name}/{k}.{i.identifier}: conversion {ty} -> {T} at a group socket or muted node')
            m = f'{k}/{i.identifier}/conv{j}'; ty, V = T, F[T]
            if V == 'VALUE': n = dict(type='MATH', props=dict(operation='ADD', use_clamp=False), ins=dict(Value_001=0.0), in_types=dict(Value='VALUE', Value_001='VALUE')); q, out2 = 'Value', 'Value'
            elif V == 'VECTOR': n = dict(type='VECT_MATH', props=dict(operation='ADD'), ins=dict(Vector_001=[0.0]*3), in_types=dict(Vector='VECTOR', Vector_001='VECTOR')); q, out2 = 'Vector', 'Vector'
            else: n = dict(type='GAMMA', props={}, ins=dict(Gamma=1.0), in_types=dict(Color='RGBA', Gamma='VALUE')); q, out2 = 'Color', 'Color'
            o.nodes[m] = dict(name=m, mute=False, img=None, group=None, out_types={out2: T}, **n); o.links.append([a, out, m, q]); a, out = m, out2
        o.links.append([a, out, k, i.identifier])
    def constant(o, k, i, s, via=()):
        """Linked input that ends in an unlinked socket: put the value on the input, with the implicit conversion as an extra node."""
        if i.type == 'SHADER' or s.type == 'SHADER': return
        v = sockval(s)
        if all(x == i.type for x in (s.type, *via)): o.nodes[k]['ins'][i.identifier] = v; o.live.append((k, i.identifier, s, v)); return
        t = {'VALUE': 'VALUE', 'INT': 'VALUE', 'BOOLEAN': 'VALUE', 'RGBA': 'RGB', 'VECTOR': 'COMBXYZ'}.get(s.type)
        if t is None: raise Unsupported(f'{o.name}: socket type {s.type} -> {i.type}')
        m = f'{k}/{i.identifier}/const'
        n = dict(name=m, type=t, mute=False, props={}, img=None, group=None, ins={}, in_types={}, out_types={})
        if t == 'COMBXYZ': n['ins'] = dict(X=v[0], Y=v[1], Z=v[2]); n['in_types'] = dict(X='VALUE', Y='VALUE', Z='VALUE'); n['out_types'] = {'Vector': 'VECTOR'}; o_ = 'Vector'
        elif t == 'RGB': n['outs'] = {'Color': v}; n['out_types'] = {'Color': 'RGBA'}; o_ = 'Color'
        else: n['outs'] = {'Value': v}; n['out_types'] = {'Value': 'VALUE'}; o_ = 'Value'
        o.nodes[m] = n; o.link(m, o_, {'Vector': 'VECTOR', 'Color': 'RGBA', 'Value': 'VALUE'}[o_], via, k, i); o.live.append((m, None, s, v))
    def make(o, path, n):
        o.trees[n.id_data.as_pointer()] = n.id_data
        k = o.key(path, n); im = getattr(n, 'image', None) if n.type in ('TEX_IMAGE', 'TEX_ENVIRONMENT') else None
        d = dict(name=k, type=n.type, mute=False, props=props(n, SKIP), img=None, group=None, ins={})
        if n.type in ('TEX_IMAGE', 'TEX_ENVIRONMENT') and im is not None: d['img'] = dict(name=im.name, size=list(im.size), cs=im.colorspace_settings.name, src=im.source, packed=bool(im.packed_file), alpha=im.alpha_mode, ch=im.channels, flt=im.is_float, index=o.img(im, n) if o.img else -1)
        if n.type == 'TEX_ENVIRONMENT' and im is not None and im.source == 'TILED': raise Unsupported(f'image {im.name}: source TILED')
        if im is not None and im.source in ('SEQUENCE', 'MOVIE'): o.users.append((im, n.image_user))
        for i in n.inputs:
            if not hasattr(i, 'default_value') or i.type in SKIP_INS: continue
            if not i.is_linked or not i.enabled or all(l.is_muted or not l.is_valid for l in i.links):
                v = sockval(i); d['ins'][i.identifier] = v
                if i.enabled: o.live.append((k, i.identifier, i, v))
        d['in_types'] = {i.identifier: i.type for i in n.inputs if i.enabled}; d['out_types'] = {i.identifier: i.type for i in n.outputs if i.enabled}
        if n.type in ('VALUE', 'RGB', 'NORMAL'): d['outs'] = {i.identifier: sockval(i) for i in n.outputs if hasattr(i, 'default_value')}; s = n.outputs[0]; o.live.append((k, None, s, sockval(s)))
        r = getattr(n, 'color_ramp', None)
        if r: d['ramp'] = ramp(r); o.bands.append((k, n))
        c = getattr(n, 'mapping', None)
        if c is not None and hasattr(c, 'curves'):
            c.initialize(); d['curves'] = dict(extend=c.extend, use_clip=c.use_clip, clip=[c.clip_min_x, c.clip_min_y, c.clip_max_x, c.clip_max_y], black=list(c.black_level), white=list(c.white_level), curves=[dict(points=[[*q.location, q.handle_type] for q in w.points]) for w in c.curves], **curve_table(c, n.type))
        ob = getattr(n, 'object', None)
        if ob is not None and n.type == 'TEX_COORD': raise Unsupported(f'{o.name}/{k}: Texture Coordinate with another object')
        if n.type == 'TEX_IMAGE' and im is None: d['img'] = None
        if n.type == 'GROUP': raise Unsupported(f'{o.name}/{k}: group as output')
        if n.type == 'SCRIPT': raise Unsupported(f'{o.name}/{k}: OSL script')
        o.nodes[k] = d; return d

def ramp(r): return dict(interpolation=r.interpolation, color_mode=r.color_mode, hue_interpolation=r.hue_interpolation, elements=[[e.position, list(e.color)] for e in r.elements])
def curve_table(c, kind):
    """The table Cycles makes of a curve mapping: 257 entries over the x range of all points; RGB Curves apply the combined curve first."""
    w = list(c.curves)[:dict(CURVE_RGB=4, CURVE_VEC=3).get(kind, 1)]; lo = min(x.points[0].location[0] for x in w); hi = max(x.points[-1].location[0] for x in w); T = []
    for i in range(257):
        t = lo+i/256*(hi-lo)
        if kind == 'CURVE_FLOAT': T.append(c.evaluate(w[0], t))
        else: T.append([c.evaluate(w[k], c.evaluate(w[3], t) if kind == 'CURVE_RGB' else t) for k in range(3)])
    return dict(min_x=lo, max_x=hi, table=T)

def out_material(nt):
    n = nt.get_output_node('CYCLES'); return n
def out_world(nt): return nt.get_output_node('CYCLES')

PROC = {'TEX_NOISE', 'TEX_VORONOI', 'TEX_WAVE', 'TEX_MAGIC', 'TEX_CHECKER', 'TEX_BRICK', 'TEX_GRADIENT', 'TEX_GABOR'}      # unlinked Vector -> Generated

def id_value(x, name):
    """A property as Cycles reads it for an Attribute node: RGBA, or None."""
    try: v = x[name] if name in x.keys() else x.path_resolve(name)
    except (ValueError, TypeError, KeyError, AttributeError): return None
    if isinstance(v, (bool, int, float)): return (v, v, v, 1)
    try: v = [float(q) for q in v] if not isinstance(v, (str, bytes, dict)) else []
    except (ValueError, TypeError): return None
    return {1: v*4, 2: v+[0, 1], 3: v+[1], 4: v}.get(len(v))

def attr_rgba(a, n):
    """A named attribute as Blender converts it to a colour."""
    q = {'FLOAT': ('value', 1), 'INT': ('value', 1), 'INT8': ('value', 1), 'BOOLEAN': ('value', 1), 'FLOAT2': ('vector', 2), 'INT16_2D': ('value', 2), 'INT32_2D': ('value', 2), 'FLOAT_VECTOR': ('vector', 3), 'FLOAT_COLOR': ('color', 4), 'BYTE_COLOR': ('color', 4)}.get(a.data_type)
    if q is None: raise Unsupported(f'attribute {a.name} of type {a.data_type} on instances')
    v = np.empty(n*q[1], {'INT': 'i4', 'INT8': 'i4', 'BOOLEAN': bool, 'INT16_2D': 'i4', 'INT32_2D': 'i4'}.get(a.data_type, 'f4')); a.data.foreach_get(q[0], v); v = v.reshape(n, q[1]).astype('f4'); R = np.zeros((n, 4), 'f4'); R[:, 3] = 1; R[:, :3 if q[1] == 1 else q[1]] = v; return R

def has_name(x, name):
    if x.type not in ('MESH', 'CURVES', 'CURVE', 'POINTCLOUD', 'FONT'): return False
    g = [x.evaluated_geometry()]
    while g:
        y = g.pop(); pc = y.instances_pointcloud()
        if pc is not None and len(pc.points): 
            if name in pc.attributes: return True
            g += [r for r in y.instance_references() if type(r).__name__ == 'GeometrySet']
    return False

def needs(tree, name):
    """Streams a material reads."""
    S = set(); used = {}; linked = {(l[2], l[3]) for l in tree['links']}
    for l in tree['links']: used.setdefault(l[0], set()).add(l[1])
    for n in tree['nodes']:
        t, p, u, k = n['type'], n['props'], used.get(n['name'], set()), n['name']
        if t == 'ATTRIBUTE':
            if p['attribute_name'] and p.get('attribute_type', 'GEOMETRY') == 'GEOMETRY': S.add('attr:'+p['attribute_name'])
        elif t == 'VERTEX_COLOR': S.add('attr:'+p['layer_name'])
        elif t == 'UVMAP':
            if p.get('from_instancer'): raise Unsupported(f'{name}/{k}: UV from instancer')
            S.add('uv:'+p['uv_map'])
        elif t == 'TEX_COORD':
            if p.get('from_instancer') and u: raise Unsupported(f'{name}/{k}: coordinates from instancer')
            if 'UV' in u: S.add('uv:')
            if 'Generated' in u: S.add('attr:generated')
        elif t == 'TEX_IMAGE' and (k, 'Vector') not in linked: S.add('uv:')
        elif t in PROC and (k, 'Vector') not in linked: S.add('attr:generated')
        elif t == 'NORMAL_MAP':
            if p['space'] == 'TANGENT': S.add('tan:'+p['uv_map'])
        elif t == 'VECTOR_DISPLACEMENT':
            if p['space'] == 'TANGENT': S.add('tan:')
        elif t == 'TANGENT': S.add('tan:'+p['uv_map'] if p['direction_type'] == 'UV_MAP' else 'attr:generated')
        elif t == 'NEW_GEOMETRY':
            if 'Random Per Island' in u: S.add('island')
            if 'Pointiness' in u: S.add('attr:pointiness')      # an Attribute node with this name reads the same in Cycles
            if 'Tangent' in u: S.add('attr:generated')
        elif t == 'HAIR_INFO': S |= {'attr:*curve_'+x.lower() for x in ('Intercept', 'Length', 'Random') if x in u}
        elif t == 'BSDF_HAIR_PRINCIPLED':
            if (k, 'Random') not in linked: S.add('attr:*curve_random')
            if p['model'] == 'HUANG' and ((k, 'Aspect Ratio') in linked or n['ins'].get('Aspect Ratio', 1) != 1): S.add('nrm')
        elif t == 'POINT_INFO':
            if 'Random' in u: S.add('attr:*point_random')
        elif t == 'VOLUME_INFO': raise Unsupported(f'{name}/{k}: {t}')
        elif 'BSDF' in t and 'Tangent' in n['in_types'] and (k, 'Tangent') not in linked and (n['ins'].get('Anisotropic', n['ins'].get('Anisotropy', 0)) or (k, 'Anisotropic') in linked or (k, 'Anisotropy') in linked): S.add('attr:generated')
    return S


# ---------------------------------------------------------------- images
def colorband():
    p = os.path.join(os.path.dirname(HERE), 'compiler'); p in sys.path or sys.path.append(p); import colorband as c; return c
def animated(nt):
    return bool(nt.animation_data and action_curves(nt.animation_data)) or any(n.type == 'GROUP' and n.node_tree and animated(n.node_tree) for n in nt.nodes)

def moves(t, anim):
    """For a material that displaces vertices: 'LIVE' when the amount may differ from frame to frame (animated nodes, world space), else 'FIXED'."""
    T = t.tree; src = {}; N = {n['name']: n for n in T['nodes']}
    for a, i, b, k in T['links']: src.setdefault(b, []).append((a, i, k))
    todo = [(a, i) for n in N.values() if n['type'] == 'OUTPUT_MATERIAL' for a, i, k in src.get(n['name'], []) if k == 'Displacement']; seen = set()
    while todo:
        a, i = todo.pop(); n = N[a]; ty = n['type']; p = n['props']
        if (anim and ty in ('VALUE', 'RGB')) or n.get('ramp_moves') or (ty == 'TEX_IMAGE' and n['img'] and n['img']['src'] in ('SEQUENCE', 'MOVIE')) or ty in ('ANIM', 'CAMERA', 'OBJECT_INFO', 'VECT_TRANSFORM') or (ty in ('DISPLACEMENT', 'VECTOR_DISPLACEMENT') and p.get('space') == 'WORLD') or (ty == 'NEW_GEOMETRY' and i in ('Position', 'Normal', 'True Normal')) or (ty == 'TEX_COORD' and i in ('Camera', 'Window', 'Reflection')) or (ty == 'TEX_COORD' and p.get('object')): return 'LIVE'
        if a not in seen: seen.add(a); todo += [(x, y) for x, y, _ in src.get(a, [])]
    return 'FIXED'

def first_corners(idx, mat, slots, nv):
    """For every vertex the first triangle corner (triangle * 3 + corner) of a material that displaces it, 0xffffffff for none."""
    c = np.flatnonzero(np.repeat(np.isin(mat, slots), 3)); v, k = np.unique(idx[c], return_index=True); r = np.full(nv, 0xffffffff, 'u4'); r[v] = c[k]; return r

def displace_normals(me, mode, tris, corner):
    if mode != 'CORNER': return np.array(view(normals_ptr(me), 'f4', len(me.vertices)*3))
    n = view(normals_ptr(me), 'f4', len(me.loops)*3).reshape(-1, 3); t = view(tris, 'i4', len(me.loop_triangles)*3); ok = corner != 0xffffffff; r = np.zeros((len(corner), 3), 'f4'); r[ok] = n[t[corner[ok]]]; return r.ravel()

class Images:
    limit = 0      # Simplify > Texture Limit
    def __init__(o, out): o.out = out; o.moves = {}; o.known = {}; o.list = []; o.by_id = {}; o.by_key = {}; o.files = {}; os.makedirs(os.path.join(out, 'images'), exist_ok=True); o.time = 0
    def picture(o, im, n):
        """An image sequence or a movie: one image per node, because every node has its own frame numbers. Its pixels come again with every frame."""
        k = (im.as_pointer(), n.as_pointer())
        if k not in o.by_id:
            a, f = o.read(im, picture_frame(im, n.image_user, bpy.context.scene.frame_current)); h, w, c = a.shape; p = f'images/moves{len(o.moves)}.bin'; a.tofile(os.path.join(o.out, p)); i = o.by_id[k] = len(o.list); q = dict(name=im.name, file=p, w=w, h=h, channels=c, format=f, colorspace=im.colorspace_settings.name, alpha_mode=im.alpha_mode)
            o.list.append(dict(q, moves=True)); o.moves[i] = (im, n.image_user, q); o.known[moving_key(im, n)] = i
        return o.by_id[k]
    def frame(o, f, out):
        """The pictures of a frame: records and names of the files."""
        L = []
        for i, (im, iu, q) in sorted(o.moves.items()):
            k = picture_frame(im, iu, f); a, t = o.read(im, k); h, w, c = a.shape; p = f'frames/{f:04d}_{i}.bin'
            if (c in (2, 4)) != (q['channels'] in (2, 4)): raise Unsupported(f'image {im.name}: frame {k} of the sequence has {c} channels, the first one {q["channels"]}')
            a.tofile(os.path.join(out, p)); L.append(dict(index=i, file=p, key=f'{im.name}:{k}', w=w, h=h, channels=c, format=t))
        return L
    def read(o, im, frame=None, tile=None):
        import OpenImageIO as oiio
        if im.source not in ('FILE', 'GENERATED') and frame is None and tile is None: raise Unsupported(f'image {im.name}: source {im.source}')
        if im.source == 'MOVIE': return shrink_to(movie_frame(im, frame), Images.limit), 'u8'
        if im.source == 'FILE' and not im.is_dirty or frame is not None or tile is not None:
            cfg = oiio.ImageSpec(); cfg.attribute('oiio:UnassociatedAlpha', 1); path = bpy.path.abspath(im.filepath_from_user() if hasattr(im, 'filepath_from_user') else im.filepath, library=im.library); inp = tmp = None
            if frame is not None: path = sequence_path(bpy.path.abspath(im.filepath, library=im.library), frame)
            pack = im.packed_file if frame is None else None
            if tile is not None: path, pack = tile_file(im, tile)
            if pack:
                data = pack.data; ext = os.path.splitext(im.filepath_raw or im.filepath or im.name)[1].lower()
                sig = {b'\x89PNG': '.png', b'\xff\xd8\xff': '.jpg', b'v/1\x01': '.exr', b'II*\0': '.tif', b'MM\0*': '.tif', b'RIFF': '.webp', b'#?RA': '.hdr', b'BM': '.bmp'}; ext = next((e for s, e in sig.items() if data[:len(s)] == s), ext)
                tmp = os.path.join(o.out, 'images', '_packed'+(ext or '.bin')); open(tmp, 'wb').write(data); inp = oiio.ImageInput.open(tmp, cfg)      # this OIIO build cannot read from memory in python
            else:
                if not os.path.exists(path): raise Unsupported(f'image {im.name}: file not found {path}')
                inp = oiio.ImageInput.open(path, cfg)
            if inp is None: raise Unsupported(f'image {im.name}: cannot read ({oiio.geterror()})')
            s = inp.spec(); b = str(s.format); f = {'uint8': 'u8', 'uint16': 'u16'}.get(b, 'f32'); a = inp.read_image({'u8': 'uint8', 'u16': 'uint16', 'f32': 'float'}[f])
            if a is None: raise Unsupported(f'image {im.name}: {inp.geterror()}')
            inp.close(); tmp and os.remove(tmp); a = np.asarray(a).reshape(s.height, s.width, s.nchannels)
            if frame is None and tile is None and list(im.size) != [s.width, s.height]: raise Unsupported(f'image {im.name}: size {list(im.size)} != file {s.width}x{s.height}')
            if s.nchannels > 4: raise Unsupported(f'image {im.name}: {s.nchannels} channels')
            a = a[::-1]
        else:
            w, h = im.size; a = np.empty(w*h*im.channels, 'f'); im.pixels.foreach_get(a); a = a.reshape(h, w, im.channels); f = 'f32'
            if not im.is_float: a = np.rint(a*255).astype(np.uint8); f = 'u8'
        return shrink_to(a, Images.limit), f
    def add(o, im, n=None):
        if im.source in ('SEQUENCE', 'MOVIE'): return o.picture(im, n)
        k = im.as_pointer()
        if k in o.by_id: return o.by_id[k]
        t = time.time()
        if im.source == 'TILED':
            if im.is_dirty or any(x.is_generated_tile for x in im.tiles): raise Unsupported(f'image {im.name}: UDIM tiles that are not saved')
            i = o.by_id[k] = len(o.list); q = dict(name=im.name, tiles=[]); o.list.append(q); q['tiles'] += [[x.number, o.store(im, x.number)] for x in im.tiles]
        else: i = o.by_id[k] = o.store(im)
        o.known[f'{im.name}|{im.library.filepath if im.library else ""}'] = [i, image_mark(im), [im.colorspace_settings.name, im.alpha_mode]]; o.time += time.time()-t; return i
    def store(o, im, tile=None):
        a, f = o.read(im, tile=tile); h, w, c = a.shape; dig = hashlib.blake2b(a, digest_size=16).hexdigest()+f'{w}x{h}x{c}{f}'; key = (dig, im.colorspace_settings.name, im.alpha_mode)
        if key not in o.by_key:
            if dig not in o.files: o.files[dig] = f'images/{len(o.files):04d}.bin'; a.tofile(os.path.join(o.out, o.files[dig]))
            o.by_key[key] = len(o.list); o.list.append(dict(name=im.name, file=o.files[dig], w=w, h=h, channels=c, format=f, colorspace=im.colorspace_settings.name, alpha_mode=im.alpha_mode))
        return o.by_key[key]


def shrink_to(a, limit):
    k = max(a.shape[:2]); n = 1
    while limit and k/n > limit: n *= 2
    return np.ascontiguousarray(shrink(a, n) if n > 1 else a)
def moving_key(im, n): return f'{im.name}|{im.library.filepath if im.library else ""}|{n.id_data.name}|{n.name}'
def picture_frame(im, u, f):
    """BKE_image_user_frame_get(): which picture of a sequence is shown in frame f of the scene."""
    n = u.frame_duration
    if n == 0: return 0
    k = f-u.frame_start+1
    if u.use_cyclic: k = k % n or n
    return min(max(k, 0), n)+u.frame_offset
def sequence_path(p, k):
    """The last number in the name of the file is replaced by the frame."""
    d, b = os.path.split(p); m = re.match(r'^(.*?)(\d+)(\D*)$', b)
    return os.path.join(d, f'{m[1]}{k:0{len(m[2])}d}{m[3]}') if m else p
def movie_frame(im, k):
    """Frame k (from 1) of a movie as bytes, rendered by the sequencer without any colour management."""
    import OpenImageIO as oiio
    if im.packed_file: raise Unsupported(f'image {im.name}: packed movie')
    p = bpy.path.abspath(im.filepath, library=im.library)
    if not os.path.exists(p): raise Unsupported(f'image {im.name}: file not found {p}')
    s = bpy.data.scenes.get('__hayate_movie__')
    if s is None:
        s = bpy.data.scenes.new('__hayate_movie__'); r = s.render; r.resolution_percentage = 100; r.use_file_extension = False; r.use_compositing = False; r.dither_intensity = 0; i = r.image_settings
        if hasattr(i, 'media_type'): i.media_type = 'IMAGE'
        i.file_format = 'PNG'; i.color_mode = 'RGB'; i.color_depth = '8'; s.display_settings.display_device = 'sRGB'; s.view_settings.view_transform = 'Raw'; s.view_settings.look = 'None'; s.view_settings.exposure = 0; s.view_settings.gamma = 1; s.sequencer_colorspace_settings.name = 'Non-Color'
    E = s.sequence_editor_create(); q = E.strips.get(im.name[:50])
    if q is None or q.filepath != p: q = E.strips.new_movie(im.name[:50], p, 1, 1); q.colorspace_settings.name = 'Non-Color'; q.use_float = False
    for x in E.strips: x.mute = x != q
    e = q.elements[0]; r = s.render; r.resolution_x, r.resolution_y = e.orig_width, e.orig_height; f = s.frame_current = bpy.context.scene.frame_current; q.frame_start = f+1-min(max(k, 1), q.frame_duration)      # the sequencer looks at the frame of the active scene
    r.filepath = t = os.path.join(o_tmp(), '_movie.png'); bpy.ops.render.render(scene=s.name, write_still=True)
    i = oiio.ImageInput.open(t); z = i.spec(); a = np.asarray(i.read_image('uint8')).reshape(z.height, z.width, z.nchannels)[::-1, :, :3].copy(); i.close(); os.remove(t); return a
def o_tmp(): return bpy.app.tempdir
def shrink(a, n):
    """An image n times smaller, util_image_resize_pixels(): the mean of n x n pixels, whatever their encoding is."""
    h, w = a.shape[:2]; H, W = max(h//n, 1), max(w//n, 1); s = a[:H*n, :W*n]; h, w = s.shape[:2]
    s = np.add.reduceat(np.add.reduceat(s, np.arange(H)*n, 0, dtype='f8'), np.arange(W)*n, 1)/(np.minimum(n, h)*np.minimum(n, w))
    return s.astype(a.dtype) if a.dtype.kind == 'f' else np.floor(s+.5).astype(a.dtype)

def image_mark(im):
    """Changes when the pixels of an image may have changed."""
    return [*image_file(im), Images.limit]
def tile_file(im, n):
    """File of a UDIM tile and, when it is packed, its data (BKE_image_set_filepath_from_tile_number())."""
    p = bpy.path.abspath(im.filepath, library=im.library).replace('<UDIM>', str(n)).replace('<UVTILE>', f'u{(n-1001)%10+1}_v{(n-1001)//10+1}'); return p, next((x.packed_file for x in im.packed_files if x.tile_number == n), None)
def image_file(im):
    if im.source == 'TILED':
        if im.is_dirty: return ['pixels', time.time()]      # refused by Images.add()
        L = []
        for x in im.tiles: q, k = tile_file(im, x.number); st = os.stat(q) if not k and os.path.exists(q) else None; L.append([x.number, hashlib.blake2b(k.data, digest_size=8).hexdigest()] if k else [x.number, q, st.st_size if st else 0, st.st_mtime_ns if st else 0])
        return ['tiles', L]
    if im.packed_file: return ['packed', im.packed_file.size, hashlib.blake2b(im.packed_file.data, digest_size=8).hexdigest()]
    if im.source != 'FILE' or im.is_dirty: a = np.empty(len(im.pixels), 'f'); im.pixels.foreach_get(a); return ['pixels', hashlib.blake2b(a, digest_size=8).hexdigest()]
    q = bpy.path.abspath(im.filepath, library=im.library); st = os.stat(q) if os.path.exists(q) else None; return ['file', q, st.st_size if st else 0, st.st_mtime_ns if st else 0]

class KnownImages(Images):
    """Images of a package that is already on the disk."""
    def __init__(o, d, l, out): o.known = o.d = d; o.list = l; o.time = 0; o.out = out; o.moves = {}
    def add(o, im, n=None):
        if im.source in ('SEQUENCE', 'MOVIE'):
            i = o.d.get(moving_key(im, n)); q = None if i is None else {k: v for k, v in o.list[i].items() if k != 'moves'}
            if i is None or [q['colorspace'], q['alpha_mode']] != [im.colorspace_settings.name, im.alpha_mode]: raise Stale(f'image {im.name}')
            o.moves[i] = (im, n.image_user, q); return i
        k = o.d.get(f'{im.name}|{im.library.filepath if im.library else ""}')
        if k is None or k[1] != image_mark(im) or k[2] != [im.colorspace_settings.name, im.alpha_mode]: raise Stale(f'image {im.name}')
        return k[0]


# ---------------------------------------------------------------- meshes
ATTR = {'FLOAT': ('value', 1, 'f'), 'INT': ('value', 1, 'i'), 'INT8': ('value', 1, 'b'), 'BOOLEAN': ('value', 1, '?'), 'FLOAT2': ('vector', 2, 'f'), 'FLOAT_VECTOR': ('vector', 3, 'f'), 'FLOAT_COLOR': ('color', 4, 'f'), 'BYTE_COLOR': ('color', 4, None), 'QUATERNION': ('value', 4, 'f'), 'FLOAT4': ('value', 4, 'f')}
FMT = {1: 'f32', 2: 'f32x2', 3: 'f32x3', 4: 'f32x4'}

MOVING = ('ARMATURE', 'CAST', 'CURVE', 'HOOK', 'LAPLACIANDEFORM', 'LATTICE', 'MESH_DEFORM', 'SHRINKWRAP', 'SIMPLE_DEFORM', 'SMOOTH', 'CORRECTIVE_SMOOTH', 'LAPLACIANSMOOTH', 'SURFACE_DEFORM', 'WARP', 'WAVE', 'DISPLACE')
MAKING = ('SUBSURF', 'MIRROR', 'ARRAY', 'SOLIDIFY', 'BEVEL', 'TRIANGULATE', 'EDGE_SPLIT')
# curves, surfaces and texts come a second time as instances of the mesh they evaluate to; Cycles draws only that one
NOT_DRAWN = ('EMPTY', 'CAMERA', 'SPEAKER', 'ARMATURE', 'LATTICE', 'LIGHT_PROBE', 'CURVE', 'SURFACE', 'FONT', 'GREASEPENCIL')

class Mesh:
    """One mesh of the package. `me` is looked up again every frame, nothing of Blender is kept."""
    texspace = grids = kind = quads = None; empty = False

def attr_ptr(me, name):
    a = me.attributes.get(name); return (ptr(a.data), a) if a is not None and len(a.data) else (None, a)

def normals_mode(me):
    """'FACE' all flat, 'POINT' vertex normals, 'CORNER' corner normals; Cycles follows Mesh::normals_domain() too."""
    return NORMALS[me.as_pointer()][0] if me.as_pointer() in NORMALS else me.normals_domain
NORMALS = {}      # meshes made by hayate_dice.py: mode and normals of the mesh they come from, as Cycles keeps them
def normals_ptr(me):
    if me.as_pointer() in NORMALS: return NORMALS[me.as_pointer()][1].ctypes.data
    return ptr(me.corner_normals if me.normals_domain == 'CORNER' else me.vertex_normals)

def view(p, dt, n):
    """numpy view on Blender memory (valid only until Blender changes the data)."""
    dt = np.dtype(dt); return np.frombuffer((ctypes.c_char*(n*dt.itemsize)).from_address(p), dt) if n else np.empty(0, dt)

def sphere_uv(p, cv, first):
    """The texture coordinates that Cycles makes up for the tangents of a mesh without any UV map: the directions of the vertices from the origin of the object, for every corner.
    A face across the seam of the sphere is unwrapped from its first corner. cv: vertex of every corner, first: first corner of its face."""
    x, y, z = p = np.asarray(p, 'f').reshape(-1, 3).T; l = np.sqrt((p*p).sum(0)); u = np.where((x == 0) & (y == 0), 0, np.arctan2(y, x)/(2*np.pi)%1)[cv]
    v = np.where(l > 0, 1-np.arccos(np.clip(z/np.where(l > 0, l, 1), -1, 1))/np.pi, 0)[cv]; return np.ascontiguousarray(np.stack([u-np.round(u-u[first]), v], 1).astype('f'))
def corner_info(me):
    s = np.empty(len(me.polygons), 'i4'); n = s.copy(); me.polygons.foreach_get('loop_start', s); me.polygons.foreach_get('loop_total', n); return np.array(view(ptr(me.loops), 'i4', len(me.loops))), np.repeat(s, n)
def ball_tangents(m, src, pos, out):
    uv = sphere_uv(pos, *m.corners); h = D.hy_tan_new(src, m.nt, cp(uv)); D.hy_tan_eval(h, src, cp(out)); D.hy_tan_free(h)
def uv_name(me, n):
    """Render UV map for an empty name, else the name when it exists."""
    if n: return n if n in me.uv_layers else None
    u = next((u for u in me.uv_layers if u.active_render), None); return u.name if u else None

def color_name(me, n):
    if n: return n if n in me.attributes else None
    i = me.color_attributes.render_color_index; return me.color_attributes[i].name if 0 <= i < len(me.color_attributes) else None

def pointiness(me):
    """Geometry > Pointiness of every vertex."""
    n = len(me.vertices); r = np.zeros(n, 'f4'); D.hy_pointiness(ptr(me.vertices), ptr(me.vertex_normals), n, ptr(me.edges), len(me.edges), cp(r)); return r

def normal_src(me, tris, tri_face, mode, pos=None):
    s = NormalSrc(); s.pos = pos or ptr(me.vertices); s.cv = ptr(me.loops); s.tris = tris; s.tri_face = tri_face; s.all_flat = mode == 'FACE'
    s.sharp = attr_ptr(me, 'sharp_face')[0] if mode != 'FACE' else None
    if mode == 'CORNER': s.cn = normals_ptr(me)
    elif mode == 'POINT': s.vn = normals_ptr(me)
    return s


def vertex_normals(v, P):
    """Mean of the unit normals of the triangles v (rows of vertex numbers) around every vertex, as Cycles makes them."""
    a = P[v[:, 0]]; g = np.cross(P[v[:, 1]]-a, P[v[:, 2]]-a); l = np.linalg.norm(g, axis=1); g /= np.where(l > 0, l, 1)[:, None]
    n = np.stack([np.bincount(v.ravel(), np.repeat(g[:, k], 3), len(P)) for k in range(3)], 1); l = np.linalg.norm(n, axis=1); return np.where(l[:, None] > 0, n/np.where(l > 0, l, 1)[:, None], (0, 0, 1)).astype('f')
def moved_normals(me, mode, pos):
    """Shading normals of a mesh whose vertices are at pos: Cycles makes vertex normals again from the triangles, corner normals get the change of the vertex normal."""
    tris = ptr(me.loop_triangles); nt = len(me.loop_triangles); s = normal_src(me, tris, ptr(me.loop_triangle_polygons), mode, cp(pos)); out = np.empty(nt*6, 'i2')
    if mode != 'FACE':
        c = view(ptr(me.loops), 'i4', len(me.loops)); v = c[view(tris, 'i4', nt*3)].reshape(-1, 3); n = vertex_normals(v, pos.reshape(-1, 3))
        if mode == 'POINT': s.vn = cp(n)
        else: k = view(normals_ptr(me), 'f4', len(c)*3).reshape(-1, 3); k = k+(n-vertex_normals(v, view(ptr(me.vertices), 'f', len(me.vertices)*3).reshape(-1, 3)))[c]; k = (k/np.maximum(np.linalg.norm(k, axis=1), 1e-20)[:, None]).astype('f'); s.cn = cp(k)
    D.hy_normals(s, nt, cp(out)); return out


def action_curves(ad):
    """All F-curves that can act on a datablock: action, NLA strips, drivers."""
    A = [ad.action] if ad.action else []; L = list(ad.drivers)
    for t in ad.nla_tracks: A += [x.action for x in t.strips if x.action]
    for a in A:
        for l in a.layers:
            for st in l.strips:
                for b in getattr(st, 'channelbags', ()): L += list(b.fcurves)
    return L


class Exporter:
    def __init__(o, a):
        o.mats_out = None; o.names = {}; o.flex = set(); o.cache_state = None; o.late = []; o.quick = None; o.objmat = set(); o.flip = 0; o.writer = None; o.write_error = None; o.work_time = []
        o.a = a; o.out = os.path.abspath(a.out); os.makedirs(os.path.join(o.out, 'frames'), exist_ok=True); o.s = bpy.context.scene; o.T = {}; o.meshes = []; o.key2mesh = {}; o.mats = []; o.mat_i = {}; o.trees = []; o.prev = None; o.prev_frame = None; o.cur = None; o.hint = set(x for x in (a.dynamic or '').split(',') if x); o.dyn = set(); o.rand = {}; o.warned = set(); o.frame_log = []; o.kelvin = None; o.lamp_list = []; o.has_lamps = False; o.prev_lamps = {}
        o.hook = None
        if a.hook:
            sp = importlib.util.spec_from_file_location('hayate_hook', a.hook); o.hook = importlib.util.module_from_spec(sp); sp.loader.exec_module(o.hook)
        for f in ('export_status.json',) if a.attach else ('scene.json', 'export_status.json', 'export_state.json'):
            p = os.path.join(o.out, f); os.path.exists(p) and os.remove(p)
        if not a.keep_frames:
            for f in os.listdir(os.path.join(o.out, 'frames')): os.remove(os.path.join(o.out, 'frames', f))
    def status(o, state, **k):
        p = os.path.join(o.out, 'export_status.json'); open(p+'.tmp', 'w', encoding='utf-8').write(json.dumps(dict(state=state, pid=os.getpid(), time=time.time(), **k), ensure_ascii=False))
        for i in range(200):                                   # Windows: 読まれている最中の置き換えは一瞬だけ失敗する
            try: os.replace(p+'.tmp', p); break
            except PermissionError:
                if i == 199: raise
                time.sleep(.01)
    def tick(o, k, t): d = time.perf_counter()-t; o.T[k] = o.T.get(k, 0)+d; return time.perf_counter()

    # ------------------------------------------------ scene state
    def sync_visibility(o):
        """Make the viewport depsgraph evaluate what a render would (in memory only)."""
        s = o.s; vl = bpy.context.view_layer; n = 0
        def walk(lc):
            nonlocal n
            if lc.exclude: return
            if lc.hide_viewport: lc.hide_viewport = False; n += 1
            if lc.collection.hide_viewport != lc.collection.hide_render: lc.collection.hide_viewport = lc.collection.hide_render; n += 1
            for c in lc.children: walk(c)
        walk(vl.layer_collection)
        import hayate_dice as DI; o.DI = DI; o.adapt = {}; o.where = {}; o.diced = {}; o.diced_tris = 0
        o.flex = set()                                                       # visibility may be animated: always evaluated, scan() leaves out what hide_render hides
        for c in bpy.data.collections:
            if c.hide_viewport != c.hide_render: c.hide_viewport = c.hide_render; n += 1
        here = {x.session_uid for x in vl.objects}; O = list(bpy.data.objects)      # not only those of the scene: a collection that is only instanced is not in it
        for ob in O:
            if ob.animation_data:
                o.flex.add(ob.session_uid)
                for c in action_curves(ob.animation_data):
                    if c.data_path == 'hide_viewport' and not c.mute: c.mute = True; n += 1
                if ob.hide_viewport: ob.hide_viewport = False; n += 1
            elif ob.hide_viewport != ob.hide_render: ob.hide_viewport = ob.hide_render; n += 1
            if ob.session_uid in here and ob.hide_get(): ob.hide_set(False); n += 1
            if ob.show_instancer_for_viewport != ob.show_instancer_for_render: ob.show_instancer_for_viewport = ob.show_instancer_for_render; n += 1
            for m in ob.modifiers:
                if m.show_viewport != m.show_render: m.show_viewport = m.show_render; n += 1
                for v, r in (('levels', 'render_levels'),):
                    if hasattr(m, r) and getattr(m, v) != getattr(m, r): setattr(m, v, getattr(m, r)); n += 1
            m = o.DI.wanted(ob)
            if m: o.adapt[ob.session_uid] = o.DI.prepare(s, ob, m); n += 1
        for p in {q.settings for ob in O for q in ob.particle_systems}:                 # number of particles and children as in a render
            for v, r in (('display_step', p.render_step), ('display_percentage', 100), ('child_percent', p.rendered_child_count), ('display_method', 'RENDER')):
                if getattr(p, v) != r and (v != 'display_method' or p.display_method == 'NONE'): setattr(p, v, r); n += 1
        o.culls = None; Images.limit = 0
        if s.render.use_simplify:                                            # what it does in a render; Blender itself only does the number of subdivisions and child particles
            q = s.render; c = s.cycles; q.simplify_subdivision, q.simplify_child_particles, q.simplify_volumes, q.use_simplify_normals = q.simplify_subdivision_render, q.simplify_child_particles_render, 1, False; n += 1
            if o.adapt:                                                      # Cycles does not limit adaptive subdivision: the limit goes into the other modifiers instead
                for ob in O:
                    for m in ob.modifiers:
                        if m.type in ('SUBSURF', 'MULTIRES') and ob.session_uid not in o.adapt: m.levels = min(m.levels, q.simplify_subdivision_render)
                q.simplify_subdivision = q.simplify_subdivision_render = 6
            Images.limit = 0 if c.texture_limit_render == 'OFF' else int(c.texture_limit_render)
            if c.use_camera_cull or c.use_distance_cull and c.distance_cull_margin: o.culls = (c.camera_cull_margin if c.use_camera_cull else None, c.distance_cull_margin if c.use_distance_cull and c.distance_cull_margin else None)
        if n: log('visibility: matched', n, 'viewport settings to the render settings')
        o.nobj = len(s.objects)
    def apply_layer(o):
        """What the view layer changes, done to the scene (in memory only). Its material override: see live()."""
        s = o.s; vl = bpy.context.view_layer; o.override = vl.material_override
        if vl.world_override: s.world = vl.world_override
        if not vl.use_sky: s.world = None
        if not vl.use_motion_blur: s.render.use_motion_blur = False
        o.without = {k for k, v in dict(solid=vl.use_solid, hair=vl.use_strand, volume=vl.use_volumes).items() if not v}
    def check_scene(o):
        s = o.s; bad = []; o.apply_layer()
        if s.render.use_multiview: bad.append('stereo (multiview)')
        if s.cycles.use_fast_gi: bad.append('fast GI')
        if s.render.use_border: log('note: the render border of the scene is ignored')
        if o.hook and o.offset(): bad.append('shutter position '+s.render.motion_blur_position+' with a hook')
        w = s.world
        if w:
            v = w.cycles_visibility
            if not all((v.diffuse, v.glossy, v.transmission, v.scatter)): bad.append('world ray visibility')
        if bad: raise Unsupported('scene settings: '+', '.join(bad))
        o.has_lamps = any(x.type == 'LIGHT' and (not x.hide_render or x.animation_data) for x in bpy.data.objects)

    # ------------------------------------------------ lamps
    def lamp_emission(o, ob, L):
        """Colour times strength of the lamp's node tree. Only an Emission shader with constant inputs."""
        if not getattr(L, 'use_nodes', False) or L.node_tree is None: return np.ones(3)
        def bad(n): raise Unsupported(f'lamp {ob.name}: node {n.name} ({n.type}) is not supported')
        def source(s):
            while s.links and s.links[0].is_valid and not s.links[0].is_muted:
                l = s.links[0]; n = l.from_node
                if n.mute: bad(n)
                if n.type == 'REROUTE': s = n.inputs[0]; continue
                return l.from_socket, n
            return s, None
        out = L.node_tree.get_output_node('CYCLES')
        if out is None or not out.inputs['Surface'].links: return np.zeros(3)
        _, e = source(out.inputs['Surface'])
        if e is None: return np.zeros(3)
        if e.type != 'EMISSION': bad(e)
        def value(sock, color):
            s, n = source(sock)
            if n is not None and n.type not in ('RGB', 'VALUE', 'BLACKBODY'): bad(n)
            if n is not None and n.type == 'BLACKBODY':
                if not color: bad(n)
                if o.kelvin is None: o.kelvin = bpy.data.lights.new('__hayate_kelvin__', 'POINT'); o.kelvin.use_temperature = True
                o.kelvin.temperature = float(value(n.inputs[0], False)); return np.array(o.kelvin.temperature_color[:3], 'f8')
            v = s.default_value
            if not hasattr(v, '__len__'): return np.full(3, v) if color else float(v)
            v = np.array(v[:3], 'f8'); return v if color else float(.2126*v[0]+.7152*v[1]+.0722*v[2])
        return value(e.inputs['Color'], True)*value(e.inputs['Strength'], False)
    def lamp_records(o):
        out = []
        for ob, m, by_parent in o.lamp_list:
            E = ob.evaluated_get(o.dg); L = E.data; c = L.cycles; n = ob.name
            if c.is_portal: raise Unsupported(f'lamp {n}: portal')
            if c.is_caustics_light and all(any(getattr(x.cycles, k) for x in bpy.data.objects if x.type == 'MESH') for k in ('is_caustics_caster', 'is_caustics_receiver')): raise Unsupported(f'lamp {n}: shadow caustics')
            ll = E.light_linking
            if ll.receiver_collection or ll.blocker_collection: raise Unsupported(f'lamp {n}: light linking')
            color = np.array(L.color[:3], 'f8')
            if L.use_temperature: color = color*np.array(L.temperature_color[:3], 'f8')
            S = color*L.energy*2.0**L.exposure*o.lamp_emission(ob, L)
            d = dict(name=n, type=L.type, m=[float(x) for x in np.ravel(m)], strength=[float(x) for x in S], normalize=bool(L.normalize), cast_shadow=bool(L.use_shadow), mis=bool(c.use_multiple_importance_sampling), max_bounces=int(c.max_bounces),
                     camera=bool(E.visible_camera), diffuse=bool(E.visible_diffuse), glossy=bool(E.visible_glossy), transmission=bool(E.visible_transmission), volume=bool(E.visible_volume_scatter), catcher=bool(E.is_shadow_catcher or by_parent))
            if L.type in ('POINT', 'SPOT'): d.update(radius=L.shadow_soft_size, soft_falloff=bool(L.use_soft_falloff))
            if L.type == 'SPOT': d.update(spot_size=L.spot_size, spot_blend=L.spot_blend)
            if L.type == 'AREA':
                if L.spread < math.radians(1): raise Unsupported(f'lamp {n}: area spread below 1 degree is not supported')
                d.update(shape=L.shape, size=L.size, size_y=L.size_y, spread=L.spread)
            if L.type == 'SUN': d['angle'] = L.angle
            out.append(d)
        return out
    def shutter_table(o):
        """Camera::device_update(): from a random number to a time, for a shutter that opens and closes gradually. None if it does not."""
        c = o.s.render.motion_blur_shutter_curve; c.initialize(); y = [c.evaluate(c.curves[0], i/256) for i in range(257)]
        if all(abs(v-1) <= 1e-6 for v in y): return None
        def at(x): x = min(max(x, 0), 1)*257-1; i = int(x); return y[256] if i >= 256 else (0. if i < 0 else y[i])+(x-i)*(y[i+1]-(0. if i < 0 else y[i]))
        a = np.cumsum([0.]+[abs(at(i/254)) for i in range(255)]); a = a/a[-1] if a[-1] else a; a[-1] = 1.; T = []
        for i in range(256): x = (i+.5)/256; k = int(np.searchsorted(a, x, 'right'))-1; T.append((k+(x-a[k])/(a[k+1]-a[k]))/256 if k < 255 else 1.)
        return T
    def offset(o):
        """From the frame to the middle of the shutter. Cycles puts everything that has a place there, but takes materials, the world and the settings of the camera from the frame itself."""
        r = o.s.render; return dict(START=.5, END=-.5).get(r.motion_blur_position, 0.)*r.motion_blur_shutter if r.use_motion_blur else 0.
    def set_frame(o, f, middle=True):
        t = time.perf_counter(); q = o.offset() if middle else 0.
        if o.hook: o.hook.set_frame(f)
        elif q: w = math.floor(f+q); o.s.frame_set(int(w), subframe=float(f+q-w))
        else: o.s.frame_set(f)
        t = o.tick('set_frame', t); n = len(o.s.objects); a = np.empty(n, bool); b = np.empty(n, bool); o.s.objects.foreach_get('hide_render', a); o.s.objects.foreach_get('hide_viewport', b)
        for i in np.flatnonzero(a != b) if (a != b).any() else ():
            x = o.s.objects[int(i)]; v = bool(a[i]) and x.session_uid not in o.flex
            if x.hide_viewport != v: x.hide_viewport = v
        o.dg = bpy.context.evaluated_depsgraph_get(); o.tick('depsgraph', t); o.cur = f

    # ------------------------------------------------ materials
    def material(o, m):
        k = m.as_pointer() if m else 0
        if k in o.mat_i: return o.mat_i[k]
        if m is None:                                                        # Cycles default surface: Principled BSDF as a new node
            m = bpy.data.materials.new('__default__'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); b = nt.nodes.new('ShaderNodeBsdfPrincipled'); nt.links.new(b.outputs[0], nt.nodes.new('ShaderNodeOutputMaterial').inputs[0])
        m = m.original if m.is_evaluated else m
        if m.node_tree is None: raise Unsupported(f'material {m.name}: no node tree')
        t = Tree(m.node_tree, out_material, m.name, o.images.add); out = t.active
        c = props(m.cycles); d = dict(name=m.name, tree=t.tree, transparent_shadow=m.use_transparent_shadow, cycles=c)
        import hayate_world as W; g = W.glow(t.tree, c.get('emission_sampling', 'AUTO'))
        if g: d['glow'] = g
        if out and out.inputs['Displacement'].is_linked: d['displacement'] = m.displacement_method
        for x in t.tree['nodes']:                                            # one value per instance: number of its column in the frame's table
            q = x['props']; y = (q.get('attribute_type', 'GEOMETRY'), q.get('attribute_name'))
            if x['type'] == 'ATTRIBUTE' and y[0] != 'GEOMETRY' and y[1]:
                if d.get('displacement', 'BUMP') != 'BUMP': raise Unsupported(f'{m.name}/{x["name"]}: attribute type {y[0]} with displacement')
                y in o.inst_attrs or o.inst_attrs.append(y); q['instance_slot'] = o.inst_attrs.index(y)
        o.mat_i[k] = o.mat_i[m.as_pointer()] = len(o.mats); o.mats.append(d); o.trees.append(t); d['_needs'] = needs(t.tree, m.name); d['_moves'] = moves(t, animated(m.node_tree)) if d.get('displacement', 'BUMP') != 'BUMP' else None; return o.mat_i[k]

    # ------------------------------------------------ instances
    def object_check(o, ob, parent=None):
        n = ob.name
        ll = ob.light_linking
        if ll.receiver_collection or ll.blocker_collection: raise Unsupported(f'object {n}: light linking')
        q = (round(ob.shadow_terminator_geometry_offset, 6), round(ob.shadow_terminator_shading_offset, 6))
        if o.term is None: o.term = q
        elif q != o.term: raise Unsupported(f'object {n}: shadow terminator offsets differ between objects ({q} and {o.term})')
        if (ob.is_shadow_catcher or parent and parent.is_shadow_catcher) and (ob.type == 'VOLUME' or any(q.material and q.material.node_tree and any(x.type == 'OUTPUT_MATERIAL' and x.inputs['Volume'].is_linked for x in q.material.node_tree.nodes) for q in ob.material_slots)): raise Unsupported(f'object {n}: shadow catcher with a volume')
    def ray_hidden(o, ob, parent=None):
        """HY_VIS_* bits of the rays that do not see the object, HOLDOUT and CATCHER. An instance takes HOLDOUT, and what its collection says, from the object that makes it."""
        q = parent or ob; vl = bpy.context.view_layer; h = 0
        for x in (ob, parent) if parent else (ob,): h |= sum(b for v, b in VISIBLE.items() if not getattr(x, v))
        if ob.is_shadow_catcher or parent and parent.is_shadow_catcher: h |= CATCHER
        return h | (HOLDOUT if q.is_holdout or q.original.holdout_get(view_layer=vl) else 1 if q.original.indirect_only_get(view_layer=vl) else 0)
    def reachable(o):
        """Objects that this scene can draw: its own, and every object its depsgraph holds (instanced collections, objects that geometry nodes read). Objects of other scenes in the file do not count, as in Cycles."""
        dg = getattr(o, 'dg', None) or bpy.context.evaluated_depsgraph_get(); seen = {}
        for x in [*o.s.objects, *(i.original for i in dg.ids if isinstance(i, bpy.types.Object))]: seen.setdefault(x.session_uid, x)
        return list(seen.values())
    def cuts_out(o):
        """Can something in the scene cut a hole into the picture?"""
        return any(n['type'] == 'HOLDOUT' for m in o.mats for n in m['tree']['nodes']) or any(x.type != 'LIGHT' and (o.ray_hidden(x) & HOLDOUT or x.animation_data and any(c.data_path == 'is_holdout' for c in action_curves(x.animation_data))) for x in o.reachable())
    def catches(o):
        """Is something in the scene a shadow catcher, or will it be?"""
        return any(x.type != 'LIGHT' and (x.is_shadow_catcher or x.animation_data and any(c.data_path == 'is_shadow_catcher' for c in action_curves(x.animation_data))) for x in o.reachable())
    def catching(o):
        """Names of the materials on shadow catchers. Rays stop in their holes: what is seen through one belongs to the shadow."""
        q = [x for x in o.reachable() if x.type != 'LIGHT' and (x.is_shadow_catcher or x.animation_data and any(c.data_path == 'is_shadow_catcher' for c in action_curves(x.animation_data)))]
        if any(x.instance_type != 'NONE' or any(m.type == 'NODES' for m in x.modifiers) or x.is_instancer for x in q): return sorted(m['name'] for m in o.mats)      # it can make anything
        have = {m['name'] for m in o.mats}; return sorted(have & {y.material.name for x in q for y in x.material_slots if y.material})
    def object_state(o):
        """What decides which objects are drawn and with which data; equal state = same instance list, only transforms and colours differ."""
        S = o.s.objects; n = len(S); h = np.empty(n, bool); u = np.empty(n, 'i4'); S.foreach_get('hide_render', h); vis = np.empty((len(VISIBLE)+2, n), bool); [S.foreach_get(v, vis[j]) for j, v in enumerate((*VISIBLE, 'is_holdout', 'is_shadow_catcher'))]; S.foreach_get('session_uid', u); D_ = o.dg.objects; v = tuple([x.original.session_uid for x in D_])          # evaluated copies have no session_uid of their own
        e = np.empty(len(D_), bool); D_.foreach_get('hide_render', e); return (h.tobytes(), u.tobytes(), v, e.tobytes(), tuple([x.data.session_uid if x.data else 0 for x in S]), tuple([c.hide_render for c in bpy.data.collections]), tuple([(sl.material.session_uid if sl.material else 0) for x in sorted(o.objmat, key=lambda x: x.session_uid) for sl in x.material_slots]), vis.tobytes())
    def scan_fast(o, st):
        """The same without a python loop over all instances. Only when nothing but transforms and colours can differ from the last full scan."""
        q = o.quick
        if q is None or q['state'] != st: return None
        n = len(o.dg.objects); M = np.empty(n*16, 'f'); C = np.empty(n*4, 'f'); P_ = np.empty(n, 'i4'); o.dg.objects.foreach_get('matrix_world', M); o.dg.objects.foreach_get('color', C); o.dg.objects.foreach_get('pass_index', P_); at = q['at']
        R = q['R'].copy(); R['tfm'] = M.reshape(n, 4, 4).transpose(0, 2, 1)[at, :3].reshape(-1, 12); R['color'] = C.reshape(n, 4)[at]; R['object_index'] = P_[at]; live = {}; mi = q['mi']; seen = {}
        for g, (org, own) in q['first'].items():
            ob = org.evaluated_get(o.dg)
            if own and o.geometry_key(ob, False, None, seen)[0] != g: return None
            live[g] = o.live(g, ob)
        o.lamp_list = [(x, np.array(x.evaluated_get(o.dg).matrix_world)[:3], False) for x in q['lamps']]
        return R, mi, q['keys'], live
    who = {}; motion = False; inst_attrs = []; vols = {}; volbox = {}; flows = False
    def scan(o, hidden=False):
        """Instances of the current frame -> record array, mesh datablock per package mesh. hidden: also what is hidden now but animated (may appear later)."""
        st = o.object_state(); F = None if hidden or o.culls else o.scan_fast(st); box = []; o.box = box
        if F: return F
        if o.cache_state != (st[1], st[4], st[6], st[7]): o.obcache.clear(); o.cache_state = (st[1], st[4], st[6], st[7])           # an object got other data or other materials
        o.quick = None; no = len(o.objmat); cache = o.obcache; dupli = False; first = {}
        n = 0; R = np.zeros(o.cap if hasattr(o, 'cap') else 1024, INST); live = {}; keys = []; M = np.empty((len(R), 3, 4), 'f'); mi = []; pi = []; par = []; hid = []; rnd = []; col = []; frame_seen = {}; lamps = []
        def one(i, ob, ty, hair):
            nonlocal n, M, dupli
            if ty in NOT_DRAWN or o.without and o.left_out(ob, ty, hair): return
            inst = i.is_instance; dupli |= inst; k = ob.original.session_uid
            if not inst and ob.parent and ob.parent.instance_type in ('VERTS', 'FACES'): dupli = True; return      # the original of such copies is not in a render
            if inst:
                if (ob.hide_render or i.parent.hide_render) and not hidden: return
                k = (k, i.parent.original.session_uid, tuple(i.persistent_id))
            elif k in o.flex and not hidden and ob.hide_render: return
            if hair: k = (k, 'hair'); dupli = True
            c = cache.get(k)
            if c is None or c[2]:                                            # c[2]: data can be re-created every frame
                nm = o.names[k] = ob.name; o.who[k] = (ob.original, i.parent.original if inst else None, i.particle_system.settings.original if inst and i.particle_system else None)
                if ty == 'LIGHT': cache.pop(k, None); lamps.append((ob.original, np.array(i.matrix_world)[:3], inst and i.parent.is_shadow_catcher)); return
                if ty not in ('MESH', 'META', 'VOLUME', 'CURVES', 'POINTCLOUD'):
                    raise Unsupported(f'object {nm}: type {ty}')
                if k not in o.checked: o.object_check(ob, i.parent if inst else None); o.checked.add(k)
                g, own = o.geometry_key(ob, inst, i, frame_seen) if not hair else (('hair', ob.original.session_uid, *o.object_mats(ob, inst)), True)
                h = i.random_id & 0xFFFFFFFF if inst else object_random(nm); c = (g, uint_to_float(h), own, ob.pass_index, i.persistent_id[0] if inst and i.particle_system and i.persistent_id[0] < len(i.particle_system.particles) else 0, o.ray_hidden(ob, i.parent if inst else None)); cache[k] = c
            g = c[0]
            if g not in live: live[g] = o.live(g, ob); first[g] = (ob.original, c[2])
            elif c[2]: dupli = True                                      # several objects with re-created data: no fast scan
            if n == len(M): M = np.concatenate([M, np.empty_like(M)])
            M[n] = np.asarray(i.matrix_world)[:3]; o.culls and box.append((np.array([c[:] for c in ob.bound_box], 'f8')@M[n, :, :3].T+M[n, :, 3], ob.original.cycles)); mi.append(g); rnd.append(c[1]); pi.append(c[3]); par.append(c[4]); hid.append(c[5]); col.append(ob.color[:]); keys.append(k); n += 1
        for i in o.dg.object_instances:
            ob = i.object; ty = ob.type
            for hair in ((False,) if i.show_self else ())+((True,) if i.show_particles and ty == 'MESH' and len(ob.particle_systems) and HC.systems(ob) else ()): one(i, ob, ty, hair)
        for u in o.adapt:
            if u not in o.where and (x := [M[j].copy() for j, g in enumerate(mi) if g[0] == 'ad' and g[1] == u]): o.where[u] = x
        o.lamp_list = lamps; o.cap = max(1024, n); R = np.zeros(n, INST); R['random'] = rnd; R['object_index'] = pi; R['pad'][:, 0] = par; R['pad'][:, 1] = hid; R['color'] = np.array(col, 'f').reshape(n, 4); R['tfm'] = M[:n].reshape(n, 12)
        if not dupli and not hidden and not o.culls:
            w = {x: j for j, x in enumerate(st[2])}; o.quick = dict(state=st if len(o.objmat) == no else o.object_state(), at=np.array([w[k] for k in keys], 'i8'), R=R.copy(), mi=mi, keys=keys, first=first, lamps=[x[0] for x in lamps])
        return R, mi, keys, live
    override = None; without = ()
    def left_out(o, ob, ty, hair): return ('hair' if hair or ty == 'CURVES' else 'volume' if ty == 'VOLUME' or VG.smoke_modifier(ob) else 'solid' if ty in ('MESH', 'META') else '') in o.without
    def culled(o, cam, c):
        """BlenderObjectCulling::test(): the instances that Simplify leaves out, by their boxes in the picture and their distance."""
        kind = c.get('lens_kind', 0)
        if kind > 1: return np.zeros(len(o.box), bool)
        m = np.array(cam.matrix_world, 'f8'); m[:, :3] /= np.linalg.norm(m[:3, :3], axis=0); far, near = cam.data.clip_end, cam.data.clip_start; vp = c['viewplane']; margin, dist = o.culls; W = np.linalg.inv(m); out = np.zeros(len(o.box), bool)
        for j, (P, q) in enumerate(o.box):
            byc = margin is not None and q.use_camera_cull; byd = dist is not None and q.use_distance_cull
            if not (byc or byd): continue
            hit = []
            if byc:
                v = P@W[:3, :3].T+W[:3, 3]; z = -v[:, 2]; d = 1 if kind else np.where(np.abs(z) > 1e-30, z, 1e-30); x, y = (v[:, 0]/d-vp[0])/(vp[1]-vp[0]), (v[:, 1]/d-vp[2])/(vp[3]-vp[2]); cz = (1 if kind else far)*(z-near)/(far-near); b = cz < 0; x, y = np.where(b, 1-x, x), np.where(b, 1-y, y)
                hit.append(bool((cz < -margin).all() or x.min() >= 1+margin or y.min() >= 1+margin or x.max() <= -margin or y.max() <= -margin))
            if byd: e = m[:3, 3]; hit.append(bool(((e-np.clip(e, P.min(0), P.max(0)))**2).sum() > dist*dist))
            out[j] = all(hit)
        return out
    def live(o, g, ob):
        """What must be known about a geometry after the instance iterator is gone (its objects are temporary): mesh or curve object, name, original, material slots."""
        mesh = ob.type == 'MESH'; me = ob.data if mesh else None; L = dict(me=me, name=ob.name, org=ob.original, ob=None if mesh else ob.original.evaluated_get(o.dg))
        if g[0] in ('hair', 'curves'): L['me'] = None; L['hair'] = ob.original if g[0] == 'hair' else ob.data; L['name'] += ' (hair)'*(g[0] == 'hair')
        if g not in o.key2mesh:
            sl = ob.material_slots; dm = ob.data.materials; L['slots'] = [sl[i].material if i < len(sl) and (sl[i].link == 'OBJECT' or i >= len(dm)) else dm[i] for i in range(max(len(sl), len(dm)))] or [None]
            if o.override: L['slots'] = [o.override]*len(L['slots'])
        if g[0] == 'vol': L['me'] = L['ob'] = None; L['vol'] = o.volume(g, ob, L)
        return L
    def volume(o, g, ob, L):
        """The grids of a Volume object or a gas domain in this frame, for a box that stands in for its mesh (volume_grids.package). Between two frames: those of the frame."""
        r = o.vols.get(g)
        if r is None:
            J = [o.mats[o.material(x)] for x in L['slots'][:1]]; r = o.vols[g] = dict(names=sorted({n for d in J for n in VG.names_read(d['tree'])}), pad=2 if J[0]['cycles'].get('volume_interpolation') == 'CUBIC' else 1, me=None, frame=None, key=None)
            if any(l[3] == 'Surface' for d in J for l in d['tree']['links']): raise Unsupported(f'{ob.name}: a volume object with a surface shader')
            for d in J: d['grids'] = sorted({*d.get('grids', ()), *r['names'], *['*velocity']*o.blurs()})
        if r['frame'] is not None and r['frame'] == o.cur or o.cur is None and r['key']: return r
        V = ob.data if ob.type == 'VOLUME' else None; m = o.s.render; blur = dict(on=ob.original.cycles.use_motion_blur, seconds=m.motion_blur_shutter*m.fps_base/m.fps) if o.blurs() else None; key = (V.grids.frame_filepath, V.render.clipping, V.render.space, *((V.velocity_scale, V.velocity_unit, V.velocity_grid, *blur.values()) if blur else ())) if V and ob.original.type == 'VOLUME' and not ob.modifiers and V.filepath else object()
        if key != r['key']:
            try:
                q = VG.grids_of(ob, o.dg, r['names'], blur)
                if q is not None and q.has_velocity and m.use_motion_blur and not blur and not o.a.allow_object_motion: raise Unsupported(f'{ob.name}: motion blur of a volume that brings velocities, with a hook')
                r['corners'], r['blocks'] = VG.package(q or VG.VolumeData({}, 0, False), r['pad'], r['names'], o.s.cycles.volume_biased)
            except VG.UnsupportedVolume as e: raise Unsupported(f'{ob.name}: {e}')
            r['hash'] = np.array(o.hash_many([[(b['name'], b['data'].ctypes.data, b['data'].nbytes) for b in r['blocks']]])[0]+[D.hy_hash(cp(m), m.nbytes) for m in [np.stack([b['m'] for b in r['blocks']]).astype('f4')]], 'u8'); r['space'] = V is not None and V.render.space == 'OBJECT'
            b = np.array([c[:] for c in ob.bound_box], 'f8'); r['tex'] = (tuple((b.max(0)-b.min(0))/2), tuple((b.max(0)+b.min(0))/2)) if V else (tuple(ob.data.texspace_size), tuple(ob.data.texspace_location))      # what Generated coordinates refer to
            r['fresh'] = True; r['key'] = key; o.flows |= any(b['name'] == '*velocity' for b in r['blocks'])
        r['frame'] = o.cur; return r
    def volume_mesh(o, r, name):
        if r['me'] is None:
            me = r['me'] = bpy.data.meshes.new('__hayate_vol_'+name); me.from_pydata(r['corners'].tolist(), [], VG.BOX); me.use_auto_texspace = False; r['fresh'] = True
        if r['fresh']: me = r['me']; me.vertices.foreach_set('co', r['corners'].ravel()); me.texspace_size, me.texspace_location = r['tex']; me.update(); r['fresh'] = False
        o.volbox[r['me'].as_pointer()] = r; return r['me']
    def grid_table(o, r, put):
        z = np.array(r['tex'][0], 'f'); z = np.where(z != 0, .5/np.where(z != 0, z, 1), 0); return dict(space=bool(r['space']), tex=[*z.tolist(), *(np.array(r['tex'][1], 'f')*z-.5).tolist()], blocks=[dict(name=b['name'], dims=[int(x) for x in b['dims']], format=b['format'], channels=b['channels'], alpha=b.get('alpha', False), m=[float(x) for x in b['m'].ravel()], offset=put(b['data'])) for b in r['blocks']])
    def geometry_key(o, ob, inst, i, seen):
        """Key of the geometry that stays the same over the frames. Second value: look it up again every frame."""
        mk = o.object_mats(ob, inst); org = ob.original
        if ob.type == 'VOLUME' or VG.smoke_modifier(ob): return ('vol', org.session_uid, mk), True
        if org.session_uid in o.adapt and ob.type == 'MESH': return ('ad', org.session_uid, mk), True
        if ob.type in ('CURVES', 'POINTCLOUD'):
            p = ob.data.as_pointer()
            if p not in seen: u = (i.parent if inst else ob).original.session_uid; seen[p] = ('curves', u, sum(1 for v in seen.values() if v[0] == 'curves' and v[1] == u), mk)
            return seen[p], True
        if ob.type != 'MESH': return ('ob', org.session_uid, mk), True
        if org.type == 'MESH' and org.data is not None and not org.modifiers and not org.data.shape_keys: return ('me', org.data.session_uid, mk), False
        p = ob.data.as_pointer()
        if p not in seen: u = (i.parent if inst else ob).original.session_uid; seen[p] = ('ev', u, sum(1 for v in seen.values() if v[0] == 'ev' and v[1] == u), mk)
        return seen[p], True
    def object_mats(o, ob, inst):
        mats = tuple((sl.material.original.as_pointer() if sl.material else 0, sl.link) for sl in ob.material_slots); objmat = any(m[1] == 'OBJECT' for m in mats); objmat and not inst and o.objmat.add(ob.original); return tuple(m[0] for m in mats) if objmat else ()

    # ------------------------------------------------ hair (curves.py)
    def strands(o, m, lv):
        """Keys, segments and attributes of a hair geometry now."""
        x = o.strcache.get(m.key)
        if x and o.cur is not None and x[0] == o.cur: return x[1]
        need = set().union(*[o.mats[i]['_needs'] for i in m.materials]); miss = lambda q: o.missing(m.name, q); shape = o.s.cycles_curves.shape; D_ = lv['hair']
        try: s = HC.from_particles(D_.evaluated_get(o.dg), need, shape, len(m.materials), miss) if m.key[0] == 'hair' else HC.from_points(D_, need, miss) if isinstance(D_, bpy.types.PointCloud) else HC.from_curves(D_, need, shape, miss)
        except HC.UnsupportedHair as e: raise Unsupported(f'{m.name}: {e}')
        s.mat = np.clip(s.mat, 0, len(m.materials)-1).astype('u2'); o.strcache[m.key] = (o.cur, s); return s
    def hair_sources(o, s): return [('position', s.keys.ctypes.data, s.keys.nbytes), ('segments', s.seg.ctypes.data, s.seg.nbytes), ('mat', s.mat.ctypes.data, s.mat.nbytes)]+[(q, a.ctypes.data, a.nbytes) for q, (a, _, _) in s.streams.items()]
    def static_hair(o, g, lv, name):
        m = Mesh(); m.key = g; m.name = name; m.index = len(o.meshes); m.dynamic = False; m.streams = {}; m.tan = {}; m.src = []; m.tans = []; m.disp = []; m.mode = 'HAIR'; m.materials = [o.material(x) for x in lv['slots']]; m.mat_names = [o.mats[i]['name'] for i in m.materials]
        s = o.strands(m, lv); m.nv, m.nt, m.nl, m.npoly = len(s.keys), len(s.seg), 0, 0; m.kind = s.kind; m.quads = 1 << min(max(o.s.cycles_curves.subdivisions, 1), 16)
        if m.quads > 16: raise Unsupported(f'{name}: more than 4 curve subdivisions')
        if m.nt == 0: m.empty = True; return m
        for u in np.unique(s.mat):
            d = o.mats[m.materials[int(u)]]
            if any(l[3] == 'Volume' for l in d['tree']['links']): raise Unsupported(f'{name}: volume on hair')
            if d.get('displacement', 'BUMP') != 'BUMP': raise Unsupported(f'{name}: displacement on hair')
            if m.kind == 'points' and any(n['type'] == 'BSDF_HAIR_PRINCIPLED' for n in d['tree']['nodes']): raise Unsupported(f'{name}: Principled Hair on a point cloud')      # a point has no direction: Cycles sends rays nowhere
        P_ = s.keys[:, :3]; r = np.abs(s.keys[:, 3:]).max(); m.bounds = [(P_.min(0)-r).tolist(), (P_.max(0)+r).tolist()]
        o.put(m, 'pos', s.keys, 'f32x4', 'POINT'); o.put(m, 'idx', s.seg, 'u32x3', 'TRI'); o.put(m, 'mat', s.mat, 'u16', 'TRI')
        for q, (a, f, d) in s.streams.items(): o.put(m, q, a, f, d)
        L = o.hair_sources(s); m.arrays = [x[0] for x in L]; m.hash = o.hash_many([L])[0]; return m
    def compare_hair(o, m, lv):
        s = o.strands(m, lv); L = o.hair_sources(s)
        if (len(s.keys), len(s.seg)) != (m.nv, m.nt) or [x[0] for x in L] != m.arrays: raise Unsupported(f'{m.name}: the number of strands or keys changes at frame {o.cur} ({m.nv} -> {len(s.keys)})')
        h = o.hash_many([L])[0]; m.now = h; m.now_frame = o.cur; d = {n for n, x, y in zip(m.arrays, h, m.hash) if x != y}
        for q in d-{'position'}:                                             # lengths change by rounding when hair moves; anything else has to stay
            a = s.streams.get(q); z = m.streams.get(q)
            if a is None: raise Unsupported(f'{m.name}: {q} changes at frame {o.cur} (only positions may be animated)')
            b = np.fromfile(os.path.join(o.out, 'geometry.bin'), 'f4', a[0].size, offset=z['offset'])
            if np.abs(a[0].ravel()-b).max() > .01*max(np.abs(b).max(), 1e-6): raise Unsupported(f'{m.name}: {q} changes at frame {o.cur} (only positions may be animated)')
        return 'position' in d

    # ------------------------------------------------ meshes
    def open_mesh(o, lv):
        """Evaluated mesh datablock of a geometry (curves etc. are converted like Cycles does)."""
        if 'vol' in lv: return o.volume_mesh(lv['vol'], lv['name']), None
        u = lv['org'].session_uid
        if u in o.adapt and lv['me'] is not None:
            if u in o.diced: return o.diced[u].follow(lv['me']), None
            o.need_edges = {'island'} if any('island' in o.mats[o.material(x)]['_needs'] for x in lv.get('slots', ())) else set(); d = o.diced[u] = o.DI.Diced(o, lv['name'], lv['me'], o.adapt[u], o.where[u]); return d.me, None
        if lv['me'] is not None: return lv['me'], None
        ob = lv['ob']; return ob.to_mesh(preserve_all_data_layers=True, depsgraph=o.dg), ob
    def sources(o, me, m):
        """All arrays the package data of this mesh depends on: (name, address, bytes). Position first."""
        nv = len(me.vertices); nl = len(me.loops); L = [('position', ptr(me.vertices), nv*12), ('corner_vert', ptr(me.loops), nl*4)]
        for nm, sz in m.src:
            p, a = attr_ptr(me, nm); L.append((nm, p, len(a.data)*sz if p else 0))
        r = o.volbox.get(me.as_pointer())
        if r: L.append(('grids', r['hash'].ctypes.data, r['hash'].nbytes))
        return L
    def static_mesh(o, g, lv, name):
        if 'hair' in lv: return o.static_hair(g, lv, name)
        me, tmp = o.open_mesh(lv); m = Mesh(); m.key = g; m.name = name; nv = len(me.vertices); me.calc_loop_triangles(); nt = len(me.loop_triangles)
        m.nv, m.nt, m.nl, m.npoly = nv, nt, len(me.loops), len(me.polygons); m.index = len(o.meshes); m.dynamic = False; m.streams = {}; m.tan = {}
        ms = [o.material(x) for x in lv['slots']]
        m.mat_names = [o.mats[i]['name'] for i in ms]
        if nt == 0 or 'vol' in lv and not lv['vol']['names']: m.empty = True;      # Cycles builds nothing for a volume whose shader reads no grid
        if m.empty: tmp and tmp.to_mesh_clear(); return m
        tris = ptr(me.loop_triangles); tf = ptr(me.loop_triangle_polygons); pos = ptr(me.vertices); cv = ptr(me.loops); m.mode = normals_mode(me)
        idx = np.empty(nt*3, 'u4'); D.hy_tri_index(cv, tris, nt, cp(idx)); m.idx_hash = D.hy_hash(cp(idx), idx.nbytes)
        mat = np.empty(nt, 'u2'); bad = D.hy_tri_mat(tf, attr_ptr(me, 'material_index')[0], nt, len(ms), cp(mat)); bad and log(f'note: {name}: {bad} triangles point to a missing material slot (clamped like Cycles)')
        used = np.unique(mat); m.materials = ms; need = set().union(*[o.mats[ms[int(u)]]['_needs'] for u in used])
        for u in used:                                                       # a volume reads an attribute instead of its own value where the mesh has one
            for x in o.mats[ms[int(u)]]['tree']['nodes']:
                for a in ('Density Attribute', 'Color Attribute', 'Temperature Attribute') if x['type'] == 'PRINCIPLED_VOLUME' else ():
                    if me.attributes.get(x['ins'].get(a) or ''): raise Unsupported(f'{name}: the volume varies in space (attribute {x["ins"][a]})')
        bb = np.empty(6, 'f'); D.hy_bounds(pos, nv, cp(bb)); m.bounds = [bb[:3].tolist(), bb[3:].tolist()]
        if any(l[3] == 'Volume' for u in used for l in o.mats[ms[int(u)]]['tree']['links']):   # Generated coordinates inside of a volume, ATTR_STD_GENERATED_TRANSFORM
            z = np.array(me.texspace_size, 'f'); z = np.where(z != 0, .5/np.where(z != 0, z, 1), 0); m.texspace = [z.tolist(), (np.array(me.texspace_location, 'f')*z-.5).tolist()]
        if 'vol' in lv:
            q = Mesh(); q.streams = {}; m.grids = o.grid_table(lv['vol'], lambda a: (o.put(q, 'g', a, '', ''), q.streams['g']['offset'])[1])
        o.put(m, 'pos', view(pos, 'f', nv*3), 'f32x3', 'POINT'); o.put(m, 'idx', idx, 'u32x3', 'TRI'); o.put(m, 'mat', mat, 'u16', 'TRI')
        m.disp = [int(u) for u in used if o.mats[ms[int(u)]]['_moves']]
        if m.disp:                                                           # vertices move along the vertex normal, or the normal of the first corner that uses them
            m.dcorner = first_corners(idx, mat, m.disp, nv); o.put(m, 'dvtx', m.dcorner, 'u32', 'POINT'); o.put(m, 'dnrm', displace_normals(me, m.mode, ptr(me.loop_triangles), m.dcorner), 'f32x3', 'POINT')
        src = normal_src(me, tris, tf, m.mode); nrm = np.empty(nt*6, 'i2'); D.hy_normals(src, nt, cp(nrm)); o.put(m, 'nrm', nrm, 'snorm16x2', 'CORNER'); m.src = []; m.tans = []
        for nm in ('material_index', 'sharp_face', 'sharp_edge', 'custom_normal'):
            a = me.attributes.get(nm)
            if a is not None: m.src.append((nm, {'INT': 4, 'BOOLEAN': 1, 'INT16_2D': 4, 'FLOAT_VECTOR': 12}[a.data_type]))
        for q in sorted(need-{'nrm'}):
            if q == 'island':
                v = np.empty(nt, 'f'); D.hy_islands(ptr(me.edges), len(me.edges), nv, cv, tris, nt, cp(v)); o.put(m, 'island', v, 'f32', 'TRI'); continue
            if q == 'attr:pointiness':
                if g[0] == 'ad': raise Unsupported(f'{name}: Pointiness with adaptive subdivision')      # Cycles 5.2 reads memory that it has not written yet: other values in every render
                if 'vol' not in lv: o.put(m, q, pointiness(me), 'f32', 'POINT')
                continue
            if q == 'attr:generated' and 'vol' in lv: continue                       # only inside of the volume: a transform, not an attribute
            if q == 'attr:generated': o.put(m, q, o.generated(lv, me), 'f32x3', 'POINT'); continue
            kind, nm = q.split(':', 1)
            if kind in ('uv', 'tan'):
                u = uv_name(me, nm)
                if u is None and kind == 'tan' and not nm and not len(me.uv_layers): m.corners = corner_info(me); ball = sphere_uv(np.array(view(ptr(me.vertices), 'f', len(me.vertices)*3)), *m.corners); up = cp(ball)       # no UV map at all
                elif u is None: o.missing(name, q); continue
                else: a = me.uv_layers[u]; up = ptr(a.uv); m.src.append((u, 8)) if (u, 8) not in m.src else None
                if kind == 'uv': v = np.empty(nt*6, 'f'); D.hy_gather_corner(up, 8, 8, tris, nt, cp(v)); o.put(m, q, v, 'f32x2', 'CORNER')
                else:
                    if m.disp: v = np.empty(nt*6, 'f'); D.hy_gather_corner(up, 8, 8, tris, nt, cp(v)); o.put(m, 'uvt:'+nm, v, 'f32x2', 'CORNER')
                    m.tans.append((nm, u)); h = D.hy_tan_new(src, nt, up); v = np.empty(nt*12, 'i2'); D.hy_tan_eval(h, src, cp(v)); D.hy_tan_free(h); v = TAN(me, u, tris, nt) if TAN and u else v; o.put(m, q, v, 'snorm16x4', 'CORNER')
                continue
            an = color_name(me, nm) if nm == '' else nm; a = me.attributes.get(an) if an else None
            if a is None: o.missing(name, q); continue
            if a.data_type not in ATTR: raise Unsupported(f'{name}: attribute {an} of type {a.data_type}')
            f, c, dt = ATTR[a.data_type]; k = len(a.data)
            if dt: raw = view(ptr(a.data), dt, k*c).astype('f', copy=False); m.src.append((an, np.dtype(dt).itemsize*c)) if an not in [x[0] for x in m.src] else None
            else: raw = np.empty(k*c, 'f'); a.data.foreach_get(f, raw); m.src.append((an, 4 if a.data_type == 'BYTE_COLOR' else 4*c)) if an not in [x[0] for x in m.src] else None
            if a.domain == 'POINT': o.put(m, q, raw, FMT[c], 'POINT')
            elif a.domain in ('CORNER', 'FACE'):
                raw = np.ascontiguousarray(raw); v = np.empty(nt*3*c, 'f'); (D.hy_gather_corner if a.domain == 'CORNER' else D.hy_gather_face)(cp(raw), 4*c, 4*c, tris if a.domain == 'CORNER' else tf, nt, cp(v)); o.put(m, q, v, FMT[c], 'CORNER')
            else: raise Unsupported(f'{name}: attribute {an} on {a.domain}')
        m.arrays = [x[0] for x in o.sources(me, m)]; m.hash = o.hash_many([o.sources(me, m)])[0]; tmp and tmp.to_mesh_clear(); return m
    def missing(o, name, q):
        o.warned.add((name, q))
    def undeformed(o, org, n, name):
        """Vertices without the modifiers that only move them, as Blender makes the texture space; evaluated on a copy in a scene of its own."""
        on = [m for m in org.modifiers if m.show_viewport]; bad = [m.type for m in on if m.type not in MOVING+MAKING]
        if bad: raise Unsupported(f'{name}: Generated coordinates of a mesh whose modifiers change the vertices ({", ".join(sorted(set(bad)))})')
        z = bpy.data.scenes.new('__hayate_orco__'); c = org.copy(); c.animation_data_clear(); c.hide_viewport = False; z.collection.objects.link(c); d = None
        if c.data.shape_keys: d = c.data = c.data.copy(); c.shape_key_clear()
        for m in list(c.modifiers):
            if not m.show_viewport or m.type in MOVING: c.modifiers.remove(m)
        z.frame_set(o.s.frame_current); g = z.view_layers[0].depsgraph; me = c.evaluated_get(g).data; r = np.array(view(ptr(me.vertices), 'f', len(me.vertices)*3)); bpy.data.scenes.remove(z); bpy.data.objects.remove(c); d and bpy.data.meshes.remove(d)
        if len(r) != n*3: raise Unsupported(f'{name}: Generated coordinates of a mesh whose modifiers change the vertices')
        return r
    def generated(o, lv, me):
        org, nm = lv['org'], lv['name']; base = lv['me'] if org.session_uid in o.diced else me; full = me; me = base
        if org.type == 'MESH' and (org.modifiers or org.data.shape_keys):
            T = org.data; co = np.empty(len(me.vertices)*3, 'f')
            if len(T.vertices) == len(me.vertices): T.vertices.foreach_get('co', co)
            else: co = o.undeformed(org, len(me.vertices), nm)
        elif org.type != 'MESH': raise Unsupported(f'{nm}: Generated coordinates on {org.type}')
        else: co = np.array(view(ptr(me.vertices), 'f', len(me.vertices)*3)); T = me
        sz = np.array(T.texspace_size, 'f'); lo = np.array(T.texspace_location, 'f'); q = np.where(sz != 0, .5/np.where(sz != 0, sz, 1), 0).astype('f'); r = (co.reshape(-1, 3)*q-(lo*q-.5)).astype('f'); return r.ravel() if full is me else o.diced[org.session_uid].eval(r[o.diced[org.session_uid].p.cv], True)
    def put(o, m, name, a, fmt, dom):
        a = np.ascontiguousarray(a); t = time.perf_counter(); off = o.geo.tell(); pad = -off % 64; o.geo.write(b'\0'*pad); a.tofile(o.geo) if a.nbytes else None; m.streams[name] = dict(file='geometry.bin', offset=off+pad, format=fmt, domain=dom); o.tick('write_static', t)
    def hash_many(o, LL):
        n = sum(map(len, LL)); p = np.zeros(n, 'u8'); s = np.zeros(n, 'i8'); k = 0
        for L in LL:
            for _, q, b in L: p[k] = q or 0; s[k] = b if q else 0; k += 1
        h = np.empty(n, 'u8'); D.hy_hash_many(cp(p), cp(s), n, cp(h)); r = []; k = 0
        for L in LL: r.append(h[k:k+len(L)].tolist()); k += len(L)
        return r

    # ------------------------------------------------ go on with a package that exists
    strcache = {}
    STATE = ('name', 'kind', 'quads', 'nv', 'nt', 'nl', 'npoly', 'mode', 'src', 'tans', 'arrays', 'hash', 'index', 'dynamic', 'empty', 'mat_names', 'disp')
    def write_state(o):
        p = os.path.join(o.out, 'export_state.json'); J = dict(version=VERSION, term=o.term, images=o.images.known, meshes=[{k: getattr(m, k, None) for k in o.STATE} for m in dict.fromkeys(o.key2mesh.values())])
        with open(p+'.tmp', 'w', encoding='utf-8') as h: json.dump(J, h, ensure_ascii=False)
        os.replace(p+'.tmp', p)
    def attach(o, frames):
        """Instead of static(): every mesh is hashed, every node tree, image and render setting compared. Any difference -> Stale."""
        t0 = time.time(); js = lambda x: json.loads(json.dumps(x, default=float)); o.term = None; o.obcache = {}; o.checked = set()
        try: J = json.load(open(os.path.join(o.out, 'scene.json'), encoding='utf-8')); Q = json.load(open(os.path.join(o.out, 'export_state.json'), encoding='utf-8')); need = max(s['offset'] for m in J['meshes'] for s in m['streams'].values())
        except (OSError, ValueError, KeyError) as e: raise Stale(f'no complete package ({e})')
        if Q.get('version') != VERSION or os.path.getsize(os.path.join(o.out, 'geometry.bin')) < need: raise Stale('geometry.bin')
        o.images = KnownImages(Q['images'], J['images'], o.out); o.mats_out = J['materials']; o.check_scene(); o.make_camera_scene(); o.motion_check(frames[0]); o.set_frame(frames[0]); R, mi, keys, live = o.scan(hidden=True); names = {}; B = {m['name']: m for m in Q['meshes']}; JM = {m['name']: m for m in J['materials']}
        if list(o.term) != Q['term']: raise Stale('shadow terminator offsets')
        for g in dict.fromkeys(mi):
            nm = live[g]['me'].name if g[0] == 'me' else live[g]['name']; names[nm] = names.get(nm, 0)+1; q = B.pop(nm, None)
            if names[nm] > 1 or f'{nm}#2' in B: raise Stale(f'two meshes named {nm}')
            if q is None: raise Stale(f'new mesh {nm}')
            m = Mesh(); m.key = g; m.streams = {}; m.tan = {}; [setattr(m, k, v) for k, v in q.items()]; o.key2mesh[g] = m; ms = [o.material(x) for x in live[g]['slots']]; m.src = [tuple(x) for x in m.src or []]; m.tans = [tuple(x) for x in m.tans or []]
            if [o.mats[i]['name'] for i in ms] != m.mat_names: raise Stale(f'materials of {nm}')
            if not m.empty: j = J['meshes'][m.index]; m.streams = j['streams']; m.materials = j['materials']; m.bounds = j['bounds']; m.texspace = j.get('texspace'); m.dynamic = j['dynamic']; m.grids = j.get('grids'); o.meshes.append(m)
        if B: raise Stale(f'missing meshes {sorted(B)[:5]}')
        o.meshes.sort(key=lambda m: m.index)
        def strip(m): return {k: v if k != 'glow' else v['sides'] for k, v in m.items() if k not in ('_needs', '_moves', 'tree')}, [{k: v for k, v in n.items() if (k != 'outs' or n['type'] not in ('VALUE', 'ANIM')) and (k != 'ramp' or not n.get('ramp_moves'))} for n in m['tree']['nodes']], m['tree']['links']
        for m in o.mats:
            if m['name'] not in JM or js(strip(m)) != js(strip(JM[m['name']])): raise Stale(f'material {m["name"]}')
        o.motion = J.get('motion', False)
        if J.get('lamps', False) != o.has_lamps: raise Stale('lamps')
        if js(o.render_dict()) != J['render']: raise Stale('render settings')
        w = o.s.world; o.world_tree = Tree(w.node_tree, out_world, 'world', None) if w else None
        if js(o.world_tree.tree if w else dict(nodes=[], links=[])) != J['world']['tree']: raise Stale('world')
        o.world_at = J['world'].get('state'); o.world_volume = J['world'].get('volume')
        for m in o.compare(live):
            if not m.dynamic: raise Stale(f'shape of {m.name}')
        o.world = J['world']; o.setup_dynamic(); log(f'attached to the package in {time.time()-t0:.1f}s, {len(o.meshes)} meshes checked')
    def reset(o):
        [bpy.data.meshes.remove(r['me']) for r in o.vols.values() if r['me']]; o.vols = {}; o.volbox = {}; o.strcache = {}; o.flows = False; o.mats_out = None; o.meshes = []; o.key2mesh = {}; o.mats = []; o.mat_i = {}; o.trees = []; o.quick = None; o.world_tree = None; o.prev = o.prev_frame = None; z = bpy.data.scenes.get('__hayate_cam__')
        if z: bpy.data.scenes.remove(z)
        for f in ('scene.json', 'export_state.json'): p = os.path.join(o.out, f); os.path.exists(p) and os.remove(p)

    # ------------------------------------------------ static export
    def static(o, frames):
        a = o.a; t0 = time.time(); o.term = None; o.obcache = {}; o.checked = set(); s = o.s; o.images = Images(o.out)
        o.check_scene(); f0 = frames[0]; o.make_camera_scene(); o.motion_check(f0); o.set_frame(f0); R, mi, keys, live = o.scan(hidden=True); o.geo = open(os.path.join(o.out, 'geometry.bin'), 'wb', buffering=0)
        log(f'{len(R)} instances, {len(live)} meshes (with hidden ones that are animated)'); order = list(dict.fromkeys(mi)); names = {}
        for g in order:
            nm = live[g]['me'].name if g[0] == 'me' else live[g]['name']
            names[nm] = names.get(nm, 0)+1; nm = nm if names[nm] == 1 else f'{nm}#{names[nm]}'
            m = o.static_mesh(g, live[g], nm); m.index = len(o.meshes) if not m.empty else -1; o.key2mesh[g] = m
            if not m.empty: o.meshes.append(m)
        o.geo.close(); t1 = time.time(); log(f'meshes {t1-t0:.1f}s  images {o.images.time:.1f}s ({len(o.images.list)} images, {len(o.images.files)} files)')
        for n, q in sorted(o.warned)[:20]: log('note: attribute not on the mesh, reads 0 like in Cycles:', n, q)
        for m in o.meshes: m.dynamic = m.name in o.hint or m.name in o.dyn or (len(frames) > 1 and any(o.mats[m.materials[u]]['_moves'] == 'LIVE' for u in m.disp)); 
        for m in o.meshes:                                                   # Cycles moves the points of an object of its own into the world: they stay round
            if m.kind == 'points' and mi.count(m.key) == 1:
                w = np.linalg.svd(R['tfm'][mi.index(m.key)].reshape(3, 4)[:, :3], compute_uv=False)
                if w[0]-w[-1] > 1e-3*w[0]: raise Unsupported(f'{m.name}: point cloud with uneven scale')
        o.motion = '*motion*' in o.hint; miss = o.hint-{m.name for m in o.meshes}-{'*motion*'}
        if miss: raise SystemExit(f'[export] --dynamic names not found: {sorted(miss)}')
        o.probe_dynamic(frames); o.setup_dynamic(); o.world = o.export_world(); o.write_state(); o.write_scene_json()
        if o.cur != f0: o.prev = None
        o.first = f0; log(f'static export {time.time()-t0:.1f}s, geometry {os.path.getsize(os.path.join(o.out, "geometry.bin"))/1e6:.0f} MB, dynamic: {[m.name for m in o.meshes if m.dynamic]}')
    def compare(o, live):
        """Hash every source array of every mesh; list of meshes whose geometry changed. Anything else that changes is an error."""
        t = time.perf_counter(); L = []; ms = []; hair = []
        for m in o.meshes:
            lv = live.get(m.key)
            if lv is None: continue
            if m.kind: o.compare_hair(m, lv) and hair.append(m); continue
            me, tmp = o.open_mesh(lv); u = [x.session_uid if x else 0 for x in me.materials]
            if u != m.__dict__.setdefault('mat_uid', u): raise Unsupported(f'mesh {m.name}: its materials change at frame {o.cur}')
            if (len(me.vertices), len(me.loops), len(me.polygons)) != (m.nv, m.nl, m.npoly): raise Unsupported(f'mesh {m.name}: topology changes at frame {o.cur} ({m.nv}/{m.nl}/{m.npoly} -> {len(me.vertices)}/{len(me.loops)}/{len(me.polygons)})')
            if tmp:                                                          # temporary mesh: hash now, before it is freed
                q = o.sources(me, m); ms.append((m, o.hash_many([q])[0])); m.last = np.array(view(q[0][1], 'f', m.nv*3)); tmp.to_mesh_clear()
            else: L.append((m, o.sources(me, m)))
        H = o.hash_many([x[1] for x in L]); ms += [(m, h) for (m, _), h in zip(L, H)]; out = hair
        for m, h in ms:
            m.now = h; m.now_frame = o.cur
            if h == m.hash: continue
            d = {n for n, x, y in zip(m.arrays, h, m.hash) if x != y}
            if d <= {'position', 'custom_normal', 'sharp_edge', 'sharp_face', 'grids'}: out.append(m)
            else: raise Unsupported(f'mesh {m.name}: {sorted(d)} changes at frame {o.cur} (only positions and normals may be animated)')
        o.tick('hash_all', t); return out
    def probe_dynamic(o, frames):
        """Look for deforming meshes on a few frames before anything is written; every later frame is checked again."""
        if o.a.probe == 0: return
        if o.blurs(): o.motion_probe(o.cur, *o.scan())
        lo, hi = min(frames), max(frames); q = sorted({lo, lo+1, hi, *[int(x) for x in np.linspace(lo, hi, o.a.probe)]}-{o.cur})
        X = {x.name: x.matrix_world.copy() for x in o.s.objects} if o.hook and not getattr(o.hook, 'STATELESS', False) else {}
        for f in q[:o.a.probe+1]:
            if o.hook: o.motion_check(f)                                     # without a hook every frame is checked, see frame()
            o.set_frame(f); _, _, _, live = o.scan(hidden=True)
            for g in live:
                if g not in o.key2mesh: raise Unsupported(f'{live[g]["name"]}: its geometry appears at frame {f} but not at frame {frames[0]}')
            for m in o.compare(live): m.dynamic = True
            if o.blurs(): o.motion_probe(f, *o.scan())
        n = 0
        for x in o.s.objects:                                                # a hook may leave poses behind: undo them, so that the probe does not change the frames
            if x.name in X and x != o.s.camera and max(abs(p-q) for a, b in zip(X[x.name], x.matrix_world) for p, q in zip(a, b)) > 1e-7: x.matrix_world = X[x.name]; n += 1
        if n: log('probe: put back', n, 'objects')
        if o.blurs(): o.set_frame(frames[0])
    def motion_probe(o, f, *S):
        T, D_ = o.motion_samples(f, *S); o.motion |= bool(T or D_ or o.flows)
        for m in o.meshes: m.dynamic |= m.index in D_
    def setup_dynamic(o):
        _, _, _, live = o.scan(hidden=True)
        for m in o.meshes:
            if m.dynamic and not m.kind and not hasattr(m, 'tris'): o.prepare_dynamic(m, live)
    def prepare_dynamic(o, m, live):
        """Keep the static triangulation (Cycles would only differ where a quad flips its diagonal) and the tangent groups."""
        me, tmp = o.open_mesh(live[m.key]); me.calc_loop_triangles(); s = m.streams['idx']; idx = np.fromfile(os.path.join(o.out, 'geometry.bin'), 'u4', m.nt*3, offset=s['offset']); m.tri_face = np.array(view(ptr(me.loop_triangle_polygons), 'i4', m.nt)); start = np.empty(m.npoly, 'i4'); me.polygons.foreach_get('loop_start', start); start = np.append(start, m.nl).astype('i4'); m.tris = np.empty(m.nt*3, 'i4')
        bad = D.hy_tris_from_index(cp(idx), ptr(me.loops), cp(start), cp(m.tri_face), m.nt, cp(m.tris))
        if bad: raise Unsupported(f'mesh {m.name}: {bad} triangles do not match the static topology')
        m.bufs = [{'pos': np.empty(m.nv*3, 'f4'), 'nrm': np.empty(m.nt*6, 'i2'), 'n': None if m.mode == 'FACE' else np.empty((m.nl if m.mode == 'CORNER' else m.nv)*3, 'f4'), 'sharp': np.empty(m.npoly, 'u1'), **{('tan', nm): np.empty(m.nt*12, 'i2') for nm, _ in m.tans}} for _ in range(2)]
        if 'attr:pointiness' in m.streams:
            m.edges = np.array(view(ptr(me.edges), 'i4', len(me.edges)*2))
            for B in m.bufs: B['vn'] = np.empty(m.nv*3, 'f4'); B['point'] = np.empty(m.nv, 'f4')
        m.cv = np.array(view(ptr(me.loops), 'i4', m.nl))
        if m.disp: s = m.streams['dvtx']; m.dcorner = np.fromfile(os.path.join(o.out, 'geometry.bin'), 'u4', m.nv, offset=s['offset'])
        if m.tans:
            src = normal_src(me, cp(m.tris), cp(m.tri_face), m.mode)
            if not all(u for _, u in m.tans): m.corners = corner_info(me)
            for nm, u in m.tans: m.tan[nm] = D.hy_tan_new(src, m.nt, ptr(me.uv_layers[u].uv)) if u else None
        tmp and tmp.to_mesh_clear()
    def render_dict(o):
        s = o.s; r = s.render; c = s.cycles; k = r.resolution_percentage/100
        ren = dict(w=int(r.resolution_x*k), h=int(r.resolution_y*k), fps=r.fps/r.fps_base, light_tree=bool(c.use_light_tree), filter=c.pixel_filter_type, filter_width=c.filter_width if c.pixel_filter_type != 'BOX' else 1.0, bounces=dict(total=c.max_bounces, diffuse=c.diffuse_bounces, glossy=c.glossy_bounces, transmission=c.transmission_bounces, volume=c.volume_bounces, transparent=c.transparent_max_bounces), clamp_direct=c.sample_clamp_direct, clamp_indirect=c.sample_clamp_indirect, blur_glossy=c.blur_glossy, caustics=[c.caustics_reflective, c.caustics_refractive], exposure=c.film_exposure,
                   light_sampling_threshold=c.light_sampling_threshold, shadow_terminator_geometry_offset=o.term[0], shadow_terminator_shading_offset=o.term[1], use_texture_cache=r.use_texture_cache, cycles=props(c))
        ren['ray_visibility'] = any(o.ray_hidden(x) & 255 for x in o.reachable() if x.type != 'LIGHT'); clear = bool(r.film_transparent); o.catcher = o.catches() or bool(bpy.context.view_layer.cycles.use_pass_shadow_catcher); o.alpha = clear or o.catcher or o.cuts_out()
        if r.use_motion_blur:
            if (T := o.shutter_table()): ren['shutter'] = T
            if c.rolling_shutter_type != 'NONE': ren['rolling'] = c.rolling_shutter_duration
        if o.alpha: ren.update(alpha=True, clear=clear, clear_glass=c.film_transparent_roughness**4 if clear and c.film_transparent_glass else -1)      # the picture has an alpha channel; the background is left out of it; glass up to this roughness (alpha squared) too
        if o.catcher: ren['catcher'] = dict(apart=bool(bpy.context.view_layer.cycles.use_pass_shadow_catcher), materials=o.catching())      # apart: the shadow stays out of the picture and becomes a pass of its own
        return ren
    def write_scene_json(o):
        ren = o.render_dict()
        J = dict(version=VERSION, render=ren, images=o.images.list, materials=o.mats_out or [{k: v for k, v in m.items() if k[0] != '_'} for m in o.mats], meshes=[dict(name=m.name, nverts=m.nv, ntris=m.nt, dynamic=bool(m.dynamic), bounds=m.bounds, materials=m.materials, streams=m.streams, **(dict(texspace=m.texspace) if m.texspace else {}), **(dict(kind=m.kind, quads=m.quads) if m.kind else {}), **(dict(move=m.mode) if m.disp else {}), **(dict(grids=m.grids) if m.grids else {})) for m in o.meshes], world=o.world, lamps=o.has_lamps, **(dict(motion=True) if o.motion else {}), **(dict(instance_attrs=[':'.join(x) for x in o.inst_attrs]) if o.inst_attrs else {}), source=dict(blend=bpy.data.filepath, blender=bpy.app.version_string))
        p = os.path.join(o.out, 'scene.json'); json.dump(J, open(p+'.tmp', 'w', encoding='utf-8'), ensure_ascii=False, default=float); os.replace(p+'.tmp', p)

    # ------------------------------------------------ world
    def export_world(o):
        import hayate_world as W; t = time.time(); w = o.s.world; r = W.export(o, w); o.world_at = r['state'] = o.world_state(o.s.frame_current); o.world_volume = r.get('volume'); log(f'world {time.time()-t:.1f}s', {k: v for k, v in (r.get('check') or {}).items()}); return r

    # ------------------------------------------------ camera
    def make_camera_scene(o):
        """A scene with only the camera, so that shutter samples do not re-evaluate the big scene."""
        c = o.s.camera
        if c is None: raise Unsupported('no camera')
        if c.data.type not in ('PERSP', 'ORTHO', 'PANO'): raise Unsupported(f'camera type {c.data.type}')
        z = bpy.data.scenes.new('__hayate_cam__'); z.world = None; q = c
        while q: z.collection.objects.link(q); q = q.parent
        z.camera = c; o.camscene = z; z.render.fps = o.s.render.fps; z.render.fps_base = o.s.render.fps_base; o.camwarn = False
    def cam_matrix(o, f, sub):
        z = o.camscene; g = math.floor(f+sub); z.frame_set(int(g), subframe=float(f+sub-g)); return o.clean(o.s.camera.evaluated_get(z.view_layers[0].depsgraph).matrix_world)
    @staticmethod
    def clean(m):
        m = np.array(m, 'f8'); m[:3, :3] /= np.linalg.norm(m[:3, :3], axis=0); return m
    def camera_samples(o, f, sh):
        """Same times as Cycles: object motion steps give 2^n+1 samples over the shutter."""
        n = 2**max(1, o.s.camera.cycles.motion_steps)+1; q = o.offset(); return [(i/(n-1), o.cam_matrix(f, (i/(n-1)-.5)*sh+q)) for i in range(n)]
    def zoom(o, f, d, sh):
        """Size of the view plane when the shutter opens, in its middle and when it closes, against the frame itself."""
        size = lambda d: (d.sensor_height if d.sensor_fit == 'VERTICAL' else d.sensor_width)/d.lens; q = o.offset(); r = []
        for t in (q-sh/2, q, q+sh/2): o.cam_matrix(f, t); r.append(size(o.s.camera.evaluated_get(o.camscene.view_layers[0].depsgraph).data)/size(d))
        return r
    def camera(o, f, S, sh):
        s = o.s; c = s.camera.evaluated_get(o.dg); d = c.data; m = o.clean(c.matrix_world); r = s.render; w, h = int(r.resolution_x*r.resolution_percentage/100), int(r.resolution_y*r.resolution_percentage/100)
        if S:
            mid = S[len(S)//2][1]
            if not o.offset() and np.abs(mid-m).max() > 1e-4: raise Unsupported(f'camera at frame {f}: the isolated camera differs from the scene camera (max {np.abs(mid-m).max():.2e}); it depends on things a hook changed')
        else: S = [(0.5, m)]
        if d.type not in ('PERSP', 'ORTHO', 'PANO'): raise Unsupported(f'camera type {d.type}')
        kind, lens = lens_of(d, w*r.pixel_aspect_x, h*r.pixel_aspect_y)
        if kind > 1: vp = [d.shift_x, 1+d.shift_x, d.shift_y, 1+d.shift_y]
        else: K = np.array(c.calc_matrix_camera(o.dg, x=w, y=h, scale_x=r.pixel_aspect_x, scale_y=r.pixel_aspect_y)); vp = [(q-K[k, 3] if kind else q+K[k, 2])/K[k, k] for k, q in ((0, -1), (0, 1), (1, -1), (1, 1))]
        Z = o.zoom(f, d, sh) if S and not kind else (1, 1, 1); more = {}
        if max(abs(x-1) for x in Z) > 1e-6: vp = [x*Z[1] for x in vp]; more['zoom'] = [Z[0]/Z[1], Z[2]/Z[1]]
        z = d.dof; dist = z.focus_distance; on = z.use_dof
        if on and z.focus_object: v = np.array(z.focus_object.evaluated_get(o.dg).matrix_world.translation)-m[:3, 3]; dist = abs(float(v@m[:3, 2]))
        ap = (1 if kind == 1 else d.lens*1e-3)/(2*max(z.aperture_fstop, 1e-5)) if on else 0.0
        if kind: more.update(lens_kind=kind, lens_values=lens)
        return dict(**more, samples=[dict(t=t, m=[float(x) for x in q.ravel()]) for t, q in S], viewplane=vp, clip=[d.clip_start, d.clip_end], focus=dist, aperture_radius=ap, blades=z.aperture_blades if z.aperture_blades >= 3 else 0, rotation=z.aperture_rotation, ratio=z.aperture_ratio, shutter=sh, type=d.type, fov_x=math.atan(vp[1])-math.atan(vp[0]), fov_y=math.atan(vp[3])-math.atan(vp[2]), lens=d.lens, sensor_width=d.sensor_width, sensor_height=d.sensor_height, sensor_fit=d.sensor_fit, shift_x=d.shift_x, shift_y=d.shift_y, focus_distance=dist, fstop=z.aperture_fstop, frame=f)
    def motion_check(o, f):
        """With a hook only the camera may move inside the shutter: the hook is not asked for the time between two frames. Compares the scene at the shutter centre and end, without the hook."""
        r = o.s.render
        if o.a.allow_object_motion or not o.hook: return
        t = time.time(); sh = max(r.motion_blur_shutter, .01); Q = []
        for sub in (0.0, sh/2):
            g = math.floor(f+sub); o.s.frame_set(int(g), subframe=f+sub-g); o.dg = bpy.context.evaluated_depsgraph_get(); R, mi, keys, live = o.scan(); H = {}
            for g_, lv in live.items(): me, tmp = o.open_mesh(lv); H[g_] = (len(me.vertices), D.hy_hash(ptr(me.vertices), len(me.vertices)*12) if len(me.vertices) else 0, me.name); tmp and tmp.to_mesh_clear()
            Q.append((dict(zip(keys, R['tfm'].copy())), H))
        bad = [o.names.get(k, str(k)) for k in Q[0][0] if k in Q[1][0] and np.abs(Q[0][0][k]-Q[1][0][k]).max() > 1e-7]+[Q[0][1][k][2] for k in Q[0][1] if Q[0][1][k] != Q[1][1].get(k)]
        if bad and r.use_motion_blur: raise Unsupported(f'{len(bad)} objects move inside the shutter (with a hook only the camera may): {bad[:8]}. --allow-object-motion exports them without their own blur')
        o.checked.clear(); log(f'object motion check {time.time()-t:.1f}s')

    # ------------------------------------------------ attributes of objects and instances
    def instance_attributes(o, keys):
        """Attribute nodes of the types Object, Instancer and View Layer: float4 [instances][names], looked up in Cycles' order (0 when nothing has the name)."""
        A = np.zeros((len(keys), len(o.inst_attrs), 4), 'f4'); memo = {}
        def of(x, name):                                                     # custom property, else a property of Blender's own
            k = (x.as_pointer(), name)
            if k not in memo: memo[k] = id_value(x, name)
            return memo[k]
        def first(L, name): return next((v for v in (of(x, name) for x in L if x) if v is not None), None)
        rows = {}; [rows.setdefault((k[0], k[1]) if isinstance(k, tuple) else (k, None), []).append(j) for j, k in enumerate(keys)]; ev = lambda x: x and x.evaluated_get(o.dg)
        for c, (kind, name) in enumerate(o.inst_attrs):
            if kind == 'VIEW_LAYER': v = first((bpy.context.view_layer, o.s, o.s.world), name); A[:, c] = 0 if v is None else v; continue
            for (_, p), J in rows.items():
                a, b, ps = o.who[keys[J[0]]]; a = ev(a); own = (a, a.data); J = np.array(J)
                if kind == 'OBJECT' or p is None: v = first(own, name); A[J, c] = 0 if v is None else v; continue
                v = first((ps,), name)
                if v is None:
                    G = o.instancer_values(ev(b), a, name, [keys[j][2] for j in J])
                    v = first((ev(b),)+own, name); v = (0, 0, 0, 0) if v is None else v
                    if G is not None: A[J, c] = np.where(np.isnan(G[:, :1]), np.array(v, 'f4'), G); continue
                A[J, c] = v
        return A
    def instancer_values(o, p, a, name, pid):
        """The attribute on the instances of geometry nodes, innermost level first. pid: persistent ids, one number per level, innermost first."""
        END = 2147483647; pid = [[x for x in q if x != END] for q in pid]
        def level(g, L):
            """Values [n, 4] or None. L: ids of the levels from here inwards, reversed (outermost last)."""
            pc = g.instances_pointcloud() if g else None
            if pc is None or not len(pc.points): return None
            n = len(pc.points); t = pc.attributes.get('id'); i = np.array([q[-1] for q in L], 'i8')
            if t is not None:
                ids = np.empty(n, 'i4'); t.data.foreach_get('value', ids); s = np.argsort(ids, kind='stable'); at = np.searchsorted(ids[s], i); at = s[np.minimum(at, n-1)]; w = ids[at] != i
                if w.any() or len(np.unique(ids)) != n:                      # Blender gave copies with the same id new numbers: only the order tells
                    if len(L) != n or len(set(map(tuple, L))) != n: raise Unsupported(f'{p.name}: attribute {name} of instances that share an id')
                    at = np.arange(n)
            else: at = i
            if at.min(initial=0) < 0 or at.max(initial=0) >= n: raise Unsupported(f'{p.name}: attribute {name}: order of the instances')
            q = pc.attributes.get(name); R = None if q is None else attr_rgba(q, n)[at]; refs = g.instance_references(); ri = np.zeros(n, 'i4'); t = pc.attributes.get('.reference_index'); t is not None and t.data.foreach_get('value', ri)
            for k in np.unique(ri[at]):                                      # instances inside the instances
                r = refs[k]; w = np.flatnonzero(ri[at] == k); M = [L[x][:-1] for x in w]
                if type(r).__name__ == 'GeometrySet':
                    z = r.instances_pointcloud()
                    if z is None or not len(z.points): continue
                    comps = any(x is not None for x in (r.mesh, r.curves, r.pointcloud, r.volume, r.grease_pencil)); d = [x for x, m in enumerate(M) if len(m) > (1 if comps else 0)]
                    I = level(r, [M[x][:-1] if comps else M[x] for x in d]) if d else None
                    if I is not None: R = np.full((len(L), 4), np.nan, 'f4') if R is None else R; has = ~np.isnan(I[:, 0]); R[w[d][has]] = I[has]
                elif r is not None and any(len(m) > (0 if type(r).__name__ == 'Object' else 1) for m in M) and any(has_name(x.evaluated_get(o.dg), name) for x in ([r] if type(r).__name__ == 'Object' else r.all_objects)): raise Unsupported(f'{p.name}: attribute {name} of instances inside instanced objects')
            return R
        g = lambda x: x.evaluated_geometry() if x.type in ('MESH', 'CURVES', 'CURVE', 'POINTCLOUD', 'FONT', 'VOLUME', 'GREASEPENCIL') else None
        if p.instance_type == 'NONE' or p == a: return level(g(p), pid)
        if a.original != p.original and has_name(a, name):                   # an object with such instances inside a collection
            d = [j for j, q in enumerate(pid) if len(q) > 1]; R = np.full((len(pid), 4), np.nan, 'f4')
            if d: R[d] = level(g(a), [pid[j][:-1] for j in d])
            return R
        c = p.instance_collection if p.instance_type == 'COLLECTION' else None
        if c and any(has_name(x.evaluated_get(o.dg), name) for x in c.all_objects): raise Unsupported(f'{p.name}: attribute {name} of instances inside an instanced collection')
        return None

    def blurs(o): return o.s.render.use_motion_blur and not o.hook and not o.a.allow_object_motion
    def motion_steps(o, k):
        """Steps over the shutter of an object as Cycles takes them (0: no blur), and whether its shape is blurred too. An instancer can switch both off."""
        a, b = o.who[k][:2]; q = [x.cycles for x in (a, b) if x]
        return (2**max(1, *[c.motion_steps for c in q])+1 if all(c.use_motion_blur for c in q) else 0), all(c.use_deform_motion for c in q)
    def step_to(o, f, sub):
        """Goes to a time between two frames. False if nothing that is drawn was touched on the way there (Blender lists what it evaluated again)."""
        hit = []; other = [h for q in (bpy.app.handlers.frame_change_pre, bpy.app.handlers.frame_change_post, bpy.app.handlers.depsgraph_update_pre, bpy.app.handlers.depsgraph_update_post) for h in q]
        def look(sc, dg=None):
            if sc != o.s: return
            for u in dg.updates if dg else (None,):
                i = u and u.id.original
                if isinstance(i, (bpy.types.Scene, bpy.types.Action, bpy.types.Camera, bpy.types.Light, bpy.types.World)) or (isinstance(i, bpy.types.Object) and i.type in ('CAMERA', 'LIGHT')): continue
                hit.append(i); break
        bpy.app.handlers.frame_change_post.append(look)
        try: o.s.frame_set(f, subframe=sub)
        finally: bpy.app.handlers.frame_change_post.remove(look)
        o.dg = bpy.context.evaluated_depsgraph_get(); o.cur = None; return bool(hit or other)          # a script of the user's can do anything
    def motion_samples(o, f, R, mi, keys, live):
        """What moves while the shutter is open. The scene is at f and is somewhere else afterwards. -> {steps: (indices into R, transforms)}, {mesh: [(positions, normals) or None = as at f, ...]}"""
        r = o.s.render; sh = r.motion_blur_shutter; first = {}; memo = {}; T = {}; n = np.empty(len(keys), 'i4'); vel = {}
        for i, k in enumerate(keys):
            w = o.who[k]; w = (w[0].session_uid, w[1].session_uid if w[1] else 0)
            if w not in memo: memo[w] = o.motion_steps(k)
            n[i] = memo[w][0]; first.setdefault(mi[i], memo[w])
        own = {}                                                             # meshes that can change their shape: steps, hash of the positions
        for g in live:
            m = o.key2mesh.get(g); st = first.get(g, (0, False))
            if m is None or m.empty or not st[0] or not st[1] or g[0] == 'vol': continue
            if m.kind:
                z = o.strands(m, live[g])
                if z.velocity is None: own[g] = (st[0], o.hash_many([o.hair_sources(z)[:1]])[0][0])
                elif z.velocity.any(): v = np.zeros_like(z.keys); v[:, :3] = z.velocity*np.float32(.5*sh*r.fps_base/r.fps); vel[m.index] = [(z.keys-v, None), None, (z.keys+v, None)]
                continue
            me, tmp = o.open_mesh(live[g]); a = me.attributes.get('velocity')
            if a is not None and a.domain == 'POINT' and a.data_type == 'FLOAT_VECTOR':      # simulations bring their own motion, half a shutter to both sides
                v = np.empty(m.nv*3, 'f'); a.data.foreach_get('vector', v); p = np.array(view(ptr(me.vertices), 'f', m.nv*3)); v *= .5*sh*r.fps_base/r.fps
                if v.any(): z = p.copy(); vel[m.index] = [(q, moved_normals(me, m.mode, q)) for q in (z-v,)]+[None]+[(q, moved_normals(me, m.mode, q)) for q in (z+v,)]
            elif g[0] != 'me': own[g] = (st[0], o.hash_many([[('position', ptr(me.vertices), m.nv*12)]])[0][0])
            tmp and tmp.to_mesh_clear()
        C = R['tfm'].copy(); X = {}; D_ = {}; at = {}; same = True
        for s in sorted({*np.unique(n[n > 0]).tolist(), *[x[0] for x in own.values()]}):
            for j in range(s):
                if j != s//2: at.setdefault(j/(s-1), []).append((s, j))
        for t in sorted(at):
            q = f+o.offset()+(t-.5)*sh; w = math.floor(q); same &= not o.step_to(int(w), float(q-w))
            if same: [X.__setitem__(x, C) for x in at[t]]; continue
            R2, mi2, keys2, live2 = o.scan(); M = R2['tfm']
            if keys2 != keys: e = dict(zip(keys2, range(len(keys2)))); z = np.array([e.get(k, -1) for k in keys], 'i8'); M = np.where((z >= 0)[:, None], M[np.maximum(z, 0)] if len(M) else C, C)
            for s, j in at[t]: X[s, j] = M.copy() if len(M) else C
            for g, (s, h) in own.items():
                lv = live2.get(g); m = o.key2mesh[g]
                if lv is None or not any(x[0] == s for x in at[t]): continue
                if m.kind:
                    z = o.strands(m, lv)
                    if len(z.keys) == m.nv and o.hash_many([o.hair_sources(z)[:1]])[0][0] != h: D_.setdefault(m.index, [None]*s)[[x[1] for x in at[t] if x[0] == s][0]] = (z.keys, None)
                    continue
                me, tmp = o.open_mesh(lv)
                if (len(me.vertices), len(me.loops)) == (m.nv, m.nl) and o.hash_many([[('position', ptr(me.vertices), m.nv*12)]])[0][0] != h:
                    p = np.array(view(ptr(me.vertices), 'f', m.nv*3)); v = None
                    if hasattr(m, 'tris'): v = np.empty(m.nt*6, 'i2'); D.hy_normals(normal_src(me, cp(m.tris), cp(m.tri_face), m.mode), m.nt, cp(v))
                    D_.setdefault(m.index, [None]*s)[[x[1] for x in at[t] if x[0] == s][0]] = (p, v)
                tmp and tmp.to_mesh_clear()
        for s in np.unique(n[n > 0]).tolist():
            A = np.stack([C if j == s//2 else X[s, j] for j in range(s)], 1); i = np.flatnonzero((n == s) & (np.abs(A-C[:, None]).max((1, 2)) > 1e-7))
            if len(i): T[s] = (i, A[i])
        D_.update(vel); return T, D_

    # ------------------------------------------------ frames
    def animated_values(o, f):
        """Value nodes go into the frame, any other animated socket is an error."""
        V = {}; chg = []
        for t, m in zip(o.trees, o.mats):
            for k, i, s, v0 in t.live:
                v = s.default_value; v = v if isinstance(v, (float, int, str)) else list(v)
                if i is None: V[f'{m["name"]}/{k}'] = v
                elif v != v0 and (m['name'] != '*world volume' or k in {n['name'] for n in m['tree']['nodes']}): chg.append(f'{m["name"]}/{k}.{i}: {v0} -> {v}')
            here = {n['name'] for n in m['tree']['nodes']} if m['name'] == '*world volume' else None      # the rest of that tree is the sky, which is baked again
            for k, n in t.bands:
                r = ramp(n.color_ramp); r0 = next(x for x in m['tree']['nodes'] if x['name'] == k)['ramp'] if here is None or k in here else r
                if (r['interpolation'] == 'CONSTANT') != (r0['interpolation'] == 'CONSTANT'): raise Unsupported(f'frame {f}: material {m["name"]}: the node setting color_ramp.interpolation is animated')
                try: V.update((f'{m["name"]}/{k}#{i}', [float(y) for y in x]) for i, x in enumerate(colorband().table(r)))
                except ValueError as e: raise Unsupported(f'frame {f}: material {m["name"]}: {e}')
            for nt, c, v0 in t.fixed:
                if here is not None and not any(c.startswith(f'nodes["{x}"]') for x in here): continue
                if plain(nt.path_resolve(c)) != v0: raise Unsupported(f'frame {f}: material {m["name"]}: the node setting {c} is animated')
        if chg: raise Unsupported(f'frame {f}: {len(chg)} material inputs are animated without key frames or drivers: {chg[:6]}')
        return V
    def world_state(o, f):
        """Everything in the world's nodes that can differ from frame to frame."""
        t = o.world_tree
        return None if t is None else [[plain(s.default_value) for _, _, s, _ in t.live], [plain(nt.path_resolve(c)) for nt, c, _ in t.fixed], [picture_frame(im, u, f) for im, u in t.users], [ramp(n.color_ramp) for _, n in t.bands]]
    def frame_world(o, f):
        """The sky of a frame when it is not the one of the package."""
        import hayate_world as W
        if json.dumps(o.world_state(f)) == json.dumps(o.world_at): return None
        t = o.tick('world', time.perf_counter()); r = W.again(o, o.s.world, f'frames/{f:04d}_'); o.dg = bpy.context.evaluated_depsgraph_get(); o.tick('world', t); return r
    def frame(o, f):
        """Export one frame. The caller guarantees that the scene was at f-1 (or prepares it for the first frame of a run)."""
        T0 = time.perf_counter(); o.T = {}; r = o.s.render
        if o.prev_frame != f-1 and f > 1 and not o.a.no_prev: o.set_frame(f-1); t = time.perf_counter(); R, _, keys, _ = o.scan(); o.prev = dict(keys=keys, tfm=R['tfm']); o.T = {'previous_frame': time.perf_counter()-T0}; T1 = time.perf_counter()
        else:
            T1 = T0
            if o.prev_frame != f-1: o.prev = None
        off = o.offset(); o.set_frame(f, middle=False); sky = o.frame_world(f); t = time.perf_counter(); sh = r.motion_blur_shutter if r.use_motion_blur else 0.0; S = o.camera_samples(f, sh) if sh > 0 else None; cam = o.camera(f, S, sh); t = o.tick('camera', t)
        V = None
        if off: V = o.animated_values(f); o.set_frame(f); t = time.perf_counter()
        R, mi, keys, live = o.scan(); t = o.tick('instances', t)
        for g in live:
            if g not in o.key2mesh: raise Unsupported(f'{live[g]["name"]}: its geometry appears at frame {f} but was not there in the static export')
        idx = np.array([o.key2mesh[g].index for g in mi], 'i8'); ok = idx >= 0; R['mesh'] = np.where(ok, idx, 0)
        if o.prev and o.prev['keys'] == keys: R['prev'] = o.prev['tfm']
        elif o.prev: d = dict(zip(o.prev['keys'], o.prev['tfm'])); R['prev'] = np.array([d.get(k, m) for k, m in zip(keys, R['tfm'])], 'f').reshape(-1, 12)
        else: R['prev'] = R['tfm']
        o.prev = dict(keys=keys, tfm=R['tfm'].copy()); o.prev_frame = f; full = R
        if o.culls: ok &= ~o.culled(o.s.camera.evaluated_get(o.dg), cam)
        R = R[ok]; t = o.tick('instances', t)
        if not o.alpha and (R['pad'][:, 1] & HOLDOUT).any(): raise Unsupported(f'an object is a holdout at frame {f} but not at the start')
        if not o.catcher and (R['pad'][:, 1] & CATCHER).any(): raise Unsupported(f'an object is a shadow catcher at frame {f} but not at the start')
        late = [m for m in o.compare(live) if not m.dynamic]; t = time.perf_counter()
        lamps = o.lamp_records() if o.has_lamps else []
        if late: raise LateDynamic([m.name for m in late])
        if V is None: V = o.animated_values(f)
        ia = o.instance_attributes(keys)[ok] if o.inst_attrs else None; t = o.tick('values', t); out = []; jobs = []; bufs = [R]; off = -R.nbytes % 16+R.nbytes
        for m in o.meshes:
            if not m.dynamic or m.key not in live: continue
            if m.kind: a = o.strands(m, live[m.key]).keys; out.append(dict(mesh=m.index, pos=off)); bufs.append(a); off += a.nbytes+(-a.nbytes % 16); continue
            t = time.perf_counter(); me, tmp = o.open_mesh(live[m.key]); q = normal_src(me, cp(m.tris), cp(m.tri_face), m.mode); t = o.tick('blender_normals', t)
            B = m.bufs[o.flip]; pb, nb = B['pos'], B['nrm']; D.hy_copy(cp(pb), ptr(me.vertices), pb.nbytes); src = NormalSrc(); src.pos = cp(pb); src.cv = cp(m.cv); src.tris = cp(m.tris); src.tri_face = cp(m.tri_face); src.all_flat = q.all_flat          # own copies: the worker reads them while Blender goes on
            if q.sharp: D.hy_copy(cp(B['sharp']), q.sharp, m.npoly); src.sharp = cp(B['sharp'])
            if q.cn or q.vn: D.hy_copy(cp(B['n']), q.cn or q.vn, B['n'].nbytes); setattr(src, 'cn' if q.cn else 'vn', cp(B['n']))
            jobs.append(('hy_normals', src, m.nt, cp(nb))); t = o.tick('copy', t); e = dict(mesh=m.index); L = [('pos', pb), ('nrm', nb)]
            if m.disp: L.append(('dnrm', displace_normals(me, m.mode, m.tris.ctypes.data, m.dcorner)))
            if 'attr:pointiness' in m.streams:                                # made from the vertices, so it changes with them
                z = B['point']; D.hy_copy(cp(B['vn']), ptr(me.vertex_normals), B['vn'].nbytes); jobs.append(('hy_pointiness', cp(pb), cp(B['vn']), m.nv, cp(m.edges), len(m.edges)//2, cp(z)))
                L.append((('attr', 'attr:pointiness'), z))
            if m.tan and not o.a.static_tangents:
                for k, h in m.tan.items(): jobs.append(('hy_tan_eval', h, src, cp(B['tan', k])) if h else (ball_tangents, m, src, pb, B['tan', k])); L.append((('tan', k), B['tan', k]))
            if m.grids is not None:
                def add_grid(a):
                    nonlocal off
                    p = off; bufs.append(a); off += a.nbytes+(-a.nbytes % 16); return p
                e['grids'] = o.grid_table(o.volbox[me.as_pointer()], add_grid)
            for k, a in L:
                if isinstance(k, tuple): e.setdefault(k[0], {})[k[1]] = off
                else: e[k] = off
                bufs.append(a); off += a.nbytes+(-a.nbytes % 16)
            out.append(e); tmp and tmp.to_mesh_clear()
        moving = []
        if sh > 0 and o.blurs():
            t = time.perf_counter(); T, S_ = o.motion_samples(f, full, mi, keys, live); row = np.cumsum(ok)-1; late = [m.name for m in o.meshes if m.index in S_ and not m.dynamic]+['*motion*']*bool((T or S_ or o.flows) and not o.motion)
            if late: raise LateDynamic(late)
            def add(a):
                nonlocal off
                p = off; a = np.ascontiguousarray(a); bufs.append(a); off += a.nbytes+(-a.nbytes % 16); return p
            for s, (i, A) in T.items():
                i, A = i[ok[i]], A[ok[i]]
                if len(i): moving.append(dict(steps=s, count=len(i), rows=add(row[i].astype('u4')), tfm=add(A.astype('f4'))))
            for e in out:
                if e['mesh'] in S_: e['steps'] = [[e['pos'], e.get('nrm', 0)] if q is None else [add(q[0]), add(q[1]) if q[1] is not None else e.get('nrm', 0)] for q in S_[e['mesh']]]
            o.tick('motion', t)
        work = time.perf_counter(); o.join_writer(); o.tick('wait_for_worker', work); o.T.update(zip(('(worker) normals', '(worker) write'), o.work_time)); w0 = time.perf_counter(); o.wait_ring(f); wait = time.perf_counter()-w0
        J = dict(frame=f, bin=f'{f:04d}.bin', cam=cam, instances=dict(offset=0, count=len(R), stride=INST.itemsize), dynamic=out, values=V)
        if o.has_lamps: J['lamps'] = lamps
        if o.images.moves: t = time.perf_counter(); J['images'] = o.images.frame(f, o.out); o.tick('pictures', t)
        if sky: J['world'] = sky
        own = [x['file'] for x in J.get('images', ())]+[y['file'] for m in ([sky]+sky.get('maps', []) if sky else ()) for k in ('env', 'env_horizon') for y in [m.get(k)] if y]
        if own: J['files'] = own
        if moving: J['motion'] = moving
        if o.inst_attrs: J['instance_attrs'] = off; bufs.append(ia)
        o.writer = threading.Thread(target=o.write_frame, args=(f, bufs, J, jobs)); o.writer.start(); o.written.append(f); o.flip ^= 1
        o.T['total'] = time.perf_counter()-T1-wait; o.T['MB'] = sum(a.nbytes for a in bufs)/1e6; o.frame_log.append((f, dict(o.T))); log(f'frame {f}: '+'  '.join(f'{k} {v:.3f}' for k, v in o.T.items()))
    def write_frame(o, f, bufs, J, jobs):
        """Normals, tangents and the file. Runs in a thread while the next frame is evaluated: only touches its own buffers."""
        try:
            t = time.perf_counter()
            for n, *x in jobs: (getattr(D, n) if isinstance(n, str) else n)(*x)
            o.work_time = [time.perf_counter()-t]; t = time.perf_counter(); p = os.path.join(o.out, 'frames', f'{f:04d}'); fl = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_BINARY', 0) | (getattr(os, 'O_SHORT_LIVED', 0) if o.a.temp_frames else 0)      # short lived: Windows keeps it in memory and does not hurry to write it to the disk
            with open(os.open(p+'.bin', fl), 'wb', buffering=0) as h:
                for a in bufs: mv = memoryview(a.view('u1').reshape(-1)); h.write(mv); g = -len(mv) % 16; g and h.write(b'\0'*g)
            
            with open(p+'.json.tmp', 'w', encoding='utf-8') as h: json.dump(J, h, ensure_ascii=False, default=float)
            os.replace(p+'.json.tmp', p+'.json'); o.work_time.append(time.perf_counter()-t)
        except BaseException as e: o.write_error = e
    def join_writer(o):
        if o.writer: o.writer.join(); o.writer = None
        if o.write_error: e = o.write_error; o.write_error = None; raise RuntimeError(f'writing a frame failed: {e!r}')
    def wait_ring(o, f):
        """Ring: never more than --ahead complete frames waiting for the engine."""
        K = o.a.ahead; t = time.time()
        while K:
            o.written = [x for x in o.written if os.path.exists(os.path.join(o.out, 'frames', f'{x:04d}.json'))]
            if len(o.written) < K: return
            if time.time()-t > o.a.ring_timeout: raise RuntimeError(f'ring: nobody consumed a frame for {o.a.ring_timeout}s')
            time.sleep(.01)


def frame_list(t):
    o = []
    for p in t.split(','):
        p, st = (p.split(':')+['1'])[:2]; a, b = p.split('-') if '-' in p else (p, p); o += range(int(a), int(b)+1, int(st))
    return list(dict.fromkeys(o))

def parse(argv):
    q = argparse.ArgumentParser(prog='hayate_export'); A = q.add_argument
    A('--out', required=True); A('--frames', default='', help='1-10,20,30-40:2 (default: current frame)'); A('--hook', default='', help='python file with load() and set_frame(f)'); A('--ahead', type=int, default=0, help='ring mode: at most K unread frames'); A('--ring-timeout', type=float, default=1800)
    A('--dynamic', default='', help='names of meshes known to deform'); A('--probe', type=int, default=4, help='frames looked at to find deforming meshes (0 = none)'); A('--height', type=int, default=0, help='height of the picture when it is not the one of the scene (adaptive subdivision follows it)'); A('--static-only', action='store_true'); A('--env-width', type=int, default=4096); A('--no-prev', action='store_true', help='do not evaluate frame f-1 for the first frame of a run'); A('--static-tangents', action='store_true'); A('--allow-object-motion', action='store_true'); A('--keep-frames', action='store_true'); A('--attach', action='store_true', help='the package in --out was exported from the same scene: check that and only write frames'); A('--no-world-check', action='store_true'); A('--temp-frames', action='store_true', help='frame files are read and deleted at once: let Windows keep them in memory')
    return q.parse_args(argv)

def run(argv):
    a = parse(argv); sys.path.insert(0, HERE); o = Exporter(a); o.status('running', phase='static'); o.written = []
    try:
        if o.hook and hasattr(o.hook, 'load'): t = time.time(); o.hook.load(); log(f'hook load {time.time()-t:.1f}s')
        fr = frame_list(a.frames) if a.frames else [o.s.frame_current]; o.all_frames = fr; o.sync_visibility()
        if a.attach:
            try: o.attach(fr)
            except Stale as e: log(f'the package does not fit this scene any more ({e}): exporting it again'); a.attach = False; o.reset(); o.static(fr)
        else: o.static(fr)
        if a.static_only: fr = []
        ph = lambda: o.status('running', phase='frames', dynamic=[m.name for m in o.meshes if m.dynamic]); ph()
        i = 0
        while i < len(fr):
            try: o.frame(fr[i]); i += 1
            except LateDynamic as e:
                o.join_writer()
                if a.ahead: o.late = e.args[0]; raise Unsupported(f'meshes {e.args[0]} start to deform at frame {fr[i]} but the engine already read scene.json: pass --dynamic or raise --probe')
                log(f'frame {fr[i]}: found more deforming meshes {e.args[0]}; writing the frames again'); 
                for m in o.meshes: m.dynamic = m.dynamic or m.name in e.args[0]
                o.motion |= '*motion*' in e.args[0]
                o.setup_dynamic(); o.write_scene_json(); o.prev_frame = None; o.prev = None; i = 0; ph()
        o.join_writer(); o.status('done', frames=len(fr), phase='frames', dynamic=[m.name for m in o.meshes if m.dynamic]); return o
    except BaseException as e: o.status('error', error=str(e)[:2000] or repr(e), late=o.late); raise

if __name__ == '__main__':
    try: run(sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else [])
    except (Unsupported, RuntimeError) as e: print('[export] ERROR', e, flush=True); traceback.print_exc(); sys.stdout.flush(); os._exit(1)
    except Exception: traceback.print_exc(); sys.stdout.flush(); os._exit(1)
