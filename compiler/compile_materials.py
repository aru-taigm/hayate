# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Turns the material node trees of scene.json (or out/probe.json) into specialised HLSL.

  python compile_materials.py <package dir | scene.json | probe.json> --out DIR [--only NAME ...]

Writes DIR/mat_NNN.hlsl, DIR/cutout.hlsli and DIR/materials_meta.json (Contract 2 of docs/DESIGN.md).
Node semantics follow the Cycles 5.2 kernel (kernel/svm). Anything unsupported raises Unsupported and
names the material and the node."""
import argparse, hashlib, json, math, os, re, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ir import IR, Stmt, batch_noise, emit, reach, fnum, LAZY_MIN
import colorband

F = np.float32
SHADERS = os.path.join(HERE, '..', 'shaders')


class Unsupported(Exception):
    pass


# ---- numpy versions used for constant folding ----------------------------------------------
def sdiv(a, b):
    b = np.asarray(b, F)
    return np.where(b != 0, np.asarray(a, F) / np.where(b != 0, b, 1), 0)


def smoothstep(a, b, x):
    if x < a: return F(0)
    if x >= b: return F(1)
    t = (x - a) / (b - a)
    return (3 - 2 * t) * (t * t)


def f0_ior(i): return ((i - 1) / (i + 1)) ** 2
def ior_f0(f):
    s = np.sqrt(np.clip(f, 0, F(.99)))
    return (1 + s) / (1 - s)


def principled_f0(ior, level):
    f0 = f0_ior(ior)
    return f0 * 2 * level if level != F(.5) else f0


def principled_eta(ior, level):
    if level == F(.5): return ior
    e = ior_f0(principled_f0(ior, level))
    return 1 / e if ior < 1 else e


def euler(r):
    (cx, cy, cz), (sx, sy, sz) = np.cos(r), np.sin(r)
    return np.array([[cy*cz, sy*sx*cz - cx*sz, sy*cx*cz + sx*sz], [cy*sz, sy*sx*sz + cx*cz, sy*cx*sz - sx*cz], [-sy, cy*sx, cy*cx]], F)


CMP = ('cmp',)
# operation: (HLSL, numpy or None, cost, flags)   {0} {1} {2} = Value, Value_001, Value_002
MATH = {
    'DIVIDE': ('hy_safe_divide({0}, {1})', sdiv, 2, ''), 'POWER': ('hy_safe_pow({0}, {1})', None, 8, ''), 'LOGARITHM': ('hy_safe_log({0}, {1})', None, 6, ''),
    'SQRT': ('sqrt(max({0}, 0.0f))', lambda a: np.sqrt(max(a, F(0))), 2, ''), 'INVERSE_SQRT': ('hy_math_inverse_sqrt({0})', None, 2, ''), 'ABSOLUTE': ('abs({0})', np.abs, 1, 'z'),
    'RADIANS': ('({0} * 0.0174532925f)', lambda a: a * F(math.pi / 180), 1, ''), 'DEGREES': ('({0} * 57.2957795f)', lambda a: a * F(180 / math.pi), 1, ''),
    'MINIMUM': ('min({0}, {1})', np.minimum, 1, 'c'), 'MAXIMUM': ('max({0}, {1})', np.maximum, 1, 'c'),
    'LESS_THAN': ('(({0} < {1}) ? 1.0f : 0.0f)', lambda a, b: F(a < b), 1, 'zoC'), 'GREATER_THAN': ('(({0} > {1}) ? 1.0f : 0.0f)', lambda a, b: F(a > b), 1, 'zoC'),
    'ROUND': ('floor({0} + 0.5f)', lambda a: np.floor(a + F(.5)), 1, 'zo'), 'FLOOR': ('floor({0})', np.floor, 1, 'zo'), 'CEIL': ('ceil({0})', np.ceil, 1, 'zo'),
    'FRACT': ('hy_fract({0})', lambda a: a - np.floor(a), 1, ''), 'MODULO': ('hy_math_modulo({0}, {1})', None, 3, ''), 'FLOORED_MODULO': ('hy_math_floored_modulo({0}, {1})', None, 3, ''),
    'TRUNC': ('trunc({0})', np.trunc, 1, 'zo'), 'SNAP': ('(floor(hy_safe_divide({0}, {1})) * {1})', None, 3, 'z'), 'WRAP': ('hy_math_wrap({0}, {1}, {2})', None, 4, ''),
    'PINGPONG': ('hy_math_pingpong({0}, {1})', None, 4, ''), 'SINE': ('sin({0})', np.sin, 2, ''), 'COSINE': ('cos({0})', np.cos, 2, ''), 'TANGENT': ('tan({0})', np.tan, 3, ''),
    'SINH': ('sinh({0})', np.sinh, 4, ''), 'COSH': ('cosh({0})', np.cosh, 4, ''), 'TANH': ('tanh({0})', np.tanh, 4, ''),
    'ARCSINE': ('asin(clamp({0}, -1.0f, 1.0f))', None, 4, ''), 'ARCCOSINE': ('acos(clamp({0}, -1.0f, 1.0f))', None, 4, ''), 'ARCTANGENT': ('atan({0})', np.arctan, 4, ''),
    'ARCTAN2': ('hy_math_atan2({0}, {1})', None, 6, ''), 'SIGN': ('hy_math_sign({0})', np.sign, 1, ''), 'EXPONENT': ('exp({0})', np.exp, 2, ''),
    'COMPARE': ('hy_math_compare({0}, {1}, {2})', lambda a, b, c: F(a == b or abs(a - b) <= max(c, F(1.1920929e-7))), 2, 'zoC'),
    'SMOOTH_MIN': ('hy_math_smoothmin({0}, {1}, {2})', None, 6, ''), 'SMOOTH_MAX': ('(-hy_math_smoothmin(-{0}, -{1}, {2}))', None, 6, '')}
NARG = {'WRAP': 3, 'COMPARE': 3, 'SMOOTH_MIN': 3, 'SMOOTH_MAX': 3}
VMATH = {  # -> vector
    'DIVIDE': ('hy_safe_divide({0}, {1})', sdiv), 'CROSS_PRODUCT': ('cross({0}, {1})', np.cross), 'PROJECT': ('hy_vmath_project({0}, {1})', None),
    'REFLECT': ('hy_vmath_reflect({0}, {1})', None), 'FACEFORWARD': ('((dot({2}, {1}) < 0.0f) ? {0} : -{0})', None), 'NORMALIZE': ('hy_safe_normalize({0})', None),
    'SNAP': ('(floor(hy_safe_divide({0}, {1})) * {1})', None), 'ROUND': ('floor({0} + 0.5f)', None), 'FLOOR': ('floor({0})', np.floor), 'CEIL': ('ceil({0})', np.ceil),
    'MODULO': ('hy_vmath_modulo({0}, {1})', None), 'WRAP': ('hy_vmath_wrap({0}, {1}, {2})', None), 'FRACTION': ('({0} - floor({0}))', lambda a: a - np.floor(a)),
    'ABSOLUTE': ('abs({0})', np.abs), 'POWER': ('hy_vmath_pow({0}, {1})', None), 'SIGN': ('hy_vmath_sign({0})', np.sign), 'MINIMUM': ('min({0}, {1})', np.minimum),
    'MAXIMUM': ('max({0}, {1})', np.maximum), 'SINE': ('sin({0})', np.sin), 'COSINE': ('cos({0})', np.cos), 'TANGENT': ('tan({0})', np.tan)}
BLEND = {'MIX': 'blend', 'ADD': 'add', 'MULTIPLY': 'mul', 'SCREEN': 'screen', 'OVERLAY': 'overlay', 'SUBTRACT': 'sub', 'DIVIDE': 'div', 'DIFFERENCE': 'diff', 'EXCLUSION': 'exclusion',
         'DARKEN': 'dark', 'LIGHTEN': 'light', 'DODGE': 'dodge', 'BURN': 'burn', 'HUE': 'hue', 'SATURATION': 'sat', 'VALUE': 'val', 'COLOR': 'color', 'SOFT_LIGHT': 'soft', 'LINEAR_LIGHT': 'linear'}
# Modes that return A unchanged when the factor is 0.
KEEPS_A = {'MIX', 'ADD', 'MULTIPLY', 'SCREEN', 'OVERLAY', 'SUBTRACT', 'DIVIDE', 'DIFFERENCE', 'DARKEN', 'LIGHTEN', 'SOFT_LIGHT', 'LINEAR_LIGHT'}
NOISE = {'MULTIFRACTAL': 0, 'FBM': 1, 'HYBRID_MULTIFRACTAL': 2, 'RIDGED_MULTIFRACTAL': 3, 'HETERO_TERRAIN': 4}
MAPR = {'LINEAR': 0, 'STEPPED': 1, 'SMOOTHSTEP': 2, 'SMOOTHERSTEP': 3}
LP = {'Is Camera Ray': ('vis', 'CAMERA'), 'Is Shadow Ray': ('vis', 'SHADOW'), 'Is Diffuse Ray': ('vis', 'DIFFUSE'), 'Is Glossy Ray': ('vis', 'GLOSSY'), 'Is Transmission Ray': ('vis', 'TRANSMIT'),
      'Is Volume Scatter Ray': ('vis', 'VOLUME_SCATTER'), 'Is Singular Ray': ('path_flags', 'SINGULAR'), 'Is Reflection Ray': ('path_flags', 'REFLECT')}
# What hy_cutout() may not read: view dependent or expensive things (P, bary, streams, images and object data are fine).
NOT_IN_CUTOUT = {'N', 'Ng', 'I', 'vis', 'ao', 'bevel', 'tan', 'cam', 'bf', 'ray', 'tri', 'particle'}


class Mat:
    def __init__(self, index, name, tree, opt):
        self.index, self.name, self.opt = index, name, opt
        self.ir = IR()
        self.nodes = {n['name']: n for n in tree['nodes']}
        self.src = {}
        for a, b, c, d in tree['links']:
            if (c, d) in self.src:
                raise Unsupported(f'{name}/{c}: several links into {d}')
            self.src[c, d] = (a, b)
        self.memo, self.mode, self.alphas, self.within, self.merged, self.kinds = {}, 'surface', {}, None, {}, {}
        self.grids = opt.get('grids', {}).get(name, ())          # attributes that are grids of a volume
        if self.grids:                                           # a node of its own for every reader, see linear()
            for i, (k, (a, b)) in enumerate(list(self.src.items())):
                if self.nodes[a]['type'] == 'ATTRIBUTE': n = dict(self.nodes[a], name='%s#%d' % (a, i)); self.nodes[n['name']] = n; self.src[k] = (n['name'], b)
        self.attrs, self.uvs, self.tangents, self.images, self.values, self.rgb = [], [], [], [], [], []
        self.decls, self.flags, self.etas, self.glass, self.huang = [], set(), [], [], []
        self.colors = set()          # values that are colours >= 0 (stored with a shared exponent in the material cache)

    def bad(self, n, why):
        raise Unsupported(f'material "{self.name}", node "{n["name"]}" ({n["type"]}): {why}')

    def alpha_read(self, n):
        """Is the Alpha output of a picture connected to something that reaches the output? Only then Cycles divides the colour by the alpha of the picture
        (ImageTextureNode::compile). It first cuts off what a mix with a fixed factor never shows, and merges equal nodes, so an equal node counts too. Samples of
        a bump height come from a copy of the nodes in front of the height, where only links among them count (self.within, see n_BUMP)."""
        if self.within not in self.alphas:
            seen, todo = set(), [self.within] if self.within else [x['name'] for x in self.nodes.values() if x['type'] == 'OUTPUT_MATERIAL']; into, found = {}, set()
            for (c, d), (a, b) in self.src.items(): into.setdefault(c, []).append((d, a, b))
            while todo:
                k = todo.pop()
                if k in seen: continue
                seen.add(k); off = self.unseen(self.nodes[k])
                for d, a, b in into.get(k, ()):
                    if d in off: continue
                    todo.append(a)
                    if self.nodes[a]['type'] == 'TEX_IMAGE' and b == 'Alpha': found.add(self.same(a))
            self.alphas[self.within] = found
        return self.same(n['name']) in self.alphas[self.within]

    def unseen(self, n):
        """Inputs of a mix that never show because its factor is not linked and 0 or 1 (ConstantFolder::fold_mix and MixClosureNode::constant_fold in Cycles)."""
        t, p = n['type'], n['props']; kind = p.get('blend_type', 'MIX')
        if t == 'MIX_SHADER': f, a, b, kind = 'Fac', 'Shader', 'Shader_001', 'MIX'
        elif t == 'MIX_RGB': f, a, b = 'Fac', 'Color1', 'Color2'
        elif t == 'MIX':
            q = {'FLOAT': 'Float', 'VECTOR': 'Vector', 'RGBA': 'Color'}.get(p['data_type'])
            if q is None or q == 'Vector' and p.get('factor_mode', 'UNIFORM') != 'UNIFORM': return ()
            f, a, b = 'Factor_Float', 'A_' + q, 'B_' + q
            if q != 'Color': kind = 'MIX'
        else: return ()
        if self.linked(n, f): return ()
        v = n['ins'][f]
        if t != 'MIX' or p.get('clamp_factor', True): v = min(max(v, 0.0), 1.0)
        if v == 0.0 and kind not in ('LIGHTEN', 'DODGE', 'BURN'): return (b,)
        return (a,) if v == 1.0 and kind == 'MIX' else ()

    def same(self, k):
        """A number that is the same for nodes that Cycles merges: equal settings, and inputs that are equal or come from the same output of nodes that are merged."""
        todo = [k]
        while todo:
            k = todo[-1]; n = self.nodes[k]; more = [self.src[k, i][0] for i in n['in_types'] if (k, i) in self.src and self.src[k, i][0] not in self.merged]
            if more and k not in self.merged: todo += more; continue
            todo.pop()
            if k in self.merged: continue
            I = [(i, (self.merged[self.src[k, i][0]], self.src[k, i][1]) if (k, i) in self.src else repr(n['ins'].get(i))) for i in sorted(n['in_types'])]
            self.merged[k] = self.kinds.setdefault(repr((I, sorted((a, repr(b)) for a, b in n.items() if a not in ('name', 'mute', 'ins', 'in_types', 'out_types')))), len(self.kinds))
        return self.merged[k]

    # ---- helpers -------------------------------------------------------------------------
    def c(self, v): return self.ir.const(v)
    def mk(self, *a, **k): return self.ir.mk(*a, **k)

    def slot(self, table, name):
        if name not in table: table.append(name)
        return table.index(name)

    def tan(self, uv):
        """Slot of a tangent stream. On a mesh whose vertices are displaced Cycles computes the tangents again, from the displaced mesh."""
        return self.slot(self.tangents, 'tan:' + ('*displaced:' if self.name in self.opt.get('displaced', ()) else '') + uv)

    def heavy(self, e):
        return e.v is None and sum(x.cost for x in reach([e]) if x.v is None) >= LAZY_MIN

    def splat(self, e):
        if e.t == 'v': return e
        return self.c([e.v] * 3) if e.v is not None else self.mk('v', '((float3){0})', e)

    def vec(self, a, b, c):
        if a is b is c: return self.splat(a)
        return self.mk('v', 'float3({0}, {1}, {2})', a, b, c, py=lambda *x: x)

    def comp(self, e, i):
        if e.v is not None: return self.c(e.v[i])
        if e.fmt == 'float3({0}, {1}, {2})': return e.args[i]
        if e.fmt == '((float3){0})': return e.args[0]
        if e.fmt == 'float3({0}, 0.0f)': return self.c(0) if i == 2 else self.mk('f', '{0}.' + 'xy'[i], e.args[0], cost=0)
        return self.mk('f', '{0}.' + 'xyzw'[i], e, cost=0, zero=e.zero, one=e.one)

    def pair(self, a, b):
        t = 'v' if 'v' in (a.t, b.t) else a.t
        if t == 'v' and a.t != 'v' and a.v is not None: a = self.splat(a)
        if t == 'v' and b.t != 'v' and b.v is not None: b = self.splat(b)
        return t, a, b

    @staticmethod
    def isv(e, x): return e.v is not None and bool(np.all(e.v == F(x)))

    def mul(self, a, b):
        t, a, b = self.pair(a, b)
        for x, y in ((a, b), (b, a)):
            if self.isv(x, 0): return self.c([0.] * 3 if t == 'v' else 0.)
            if self.isv(x, 1) and y.t == t: return y
        # a zero on one side makes the other side irrelevant
        if a.t == b.t == 'f' and (a.zero or b.zero) and a.v is None and b.v is None and a is not b:
            z, o = (a, b) if a.zero and (not b.zero or sum(x.cost for x in reach([a])) <= sum(x.cost for x in reach([b]))) else (b, a)
            if self.heavy(o):
                o2 = self.ir.choose(self.ne0(z), o, self.c(0))
                return self.mk('f', '({0} * {1})', z, o2, py=lambda x, y: x * y, zero=True, one=z.one and o.one)
        return self.mk(t, '({0} * {1})', a, b, py=lambda x, y: x * y, zero=a.zero or b.zero, one=a.one and b.one)

    def add(self, a, b):
        t, a, b = self.pair(a, b)
        for x, y in ((a, b), (b, a)):
            if self.isv(x, 0) and y.t == t: return y
        return self.mk(t, '({0} + {1})', a, b, py=lambda x, y: x + y, zero=a.zero and b.zero, one=(a.zero and b.one) or (a.one and b.zero))

    def sub(self, a, b):
        t, a, b = self.pair(a, b)
        if self.isv(b, 0) and a.t == t: return a
        return self.mk(t, '({0} - {1})', a, b, py=lambda x, y: x - y, zero=self.isv(a, 1) and b.one, one=self.isv(a, 1) and b.zero,
                       tags=('unit',) if self.isv(a, 1) and 'unit' in b.tags else ())

    def om(self, a): return self.sub(self.c(1), a)
    def ne0(self, a): return self.mk('b', '({0} != 0.0f)', a, py=None, tags=('ne0',))

    def sat(self, e):
        if e.v is not None: return self.c(np.clip(e.v, 0, 1))
        if 'unit' in e.tags or e.fmt == 'saturate({0})': return e
        return self.mk(e.t, 'saturate({0})', e, py=lambda x: np.clip(x, 0, 1), zero=True, one=True, tags=('unit',))

    def clampv(self, e, lo, hi):
        if e.v is not None: return self.c(np.clip(e.v, lo, hi))
        return self.mk(e.t, 'clamp({0}, %s, %s)' % (fnum(lo), fnum(hi)), e, zero=lo == 0, one=hi == 1)

    def maxv(self, e, lo):
        if e.v is not None: return self.c(np.maximum(e.v, F(lo)))
        return self.mk(e.t, 'max({0}, %s)' % fnum(lo), e, py=lambda x: np.maximum(x, F(lo)), zero=lo == 0)

    def minv(self, e, hi):
        if e.v is not None: return self.c(np.minimum(e.v, F(hi)))
        return self.mk(e.t, 'min({0}, %s)' % fnum(hi), e, py=lambda x: np.minimum(x, F(hi)), one=hi == 1)

    def neg(self, e): return self.mk(e.t, '(-{0})', e, py=lambda x: -x, cost=0)

    def conv(self, ek, want):
        e, k = ek
        if want == 'f':
            if e.t == 'f': return e
            if k == 'c':
                y = self.opt['rgb_to_y']
                return self.mk('f', 'dot({0}, float3(%s))' % ', '.join(fnum(x) for x in y), e, py=lambda v: F(np.dot(v, np.asarray(y, F))), zero=e.zero, one=e.one)
            return self.mk('f', 'hy_average({0})', e, py=lambda v: F(sum(v) * F(1 / 3)))
        return self.splat(e)

    # ---- inputs ----------------------------------------------------------------------------
    def linked(self, n, s): return (n['name'], s) in self.src

    def inp(self, n, s, want, var):
        """Input socket as float ('f') or float3 ('v')."""
        l = self.src.get((n['name'], s))
        if l: return self.conv(self.ev(l[0], l[1], var), want)
        if s not in n['ins']: self.bad(n, f'input "{s}" has no value')
        v = n['ins'][s]
        if isinstance(v, (list, tuple)):
            return self.conv((self.c(v[:3]), 'c' if len(v) == 4 else 'v'), want)
        return self.conv((self.c(float(v)), 'f'), want)

    def copied(self, n, s, want, var, copy):
        """An input as Cycles computes it for a bump sample: from a copy of the nodes in front of it, see alpha_read()."""
        old = self.within; l = self.src.get((n['name'], s))
        if copy and l: self.within = l[0]
        try: return self.inp(n, s, want, var)
        finally: self.within = old

    def normal(self, n, s, var):
        return self.inp(n, s, 'v', var) if self.linked(n, s) else self.N()

    def N(self): return self.mk('v', 'c.N', cost=0, reads=('N',))

    def P(self, var):
        if var is None: return self.mk('v', 'c.P', cost=0, reads=('P',))
        return self.mk('v', '(c.P + c.dPd%s * %s)' % ('xy'[var[0]], fnum(var[1])), cost=2, reads=('P',))

    def bary(self, var):
        if var is None: return self.mk('d', 'c.bary', cost=0, reads=('bary',))
        return self.mk('d', '(c.bary + float2(c.du.{0}, c.dv.{0}) * {1})'.format('xy'[var[0]], fnum(var[1])), cost=2, reads=('bary',))

    def Pobj(self, var):
        if self.mode == 'volume': return self.mk('v', 'Po', cost=0, reads=('Po',))
        return self.mk('v', 'hy_transform_point(c.w2o, {0})', self.P(var), cost=9, reads=('P',))
    def generated(self, var):
        if self.mode == 'volume': return self.mk('v', 'Pg', cost=0, reads=('Pg',))            # volume_normalized_position()
        return self.mk('v', 'HY_GENERATED(c, %du, {0}, %s)' % (self.attr('generated'), 'c.P' if var is None else '(c.P + c.dPd%s * %s)' % ('xy'[var[0]], fnum(var[1]))), self.bary(var), cost=20, reads=('attr',))
    def grid(self, name): return '%du, Po, %s' % (self.opt['grid_names'].index(name) + 1, str(self.opt['grid_cubic'].get(self.name, False)).lower())
    def grid_index(self, name): return self.opt['grid_names'].index(name) + 1
    def linear(self, k):
        """How Cycles mixes the voxels of a grid for the node k. Where the value is only scaled, shifted and split on its way to an input of a closure it takes one voxel at random: 1 if the closure
        is proportional to that input, so that the mean of the voxels does the same, 2 if not. Everywhere else it mixes them first, 0. (For colours with alpha this differs: they are divided by it after they are mixed.)"""
        def one(c, s):
            n = self.nodes[c]; t, p = n['type'], n['props']; const = lambda i: not self.linked(n, i) and np.all(np.asarray(n['ins'].get(i, 0.0), float) == 1)
            if t in ('VECT_MATH', 'MATH'): ok = p.get('operation') in ('ADD', 'SUBTRACT', 'MULTIPLY', 'SCALE', 'DIVIDE') and sum(x == c for x, _ in self.src) == 1 and not p.get('use_clamp')
            elif t in ('SEPARATE_COLOR', 'COMBINE_COLOR', 'SEPXYZ', 'COMBXYZ'): ok = p.get('mode', 'RGB') == 'RGB'
            elif t == 'GAMMA': ok = const('Gamma')                # Cycles drops the node
            elif t in ('PRINCIPLED_VOLUME', 'VOLUME_SCATTER', 'VOLUME_ABSORPTION', 'VOLUME_COEFFICIENTS', 'EMISSION'): return 2 if s in ('Absorption Color', 'Temperature', 'Anisotropy', 'IOR', 'Backscatter', 'Alpha', 'Diameter') else 1
            else: ok = t == 'REROUTE'
            return self.linear(c) if ok else 0
        r = [one(c, d) for (c, d), (a, _) in self.src.items() if a == k]; return 0 if 0 in r or not r else max(r)
    def attr(self, name): return self.slot(self.attrs, 'attr:' + name)
    def uv(self, name, var): return self.mk('d', 'hy_uv(c, %du, {0})' % self.slot(self.uvs, 'uv:' + name), self.bary(var), cost=15, reads=('uv',))

    # ---- evaluation -------------------------------------------------------------------------
    def ev(self, name, sock, var=None):
        k = (name, sock, var, self.mode, self.within)
        r = self.memo.get(k)
        if r is None:
            self.memo[k] = 'busy'
            n = self.nodes[name]
            if n.get('mute'): self.bad(n, 'muted node (the exporter must resolve it)')
            fn = getattr(self, 'n_' + n['type'], None)
            if fn is None: self.bad(n, 'node type is not supported')
            e, kind = fn(n, n['props'], sock, var)
            r = self.memo[k] = (e, kind)
        elif r == 'busy':
            raise Unsupported(f'material "{self.name}": cycle through node "{name}"')
        return r

    def n_REROUTE(self, n, p, s, var):
        l = self.src.get((n['name'], 'Input'))
        if not l: self.bad(n, 'unconnected reroute')
        return self.ev(l[0], l[1], var)

    def n_VALUE(self, n, p, s, var):
        v = n.get('outs', {}).get(s, 0.0)
        if n['name'].endswith('/const'): return self.c(v), 'f'      # made by the exporter for a constant link
        T = self.opt['values']
        i = next((i for i, x in enumerate(T) if x['material'] == self.name and x['node'] == n['name']), None)
        if i is None:
            i = len(T)
            T.append(dict(material=self.name, node=n['name'], socket=s, default=v))
        if i not in self.values: self.values.append(i)
        return self.mk('f', 'hy_value(%du)' % i, cost=2), 'f'

    def n_ANIM(self, n, p, s, var):
        """An input with key frames (made by the exporter): its value is in the table of the frame."""
        ty = n['out_types'][s]; v = n['outs'][s]; T = self.opt['values']; i = next((i for i, x in enumerate(T) if x['material'] == self.name and x['node'] == n['name']), None)
        if i is None: i = len(T); T.append(dict(material=self.name, node=n['name'], socket=s, default=float(v[0] if isinstance(v, (list, tuple)) else v)))
        if i not in self.values: self.values.append(i)
        return (self.mk('v', 'hy_value3(%du)' % i, cost=2), 'c' if ty == 'RGBA' else 'v') if isinstance(v, (list, tuple)) else (self.mk('f', 'hy_value(%du)' % i, cost=2), 'f')

    def n_RGB(self, n, p, s, var):
        if 'outs' not in n: self.bad(n, 'no output value in the package')
        if not n['name'].endswith('/const'): self.slot(self.rgb, n['name'])
        return self.c(n['outs'][s][:3]), 'c'

    def n_MATH(self, n, p, s, var):
        op, ids = p['operation'], ('Value', 'Value_001', 'Value_002')
        i = lambda k: self.inp(n, ids[k], 'f', var)
        if op == 'ADD': r = self.add(i(0), i(1))
        elif op == 'SUBTRACT': r = self.sub(i(0), i(1))
        elif op == 'MULTIPLY': r = self.mul(i(0), i(1))
        elif op == 'MULTIPLY_ADD': r = self.add(self.mul(i(0), i(1)), i(2))
        elif op in MATH:
            fmt, py, cost, fl = MATH[op]
            na = NARG.get(op) or (2 if '{1}' in fmt else 1)
            a = [i(k) for k in range(na)]
            z, o = 'z' in fl, 'o' in fl
            if fl == 'z': z = a[0].zero
            if fl == 'c': z, o = any(x.zero for x in a), any(x.one for x in a)
            if op == 'POWER' and a[1].v is not None:
                if self.isv(a[1], 1): a, fmt, cost = a[:1], '{0}', 0
                z, o = a[0].zero, a[0].one
            if op == 'DIVIDE' and a[1].v is not None and a[1].v != 0:
                r = self.mk('f', '({0} / {1})', *a, py=sdiv, zero=a[0].zero)
            else:
                r = self.mk('f', fmt, *a, py=py, cost=cost, zero=z, one=o, tags=('cmp', 'unit') if 'C' in fl else ())
        else: self.bad(n, f'operation {op}')
        return (self.sat(r) if p.get('use_clamp') else r), 'f'

    def n_VECT_MATH(self, n, p, s, var):
        op, ids = p['operation'], ('Vector', 'Vector_001', 'Vector_002')
        i = lambda k: self.inp(n, ids[k], 'v', var)
        if s == 'Value':
            if op == 'DOT_PRODUCT': return self.mk('f', 'dot({0}, {1})', i(0), i(1), py=lambda a, b: F(np.dot(a, b)), cost=3), 'f'
            if op == 'DISTANCE': return self.mk('f', 'distance({0}, {1})', i(0), i(1), cost=5), 'f'
            if op == 'LENGTH': return self.mk('f', 'length({0})', i(0), py=lambda a: F(np.sqrt(np.dot(a, a))), cost=4), 'f'
            return self.c(0), 'f'
        if op == 'ADD': r = self.add(i(0), i(1))
        elif op == 'SUBTRACT': r = self.sub(i(0), i(1))
        elif op == 'MULTIPLY': r = self.mul(i(0), i(1))
        elif op == 'MULTIPLY_ADD': r = self.add(self.mul(i(0), i(1)), i(2))
        elif op == 'SCALE': r = self.splat(self.mul(i(0), self.inp(n, 'Scale', 'f', var)))
        elif op == 'REFRACT': r = self.mk('v', 'hy_refract({0}, hy_safe_normalize({1}), {2})', i(0), i(1), self.inp(n, 'Scale', 'f', var), cost=12)
        elif op in VMATH:
            fmt, py = VMATH[op]
            r = self.mk('v', fmt, *[i(k) for k in range(3 if '{2}' in fmt else 2 if '{1}' in fmt else 1)], py=py, cost=5)
        elif op in ('DOT_PRODUCT', 'DISTANCE', 'LENGTH'): r = self.c([0, 0, 0])
        else: self.bad(n, f'operation {op}')
        return r, 'v'

    # ---- converters
    def n_SEPXYZ(self, n, p, s, var): return self.comp(self.inp(n, 'Vector', 'v', var), 'XYZ'.index(s)), 'f'
    def n_COMBXYZ(self, n, p, s, var): return self.vec(*[self.inp(n, k, 'f', var) for k in 'XYZ']), 'v'

    def n_SEPARATE_COLOR(self, n, p, s, var):
        e = self.inp(n, 'Color', 'v', var)
        if p['mode'] != 'RGB': e = self.mk('v', 'hy_rgb_to_%s({0})' % p['mode'].lower(), e, cost=15)
        return self.comp(e, ('Red', 'Green', 'Blue').index(s)), 'f'

    def n_COMBINE_COLOR(self, n, p, s, var):
        e = self.vec(*[self.inp(n, k, 'f', var) for k in ('Red', 'Green', 'Blue')])
        return (e if p['mode'] == 'RGB' else self.mk('v', 'hy_%s_to_rgb({0})' % p['mode'].lower(), e, cost=15)), 'c'

    def n_RGBTOBW(self, n, p, s, var): return self.conv((self.inp(n, 'Color', 'v', var), 'c'), 'f'), 'f'

    def n_CLAMP(self, n, p, s, var):
        a = [self.inp(n, k, 'f', var) for k in ('Value', 'Min', 'Max')]
        return self.mk('f', 'clamp({0}, {1}, {2})' if p.get('clamp_type', 'MINMAX') == 'MINMAX' else 'hy_clamp_range({0}, {1}, {2})', *a, zero=self.isv(a[1], 0), one=self.isv(a[2], 1)), 'f'

    def n_MAP_RANGE(self, n, p, s, var):
        t = p['interpolation_type']
        if p['data_type'] == 'FLOAT':
            a = [self.inp(n, k, 'f', var) for k in ('Value', 'From Min', 'From Max', 'To Min', 'To Max')]
            z = self.isv(a[3], 0) or self.isv(a[4], 0)
            o = self.isv(a[3], 1) or self.isv(a[4], 1)
            unit = ('unit',) if all(x.v is not None and 0 <= x.v <= 1 for x in a[3:]) else ()
            if t == 'STEPPED':
                r = self.mk('f', 'hy_map_range_stepped({0}, {1}, {2}, {3}, {4}, {5})', *a, self.inp(n, 'Steps', 'f', var), cost=6, zero=z, one=o)
            elif t == 'LINEAR':
                r = self.mk('f', 'hy_map_range_linear({0}, {1}, {2}, {3}, {4})', *a, cost=4, zero=z and p['clamp'], one=o and p['clamp'],
                            py=lambda v, a0, a1, b0, b1: b0 + ((v - a0) / (a1 - a0)) * (b1 - b0) if a1 != a0 else F(0))
            else:
                py = None
                if t == 'SMOOTHSTEP':
                    py = lambda v, a0, a1, b0, b1: F(0) if a0 == a1 else b0 + (1 - smoothstep(a1, a0, v) if a0 > a1 else smoothstep(a0, a1, v)) * (b1 - b0)
                return self.mk('f', 'hy_map_range_%s({0}, {1}, {2}, {3}, {4})' % t.lower(), *a, cost=6, zero=z, one=o, tags=unit, py=py), 'f'
            if p['clamp']:
                r = self.mk('f', 'hy_clamp_range({0}, {1}, {2})', r, a[3], a[4], cost=2, zero=z, one=o, tags=unit, py=lambda v, l, h: np.clip(v, min(l, h), max(l, h)))
            return r, 'f'
        if p['data_type'] != 'FLOAT_VECTOR': self.bad(n, f'data type {p["data_type"]}')
        a = [self.inp(n, k, 'v', var) for k in ('Vector', 'From_Min_FLOAT3', 'From_Max_FLOAT3', 'To_Min_FLOAT3', 'To_Max_FLOAT3', 'Steps_FLOAT3')]
        return self.mk('v', 'hy_vmap_range({0}, {1}, {2}, {3}, {4}, {5}, %du, %s)' % (MAPR[t], 'true' if p['clamp'] else 'false'), *a, cost=16), 'v'

    # ---- colour
    def lerp_flags(self, t, a, b):
        return dict(zero=(a.zero and b.zero) or (t.one and b.zero) or (t.zero and a.zero), one=(a.one and b.one) or (t.one and b.one) or (t.zero and a.one))

    def blend(self, mode, t, a, b):
        """a, b float3 or (MIX only) float; the factor is already clamped."""
        if self.isv(t, 0) and mode in KEEPS_A: return a
        if mode == 'MIX' and self.isv(t, 1): return b
        if mode == 'MIX' and a is b: return a
        fl = self.lerp_flags(t, a, b) if mode == 'MIX' else {}
        z = self.c(0) if a.t == 'f' else self.c([0, 0, 0])
        if t.v is None:
            if mode in KEEPS_A and t.zero and self.heavy(b): b = self.ir.choose(self.ne0(t), b, z)
            if mode == 'MIX' and t.one and self.heavy(a): a = self.ir.choose(self.mk('b', '({0} != 1.0f)', t, tags=('ne1',)), a, z)
        if a.t == 'f': return self.mk('f', 'hy_mix_float({0}, {1}, {2})', t, a, b, cost=2, py=lambda t, a, b: a * (1 - t) + b * t, **fl)
        py = {'MIX': lambda t, a, b: a + t * (b - a), 'MULTIPLY': lambda t, a, b: a + t * (a * b - a), 'ADD': lambda t, a, b: a + t * (a + b - a)}.get(mode)
        return self.mk('v', 'hy_mix_%s({0}, {1}, {2})' % BLEND[mode], t, a, b, cost=8 if mode in KEEPS_A else 25, py=py, **fl)

    def n_MIX(self, n, p, s, var):
        dt = p['data_type']
        fac = lambda k, w: (self.sat(self.inp(n, k, w, var)) if p.get('clamp_factor', True) else self.inp(n, k, w, var))
        if dt == 'FLOAT': return self.blend('MIX', fac('Factor_Float', 'f'), self.inp(n, 'A_Float', 'f', var), self.inp(n, 'B_Float', 'f', var)), 'f'
        if dt == 'VECTOR':
            a, b = self.inp(n, 'A_Vector', 'v', var), self.inp(n, 'B_Vector', 'v', var)
            if p.get('factor_mode', 'UNIFORM') == 'UNIFORM': return self.blend('MIX', fac('Factor_Float', 'f'), a, b), 'v'
            return self.mk('v', 'hy_mix_vector_nu({0}, {1}, {2})', fac('Factor_Vector', 'v'), a, b, cost=6), 'v'
        if dt != 'RGBA': self.bad(n, f'data type {dt}')
        r = self.blend(p['blend_type'], fac('Factor_Float', 'f'), self.inp(n, 'A_Color', 'v', var), self.inp(n, 'B_Color', 'v', var))
        return (self.sat(r) if p.get('clamp_result') else r), 'c'

    def n_MIX_RGB(self, n, p, s, var):
        r = self.blend(p['blend_type'], self.sat(self.inp(n, 'Fac', 'f', var)), self.inp(n, 'Color1', 'v', var), self.inp(n, 'Color2', 'v', var))
        return (self.sat(r) if p.get('use_clamp') else r), 'c'

    def n_HUE_SAT(self, n, p, s, var):
        return self.mk('v', 'hy_node_hsv({0}, {1}, {2}, {3}, {4})', self.inp(n, 'Color', 'v', var), *[self.inp(n, k, 'f', var) for k in ('Hue', 'Saturation', 'Value', 'Fac')], cost=35), 'c'

    def n_BRIGHTCONTRAST(self, n, p, s, var):
        return self.mk('v', 'hy_node_bright_contrast({0}, {1}, {2})', self.inp(n, 'Color', 'v', var), self.inp(n, 'Bright', 'f', var), self.inp(n, 'Contrast', 'f', var), cost=6), 'c'

    def n_GAMMA(self, n, p, s, var): return self.mk('v', 'hy_node_gamma({0}, {1})', self.inp(n, 'Color', 'v', var), self.inp(n, 'Gamma', 'f', var), cost=12), 'c'
    def n_INVERT(self, n, p, s, var): return self.mk('v', 'hy_node_invert({0}, {1})', self.inp(n, 'Color', 'v', var), self.inp(n, 'Fac', 'f', var), cost=6), 'c'

    def n_VALTORGB(self, n, p, s, var):
        r = n.get('ramp') or self.opt.get('stub_ramp')
        if not r: self.bad(n, 'no "ramp" data in the package')
        try: T = colorband.table(r)
        except ValueError as e: self.bad(n, str(e))
        if n.get('ramp_moves'):                                              # its table comes with every frame
            V = self.opt['values']; i = next((i for i, x in enumerate(V) if x['material'] == self.name and x['node'] == n['name']+'#0'), None)
            if i is None: i = len(V); V += [dict(material=self.name, node=f'{n["name"]}#{k}', socket=s, default=0.) for k in range(len(T))]
            self.values += [i+k for k in range(len(T)) if i+k not in self.values]; q = self.mk('q', 'hy_moving_ramp(%du, %s, {0})' % (i, 'false' if r['interpolation'] == 'CONSTANT' else 'true'), self.inp(n, 'Fac', 'f', var), cost=14)
            return (self.mk('v', '{0}.xyz', q, cost=0), 'c') if s == 'Color' else (self.comp(q, 3), 'f')
        i = self.slot(self.decls, (np.asarray(T, F).tobytes(), r['interpolation'] != 'CONSTANT'))
        q = self.mk('q', 'hy_ramp%d({0})' % i, self.inp(n, 'Fac', 'f', var), cost=12)
        return (self.mk('v', '{0}.xyz', q, cost=0), 'c') if s == 'Color' else (self.comp(q, 3), 'f')

    # ---- curves and other converters
    def curve(self, n, v, t):
        """v (float or float3) through the 257 entry table of the node, sampled and extended like svm/ramp.h."""
        cu = n.get('curves')
        if not cu or 'table' not in cu: self.bad(n, 'no curve table in the package')
        w = 1 if t == 'f' else 3
        T = np.asarray(cu['table'], F).reshape(257, w)
        i = self.slot(self.decls, (T.tobytes(), True, w))
        x = self.mk(t, 'hy_safe_divide({0} - %s, %s)' % ((fnum(cu['min_x']), fnum(cu['max_x'] - cu['min_x'])) if t == 'f' else
                    ('float3(%s)' % ', '.join([fnum(cu['min_x'])] * 3), 'float3(%s)' % ', '.join([fnum(cu['max_x'] - cu['min_x'])] * 3))), v, cost=3)
        if t == 'f': r = self.mk('f', 'hy_ramp%d({0})' % i, x, cost=8)
        else: r = self.vec(*[self.mk('f', 'hy_ramp%d({0}).%s' % (i, 'xyz'[k]), self.comp(x, k), cost=8) for k in range(3)])
        if cu['extend'] != 'EXTRAPOLATED': return r
        lit = lambda a: fnum(a[0]) if t == 'f' else 'float3(%s)' % ', '.join(fnum(y) for y in a[:3])
        ends = (T[0], T[0] - T[1], T[256], T[256] - T[255])
        return self.mk(t, 'hy_curve_extend({0}, {1}, %s)' % ', '.join(lit(e) for e in ends), x, r, cost=6)

    def n_CURVE_RGB(self, n, p, s, var):
        v = self.inp(n, 'Color', 'v', var)
        return self.mk('v', 'hy_mix_vector({0}, {1}, {2})', self.inp(n, 'Fac', 'f', var), v, self.curve(n, v, 'v'), cost=4), 'c'

    def n_CURVE_VEC(self, n, p, s, var):
        v = self.inp(n, 'Vector', 'v', var)
        return self.mk('v', 'hy_mix_vector({0}, {1}, {2})', self.inp(n, 'Fac', 'f', var), v, self.curve(n, v, 'v'), cost=4), 'v'

    def n_CURVE_FLOAT(self, n, p, s, var):
        v = self.inp(n, 'Value', 'f', var)
        return self.mk('f', 'hy_mix_float({0}, {1}, {2})', self.inp(n, 'Factor', 'f', var), v, self.curve(n, v, 'f'), cost=2), 'f'

    def n_WAVELENGTH(self, n, p, s, var): return self.mk('v', 'hy_wavelength({0})', self.inp(n, 'Wavelength', 'f', var), cost=20), 'c'

    # ---- vector nodes
    def n_VECTOR_ROTATE(self, n, p, s, var):
        v, c = self.inp(n, 'Vector', 'v', var), self.inp(n, 'Center', 'v', var)
        t, inv = p['rotation_type'], p['invert']
        if t == 'EULER_XYZ':
            return self.mk('v', '(mul({0} - {2}, hy_euler_to_matrix({1})) + {2})' if inv else '(mul(hy_euler_to_matrix({1}), {0} - {2}) + {2})',
                           v, self.inp(n, 'Rotation', 'v', var), c, cost=30), 'v'
        a = self.inp(n, 'Axis', 'v', var) if t == 'AXIS_ANGLE' else self.c([float(t[0] == k) for k in 'XYZ'])
        angle = self.inp(n, 'Angle', 'f', var)
        return self.mk('v', 'hy_vector_rotate({0}, {1}, {2}, {3})', v, c, a, self.neg(angle) if inv else angle, cost=25), 'v'

    def n_VECT_TRANSFORM(self, n, p, s, var):
        e = self.inp(n, 'Vector', 'v', var)
        a, b, kind = p['convert_from'], p['convert_to'], p['vector_type']
        if a == b: return e, 'v'
        def step(e, fmt, reads=()): return self.mk('v', fmt, e, cost=12, reads=reads)
        cam = {'POINT': 'hy_transform_point', 'VECTOR': 'hy_transform_dir', 'NORMAL': 'hy_transform_normal'}[kind]
        if a == 'CAMERA': e = step(e, 'hy_camera_to_world_%s({0})' % kind.lower(), ('cam',))
        elif a == 'OBJECT': e = step(e, {'POINT': 'hy_transform_point(c.o2w, {0})', 'VECTOR': 'hy_transform_dir(c.o2w, {0})', 'NORMAL': 'hy_normal_o2w(c, {0})'}[kind])
        if b == 'CAMERA': e = step(e, ('hy_safe_normalize(hy_transform_dir(hy_world_to_camera(), {0}))' if kind == 'NORMAL' else cam + '(hy_world_to_camera(), {0})'), ('cam',))
        elif b == 'OBJECT': e = step(e, {'POINT': 'hy_transform_point(c.w2o, {0})', 'VECTOR': 'hy_transform_dir(c.w2o, {0})', 'NORMAL': 'hy_normal_w2o(c, {0})'}[kind])
        return e, 'v'

    def n_NORMAL(self, n, p, s, var):
        if 'outs' not in n: self.bad(n, 'no output value in the package')
        self.slot(self.rgb, n['name'])
        d = np.asarray(n['outs']['Normal'], F)
        l = np.sqrt(np.dot(d, d))
        d = self.c(d / l if l > 0 else d * 0)
        if s == 'Normal': return d, 'v'
        return self.mk('f', 'dot({0}, hy_safe_normalize({1}))', d, self.inp(n, 'Normal', 'v', var), cost=6), 'f'

    def tangent(self, n, slot=None, axis=2, out='{0}'):
        """svm_node_tangent(): from a UV tangent, or radial around an axis of the generated coordinates.
        Cycles 5.2 gives neither tangent output a bump offset (measured), so there is no derivative inside a height."""
        if slot is not None: t = self.mk('v', 'hy_tangent_at(c, %du, {0})' % slot, self.bary(None), cost=25, reads=('tan',))
        else: t = self.mk('v', 'hy_radial_tangent({0}, %du)' % axis, self.mk('v', 'HY_TANGENT_GENERATED(c, %du, {0})' % self.attr('generated'), self.bary(None), cost=20, reads=('attr',)), cost=3)
        return self.mk('v', out.replace('{0}', 'hy_tangent_finish(c, {0})'), t, cost=15, reads=('N',))

    def n_TANGENT(self, n, p, s, var):
        if p['direction_type'] == 'UV_MAP': return self.tangent(n, self.tan(p['uv_map'])), 'v'
        return self.tangent(n, axis='XYZ'.index(p['axis'])), 'v'

    def n_WIREFRAME(self, n, p, s, var):
        size = self.inp(n, 'Size', 'f', var)
        r = self.mk('f', 'hy_wireframe(c, {0}, {1}, %s)' % str(bool(p['use_pixel_size'])).lower(), self.P(var), size, cost=40, zero=True, one=True,
                    reads=('P', 'tri', 'I', 'ray') if p['use_pixel_size'] else ('P', 'tri'), tags=('unit',))
        return r, 'f'

    def n_RADIAL_TILING(self, n, p, s, var):
        v = self.inp(n, 'Vector', 'v', var)
        co = self.mk('d', '{0}.xy', v, cost=0)
        sides = self.maxv(self.inp(n, 'Sides', 'f', var), 2)
        if s == 'Segment ID': return self.mk('f', 'calculate_out_segment_id({0}, {1})', sides, co, cost=10), 'f'
        k = {'Segment Coordinates': 0, 'Segment Width': 1, 'Segment Rotation': 2}.get(s)
        if k is None: self.bad(n, f'output {s}')
        flags = ['true' if k == 0 else 'false', 'true' if k == 1 else 'false', 'true' if p['normalize'] else 'false']
        q = self.mk('q', 'calculate_out_variables(%s, {0}, {1}, {2})' % ', '.join(flags), sides, self.sat(self.inp(n, 'Roundness', 'f', var)), co, cost=60)
        if k == 0: return self.mk('v', 'float3({0}.y, {0}.x, 0.0f)', q, cost=0), 'v'
        return self.comp(q, 2 if k == 1 else 3), 'f'

    n_ShaderNodeRadialTiling = n_RADIAL_TILING       # the type name Blender 5.2 gives the node

    def n_PARTICLE_INFO(self, n, p, s, var):
        if s == 'Index': return self.mk('f', '(float)c.particle', cost=1), 'f'
        if s == 'Random': return self.mk('f', 'hy_uint_to_01(hy_hash2(c.particle, 0u))', cost=10), 'f'
        self.bad(n, f'Particle Info output {s}: the exporter gives no particle data but Index and Random')

    def n_BLACKBODY(self, n, p, s, var): return self.mk('v', 'hy_blackbody({0})', self.inp(n, 'Temperature', 'f', var), cost=20), 'c'

    # ---- textures
    def coord(self, n, var):
        """Vector input of a procedural texture, Generated when unlinked."""
        if self.linked(n, 'Vector'): return self.inp(n, 'Vector', 'v', var)
        return self.generated(var)

    def n_TEX_NOISE(self, n, p, s, var):
        f = lambda k: self.inp(n, k, 'f', var)
        dim, scale = int(p['noise_dimensions'][0]), f('Scale')
        if dim == 1: x = self.mul(f('W'), scale)
        else:
            v = self.mul(self.coord(n, var), scale)
            x = {2: lambda: self.mk('d', '{0}.xy', v, cost=0), 3: lambda: v, 4: lambda: self.mk('q', 'float4({0}, {1})', v, self.mul(f('W'), scale), cost=0)}[dim]()
        if not self.linked(n, 'Distortion') and n['ins']['Distortion'] == 0: pass
        else: x = self.mk(x.t, 'hy_noise_distort({0}, {1})', x, f('Distortion'), cost=45 * dim)
        det, rough = self.clampv(f('Detail'), 0, 15), self.maxv(f('Roughness'), 0)
        oct_ = (math.floor(det.v) + 1 + (det.v % 1 > 0)) if det.v is not None else 8
        ty = {1: 'float', 2: 'float2', 3: 'float3', 4: 'float4'}[dim]
        fmt = 'hy_noise_select<%du, %s, %s>(%%s, {1}, {2}, {3}, {4}, {5})' % (NOISE[p['noise_type']], 'true' if p.get('normalize') else 'false', ty)
        a = (x, det, rough, f('Lacunarity'), f('Offset'), f('Gain'))
        if p['noise_type'] in ('FBM', 'MULTIFRACTAL'): a = a[:4] + (self.c(0), self.c(0))
        val = lambda o: self.mk('f', fmt % ('{0}' + o), *a, cost=22 * 2 ** (dim - 2) * oct_)
        if s == 'Fac': return val(''), 'f'
        o = [' + hy_noise_ofs1[%d]' % k for k in (1, 2)] if dim == 1 else [' + hy_noise_ofs[%d]%s' % (dim - 2 + k, {2: '.xy', 3: '.xyz', 4: ''}[dim]) for k in (2, 3)]
        return self.vec(val(''), val(o[0]), val(o[1])), 'c'

    def n_TEX_VORONOI(self, n, p, s, var):
        f = lambda k: self.inp(n, k, 'f', var) if k in n['ins'] or self.linked(n, k) else self.c(0)
        dim, feat = p['voronoi_dimensions'], p['feature']
        d = int(dim[0])
        scale = f('Scale')
        if d == 1: v = self.mul(f('W'), scale)
        else:
            v = self.mul(self.coord(n, var), scale)
            if d == 2: v = self.mk('d', '{0}.xy', v, cost=0)
            if d == 4: v = self.mk('q', 'float4({0}, {1})', v, self.mul(f('W'), scale), cost=0)
        ty = {1: 'float, int', 2: 'float2, int2', 3: 'float3, int3', 4: 'float4, int4'}[d]
        cells = 3 ** d
        det = f('Detail')
        k = 1 + (math.ceil(det.v) if det.v is not None else 4)
        norm = 'true' if p.get('normalize') else 'false'
        if feat == 'DISTANCE_TO_EDGE':
            return self.mk('f', 'hy_tex_voronoi_edge<%s, %s>({0}, {1}, {2}, {3}, {4})' % (norm, ty), v, det, f('Roughness'), f('Lacunarity'), f('Randomness'), cost=cells * 24 * k), 'f'
        if feat == 'N_SPHERE_RADIUS':
            return self.mk('f', 'hy_voronoi_n_sphere_radius<%s>({0}, saturate({1}))' % ty, v, f('Randomness'), cost=cells * 24), 'f'
        ft = {'F1': 0, 'F2': 1, 'SMOOTH_F1': 2}[feat]
        me = {'EUCLIDEAN': 0, 'MANHATTAN': 1, 'CHEBYCHEV': 2, 'MINKOWSKI': 3}[p['distance']] if d > 1 else 0       # 1D has no metric
        r = self.mk('V', 'hy_tex_voronoi<%du, %du, %s, %s>({0}, {1}, {2}, {3}, {4}, {5}, {6}, {7})' % (ft, me, norm, ty), v, scale, det, f('Roughness'), f('Lacunarity'),
                    f('Smoothness') if ft == 2 else self.c(0), f('Exponent') if me == 3 else self.c(1), f('Randomness'), cost=cells * k * (60 if ft == 2 else 12) * (5 if ft == 2 else 1))
        if s == 'Distance': return self.mk('f', '{0}.distance', r, cost=0), 'f'
        if s == 'Color': return self.mk('v', '{0}.color', r, cost=0), 'c'
        if s == 'Position': return self.mk('v', '{0}.position', r, cost=0), 'v'
        if s == 'W': return self.mk('f', '{0}.w', r, cost=0), 'f'
        self.bad(n, f'output {s}')

    def n_TEX_WHITE_NOISE(self, n, p, s, var):
        d = int(p['noise_dimensions'][0])
        a = ([self.coord(n, var)] if d > 1 else []) + ([self.inp(n, 'W', 'f', var)] if d in (1, 4) else [])
        col = s == 'Color'
        return self.mk('v' if col else 'f', 'hy_white_noise%d%s(%s)' % (d, '_color' if col else '', ', '.join('{%d}' % i for i in range(len(a)))), *a, cost=45 if col else 15), 'c' if col else 'f'

    def n_TEX_GRADIENT(self, n, p, s, var):
        t = ['LINEAR', 'QUADRATIC', 'EASING', 'DIAGONAL', 'RADIAL', 'QUADRATIC_SPHERE', 'SPHERICAL'].index(p['gradient_type'])
        r = self.mk('f', 'hy_tex_gradient({0}, %du)' % t, self.coord(n, var), cost=6, zero=True, one=True, tags=('unit',))
        return (r, 'f') if s == 'Fac' else (self.splat(r), 'c')

    def n_TEX_CHECKER(self, n, p, s, var):
        r = self.mk('f', 'hy_tex_checker({0})', self.mul(self.coord(n, var), self.inp(n, 'Scale', 'f', var)), cost=8, zero=True, one=True, tags=('cmp', 'unit'))
        if s == 'Fac': return r, 'f'
        return self.blend('MIX', r, self.inp(n, 'Color2', 'v', var), self.inp(n, 'Color1', 'v', var)), 'c'

    def n_TEX_BRICK(self, n, p, s, var):
        f = lambda k: self.inp(n, k, 'f', var)
        r = self.mk('d', 'hy_tex_brick({0}, {1}, {2}, {3}, {4}, {5}, %s, %d, %s, %d)' % (fnum(p['offset']), p['offset_frequency'], fnum(p['squash']), p['squash_frequency']),
                    self.mul(self.coord(n, var), f('Scale')), f('Mortar Size'), f('Mortar Smooth'), f('Bias'), f('Brick Width'), f('Row Height'), cost=40)
        if s == 'Fac': return self.mk('f', '{0}.y', r, cost=0, zero=True, one=True, tags=('unit',)), 'f'
        return self.mk('v', 'hy_brick_color({0}, {1}, {2}, {3})', r, *[self.inp(n, k, 'v', var) for k in ('Color1', 'Color2', 'Mortar')], cost=6), 'c'

    def n_TEX_MAGIC(self, n, p, s, var):
        r = self.mk('v', 'hy_tex_magic({0}, {1}, %d, {2})' % p['turbulence_depth'], self.coord(n, var), self.inp(n, 'Scale', 'f', var), self.inp(n, 'Distortion', 'f', var), cost=60)
        return (r, 'c') if s == 'Color' else (self.mk('f', 'hy_average({0})', r), 'f')

    def n_TEX_WAVE(self, n, p, s, var):
        t = 0 if p['wave_type'] == 'BANDS' else 1
        d = ['X', 'Y', 'Z', 'DIAGONAL' if t == 0 else 'SPHERICAL'].index(p['bands_direction' if t == 0 else 'rings_direction'])
        pr = ['SIN', 'SAW', 'TRI'].index(p['wave_profile'])
        f = lambda k: self.inp(n, k, 'f', var)
        r = self.mk('f', 'hy_tex_wave(%du, %du, %du, {0}, {1}, {2}, {3}, {4}, {5})' % (t, d, pr), self.mul(self.coord(n, var), f('Scale')), f('Distortion'), f('Detail'), f('Detail Scale'),
                    f('Detail Roughness'), f('Phase Offset'), cost=150)
        return (r, 'f') if s == 'Fac' else (self.splat(r), 'c')

    def n_TEX_IMAGE(self, n, p, s, var):
        im = n.get('img')
        if not im: self.bad(n, 'no image')
        i = im.get('index', -1)
        if i < 0:
            T = self.opt.get('image_names')
            if T is None: self.bad(n, 'image has no index in the package')
            i = self.slot(T, im['name'])
        if im.get('src') not in ('FILE', 'GENERATED', 'SEQUENCE', 'MOVIE', 'TILED', None): self.bad(n, f'image source {im["src"]}')
        it = {'Linear': 1, 'Closest': 0, 'Cubic': 2, 'Smart': 2}.get(p['interpolation'])
        ex = {'REPEAT': 0, 'EXTEND': 1, 'CLIP': 2, 'MIRROR': 3}.get(p['extension'])
        if it is None: self.bad(n, f'interpolation {p["interpolation"]}')
        if ex is None: self.bad(n, f'extension {p["extension"]}')
        self.slot(self.images, i)
        if self.alpha_read(n): ex |= 4
        many = '_tiles' if im.get('src') == 'TILED' else ''
        if many: self.flags.add('tiles')
        lk = self.linked(n, 'Vector')
        if p['projection'] == 'FLAT':
            if lk:
                v = self.inp(n, 'Vector', 'v', var)
                d = v.args[0] if v.fmt == 'float3({0}, 0.0f)' else self.mk('d', '{0}.xy', v, cost=0)
            else: d = self.uv('', var)
            q = self.mk('q', 'hy_tex%s(%du, {0}, %du, %du)' % (many, i, ex, it), d, cost=40, reads=('img',))
        elif p['projection'] == 'BOX':
            v = self.inp(n, 'Vector', 'v', var) if lk else self.mk('v', 'float3({0}, 0.0f)', self.uv('', var), cost=0)
            No = self.mk('v', 'hy_normal_w2o(c, c.N)', cost=12, reads=('N',))
            w = self.mk('v', 'hy_box_weights({0}, %s)' % fnum(p['projection_blend']), No, cost=20)
            if many: ex |= 8                                              # Cycles loads tile 1001 only
            q = self.mk('q', 'hy_tex_box%s(%du, {0}, {1}, {2}, %du, %du)' % (many, i, ex, it), v, No, w, cost=90, reads=('img',))
        else: self.bad(n, f'projection {p["projection"]}')
        if s == 'Alpha': return self.mk('f', '{0}.w', q, cost=0, zero=True, one=True), 'f'
        return self.mk('v', '{0}.xyz', q, cost=0), 'c'

    # ---- vectors
    def n_MAPPING(self, n, p, s, var):
        t = p['vector_type']
        v, r, k = (self.inp(n, i, 'v', var) for i in ('Vector', 'Rotation', 'Scale'))
        l = self.inp(n, 'Location', 'v', var) if t in ('POINT', 'TEXTURE') else None

        def rot(x, inv):
            if r.v is None: return self.mk('v', 'mul(%s)' % ('{0}, hy_euler_to_matrix({1})' if inv else 'hy_euler_to_matrix({1}), {0}'), x, r, cost=25)
            if not np.any(r.v): return x
            m = euler(r.v)
            if inv: m = m.T
            return self.mk('v', 'mul(float3x3(%s), {0})' % ', '.join(fnum(y) for y in m.ravel()), x, cost=6)
        div = lambda a, b: self.mk('v', 'hy_safe_divide({0}, {1})', a, b, py=sdiv, cost=3)
        if t == 'POINT': e = self.add(rot(self.mul(v, k), False), l)
        elif t == 'TEXTURE': e = div(rot(self.sub(v, l), True), k)
        elif t == 'VECTOR': e = rot(self.mul(v, k), False)
        elif t == 'NORMAL': e = self.mk('v', 'hy_safe_normalize({0})', rot(div(v, k), False), cost=6)
        else: self.bad(n, f'type {t}')
        return e, 'v'

    def n_NORMAL_MAP(self, n, p, s, var):
        if var: self.bad(n, 'normal map inside a bump height is not supported')
        st = self.maxv(self.inp(n, 'Strength', 'f', None), 0)
        col = self.mul(self.sub(self.inp(n, 'Color', 'v', None), self.c([.5] * 3)), self.c(2.))
        if p.get('convention', 'OPENGL') == 'DIRECTX': col = self.mul(col, self.c([1, -1, 1]))
        if p['space'] == 'TANGENT':
            self.flags.add('normal_os')
            if p.get('base') == 'ORIGINAL' and self.name in self.opt.get('displaced', ()):
                return self.mk('v', 'hy_normal_map_original(c, %du, %du, {0}, {1})' % (self.slot(self.tangents, 'tan:' + p['uv_map']), self.slot(self.tangents, 'tan:*normal')), col, st, cost=75, reads=('tan', 'N', 'bf')), 'v'
            return self.mk('v', 'hy_normal_map_tangent(c, %du, {0}, {1})' % self.tan(p['uv_map']), col, st, cost=60, reads=('tan', 'N', 'bf')), 'v'
        o, b = p['space'].endswith('OBJECT'), p['space'].startswith('BLENDER')
        return self.mk('v', 'hy_normal_map_space(c, {0}, {1}, %s, %s)' % (str(o).lower(), str(b).lower()), col, st, cost=25, reads=('N', 'bf')), 'v'

    def n_BUMP(self, n, p, s, var):
        if var: self.bad(n, 'bump inside a bump height is not supported')
        if self.mode == 'emission': return self.c([0, 0, 0]), 'v'     # light evaluation has no bump feature in Cycles
        N = self.normal(n, 'Normal', None)
        if not self.linked(n, 'Height'): return N, 'v'
        fw = self.inp(n, 'Filter Width', 'f', None) if 'Filter Width' in n['ins'] or self.linked(n, 'Filter Width') else self.c(.1)
        if fw.v is None: self.bad(n, 'Filter Width must be constant')
        w = float(fw.v)
        h = [self.copied(n, 'Height', 'f', v, v is not None) for v in (None, (0, w), (1, w))]
        st, d = self.inp(n, 'Strength', 'f', None), self.inp(n, 'Distance', 'f', None)
        if h[0] is h[1] is h[2] or self.isv(st, 0) or self.isv(d, 0): return N, 'v'
        return self.mk('v', 'hy_bump(c, {0}, {1}, {2}, {3}, {4}, {5}, %s, %s)' % (fnum(w), str(bool(p['invert'])).lower()), *h, N, d, st, cost=45, reads=('N', 'Ng')), 'v'

    # ---- inputs
    def n_NEW_GEOMETRY(self, n, p, s, var):
        if s == 'Position': return self.P(var), 'v'
        if s == 'Normal': return self.N(), 'v'
        if s == 'Tangent': return self.tangent(n, out='HY_GEOM_TANGENT(c, {0})'), 'v'
        if s == 'True Normal': return self.mk('v', 'c.Ng', cost=0, reads=('Ng',)), 'v'
        if s == 'Incoming':
            if var: self.bad(n, 'Incoming inside a bump height is not supported')
            return self.mk('v', 'c.I', cost=0, reads=('I',)), 'v'
        if s == 'Backfacing': return self.mk('f', '(c.backfacing ? 1.0f : 0.0f)', reads=('bf',), zero=True, one=True, tags=('cmp', 'unit')), 'f'
        if s == 'Parametric': return self.mk('v', 'HY_GEOM_UV(c, float3(1.0f - {0}.x - {0}.y, {0}.x, 0.0f))', self.bary(var)), 'v'
        if s == 'Random Per Island':
            self.flags.add('island')
            return self.mk('f', 'c.island', cost=0, reads=('island',), tags=('unit',)), 'f'
        if s == 'Pointiness': return (self.c(0), 'f') if self.mode == 'volume' else self.any_attr(n, 'pointiness', 'Fac', var)
        self.bad(n, f'output {s}')

    def n_HAIR_INFO(self, n, p, s, var):
        if self.mode == 'volume': return (self.c([0, 0, 0]), 'v') if s == 'Tangent Normal' else (self.c(0), 'f')
        self.flags.add('hair')
        if s in ('Intercept', 'Length', 'Random'): return self.any_attr(n, '*curve_' + s.lower(), 'Fac', var)
        if s == 'Is Strand': return self.mk('f', '(hy_on_curve(c) ? 1.0f : 0.0f)', reads=('tri',), zero=True, one=True, tags=('cmp', 'unit')), 'f'
        if s == 'Thickness': return self.mk('f', 'c.curve_thickness', cost=0, reads=('tri',)), 'f'
        if s == 'Tangent Normal': return self.mk('v', 'hy_tangent_normal(c)', cost=10, reads=('tri', 'I')), 'v'
        self.bad(n, f'output {s}')

    def n_POINT_INFO(self, n, p, s, var):
        if self.mode == 'volume': return (self.c([0, 0, 0]), 'v') if s == 'Position' else (self.c(0), 'f')
        self.flags.add('hair')
        if s == 'Random': return self.any_attr(n, '*point_random', 'Fac', var)
        if s == 'Position': return self.mk('v', 'c.point_position', cost=0, reads=('tri',)), 'v'
        if s == 'Radius': return self.mk('f', 'c.point_radius', cost=0, reads=('tri',)), 'f'
        self.bad(n, f'output {s}')

    def n_TEX_COORD(self, n, p, s, var):
        if p.get('from_instancer'): self.bad(n, 'From Instancer')
        if s == 'Object': return self.Pobj(var), 'v'
        if s == 'UV': return self.mk('v', 'float3({0}, 0.0f)', self.uv('', var), cost=0), 'v'
        if s == 'Generated': return self.generated(var), 'v'
        if s == 'Normal': return self.mk('v', 'hy_texco_normal(c)', cost=12, reads=('N',)), 'v'
        if s == 'Camera': return self.mk('v', 'hy_texco_camera(c, {0})', self.P(var), cost=9, reads=('cam',)), 'v'
        if s == 'Reflection' and not var: return self.mk('v', 'hy_texco_reflection(c)', cost=6, reads=('N', 'I')), 'v'
        self.bad(n, f'output {s}' + (' inside a bump height' if var else ''))

    def n_UVMAP(self, n, p, s, var):
        if p.get('from_instancer'): self.bad(n, 'From Instancer')
        return self.mk('v', 'float3({0}, 0.0f)', self.uv(p['uv_map'], var), cost=0), 'v'

    def any_attr(self, n, name, s, var):
        if self.mode == 'volume' and name in self.grids:
            how = self.linear(n['name']) and max(self.linear(x['name']) for x in self.nodes.values() if x['type'] == 'ATTRIBUTE' and x['props'].get('attribute_name') == name)      # Cycles makes one node of equal ones: the same voxel
            q = self.mk('q', 'hy_grid_attr(%s, %du)' % (self.grid(name), how), cost=30, reads=('grid',))
            if s in ('Fac', 'Alpha'): return self.mk('f', '{0}.w' if s == 'Alpha' else 'hy_average({0}.xyz)', q, cost=1), 'f'
            return self.mk('v', '{0}.xyz', q, cost=0), 'c' if s == 'Color' else 'v'
        if self.mode == 'volume': return (self.c(0), 'f') if s in ('Fac', 'Alpha') else (self.c([0, 0, 0]), 'c' if s == 'Color' else 'v')      # a point inside is on no face
        i, b = self.attr(name), self.bary(var)
        if s == 'Fac': return self.mk('f', 'hy_attr_f(c, %du, {0})' % i, b, cost=15, reads=('attr',), zero=True, one=True), 'f'
        if s == 'Alpha': return self.mk('f', '{0}.w', self.mk('q', 'hy_attr4(c, %du, {0})' % i, b, cost=20, reads=('attr',)), cost=0, zero=True, one=True), 'f'
        return self.mk('v', 'hy_attr3(c, %du, {0})' % i, b, cost=20, reads=('attr',)), 'c' if s == 'Color' else 'v'

    def n_ATTRIBUTE(self, n, p, s, var):
        if p.get('attribute_type', 'GEOMETRY') != 'GEOMETRY' and p['attribute_name']:            # one value per instance
            if 'instance_slot' not in p: self.bad(n, f'attribute type {p["attribute_type"]}')
            q = self.mk('q', 'hy_inst_attr(c, %du)' % p['instance_slot'], cost=8)
            if s in ('Fac', 'Alpha'): return self.mk('f', '{0}.w' if s == 'Alpha' else 'hy_average({0}.xyz)', q, cost=1), 'f'
            return self.mk('v', '{0}.xyz', q, cost=0), 'c' if s == 'Color' else 'v'
        if not p['attribute_name']: return (self.c(0), 'f') if s in ('Fac', 'Alpha') else (self.c([0, 0, 0]), 'c' if s == 'Color' else 'v')
        return self.any_attr(n, p['attribute_name'], s, var)

    # Cycles 5.2 gives this node no bump offset (measured): no derivative inside a height.
    def n_VERTEX_COLOR(self, n, p, s, var): return self.any_attr(n, p['layer_name'], s, None)

    def n_OBJECT_INFO(self, n, p, s, var):
        if s == 'Location': return self.mk('v', 'float3(c.o2w[0].w, c.o2w[1].w, c.o2w[2].w)', cost=0), 'v'
        if s in ('Color', 'Alpha'):
            self.flags.add('object_color')
            return (self.mk('v', 'c.obj_color.xyz', cost=0), 'c') if s == 'Color' else (self.mk('f', 'c.obj_color.w', cost=0), 'f')
        if s == 'Random':
            self.flags.add('object_random')
            return self.mk('f', 'c.obj_random', cost=0, tags=('unit',)), 'f'
        self.bad(n, f'output {s}')

    def n_CAMERA(self, n, p, s, var):
        r = {'View Distance': ('f', 'hy_view_distance(c)'), 'View Z Depth': ('f', 'hy_view_z(c)'), 'View Vector': ('v', 'hy_view_vector(c)')}[s]
        return self.mk(*r, cost=12, reads=('cam', 'P')), r[0]

    def n_LIGHT_PATH(self, n, p, s, var):
        if s in LP:
            a, b = LP[s]
            return self.mk('f', '(((c.%s & HY_%s_%s) != 0u) ? 1.0f : 0.0f)' % (a, 'VIS' if a == 'vis' else 'PATH', b), reads=('vis',), zero=True, one=True, tags=('cmp', 'unit')), 'f'
        if s == 'Ray Length': return self.mk('f', 'c.ray_length', cost=0, reads=('ray',)), 'f'
        if s == 'Ray Depth': return self.mk('f', '(float)(c.bounce + (((c.vis & HY_VIS_SHADOW) != 0u%s) ? 1u : 0u))' % (' || true' if self.mode == 'emission' else ''), reads=('ray',)), 'f'
        d = {'Transparent Depth': 'transparent', 'Diffuse Depth': 'diffuse', 'Glossy Depth': 'glossy', 'Transmission Depth': 'transmission'}.get(s)
        if d is None: self.bad(n, f'output {s}')
        return self.mk('f', '(float)c.%s_bounce' % d, reads=('ray',)), 'f'

    def n_FRESNEL(self, n, p, s, var):
        return self.mk('f', 'hy_node_fresnel(c, {0}, {1})', self.normal(n, 'Normal', var), self.inp(n, 'IOR', 'f', var), cost=14, reads=('I', 'bf')), 'f'

    def n_LAYER_WEIGHT(self, n, p, s, var):
        return self.mk('f', 'hy_node_layer_weight_%s(c, {0}, {1})' % s.lower(), self.normal(n, 'Normal', var), self.inp(n, 'Blend', 'f', var), cost=14, reads=('I', 'bf')), 'f'

    def n_AMBIENT_OCCLUSION(self, n, p, s, var):
        if self.mode in ('shadow', 'emission', 'displace'): ao = self.c(1)        # raytrace nodes are off in these kernels
        else:
            self.flags.add('ao')
            N, d = self.normal(n, 'Normal', None), self.inp(n, 'Distance', 'f', None)
            if self.linked(n, 'Normal'): N = self.mk('v', 'hy_safe_normalize({0})', N, cost=5)
            ao = self.mk('f', 'hy_ao(c, {0}, {1}, %du, %s, %s)' % (p['samples'], str(p['only_local']).lower(), str(p['inside']).lower()), N, d, cost=3000, reads=('ao',), zero=True, one=True, tags=('unit',))
        return (ao, 'f') if s == 'AO' else (self.mul(self.inp(n, 'Color', 'v', var), ao), 'c')

    # ---- displacement
    def n_DISPLACEMENT(self, n, p, s, var):
        f = lambda k: self.inp(n, k, 'f', var)
        h = self.mul(self.sub(f('Height'), f('Midlevel')), f('Scale'))
        N = self.normal(n, 'Normal', var)
        if p['space'] == 'WORLD': return self.mul(N, self.splat(h)), 'v'
        return self.mk('v', 'hy_displacement_object(c, {0}, {1})', N, h, cost=15), 'v'

    def n_VECTOR_DISPLACEMENT(self, n, p, s, var):
        v = self.mul(self.sub(self.inp(n, 'Vector', 'v', var), self.splat(self.inp(n, 'Midlevel', 'f', var))), self.splat(self.inp(n, 'Scale', 'f', var)))
        if p['space'] == 'WORLD': return v, 'v'
        if p['space'] == 'OBJECT': return self.mk('v', 'hy_transform_dir(c.o2w, {0})', v, cost=5), 'v'
        return self.mk('v', 'hy_vector_displacement_tangent(c, %du, {0})' % self.slot(self.tangents, 'tan:'), v, cost=40, reads=('tan', 'N')), 'v'

    def n_BEVEL(self, n, p, s, var):
        N = self.normal(n, 'Normal', None)
        if self.mode in ('shadow', 'emission', 'displace'): return N, 'v'
        self.flags.add('bevel')
        b = self.mk('v', 'HY_BEVEL(c, {0}, %du)' % p['samples'], self.inp(n, 'Radius', 'f', None), cost=3000, reads=('bevel',))
        return (self.mk('v', 'hy_bevel_with_normal(c, {0}, {1})', b, N, cost=8, reads=('N',)) if self.linked(n, 'Normal') else b), 'v'

    # ---- closures ------------------------------------------------------------------------------
    def output(self):
        outs = [n for n in self.nodes.values() if n['type'] == 'OUTPUT_MATERIAL']
        act = [n for n in outs if n['props'].get('is_active_output')] or outs
        if len(act) > 1: act = [n for n in act if n['props'].get('target') == 'CYCLES'] or [n for n in act if n['props'].get('target') == 'ALL']
        if len(act) != 1: raise Unsupported(f'material "{self.name}": no unique active output')
        return act[0]

    def bump_code(self):
        """Displacement as bump (the material methods "Bump Only" and "Displacement and Bump"): HLSL body that replaces c.N before the surface is evaluated (with
        its cost), or None. Like Cycles' ShaderGraph::bump_from_displacement: the height is the displacement along the unperturbed normal."""
        outs = [n for n in self.nodes.values() if n['type'] == 'OUTPUT_MATERIAL']
        if not outs or not any(self.linked(n, 'Displacement') for n in outs): return None
        o = self.output()
        if not self.linked(o, 'Displacement'): return None
        method = self.opt.get('displacement', {}).get(self.name, 'BUMP')
        if method == 'DISPLACEMENT': return None
        saved = self.ir, self.memo, self.mode
        self.ir, self.memo, self.mode = IR(), {}, 'surface'
        w = .1
        h = [self.mk('f', 'dot({0}, {1})', self.copied(o, 'Displacement', 'v', v, True), self.N(), cost=3) for v in (None, (0, w), (1, w))]
        r = self.mk('v', ('hy_bump_object(c, hy_ux, hy_uy, {0}, {1}, {2}, %s)' if method == 'BOTH' else 'hy_bump(c, {0}, {1}, {2}, c.N, 1.0f, 1.0f, %s, false)') % fnum(w), *h, cost=45, reads=('N', 'Ng'))
        body, cost = emit(self.ir, [Stmt('c.N = {0};', (r,))]), sum(x.cost for x in reach([r]) if x.v is None)
        self.ir, self.memo, self.mode = saved
        if method == 'BOTH':       # the bump is that of the surface before its vertices moved
            body = '  const float3 hy_p = c.P; const float hy_pr = c.dP; float3 hy_ux, hy_uy;\n  hy_undisplace(c, %du, %du, hy_ux, hy_uy);\n' % (self.slot(self.attrs, 'attr:*position'), self.slot(self.tangents, 'tan:*normal')) + body + '  c.P = hy_p; c.dP = hy_pr;\n'
            cost += 40
        return body, cost

    def displace_code(self):
        """HLSL body that returns how far the vertex at c moves (world space), or None."""
        if self.opt.get('displacement', {}).get(self.name, 'BUMP') == 'BUMP': return None
        saved = self.ir, self.memo, self.mode, set(self.flags)
        self.ir, self.memo, self.mode = IR(), {}, 'displace'
        body = emit(self.ir, [Stmt('return {0};', (self.inp(self.output(), 'Displacement', 'v', None),))])
        self.ir, self.memo, self.mode, self.flags = saved
        return body

    def leaves(self, socket='Surface'):
        """Closure nodes reached from the output with their total weight, in evaluation order."""
        o = self.output()
        R = {}

        def walk(link, w):
            if self.isv(w, 0): return
            n = self.nodes[link[0]]
            t = n['type']
            if n.get('mute'): self.bad(n, 'muted node (the exporter must resolve it)')
            if t == 'REROUTE': kids = [('Input', w)]
            elif t == 'MIX_SHADER':
                f = self.sat(self.inp(n, 'Fac', 'f', None))
                kids = [('Shader', self.mul(w, self.om(f))), ('Shader_001', self.mul(w, f))]
            elif t == 'ADD_SHADER': kids = [('Shader', w), ('Shader_001', w)]
            else:
                R[n['name']] = self.add(R[n['name']], w) if n['name'] in R else w
                return
            for k, x in kids:
                l = self.src.get((n['name'], k))
                if l: walk(l, x)
        l = self.src.get((o['name'], socket))
        if l: walk(l, self.mk('f', 'hy_gw', cost=0, zero=True, reads=('gw',)) if socket == 'Volume' and self.grids else self.c(1))
        return [(self.nodes[k], w) for k, w in R.items()]

    def volume_code(self):
        """HLSL body that adds what the Volume output of the material does to v (HyVolume), the number of phase functions, whether it depends on the kind of ray, and what in space it depends on; or None.
        svm_node_closure_volume(), svm_node_principled_volume(), svm_node_volume_coefficients()"""
        if not self.linked(self.output(), 'Volume'): return None
        saved = self.ir, self.memo, self.mode, set(self.flags), self.attrs, self.uvs, self.tangents
        self.ir, self.memo, self.mode, self.attrs, self.uvs, self.tangents = IR(), {}, 'volume', [], [], []
        st, phases = [], 0

        def scatter(n, w):
            nonlocal phases
            f, k = lambda s: self.inp(n, s, 'f', None), n['props']['phase']
            name, args = {'HENYEY_GREENSTEIN': ('hg', ('Anisotropy',)), 'RAYLEIGH': ('rayleigh', ()), 'DRAINE': ('draine', ('Anisotropy', 'Alpha')), 'FOURNIER_FORAND': ('ff', ('IOR', 'Backscatter')), 'MIE': ('mie', ('Diameter',))}[k]
            phases += 2 if k == 'MIE' else 1
            st.append(Stmt('hy_vol_%s(v, {0}%s);' % (name, ''.join(', {%d}' % (i + 1) for i in range(len(args)))), (w, *map(f, args))))
        for n, w in self.leaves('Volume'):
            t = n['type']
            f, v = lambda s: self.inp(n, s, 'f', None), lambda s: self.inp(n, s, 'v', None)
            if t in ('VOLUME_SCATTER', 'VOLUME_ABSORPTION'):
                e = self.splat(self.mul(v('Color') if t == 'VOLUME_SCATTER' else self.sub(self.c([1, 1, 1]), v('Color')), self.mul(w, self.maxv(f('Density'), 0))))
                if t == 'VOLUME_SCATTER': scatter(n, e)
                st.append(Stmt('v.sigma_t += {0};', (e,)))
            elif t == 'VOLUME_COEFFICIENTS':
                s = self.splat(self.mul(v('Scatter Coefficients'), w))
                scatter(n, s)
                st += [Stmt('v.sigma_t += {0};', (self.add(s, self.splat(self.mul(v('Absorption Coefficients'), w))),)), Stmt('v.emission += {0};', (self.splat(self.mul(v('Emission Coefficients'), w)),))]
            elif t == 'PRINCIPLED_VOLUME':
                phases += 1
                D, C, T = f('Density'), v('Color'), f('Temperature')
                at = [n['ins'].get(a) if n['ins'].get(a) in self.grids else None for a in ('Density Attribute', 'Color Attribute', 'Temperature Attribute')]
                if at[0]: D = self.mul(self.maxv(D, 0), self.mk('f', 'hy_grid_f(%s)' % self.grid(at[0]), cost=20, reads=('gw',)))
                if at[1]: C = self.mul(C, self.mk('v', 'hy_grid_rgb(%s)' % self.grid(at[1]), cost=20, reads=('gw',)))
                if at[2]: T = self.mul(T, self.maxv(self.mk('f', 'hy_grid_pick(%s)' % self.grid(at[2]), cost=20, reads=('gw',)), 0))
                st.append(Stmt('hy_vol_principled(v, {0}, {1}, {2}, {3}, {4});', (w, D, C, v('Absorption Color'), f('Anisotropy'))))
                e, b = f('Emission Strength'), f('Blackbody Intensity')
                if not self.isv(e, 0): st.append(Stmt('v.emission += {0};', (self.splat(self.mul(v('Emission Color'), self.mul(self.maxv(e, 0), w))),)))
                if not self.isv(b, 0): st.append(Stmt('v.emission += hy_vol_glow({0}, {1}, {2}) * {3};', (b, T, v('Blackbody Tint'), w)))
            elif t == 'EMISSION': st.append(Stmt('v.emission += {0};', (self.splat(self.mul(self.mul(v('Color'), f('Strength')), w)),)))
            else: self.bad(n, 'shader node in the volume is not supported')
        used = set().union(*(x.reads for s in st for x in reach(s.args))) if st else set()
        ok = {'vis', 'particle', 'P', 'Po', 'Pg', 'img', 'grid', 'gw'}
        if used - ok: raise Unsupported(f'material "{self.name}": input of the volume ({", ".join(sorted(used - ok))})')
        body = emit(self.ir, st)
        if self.grids: body = '  const float hy_gw = hy_grid_weight(c, Po);\n  if (!(hy_gw > 0.0f)) return;\n' + ('  hy_grid_move(%du, c, Po, Pg);\n' % self.grid_index('*velocity') if '*velocity' in self.grids else '') + body
        self.ir, self.memo, self.mode, self.flags, self.attrs, self.uvs, self.tangents = saved
        return body, phases, 'vis' in used, used & {'P', 'Po', 'Pg', 'grid', 'gw'}

    def zero_in(self, n, name):
        """The feature is off: unlinked and exactly 0."""
        return not self.linked(n, name) and not np.any(np.asarray(n['ins'].get(name, 0.0), float))

    def closures(self, what):
        """what: 'transparency' / 'emission' -> one float3 value; 'surface' -> statements."""
        tr, em, st, self.types = self.c([0, 0, 0]), self.c([0, 0, 0]), [], []
        for n, w in self.leaves():
            t, p, name = n['type'], n['props'], n['name']
            i = lambda k, ty: self.inp(n, k, ty, None)
            body = []
            if t == 'BSDF_TRANSPARENT':
                if what != 'emission': tr, body = self.gather(what, tr, i('Color', 'v'), w, 'hy_add_transparent(s, {0});')
            elif t == 'HOLDOUT':
                if what == 'surface': self.flags.add('holdout'); body = [Stmt('s.holdout += {0};', (self.splat(w),))]
            elif t == 'EMISSION':
                e = self.mul(i('Color', 'v'), i('Strength', 'f'))
                if what != 'transparency': em, body = self.gather(what, em, e, w, 's.emission += {0};')
            elif t == 'BSDF_DIFFUSE':
                if what == 'surface':
                    N, r, col = self.norm(n), i('Roughness', 'f'), i('Color', 'v')
                    if self.isv(r, 0): body = [Stmt('hy_setup_diffuse(s.cl[%d], {0}, {1});' % self.new_slot('DIFFUSE'), (self.mul(col, w), N))]
                    else: body = [Stmt('hy_setup_oren_nayar(s.cl[%d], c, {0}, {1}, {2}, {3});' % self.new_slot('OREN_NAYAR'), (self.mul(col, w), N, r, col), 40)]
            elif t == 'BSDF_METALLIC':
                if not self.zero_in(n, 'Thin Film Thickness'): self.bad(n, 'Thin Film Thickness is not 0')
                if p['distribution'] not in ('GGX', 'MULTI_GGX', 'BECKMANN'): self.bad(n, f'distribution {p["distribution"]}')
                if what == 'surface': body = self.metallic(n, p, w)
            elif t == 'BSDF_SHEEN':
                if p['distribution'] != 'MICROFIBER': self.bad(n, f'distribution {p["distribution"]}')
                if what == 'surface':
                    self.flags.add('sheen')
                    body = [Stmt('hy_setup_sheen(s.cl[%d], c, {0}, {1}, {2});' % self.new_slot('SHEEN'), (self.mul(i('Color', 'v'), w), self.norm(n), self.sat(i('Roughness', 'f'))), 60)]
            elif t == 'BSDF_TRANSLUCENT':
                if what == 'surface': body = [Stmt('hy_setup_diffuse(s.cl[%d], {0}, {1});' % self.new_slot('TRANSLUCENT'), (self.mul(i('Color', 'v'), w), self.validN(self.norm(n))))]
            elif t in ('BSDF_GLASS', 'BSDF_REFRACTION'):
                if p['distribution'] not in ('GGX', 'MULTI_GGX', 'BECKMANN'): self.bad(n, f'distribution {p["distribution"]}')
                if t == 'BSDF_GLASS' and not self.zero_in(n, 'Thin Film Thickness'): self.bad(n, 'Thin Film Thickness is not 0')
                if what == 'surface':
                    N, rough, ior = self.validN(self.norm(n)), self.sat(i('Roughness', 'f')), self.maxv(i('IOR', 'f'), 1e-5)
                    if t == 'BSDF_GLASS':
                        col = self.maxv(i('Color', 'v'), 0)
                        body = [self.glass_lobe(n, w, N, rough, ior, self.mk('f', 'hy_F0_from_ior({0})', ior, py=lambda e: F(((e - 1) / (e + 1)) ** 2), cost=4), col, col, p['distribution'])]
                    else:
                        self.flags.add('glass')
                        k = self.new_slot('GGX_REFRACT' + ('_BECKMANN' if p['distribution'] == 'BECKMANN' else ''))
                        body = [Stmt('hy_setup_refraction(s.cl[%d], c, {0}, {1}, {2}, {3});' % k, (self.splat(self.mul(i('Color', 'v'), w)), N, rough, ior), 40)]
            elif t in ('BSDF_GLOSSY', 'BSDF_ANISOTROPIC'):
                if p['distribution'] not in ('GGX', 'MULTI_GGX', 'BECKMANN'): self.bad(n, f'distribution {p["distribution"]}')
                if what == 'surface':
                    col = i('Color', 'v')
                    wcol = self.mul(col, w)
                    N, rough, more, aniso = self.validN(self.norm(n)), self.sat(i('Roughness', 'f')), '', []
                    k = self.new_slot('GGX_PLAIN' + ('_BECKMANN' if p['distribution'] == 'BECKMANN' else ''))
                    if not self.zero_in(n, 'Anisotropy'):
                        rough, aniso = self.anisotropy(n, 'glossy', rough, 'Anisotropy', 'Rotation', N)
                        more = '\n  hy_set_aniso(s.cl[%d], {4}, {5}, {6}, {7});' % k
                    body = [Stmt('if (hy_reflective_caustics(c)) {{\n  hy_setup_glossy(s.cl[%d], c, {0}, {1}, {2}, {3}, %s);%s\n}}' % (k, str(p['distribution'] == 'MULTI_GGX').lower(), more),
                                 (wcol, N, rough, col, *aniso), 60)]
            elif t == 'SUBSURFACE_SCATTERING':
                if what == 'surface':
                    a = []
                    def arg(e): a.append(e); return '{%d}' % (len(a) - 1)
                    col = i('Color', 'v')
                    self.colors.add(col)
                    x = self.bssrdf(n, p['falloff'], arg(self.splat(self.mul(col, w))), arg(self.validN(self.norm(n))), self.mul(i('Radius', 'v'), i('Scale', 'f')), arg(col), arg(self.sat(i('Roughness', 'f'))), arg(i('IOR', 'f')), arg(i('Anisotropy', 'f')), arg)
                    body = [Stmt(x, a, 80)]
            elif t == 'BSDF_PRINCIPLED':
                tr, em, body = self.principled(n, p, w, what, tr, em)
            elif t == 'BSDF_HAIR':
                if p['component'] not in ('Reflection', 'Transmission'): self.bad(n, f'component {p["component"]}')
                if what == 'surface': body = [self.hair(n, p, w)]
            elif t == 'BSDF_HAIR_PRINCIPLED':
                if p['model'] not in ('CHIANG', 'HUANG'): self.bad(n, f'model {p["model"]}')
                if p['parametrization'] not in ('ABSORPTION', 'MELANIN', 'COLOR'): self.bad(n, f'parametrization {p["parametrization"]}')
                if what == 'surface': body = [self.principled_hair(n, p, w)]
            else: self.bad(n, 'shader node is not supported')
            if body: st += [Stmt(cond=self.ne0(w), body=body)] if w.v is None and w.zero else body
        return tr if what == 'transparency' else em if what == 'emission' else st

    def gather(self, what, acc, color, w, text):
        e = self.splat(self.mul(color, w))
        if self.isv(e, 0): return acc, []
        return (acc, [Stmt(text, (e,))]) if what == 'surface' else (self.add(acc, e), [])

    def new_slot(self, t):
        self.types.append(t)
        return len(self.types) - 1

    def norm(self, n, s='Normal'):
        if not self.linked(n, s): return self.N()
        return self.mk('v', 'hy_safe_normalize_fallback({0}, c.N)', self.inp(n, s, 'v', None), cost=6, reads=('N',))

    def closure_tangent(self, n):
        """The Tangent input of a closure, the default tangent of Cycles when unlinked."""
        if self.linked(n, 'Tangent'): return self.inp(n, 'Tangent', 'v', None)
        g = self.mk('v', 'hy_attr3(c, %du, {0})' % self.attr('generated'), self.bary(None), cost=20, reads=('attr',))
        return self.mk('v', 'hy_default_tangent(c, {0})', g, cost=40, reads=('N',))

    def anisotropy(self, n, kind, rough, aniso, rotation, axis):
        """Returns the roughness for the setup function and the statement text and arguments that make the closure anisotropic."""
        self.flags.add('aniso')
        al = self.mk('d', 'hy_%s_alpha({0}, {1})' % kind, rough, self.inp(n, aniso, 'f', None), cost=15)
        return self.mk('f', 'hy_mean_rough({0})', al, cost=6), [al, self.closure_tangent(n), axis, self.inp(n, rotation, 'f', None)]

    def schlick_s(self, eta, rough, N):
        """ggx_gen_schlick_ior_s at the angle of the incoming ray."""
        if eta.v is None:
            self.etas.append(None)
            return self.mk('f', 'hy_schlick_ior_s({0}, dot(c.I, {1}), {2})', rough, N, eta, cost=20, reads=('I',))
        if float(eta.v) not in self.etas: self.etas.append(float(eta.v))
        q = [x for x in self.etas if x is not None].index(float(eta.v))
        return self.mk('f', 'hy_schlick_c%d({0}, dot(c.I, {1}))' % q, rough, N, cost=10, reads=('I',))

    def glass_E(self, n, ior, rough, N):
        """ggx_glass_E and its average on the side the ray comes from, a float2."""
        if ior.v is None: self.bad(n, 'Multiscatter GGX glass with a varying IOR (use the distribution GGX)')
        e = float(ior.v)
        if e not in self.glass: self.glass.append(e)
        side = 'false' if e == 1 else 'c.backfacing' if e > 1 else '!c.backfacing'
        return self.mk('d', 'hy_glass_c%d({0}, dot(c.I, {1}), %s)' % (self.glass.index(e), side), rough, N, cost=20, reads=('I',))

    def glass_lobe(self, n, w, N, rough, ior, f0, tint_r, tint_t, distribution):
        """The statement that fills one closure with reflection and refraction."""
        self.flags.add('glass')
        multi = distribution == 'MULTI_GGX'
        k = self.new_slot('GGX_GLASS' + ('_BECKMANN' if distribution == 'BECKMANN' else ''))
        return Stmt('hy_setup_glass(s.cl[%d], c, {0}, {1}, {2}, {3}, {4}, {5}, {6}, {7}, %s, {8});' % (k, str(multi).lower()),
                    (self.splat(w), N, rough, ior, self.splat(f0), self.splat(tint_r), self.splat(tint_t), self.schlick_s(ior, rough, N),
                     self.glass_E(n, ior, rough, N) if multi else self.mk('d', 'float2(1.0f, 1.0f)', cost=0)), 90)

    def layers(self, n, what, w, body):
        """Sheen and coat of the Principled BSDF: their closures go to body, returns the weight left for what is below."""
        i = lambda k, ty: self.inp(n, k, ty, None)
        coated = not self.zero_in(n, 'Coat Weight')
        coat = self.maxv(i('Coat Weight', 'f'), 0) if coated else self.c(0)
        lw = w
        if not self.zero_in(n, 'Sheen Weight'):
            self.flags.add('sheen')
            lw = self.splat(w)
            sheen, tint, rough = self.maxv(i('Sheen Weight', 'f'), 0), self.maxv(i('Sheen Tint', 'v'), 0), self.sat(i('Sheen Roughness', 'f'))
            N = self.norm(n)
            if coated:      # the sheen lies on the coat
                N = self.mk('v', 'hy_safe_normalize_fallback(lerp({0}, {1}, saturate({2})), c.N)', N, self.norm(n, 'Coat Normal'), coat, cost=10, reads=('N',))
            if what == 'surface':
                body.append(Stmt('if ({1} > 1e-5f) {{\n  hy_setup_sheen(s.cl[%d], c, {1} * {2} * {0}, {3}, {4});\n}}' % self.new_slot('SHEEN'), (lw, sheen, tint, N, rough), 60))
            lw = self.mk('v', 'hy_under_sheen(c, {0}, {1}, {2}, {3}, {4})', lw, sheen, tint, rough, N, cost=60, reads=('I',))
        if not coated: return lw
        lw, N = self.splat(lw), self.validN(self.norm(n, 'Coat Normal'))
        rough, eta, tint = self.sat(i('Coat Roughness', 'f')), self.maxv(i('Coat IOR', 'f'), 1), self.maxv(i('Coat Tint', 'v'), 0)
        al = self.c(0) if self.isv(eta, 1) else self.schlick_s(eta, rough, N)
        if what == 'surface' and not self.isv(eta, 1):
            body.append(Stmt('if ({1} > 1e-5f && hy_reflective_caustics(c)) {{\n  hy_setup_coat(s.cl[%d], c, {1}, {0}, {2}, {3}, {4}, {5});\n}}' % self.new_slot('GGX'), (lw, coat, N, rough, eta, al), 90))
        return self.mk('v', 'hy_under_coat(c, {0}, {1}, {2}, {3}, {4}, {5}, {6})', lw, coat, rough, eta, al, tint, N, cost=90, reads=('Ng', 'I'))

    def validN(self, N): return self.mk('v', 'hy_maybe_valid_N(c, {0})', N, cost=30, reads=('Ng', 'I'))

    def metallic(self, n, p, w):
        i = lambda k, ty: self.inp(n, k, ty, None)
        conductor = p['fresnel_type'] == 'PHYSICAL_CONDUCTOR'
        k = self.new_slot(('GGX_CONDUCTOR' if conductor else 'GGX_F82') + ('_BECKMANN' if p['distribution'] == 'BECKMANN' else ''))
        a, b = (self.maxv(i('IOR', 'v'), 0), self.maxv(i('Extinction', 'v'), 0)) if conductor else (self.sat(i('Base Color', 'v')), self.sat(i('Edge Tint', 'v')))
        N, rough, more, aniso = self.norm(n), self.sat(i('Roughness', 'f')), '', []
        if not self.zero_in(n, 'Anisotropy'):
            rough, aniso = self.anisotropy(n, 'aniso', rough, 'Anisotropy', 'Rotation', N)
            more = '\n  hy_set_aniso(s.cl[%d], {5}, {6}, {7}, {8});' % k
        text = 'if (hy_reflective_caustics(c)) {{\n  hy_setup_%s(s.cl[%d], c, {0}, {1}, {2}, {3}, {4}, %s);%s\n}}'
        return [Stmt(text % ('conductor' if conductor else 'f82', k, str(p['distribution'] == 'MULTI_GGX').lower(), more), (self.splat(w), self.validN(N), rough, a, b, *aniso), 90)]

    def hair(self, n, p, w):
        """Hair BSDF: one reflection or transmission closure."""
        i = lambda k, ty: self.inp(n, k, ty, None)
        self.flags.add('hair_bsdf')
        k = self.new_slot('HAIR_REFLECT' if p['component'] == 'Reflection' else 'HAIR_TRANSMIT')
        linked = self.linked(n, 'Tangent')
        return Stmt('hy_setup_hair(s.cl[%d], c, {0}, {1}, {2}, {3}, {4}, %s);' % (k, str(linked).lower()),
                    (self.splat(self.mul(i('Color', 'v'), w)), i('RoughnessU', 'f'), i('RoughnessV', 'f'), i('Offset', 'f'), i('Tangent', 'v') if linked else self.c([0, 0, 0])), 40)

    def principled_hair(self, n, p, w):
        """Principled Hair BSDF, svm/closure.h: the random factors and the absorption, then one Chiang or Huang closure."""
        i = lambda k, ty: self.inp(n, k, ty, None)
        self.flags.add('hair_bsdf')
        huang, param = p['model'] == 'HUANG', p['parametrization']
        # The random number: a linked socket, else the attribute of the curve (a mesh has none: 0).
        uses = not self.zero_in(n, 'Random Roughness') or param == 'MELANIN' and not self.zero_in(n, 'Random Color')
        if self.linked(n, 'Random'): random = i('Random', 'f')
        elif not uses: random = self.c(0)
        else:
            if not self.zero_in(n, 'Random'): self.bad(n, 'Random is not linked and not 0')
            random = self.mk('f', 'hy_attr_f(c, %du, {0})' % self.attr('*curve_random'), self.bary(None), cost=15, reads=('attr',))
        factor = self.mk('f', 'hy_hair_random_factor({0}, {1})', random, i('Random Roughness', 'f'), cost=3) if uses else self.c(1)
        rough = self.mul(i('Roughness', 'f'), factor)
        radial = rough if huang else self.mul(i('Radial Roughness', 'f'), factor)
        if param == 'ABSORPTION': sigma = i('Absorption Coefficient', 'v')
        elif param == 'COLOR': sigma = self.mk('v', 'hy_hair_sigma_color({0}, {1})', i('Color', 'v'), radial, cost=30)
        else: sigma = self.mk('v', 'hy_hair_sigma_melanin({0}, {1}, {2}, {3}, {4}, {5})', i('Melanin', 'f'), i('Melanin Redness', 'f'), i('Random Color', 'f'), random,
                              i('Tint', 'v'), radial, cost=60)
        weight, offset = self.splat(w), i('Offset', 'f')
        if not huang:
            k = self.new_slot('HAIR_CHIANG')
            return Stmt('hy_setup_hair_chiang(s.cl[%d], c, {0}, {1}, {2}, {3}, {4}, {5}, {6});' % k,
                        (weight, sigma, rough, radial, i('Coat', 'f'), offset, i('IOR', 'f')), 90)
        ior = i('IOR', 'f')
        if ior.v is None: self.bad(n, 'Principled Hair (Huang) with a varying IOR')
        e = float(ior.v)
        if e not in self.huang: self.huang.append(e)
        if len(self.huang) > HUANG_IORS: self.bad(n, f'more than {HUANG_IORS} different IORs of Principled Hair (Huang)')
        lobes = self.mk('v', 'float3({0}, {1}, {2})', i('R lobe', 'f'), i('TT lobe', 'f'), i('TRT lobe', 'f'), cost=1)
        k = self.new_slot('HAIR_HUANG')
        return Stmt('if (hy_setup_hair_huang(s.cl[%d], c, {0}, {1}, {2}, {3}, {4}, {5}, {6}, %du)) {{\n  hy_add_transparent(s, s.cl[%d].weight);\n  s.cl[%d].weight = 0.0f;\n}}' % (k, 512 * self.huang.index(e), k, k),
                    (weight, sigma, rough, offset, ior, i('Aspect Ratio', 'f'), lobes), 200)

    def bssrdf(self, n, method, w, N, radius, albedo, alpha, ior, g, arg):
        """Text that fills a closure with subsurface scattering and, where a channel may have no radius, a diffuse one."""
        self.flags.add('sss')
        if self.linked(n, 'Normal'): self.flags.add('sss_bump')
        kind = {'BURLEY': 'BURLEY', 'RANDOM_WALK': 'WALK', 'RANDOM_WALK_SKIN': 'SKIN', 'RANDOM_WALK_LEGACY': 'LEGACY'}[method]
        t = 'hy_setup_bssrdf(HY_CL_BSSRDF_%s, s.cl[%d], c, %s, %s, %s, %s, %s, %s, %s)' % (kind, self.new_slot('BSSRDF_' + kind), w, N, arg(self.splat(self.maxv(radius, 0))), albedo, alpha, ior, g)
        if kind != 'BURLEY' and radius.v is not None and np.all(np.asarray(radius.v) >= 2e-8): return t + ';\n'
        return 'hy_setup_diffuse(s.cl[%d], %s, %s);\n' % (self.new_slot('DIFFUSE'), t, N)

    def principled(self, n, p, w, what, tr, em):
        if not self.zero_in(n, 'Thin Film Thickness'): self.bad(n, 'Thin Film Thickness is not 0')
        if p['distribution'] not in ('GGX', 'MULTI_GGX'): self.bad(n, f'distribution {p["distribution"]}')
        i = lambda k, ty: self.inp(n, k, ty, None)
        body = []
        al = self.sat(i('Alpha', 'f'))
        if what != 'emission' and not self.isv(al, 1):
            tr, b = self.gather(what, tr, self.c([1, 1, 1]), self.mul(w, self.om(al)), 'hy_add_transparent(s, {0});')
            body += b
        trans, thin = self.sat(i('Transmission Weight', 'f')), False
        if (not (trans.v is not None and trans.v <= 1e-5) or not self.zero_in(n, 'Subsurface Weight')) and 'Thin Wall' in n['ins']:
            thin = i('Thin Wall', 'f')
            if thin.v is None: self.bad(n, 'Thin Wall is linked')
            thin = bool(thin.v)
        if what == 'transparency' and not thin: return tr, em, []       # only a smooth thin sheet lets shadow rays through
        w = self.mul(w, al)
        if self.isv(w, 0): return tr, em, body
        lw = self.layers(n, what, w, body)
        em, b = self.gather(what, em, self.mul(i('Emission Color', 'v'), i('Emission Strength', 'f')), lw, 's.emission += {0};')
        body += b
        if what == 'emission': return tr, em, body
        multi = str(p['distribution'] == 'MULTI_GGX').lower()
        base, metal, rough = self.maxv(i('Base Color', 'v'), 0), self.sat(i('Metallic', 'f')), self.sat(i('Roughness', 'f'))
        self.colors.add(base)
        tint, level, ior = self.maxv(i('Specular Tint', 'v'), 0), self.maxv(i('Specular IOR Level', 'f'), 0), self.maxv(i('IOR', 'f'), 1e-5)
        N = self.norm(n)
        VN = self.validN(N)
        rough0, aniso = rough, []
        if not self.zero_in(n, 'Anisotropic'):
            rough, aniso = self.anisotropy(n, 'aniso', rough, 'Anisotropic', 'Anisotropic Rotation', N)
        def set_aniso(k, first):
            return '  hy_set_aniso(s.cl[%d], {%d}, {%d}, {%d}, {%d});\n' % (k, *range(first, first + 4)) if aniso else ''
        if not (metal.v is not None and metal.v <= 1e-5):
            k = self.new_slot('GGX_F82')
            s = Stmt('if (hy_reflective_caustics(c)) {{\n  hy_setup_f82(s.cl[%d], c, {0}, {1}, {2}, {3}, {4}, %s);\n%s}}' % (k, multi, set_aniso(k, 5)),
                     (self.splat(self.mul(metal, lw)), VN, rough, self.minv(base, 1), self.minv(tint, 1), *aniso), 90)
            body.append(s if metal.v is not None else Stmt(cond=self.mk('b', '({0} > 1e-5f)', metal), body=[s]))
            lw, w = self.mul(lw, self.om(metal)) if lw is not w else None, self.mul(w, self.om(metal))
            if lw is None: lw = w
        if self.isv(w, 0): return tr, em, body
        if not (trans.v is not None and trans.v <= 1e-5):
            gw, col = self.mul(trans, lw), self.minv(base, 1)
            if thin:
                self.flags.add('glass')
                a = (self.splat(gw), VN, rough0, ior, tint, col)
                clear = self.mk('v', 'hy_thin_transparency(c, {0}, {1}, {2}, {3}, {4}, {5})', *a, cost=60, reads=('I', 'vis'))
                if rough0.v is None or ior.v is None or thin_alpha(float(rough0.v), float(ior.v)) ** 2 <= 2e-10: self.flags.add('thin'); tr, b = self.gather(what, tr, clear, self.c(1), 'hy_add_transparent(s, {0});')
                else: b = []
                if what == 'transparency': return tr, em, []
                body.append(Stmt('hy_setup_glossy(s.cl[%d], c, {0} * hy_thin_fresnel(c, {1}, {3}, {4}, {5}, false), {1}, {2}, {4}, true);\nhy_setup_thin(s.cl[%d], c, {0}, {1}, {2}, {3}, {4}, {5});' % (
                    self.new_slot('GGX_PLAIN'), self.new_slot('GGX_THIN')), a, 120))
                body += b
            else:
                body.append(self.glass_lobe(n, gw, VN, rough0, ior, self.mul(tint, self.mk('f', 'hy_F0_from_ior({0})', ior, py=lambda e: F(((e - 1) / (e + 1)) ** 2), cost=4)),
                                            self.c([1, 1, 1]), self.mk('v', 'sqrt({0})', col, py=lambda x: np.sqrt(x), cost=3), p['distribution']))
            lw, w = self.mul(lw, self.om(trans)) if lw is not w else None, self.mul(w, self.om(trans))
            if lw is None: lw = w
        if what == 'transparency' or self.isv(w, 0): return tr, em, body
        eta = self.mk('f', 'hy_principled_eta({0}, {1})', ior, level, py=principled_eta, cost=6)
        f0 = self.mk('f', 'hy_principled_f0({0}, {1})', ior, level, py=principled_f0, cost=4)
        dr = self.sat(i('Diffuse Roughness', 'f'))
        txt, a = '{{\nfloat3 rem = {0};\n', [self.splat(lw), N, base]
        if not self.isv(eta, 1):
            if eta.v is None: self.etas.append(None); sl = 'hy_schlick_ior_s({4}, dot(c.I, {3}), {5})'
            else:
                if float(eta.v) not in self.etas: self.etas.append(float(eta.v))
                sl = '$S%d({4}, dot(c.I, {3}))' % self.etas.index(float(eta.v))
            k = self.new_slot('GGX')
            txt += 'if (%shy_reflective_caustics(c)) {{\n  rem = hy_setup_schlick(s.cl[%d], c, rem, {3}, {4}, {5}, {6}, %s, %s);\n%s}}\n' % ('' if eta.v is not None else '{5} != 1.0f && ', k, sl, multi, set_aniso(k, 7))
            a += [VN, rough, eta, self.splat(self.mul(tint, f0)), *aniso]
        flat, rest = dr.v is not None and dr.v < 1e-5, ''
        def arg(e): a.append(e); return '{%d}' % (len(a) - 1)
        rd = None if flat else arg(dr)
        if not self.zero_in(n, 'Subsurface Weight'):
            ss = self.sat(i('Subsurface Weight', 'f'))
            col, g = arg(self.minv(base, 1)), i('Subsurface Anisotropy', 'f')
            ws = '%s * rem%s' % (col, '' if self.isv(ss, 1) else ' * ' + arg(ss))
            rest = None if self.isv(ss, 1) else ' * (1.0f - %s)' % arg(ss)
            if thin:
                g = arg(g)
                for x, t in (('-', 'DIFFUSE' if flat else 'OREN_NAYAR'), ('+', 'TRANSLUCENT' if flat else 'ROUGH_TRANSLUCENT')):
                    q = '%s * saturate(0.5f * (1.0f %s %s))' % (ws, x, g)
                    txt += 'hy_setup_diffuse(s.cl[%d], %s, {1});\n' % (self.new_slot(t), q) if flat else 'hy_setup_%s(s.cl[%d], c, %s, {1}, %s, %s);\n' % (t.lower(), self.new_slot(t), q, rd, col)
            else:
                txt += self.bssrdf(n, p['subsurface_method'], ws, arg(VN), self.mul(i('Subsurface Radius', 'v'), i('Subsurface Scale', 'f')), col, arg(self.mul(rough0, rough0)),
                                   arg(i('Subsurface IOR', 'f') if p['subsurface_method'] == 'RANDOM_WALK_SKIN' else eta), arg(g), arg)
        if rest is None: pass
        elif flat: txt += 'hy_setup_diffuse(s.cl[%d], {2} * rem%s, {1});\n' % (self.new_slot('DIFFUSE'), rest)
        else: txt += 'hy_setup_oren_nayar(s.cl[%d], c, {2} * rem%s, {1}, %s, {2});\n' % (self.new_slot('OREN_NAYAR'), rest, rd)
        txt += '}}'
        s = Stmt(txt, a, 120)
        body.append(s if not (w.v is None and w.zero) else Stmt(cond=self.ne0(w), body=[s]))
        return tr, em, body

    # ---- cutout ------------------------------------------------------------------------------------
    def classify(self, T):
        """How the transparency behaves: kind, plus the factors with a known value on opaque hits."""
        if self.isv(T, 0): return 'none', {}
        atoms, st, seen = [], [T], set()
        while st:
            e = st.pop()
            if e in seen: continue
            seen.add(e)
            if e.v is not None: continue
            if 'cmp' in e.tags: atoms.append(e)
            elif e.py or e.lazy or e.tags & {'ne0', 'ne1'} or e.fmt in ('((float3){0})', '{0}.x', '{0}.y', '{0}.z'): st.extend(e.args)
            else: return 'non_binary', {}
        if len(atoms) > 8 or any(a.reads & NOT_IN_CUTOUT for a in atoms): return 'non_binary', {}
        order = sorted(seen, key=lambda e: e.i)
        vals, known = set(), [set() for _ in atoms]
        for m in range(1 << len(atoms)):
            V = {}
            for e in order:
                if e in atoms: V[e] = F((m >> atoms.index(e)) & 1)
                elif e.v is not None: V[e] = e.v
                elif any(a not in V for a in e.args): continue      # only reached below an atom
                else:
                    a = [V[x] for x in e.args]
                    with np.errstate(all='ignore'):
                        V[e] = (a[1] if a[0] else a[2]) if e.lazy else a[0] != 0 if 'ne0' in e.tags else a[0] != 1 if 'ne1' in e.tags else \
                            np.array([a[0]] * 3, F) if e.fmt == '((float3){0})' else a[0]['xyz'.index(e.fmt[-1])] if e.fmt[:4] == '{0}.' else e.py(*a)
            v = tuple(float(x) for x in np.asarray(V[T], F).ravel())
            vals.add(v)
            if not any(v):
                for k, a in enumerate(atoms): known[k].add((m >> k) & 1)
        if vals == {(0., 0., 0.)}: return 'always_opaque', {}
        if not vals <= {(0., 0., 0.), (1., 1., 1.)}: return 'non_binary', {}
        return 'binary', {a: self.c(float(k.copy().pop())) for a, k in zip(atoms, known) if len(k) == 1}


# ---- material cache -----------------------------------------------------------------------------------
# Values that depend only on the surface point (position, normals, attributes, textures, object data, AO and bevel samples) can be
# cached by the engine. What the incoming ray changes (view vector, camera, ray type, ray length) stays in the live part.
LIVE_READS = {'I', 'cam', 'vis', 'ray'}
CACHE_KEEP = 60.0      # static values cheaper than this are computed again instead of stored
CACHE_MIN = 400.0      # materials with less static work than this are not cached
NORMAL_FMT = ('hy_safe_normalize_fallback(', 'hy_bump(', 'hy_bump_object(', 'hy_normal_map_', 'hy_bevel', 'HY_BEVEL')
HAIR_FLAGS = {'hair', 'hair_bsdf'}      # curve data is read / a hair closure is filled
PACK = {'n': 32, 'c': 32, 'v': 48, 'f': 16, 'd': 32, 'q': 64}      # bits: octahedral normal, shared exponent colour, half floats


def split_static(m, st, colors):
    """Cuts the surface statements into a static part (assignments to y.*) and a live part that reads y.*.
    Returns None when nothing is worth it, else (static statements, live statements, fields, static cost)."""
    ir = m.ir
    chosen, order = {}, []
    is_static = lambda e: not (e.reads & LIVE_READS)

    def cost_left(e):
        seen, q, c = set(), [e], 0.0
        while q:
            x = q.pop()
            if x in seen or x.v is not None or x in chosen: continue
            seen.add(x); c += x.cost; q.extend(x.args)
        return c
    cand, seen = [], set()

    def visit(e):
        if e in seen or e.v is not None: return
        seen.add(e)
        if is_static(e): cand.append(e)
        else:
            for a in e.args: visit(a)

    def walk(sts):
        for s in sts:
            for a in s.args: visit(a)
            if s.cond is not None: visit(s.cond); walk(s.body)
    walk(st)
    for e in sorted(cand, key=lambda e: e.i):
        if e.t == 'V': return None                              # a whole Voronoi record used by a live node: not worth handling
        while e.t == 'b' and len(e.args) == 1: e = e.args[0]    # store the number behind a comparison
        if e.v is not None or e in chosen or cost_left(e) < CACHE_KEEP: continue
        if e.t == 'b': return None
        k = e.t
        if k == 'v': k = 'n' if e.fmt.startswith(NORMAL_FMT) else 'c' if e in colors else 'v'
        chosen[e] = ('%s%d' % (k, len(order)), k); order.append(e)
    if not order: return None
    total = sum(x.cost for x in reach(order) if x.v is None)
    memo = {}

    def rebuild(e):
        if e.v is not None: return e
        r = memo.get(e)
        if r is None:
            if e in chosen: r = ir.mk(e.t, 'y.' + chosen[e][0], cost=0, tags=e.tags, zero=e.zero, one=e.one)
            else:
                a = [rebuild(x) for x in e.args]
                r = ir.choose(*a) if e.lazy else ir.mk(e.t, e.fmt, *a, py=e.py, cost=e.cost, tags=e.tags, reads=e.reads, zero=e.zero, one=e.one)
            memo[e] = r
        return r

    def used(e, acc, seen):
        if e in seen or e.v is not None: return
        seen.add(e)
        if e in chosen: acc.append(e)
        else:
            for a in e.args: used(a, acc, seen)

    def part(sts):
        fix, live, seen, done = [], [], set(), set()
        for s in sts:
            acc = []
            for a in list(s.args) + ([s.cond] if s.cond is not None else []): used(a, acc, seen)
            for e in acc:
                if e not in done: done.add(e); fix.append(Stmt('y.%s = {0};' % chosen[e][0], (e,), 1))
            if s.cond is not None:
                f, l = part(s.body)
                if f: fix += [Stmt(cond=s.cond, body=f)] if is_static(s.cond) else f
                live.append(Stmt(cond=rebuild(s.cond), body=l, cost=s.cost))
            else: live.append(Stmt(s.fmt, [rebuild(a) for a in s.args], s.cost))
        return fix, live
    fix, live = part(st)
    return fix, live, [chosen[e] for e in order], total


def pack_code(fields):
    """struct HyStatic, hy_static_pack() / hy_static_unpack(): 16 bit pieces, largest fields first."""
    fs = sorted(fields, key=lambda f: -PACK[f[1]])
    T = {'n': 'float3', 'c': 'float3', 'v': 'float3', 'f': 'float', 'd': 'float2', 'q': 'float4'}
    s = 'struct HyStatic {\n' + ''.join('  %s %s;\n' % (T[k], n) for n, k in fields) + '};\n'
    half, put, get = 0, [], []
    def h(i): return 'w[%d]%s' % (i // 2, ' >> 16' if i & 1 else ' & 0xffffu')
    for n, k in fs:
        if k in 'nc':                                       # whole words (half is even here: 64 and 32 bit fields come first, 48 bit ones pair up)
            if half & 1: half += 1
            fn = 'hy_pack_normal(c, y.%s)' % n if k == 'n' else 'hy_pack_color(y.%s, rnd)' % n
            put.append('w[%d] = %s;' % (half // 2, fn)); get.append('y.%s = %s;' % (n, ('hy_unpack_normal(c, w[%d])' if k == 'n' else 'hy_unpack_color(w[%d])') % (half // 2))); half += 2
        else:
            comp = {'f': [''], 'd': ['.x', '.y'], 'v': ['.x', '.y', '.z'], 'q': ['.x', '.y', '.z', '.w']}[k]
            for q in comp:
                put.append('w[%d] |= f32tof16(y.%s%s)%s;' % (half // 2, n, q, ' << 16' if half & 1 else '')); get.append('y.%s%s = f16tof32(%s);' % (n, q, h(half))); half += 1
    words = (half + 1) // 2
    s += '#define HY_STATIC_WORDS %d\n' % words
    s += 'void hy_static_pack(ShadeCtx c, HyStatic y, float rnd, out uint w[HY_STATIC_WORDS])\n{\n  [unroll] for (uint i = 0; i < HY_STATIC_WORDS; i++) w[i] = 0;\n  ' + '\n  '.join(put) + '\n}\n'
    s += 'void hy_static_unpack(ShadeCtx c, uint w[HY_STATIC_WORDS], out HyStatic y)\n{\n  ' + '\n  '.join(get) + '\n}\n'
    return s, words


# ---- output ------------------------------------------------------------------------------------------
_T = np.load(os.path.join(HERE, 'ggx_tables.npz'))


def schlick_slice(eta):
    """ggx_gen_schlick_ior_s at one IOR: 16 x 16 (roughness, cosNI)."""
    t = _T['ggx_gen_schlick_ior_s'].reshape(16, 256)
    z = min(max(math.sqrt(abs((eta - 1) / (eta + 1))), 0), 1) * 15
    k = min(int(z), 15)
    return (1 - (z - k)) * t[k] + (z - k) * t[min(k + 1, 15)]


def glass_decl(i, eta):
    """ggx_glass_E, ggx_glass_inv_E and their averages at one IOR."""
    z = min(max(math.sqrt(abs((eta - 1) / (eta + 1))), 0), 1) * 15
    k = min(int(z), 15)
    out = []
    for key, name, n in (('E', 't', 256), ('Eavg', 'a', 16), ('inv_E', 'it', 256), ('inv_Eavg', 'ia', 16)):
        t = _T['ggx_glass_' + key].reshape(16, n)
        out.append('static const float hy_glass_%s%d[%d] = {%s};' % (name, i, n, ', '.join(fnum(x) for x in (1 - (z - k)) * t[k] + (z - k) * t[min(k + 1, 15)])))
    return ' '.join(out) + ' HY_GLASS_SLICE(hy_glass_c%d, %s)' % (i, ', '.join('hy_glass_%s%d' % (x, i) for x in ('t', 'a', 'it', 'ia')))


HUANG_IORS = 4      # each adds 2 KB of static tables


def huang_decl(iors):
    """Per IOR of Huang hair, the slices of ggx_glass_E and ggx_glass_inv_E at its z (the same for eta and 1/eta)."""
    values = []
    for eta in iors:
        z = min(max(math.sqrt(abs((eta - 1) / (eta + 1))), 0), 1) * 15
        k = min(int(z), 15)
        for key in ('E', 'inv_E'):
            t = _T['ggx_glass_' + key].reshape(16, 256)
            values += list((1 - (z - k)) * t[k] + (z - k) * t[min(k + 1, 15)])
    return 'static const float hy_huang_table[%d] = {%s};' % (len(values), ', '.join(fnum(x) for x in values))


def thin_alpha(rough, ior):
    """hy_thin_alpha() of roughness squared"""
    return min(rough * rough * math.sqrt(max(3.4 * (ior - 1) * (ior - .5) ** 2 / ior ** 3, 0)), 1)


def ramp_decl(i, d):
    w = d[2] if len(d) > 2 else 4                            # colour ramps: float4; curves: float3 or float
    t = np.frombuffer(d[0], F).reshape(-1, w)
    ty = 'float%d' % w if w > 1 else 'float'
    lit = lambda r: '%s(%s)' % (ty, ', '.join(fnum(x) for x in r)) if w > 1 else fnum(r[0])
    return 'static const %s hy_ramp%d_table[%d] = {\n%s};\nHY_RAMP_LOOKUP(hy_ramp%d, %s, hy_ramp%d_table, %d, %s)\n' % (
        ty, i, len(t), ',\n'.join('  ' + ', '.join(lit(r) for r in t[j:j + 2]) for j in range(0, len(t), 2)), i, ty, i, len(t), str(d[1]).lower())


TABLE_LIMIT = 8 * 257 * 16      # bytes of static tables in one shader; past about 32 KB the tested GPU driver reads wrong values


def check_tables(decls, what):
    if sum(len(d[0]) for d in decls) > TABLE_LIMIT:
        raise Unsupported(f'{what}: too many colour ramps and curves (their tables exceed {TABLE_LIMIT} bytes)')


def compile_one(index, name, tree, opt):
    m = Mat(index, name, tree, opt)
    kind, subst = m.classify(m.closures('transparency'))
    if kind == 'binary' and (m.flags & (HAIR_FLAGS | {'tiles'}) or name in opt.get('on_curves', ()) or name in opt.get('on_catchers', ())): kind, subst = 'non_binary', {}      # the cutout shaders know no curves, and micromaps no tiles
    cut = None
    if kind == 'binary' and opt.get('no_cutout'): kind, subst = 'non_binary', {}     # reference for check/cutout_test.py
    if kind == 'binary':
        T = m.closures('transparency')
        cut = emit(m.ir, [Stmt('return !({0} != 0.0f);', (m.comp(T, 0),))])
        nd = len(m.decls)
        cut_bytes = sum(len(d[0]) for d in m.decls)
        cut_decl = ''.join(ramp_decl(i, d) for i, d in enumerate(m.decls))
    m.mode = 'shadow'
    transp = emit(m.ir, [Stmt('return {0};', (m.closures('transparency') if kind == 'non_binary' else m.c([0, 0, 0]),))])
    bump = m.bump_code()
    if bump and 'c.N' in transp: transp = '  material_bump(c);\n' + transp
    m.mode, em = 'emission', None
    em = m.closures('emission')
    emissive = not m.isv(em, 0)
    emission = emit(m.ir, [Stmt('return {0};', (em,))])
    # Surface hit. A binary cutout has been resolved by the traversal, so the hit is opaque here.
    m.mode, m.memo, m.ir.subst = 'surface', {}, subst
    m.flags -= {'ao', 'bevel'}
    st = m.closures('surface')
    if kind != 'non_binary': st = drop_transparent(st)
    body = emit(m.ir, st)
    cut3 = split_static(m, st, m.colors) if opt.get('cache', True) and not m.flags & HAIR_FLAGS else None      # the cache cells would mix strands
    if cut3 and cut3[3] + (bump[1] if bump else 0) < CACHE_MIN: cut3 = None
    if cut3:
        fix, live, fields, scost = cut3
        bn = batch_noise(m.ir, fix) if opt.get('batch', True) else None
        fix, live = emit(m.ir, bn[0] if bn else fix), emit(m.ir, live)
    m.ir.subst = {}
    move = m.displace_code()
    nd = len(m.decls)
    vol = m.volume_code()
    if vol:                                                      # its tables go to volume_mat.hlsli
        volume = ''.join(ramp_decl(i, d) for i, d in enumerate(m.decls) if i >= nd or 'hy_ramp%d(' % i in vol[0]) + 'template<typename V> void hy_volume_%d(ShadeCtx c, float3 Po, float3 Pg, inout V v)\n{\n%s}\n' % (index, vol[0])
        volume = volume.replace('hy_ramp', 'hy_vol%d_ramp' % index)
        check_tables(m.decls, f'material "{name}"')
        del m.decls[nd:]
    check_tables(m.decls + [(bytes(2048 * len(m.huang)),)], f'material "{name}"')      # the Huang tables count too
    types = m.types
    d = ['#define HY_MAX_CLOSURES %d' % len(types)]
    if m.flags & HAIR_FLAGS: d.append('#ifndef HY_HAIR\n#define HY_HAIR 1\n#endif')
    if 'hair_bsdf' in m.flags:
        d += ['#define HY_HAIR_BSDF', '#define HY_RGB_TO_Y float3(%s)' % ', '.join(fnum(x) for x in opt['rgb_to_y'])]
        if m.huang: d.append('#define HY_HUANG_DECL ' + huang_decl(m.huang))
    if types: d.append('#define HY_CL_TYPES %s' % ', '.join('HY_CL_' + t for t in types))
    pre = 'void material_bump(inout ShadeCtx c)\n{\n' + bump[0] + '}\n\n' if bump else ''
    if bump:
        body = '  material_bump(c);\n' + body
        if cut3:
            nb = 'n%d' % len(fields)                          # the bumped normal is one more cached value
            fields = fields + [(nb, 'n')]
            fix = '  const float3 hy_n0 = c.N;       /* the cache packs normals relative to the unbumped one */\n  material_bump(c);\n  y.%s = c.N;\n' % nb + fix + '  c.N = hy_n0;\n'
            live = '  c.N = y.%s;\n' % nb + live
            scost += bump[1]
    d += ['#define HY_CAUSTICS_REFLECTIVE %d' % opt['caustics_reflective'], '#define HY_FILTER_GLOSSY %s' % fnum(1 / opt['blur_glossy'] if opt['blur_glossy'] > 0 else 0),
          '#define HY_BUMP_MAP_CORRECTION %d' % opt['bump_correction'].get(name, 1)]
    etas = [e for e in m.etas if e is not None]
    if None in m.etas: d.append('#define HY_NEED_SCHLICK_IOR_3D')
    if 'sheen' in m.flags: d.append('#define HY_SHEEN')
    if 'sss_bump' in m.flags or bump and 'sss' in m.flags: d.append('#define HY_SSS_BUMP')
    if 'aniso' in m.flags: d.append('#define HY_ANISOTROPIC')
    if 'holdout' in m.flags: d.append('#define HY_HOLDOUT')
    if 'glass' in m.flags:
        d += ['#define HY_GLASS', '#define HY_CAUSTICS_REFRACTIVE %d' % opt.get('caustics_refractive', 1)]
        if m.glass: d.append('#define HY_GLASS_DECL ' + ' '.join(glass_decl(i, e) for i, e in enumerate(m.glass)))
    if m.etas:
        if etas:
            d.append('#define HY_SCHLICK_DECL ' + ' '.join('static const float hy_schlick_t%d[256] = {%s}; HY_SCHLICK_SLICE(hy_schlick_c%d, hy_schlick_t%d)' % (
                i, ', '.join(fnum(x) for x in schlick_slice(e)), i, i) for i, e in enumerate(etas)))
        ch = 'hy_schlick_ior_s(r, mu, i)' if None in m.etas else 'hy_schlick_c%d(r, mu)' % (len(etas) - 1)
        for i, e in list(enumerate(etas))[::-1][0 if None in m.etas else 1:]: ch = '((i) == %s ? hy_schlick_c%d(r, mu) : %s)' % (fnum(e), i, ch)
        d.append('#define HY_SCHLICK_ALBEDO(r, mu, i) ' + ch)
        pos = {j: etas.index(e) for j, e in enumerate(m.etas) if e is not None}
        for j, q in pos.items():
            body = body.replace('$S%d(' % j, 'hy_schlick_c%d(' % q)
            if cut3: live = live.replace('$S%d(' % j, 'hy_schlick_c%d(' % q)
    src = '/* SPDX-License-Identifier: Apache-2.0\n * Generated by compiler/compile_materials.py. Material %d: %s */\n' % (index, name.replace('*/', '* /'))
    src += '\n'.join(d) + '\n#include "hayate_common.hlsli"\n#include "nodes.hlsli"\n#include "closures.hlsli"\n\n' + ''.join(ramp_decl(i, x) for i, x in enumerate(m.decls)) + pre
    words = 0
    if cut3:
        # HY_STATIC_WORDS defined = the material can be cached. material_eval() stays the plain version.
        ps, words = pack_code(fields)
        if bn: src = src.replace('#include "nodes.hlsli"', '#ifdef HY_CACHE_PART\n#define HY_NOISE_N %d\n#define HY_NOISE_Q %d\n#define HY_NOISE_CONSTS %s\n#endif\n#include "nodes.hlsli"' % (len(bn[1]), bn[2], ', '.join(bn[1])), 1)
        src += '\n#ifdef HY_CACHE_PART\n#include "static_pack.hlsli"\n' + ps + 'void material_static(inout ShadeCtx c, out HyStatic y)\n{\n  y = (HyStatic)0;\n' + fix + '}\n'
        src += 'void material_live(inout ShadeCtx c, HyStatic y, out Surface s)\n{\n  hy_surface_init(s);\n' + live + '  hy_surface_finish(s, c);\n}\n#endif\n'
    src += '\nvoid material_eval(inout ShadeCtx c, out Surface s)\n{\n  hy_surface_init(s);\n' + body + '  hy_surface_finish(s, c);\n}\n'
    src += '\nfloat3 material_transparency(inout ShadeCtx c)\n{\n' + transp + '}\n\nfloat3 material_emission(inout ShadeCtx c)\n{\n' + emission + '}\n'
    if move: src += '\n#ifdef HY_DISPLACE\nfloat3 material_displacement(inout ShadeCtx c)\n{\n' + move + '}\n#endif\n'
    # Shading part for the shared shaders (see share()): without the static code when that is cached
    code = ((ps if cut3 else '') + pre + ('void material_live(inout ShadeCtx c, HyStatic y, out Surface s)\n{\n  hy_surface_init(s);\n' + live if cut3 else 'void material_eval(inout ShadeCtx c, out Surface s)\n{\n  hy_surface_init(s);\n' + body)) + '  hy_surface_finish(s, c);\n}\n'
    if emissive: code += 'float3 material_emission(inout ShadeCtx c)\n{\n' + emission + '}\n'
    one = len(etas) == 1 and None not in m.etas                 # one constant IOR: its table goes to the parameters
    head = [x for x in d if not (one and x.startswith('#define HY_SCHLICK_DECL'))] + (['#define HY_SCHLICK_DECL HY_SCHLICK_SLICE_F(hy_schlick_c0, hy_par_table)', 'float hy_par_table(uint i);'] if one else [])
    unit = dict(head=head, ramps=''.join(ramp_decl(i, x) for i, x in enumerate(m.decls) if 'hy_ramp%d(' % i in code), code=code, table=schlick_slice(etas[0]) if one else [],
                kind=(bool(cut3), emissive, 'bevel' in m.flags, not cut3 and bool(m.flags & {'ao', 'bevel'})))
    reads = m.attrs + m.uvs + m.tangents + (['island'] if 'island' in m.flags else [])
    meta = dict(index=index, name=name, file='mat_%03d.hlsl' % index, attrs=m.attrs, uvs=m.uvs, tangents=m.tangents, normal_os='normal_os' in m.flags, reads=reads, images=m.images,
                values=[dict(index=i, **opt['values'][i]) for i in m.values], constant_rgb=m.rgb, cutout=dict(kind=kind), emissive=emissive, transparent=kind == 'non_binary',
                uses_hair=bool(m.flags & HAIR_FLAGS), uses_ao='ao' in m.flags, subsurface='sss' in m.flags, thin='thin' in m.flags, uses_bevel='bevel' in m.flags, uses_island='island' in m.flags, uses_object_random='object_random' in m.flags,
                uses_object_color='object_color' in m.flags, displaces=bool(move), max_closures=len(types), closure_types=types,
                cache=dict(words=words, cost=int(scost), fields=[k for _, k in fields]) if cut3 else None)
    if vol: meta['volume'] = dict(phases=vol[1], by_ray=vol[2], varies=bool(vol[3]) or bool(m.grids), grids=[opt['grid_names'].index(x) for x in m.grids if x != '*velocity'], moves='*velocity' in m.grids, exact='*velocity' not in m.grids and vol[3] == {'gw'} and vol[0].count('hy_grid_f(') == 1 and 'hy_grid_rgb' not in vol[0] and not opt['grid_cubic'].get(name), generated='Pg' in vol[3], emits='v.emission' in vol[0] or 'hy_vol_glow' in vol[0], own=bool(re.search(r'\bc\.(P|o2w|w2o|obj_\w+|particle|inst)\b|hy_inst_attr|hy_\w*particle\w*\(c', vol[0])), surface=m.linked(m.output(), 'Surface'), code=volume)
    if cut:
        meta['cut_table_bytes'] = cut_bytes
        ren = lambda s: s.replace('hy_ramp', 'hy_cut%d_ramp' % index)
        cut = ren(cut_decl) + 'bool hy_cutout_%d(ShadeCtx c)\n{\n%s}\n' % (index, ren(cut))
    return src, meta, cut, unit


LITERAL = re.compile(r'(?<![A-Za-z_0-9.])-?[0-9]+[.]?[0-9]*(?:e[-+]?[0-9]+)?f(?![A-Za-z_0-9])')
LOCAL = re.compile(r'\b[a-zA-Z][0-9]+\b')


def share(units, metas, out, lib):
    """Materials whose shading code differs only in numbers share one shader, live_NNN.hlsl; the numbers that differ become hy_par(i).
    Fewer, larger dispatches and less code on the GPU, same arithmetic. params.bin: uint offset per material, then the floats
    (Schlick table if any, then hy_par(0..))."""
    groups = {}
    for k, u in enumerate(units):
        ids = {}
        def ren(x): return ids.setdefault(x.group(0), x.group(0)[0] + str(len(ids)))
        code = u['code']
        body = code[code.index('void material_'):]
        fixed = code[:code.index('void material_')]                # HyStatic and its packing: field names must stay as they are in both parts
        names = {n: 'y_%d' % i for i, n in enumerate(re.findall(r'float[234]? ([a-z][0-9]+);', fixed))}
        fixed = re.sub(r'\b(%s)\b' % '|'.join(names), lambda x: names[x.group(0)], fixed) if names else fixed
        body = re.sub(r'\by[.]([a-z][0-9]+)', lambda x: 'y.' + names[x.group(1)], body)
        body = LOCAL.sub(ren, body)
        nums = LITERAL.findall(body)
        groups.setdefault((tuple(u['head']), u['ramps'], fixed, LITERAL.sub('\0', body), u['kind']), []).append((k, nums))
    offsets, data, res = [0] * (max(m['index'] for m in metas) + 1), [], []
    for g, ((head, ramps, fixed, body, kind), mem) in enumerate(sorted(groups.items(), key=lambda x: x[1][0][0])):
        cols, rep = {}, []
        for c in zip(*(n for _, n in mem)): rep.append(c[0] if len(set(c)) == 1 else 'hy_par(%du)' % cols.setdefault(c, len(cols)))
        it = iter(rep)
        s = '/* SPDX-License-Identifier: Apache-2.0\n * Generated by compiler/compile_materials.py. Shading of %d material(s): %s */\nfloat hy_par(uint i);\n' % (
            len(mem), ', '.join(metas[k]['name'] for k, _ in mem).replace('*/', '* /'))
        s += '\n'.join(head) + '\n#include "hayate_common.hlsli"\n#include "nodes.hlsli"\n#include "closures.hlsli"\n' + ('#include "static_pack.hlsli"\n' if kind[0] else '') + '\n' + ramps + fixed
        s += re.sub('\0', lambda _: next(it), body)
        f = 'live_%03d.hlsl' % g
        write(os.path.join(out, f), s)
        res.append(dict(file=f, materials=[metas[k]['index'] for k, _ in mem], cached=kind[0], emissive=kind[1], uses_bevel=kind[2], uses_rt=kind[3], params=len(cols), table=len(units[mem[0][0]]['table']),
                        hash=hashlib.sha1(lib.digest() + s.encode()).hexdigest()))
        for j, (k, _) in enumerate(mem):
            offsets[metas[k]['index']] = len(data)
            data += [float(x) for x in units[k]['table']] + [float(c[j][:-1]) for c in cols]
    b = np.array([len(offsets) + o for o in offsets], '<u4').tobytes() + np.array(data, '<f4').tobytes()
    with open(os.path.join(out, 'params.bin'), 'wb') as f: f.write(b)
    return res


def drop_transparent(st):
    r = []
    for s in st:
        if s.cond is not None:
            s.body = drop_transparent(s.body)
            if s.body: r.append(s)
        elif not s.fmt.startswith('hy_add_transparent('): r.append(s)
    return r


def load(path):
    if os.path.isdir(path): path = os.path.join(path, 'scene.json')
    with open(path, encoding='utf-8') as f: j = json.load(f)
    opt = dict(values=[], rgb_to_y=[0.2126390, 0.7151687, 0.0721923], bump_correction={})
    if 'mats' in j:
        mats = [(k, v['tree']) for k, v in j['mats'].items()]
        cy = j['cycles']
        opt.update(caustics_reflective=int(cy['caustics_reflective']), caustics_refractive=int(cy['caustics_refractive']), blur_glossy=cy['blur_glossy'], image_names=[],
                   bump_correction={k: int(v['cyc']['use_bump_map_correction']) for k, v in j['mats'].items()},
                   stub_ramp=dict(interpolation='LINEAR', color_mode='RGB', hue_interpolation='NEAR', elements=[[0, [0, 0, 0, 1]], [1, [1, 1, 1, 1]]]))
    else:
        mats = [(m['name'], m['tree']) for m in j['materials']]
        r = j['render']
        opt.update(caustics_reflective=int(bool(r['caustics'][0])), caustics_refractive=int(bool(r['caustics'][1])), blur_glossy=r['blur_glossy'],
                   bump_correction={m['name']: int(m.get('use_bump_map_correction', True)) for m in j['materials']})
        opt['displacement'] = {m['name']: m['displacement'] for m in j['materials'] if m.get('displacement', 'BUMP') != 'BUMP'}
        opt['displaced'] = {j['materials'][i]['name'] for x in j.get('meshes', []) if 'move' in x for i in x['materials']}      # on a mesh whose vertices move
        opt['on_curves'] = {j['materials'][i]['name'] for x in j.get('meshes', []) if x.get('kind', 'points') != 'points' for i in x['materials']}
        opt['on_catchers'] = set(j['render'].get('catcher', {}).get('materials', ()))      # Cycles stops in the holes of a shadow catcher, and from there on it is its shadow
        opt['grids'] = {m['name']: m['grids'] for m in j['materials'] if m.get('grids')}; opt['grid_names'] = sorted(set().union(*opt['grids'].values()))      # materials of volumes that bring grids
        opt['grid_cubic'] = {m['name']: m.get('cycles', {}).get('volume_interpolation') == 'CUBIC' for m in j['materials']}
        if r.get('rgb_to_y'): opt['rgb_to_y'] = r['rgb_to_y']
    return mats, opt


def write(path, s):
    """Keep the file time when nothing changed, so PSO caches stay valid."""
    try:
        with open(path, encoding='utf-8', newline='') as f:
            if f.read() == s: return
    except FileNotFoundError: pass
    with open(path, 'w', encoding='utf-8', newline='') as f: f.write(s)


def build(src, out, only=None, quiet=False, batch=True):
    t0 = time.time()
    mats, opt = load(src)
    opt["batch"] = batch
    os.makedirs(out, exist_ok=True)
    lib = hashlib.sha1()
    for f in ('hayate_common.hlsli', 'nodes.hlsli', 'radial_tiling.hlsli', 'closures.hlsli', 'hair.hlsli', 'ggx_tables.hlsli', 'volume.hlsli'):
        with open(os.path.join(SHADERS, f), 'rb') as h: lib.update(h.read())
    metas, cuts, vols, errs, units, cut_total = [], [], [], [], [], 0
    for i, (name, tree) in enumerate(mats):
        if only and name not in only: continue
        try: s, meta, cut, unit = compile_one(i, name, tree, opt)
        except Unsupported as e:
            errs.append(str(e))
            continue
        cut_total += meta.pop('cut_table_bytes', 0)
        if cut_total > TABLE_LIMIT: errs.append(f'material "{name}": too many colour ramps and curves in the cutout materials of the scene'); continue
        meta['hash'] = hashlib.sha1(lib.digest() + s.encode()).hexdigest()
        write(os.path.join(out, meta['file']), s)
        metas.append(meta); units.append(unit)
        if cut: cuts.append((i, cut))
        if 'volume' in meta: vols.append((i, meta['volume'].pop('code')))
    if errs: raise Unsupported('%d unsupported material(s):\n  ' % len(errs) + '\n  '.join(errs))
    s = '/* SPDX-License-Identifier: Apache-2.0\n * Generated by compiler/compile_materials.py: binary cutouts. */\n#ifndef HAYATE_CUTOUT_HLSLI\n#define HAYATE_CUTOUT_HLSLI\n#include "nodes.hlsli"\n\n'
    s += '\n'.join(c for _, c in cuts) + '\n/* true = the hit counts, false = the ray goes on. Needs P, bary, inst, prim, the transforms and the streams of the material. */\nbool hy_cutout(uint mat, ShadeCtx c)\n{\n'
    if cuts: s += '  switch (mat) {\n' + ''.join('    case %du: return hy_cutout_%d(c);\n' % (i, i) for i, _ in cuts) + '    default: break;\n  }\n'
    s += '  return true;\n}\n#endif\n'
    write(os.path.join(out, 'cutout.hlsli'), s)
    if vols:
        s = '/* SPDX-License-Identifier: Apache-2.0\n * Generated by compiler/compile_materials.py: volumes. */\n#ifndef HAYATE_VOLUME_MAT_HLSLI\n#define HAYATE_VOLUME_MAT_HLSLI\n#include "nodes.hlsli"\n#include "volume.hlsli"\n%s\n' % ('#define HY_GRIDS 1\n#include "grids.hlsli"\n' if opt.get('grid_names') else '')
        vary = {m['index'] for m in metas if m.get('volume', {}).get('varies')}
        s += '\n'.join(c for _, c in vols) + '\n/* Adds what the volume of a material absorbs, scatters and emits at c.P. Needs the transforms and object data of c. Po, Pg: the point in object space and in Generated coordinates.\n * One function for the volumes that are the same everywhere, one for those that vary in space. */\n'
        for nm, pick in ('even', lambda i: i not in vary), ('vary', lambda i: i in vary):
            s += 'template<typename V> void hy_volume_%s(uint mat, ShadeCtx c, float3 Po, float3 Pg, inout V v)\n{\n  switch (mat) {\n' % nm + ''.join('    case %du: hy_volume_%d(c, Po, Pg, v); break;\n' % (i, i) for i, _ in vols if pick(i)) + '    default: break;\n  }\n}\n'
        s += '#endif\n'
        write(os.path.join(out, 'volume_mat.hlsli'), s)
    J = dict(version=1, materials=metas, **(dict(grids=opt['grid_names']) if opt.get('grid_names') else {}), values=opt['values'], shared=share(units, metas, out, lib))
    if opt.get('image_names') is not None: J['probe_image_names'] = opt['image_names']
    write(os.path.join(out, 'materials_meta.json'), json.dumps(J, indent=1, ensure_ascii=False))
    if not quiet: print('%d materials, %d cutouts, %.1f s -> %s' % (len(metas), len(cuts), time.time() - t0, out))
    return J


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('src')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--no-batch', action='store_true', help='do not collect noise calls into batches (same values, slower)')
    a = ap.parse_args()
    rc = []

    def go():
        try: build(a.src, a.out, a.only, batch=not a.no_batch)
        except Unsupported as e:
            print('ERROR:', e, file=sys.stderr)
            rc.append(1)
    # deep node chains
    sys.setrecursionlimit(100000)
    threading.stack_size(200 << 20)
    t = threading.Thread(target=lambda: go())
    t.start()
    t.join()
    sys.exit(1 if rc else 0)


if __name__ == '__main__':
    main()
