# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Blender side of node_test.py: builds node setups, renders them with Cycles (CPU) as AOVs of one sphere and
dumps the trees, the values and the shading points.  blender -b --factory-startup -P node_test_blend.py -- OUTDIR"""
import bpy, sys, os, json, math
import numpy as np
sys.dont_write_bytecode = True
OUT = sys.argv[sys.argv.index('--') + 1]
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
sys.path.insert(0, os.path.join(ROOT, 'export'))
import hayate_export as hx
RES = 96
TESTS = []      # (name, function(b) -> output socket)


def test(name):
    def d(f): TESTS.append((name, f)); return f
    return d


class B:
    """Small node builder."""
    def __init__(s, nt): s.nt, s.cache = nt, {}
    def n(s, t, ins=None, **p):
        x = s.nt.nodes.new(t)
        for k, v in p.items(): setattr(x, k, v)
        for k, v in (ins or {}).items():
            i = x.inputs[k] if isinstance(k, int) else next((q for q in x.inputs if q.identifier == k), None) or x.inputs[k]
            if isinstance(v, bpy.types.NodeSocket): s.nt.links.new(v, i)
            else: i.default_value = v
        return x
    def o(s, x, k=0): return x.outputs[k] if isinstance(k, int) else next(q for q in x.outputs if q.identifier == k)
    def geo(s, k):
        if 'geo' not in s.cache: s.cache['geo'] = s.n('ShaderNodeNewGeometry')
        return s.o(s.cache['geo'], k)
    def P(s, scale=1.0, ofs=(0, 0, 0)):
        k = ('P', scale, ofs)
        if k not in s.cache: s.cache[k] = s.o(s.n('ShaderNodeVectorMath', {0: s.geo('Position'), 1: (scale,) * 3, 2: ofs}, operation='MULTIPLY_ADD'))
        return s.cache[k]
    def xyz(s, k, scale=2.0):
        c = ('xyz', scale)
        if c not in s.cache: s.cache[c] = s.n('ShaderNodeSeparateXYZ', {0: s.P(scale)})
        return s.cache[c].outputs[k]
    def rgb(s, k=0):
        """Colour input that covers about -.2 .. 1.2"""
        c = ('rgb', k)
        if c not in s.cache:
            s.cache[c] = s.o(s.n('ShaderNodeVectorMath', {0: s.P(1.0, ((.13, .4, -.2), (-.3, .1, .25))[k]), 1: ((.7, -.6, .65), (-.5, .62, .71))[k], 2: (.5, .5, .5)}, operation='MULTIPLY_ADD'))
        return s.cache[c]


def reg():
    M = [i.identifier for i in bpy.types.ShaderNodeMath.bl_rna.properties['operation'].enum_items]
    for op in M:
        test('math ' + op)(lambda b, op=op: b.o(b.n('ShaderNodeMath', {0: b.xyz(0), 1: b.xyz(1), 2: b.xyz(2)}, operation=op)))
    test('math clamp')(lambda b: b.o(b.n('ShaderNodeMath', {0: b.xyz(0), 1: b.xyz(1)}, operation='ADD', use_clamp=True)))
    for op in [i.identifier for i in bpy.types.ShaderNodeVectorMath.bl_rna.properties['operation'].enum_items]:
        out = 'Value' if op in ('DOT_PRODUCT', 'DISTANCE', 'LENGTH') else 'Vector'
        test('vmath ' + op)(lambda b, op=op, out=out: b.o(b.n('ShaderNodeVectorMath', {0: b.P(2), 1: b.rgb(0), 2: b.rgb(1), 'Scale': b.xyz(1)}, operation=op), out))
    for bl in [i.identifier for i in bpy.types.ShaderNodeMix.bl_rna.properties['blend_type'].enum_items]:
        test('mix ' + bl)(lambda b, bl=bl: b.o(b.n('ShaderNodeMix', {'Factor_Float': b.xyz(2), 'A_Color': b.rgb(0), 'B_Color': b.rgb(1)}, data_type='RGBA', blend_type=bl), 'Result_Color'))
    test('mix clamp_result')(lambda b: b.o(b.n('ShaderNodeMix', {'Factor_Float': b.xyz(2), 'A_Color': b.rgb(0), 'B_Color': b.rgb(1)}, data_type='RGBA', blend_type='ADD', clamp_result=True), 'Result_Color'))
    test('mix FLOAT')(lambda b: b.o(b.n('ShaderNodeMix', {'Factor_Float': b.xyz(2), 'A_Float': b.xyz(0), 'B_Float': b.xyz(1)}, data_type='FLOAT'), 'Result_Float'))
    test('mix FLOAT noclamp')(lambda b: b.o(b.n('ShaderNodeMix', {'Factor_Float': b.xyz(2), 'A_Float': b.xyz(0), 'B_Float': b.xyz(1)}, data_type='FLOAT', clamp_factor=False), 'Result_Float'))
    test('mix VECTOR')(lambda b: b.o(b.n('ShaderNodeMix', {'Factor_Float': b.xyz(2), 'A_Vector': b.P(2), 'B_Vector': b.rgb(1)}, data_type='VECTOR'), 'Result_Vector'))
    test('mix VECTOR non uniform')(lambda b: b.o(b.n('ShaderNodeMix', {'Factor_Vector': b.rgb(0), 'A_Vector': b.P(2), 'B_Vector': b.rgb(1)}, data_type='VECTOR', factor_mode='NON_UNIFORM'), 'Result_Vector'))
    heavy = lambda b, s: b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(s), 'Detail': 6.0}), 'Fac')
    for bl in ('MIX', 'MULTIPLY', 'SCREEN', 'DIVIDE', 'SOFT_LIGHT'):
        test('mix lazy ' + bl)(lambda b, bl=bl: b.o(b.n('ShaderNodeMix', {'Factor_Float': b.xyz(2), 'A_Color': heavy(b, 3), 'B_Color': heavy(b, 5)}, data_type='RGBA', blend_type=bl), 'Result_Color'))
    test('multiply lazy')(lambda b: b.o(b.n('ShaderNodeMath', {0: b.o(b.n('ShaderNodeMapRange', {'Value': b.xyz(0), 'From Min': -.3, 'From Max': .4})), 1: heavy(b, 4)}, operation='MULTIPLY')))
    for t in ('LINEAR', 'STEPPED', 'SMOOTHSTEP', 'SMOOTHERSTEP'):
        for cl in (True, False):
            for rv in (0, 1):
                a, c = ((-.5, .8), (.9, -.4))[rv]
                test(f'maprange {t}{" clamp" if cl else ""}{" reversed" if rv else ""}')(lambda b, t=t, cl=cl, a=a, c=c: b.o(b.n('ShaderNodeMapRange', {'Value': b.xyz(0), 'From Min': a, 'From Max': c, 'To Min': .2, 'To Max': 1.7}, interpolation_type=t, clamp=cl)))
        test(f'maprange vector {t}')(lambda b, t=t: b.o(b.n('ShaderNodeMapRange', {'Vector': b.P(2), 'From_Min_FLOAT3': (-.5, -.2, .8), 'From_Max_FLOAT3': (.7, .9, -.6), 'To_Min_FLOAT3': (.1, 1, 0), 'To_Max_FLOAT3': (1, -.5, 2)}, interpolation_type=t, data_type='FLOAT_VECTOR'), 'Vector'))
    test('maprange inputs')(lambda b: b.o(b.n('ShaderNodeMapRange', {'Value': b.xyz(0), 'From Min': b.xyz(1), 'From Max': b.xyz(2), 'To Min': .1, 'To Max': .9}, interpolation_type='SMOOTHSTEP')))
    test('clamp minmax')(lambda b: b.o(b.n('ShaderNodeClamp', {'Value': b.xyz(0), 'Min': b.xyz(1), 'Max': b.xyz(2)})))
    test('clamp range')(lambda b: b.o(b.n('ShaderNodeClamp', {'Value': b.xyz(0), 'Min': b.xyz(1), 'Max': b.xyz(2)}, clamp_type='RANGE')))
    # colour
    test('hue sat')(lambda b: b.o(b.n('ShaderNodeHueSaturation', {'Hue': b.xyz(0, .9), 'Saturation': 1.3, 'Value': .8, 'Fac': .7, 'Color': b.rgb(0)})))
    test('hue sat .5')(lambda b: b.o(b.n('ShaderNodeHueSaturation', {'Saturation': b.xyz(1), 'Color': b.rgb(1)})))
    test('bright contrast')(lambda b: b.o(b.n('ShaderNodeBrightContrast', {'Color': b.rgb(0), 'Bright': .2, 'Contrast': b.xyz(1)})))
    test('gamma')(lambda b: b.o(b.n('ShaderNodeGamma', {'Color': b.rgb(0), 'Gamma': 2.2})))
    test('invert')(lambda b: b.o(b.n('ShaderNodeInvert', {'Color': b.rgb(0), 'Fac': .7})))
    test('rgb to bw')(lambda b: b.o(b.n('ShaderNodeRGBToBW', {'Color': b.rgb(0)})))
    test('convert vector to float')(lambda b: b.o(b.n('ShaderNodeMath', {0: b.P(1), 1: 0.0}, operation='ADD')))
    test('convert colour to float')(lambda b: b.o(b.n('ShaderNodeMath', {0: b.o(b.n('ShaderNodeMix', {'Factor_Float': 0.0, 'A_Color': b.rgb(0)}, data_type='RGBA'), 'Result_Color'), 1: 0.0}, operation='ADD')))
    for m in ('RGB', 'HSV', 'HSL'):
        test('separate color ' + m)(lambda b, m=m: b.o(b.n('ShaderNodeCombineXYZ', {k: b.o(b.cache.setdefault('sep' + m, b.n('ShaderNodeSeparateColor', {0: b.rgb(0)}, mode=m)) if False else b.cache.get('sep' + m) or b.cache.setdefault('sep' + m, b.n('ShaderNodeSeparateColor', {0: b.rgb(0)}, mode=m)), k) for k in range(3)})))
        test('combine color ' + m)(lambda b, m=m: b.o(b.n('ShaderNodeCombineColor', {0: b.xyz(0, .4), 1: b.xyz(1, .4), 2: b.xyz(2, .4)}, mode=m)))
    for ip in ('LINEAR', 'EASE', 'CONSTANT', 'CARDINAL', 'B_SPLINE'):
        def ramp(b, ip=ip):
            x = b.n('ShaderNodeValToRGB', {0: b.xyz(0, .6)}); r = x.color_ramp; r.interpolation = ip
            r.elements[0].position = .1; r.elements[0].color = (.1, .2, .9, 1); r.elements[1].position = .45; r.elements[1].color = (.9, .3, .1, .4); e = r.elements.new(.7); e.color = (.2, 1, .3, .8)
            return x.outputs[0]
        test('ramp ' + ip)(ramp)
    # curves, blackbody
    def curves(x, pts, extend):
        m = x.mapping; m.extend = extend
        for c, q in zip(m.curves, pts):
            c.points[0].location, c.points[-1].location = q[0], q[-1]
            for v in q[1:-1]: c.points.new(*v)
        m.update()
    CP = (((.1, .2), (.4, .7), (.9, .6)), ((0, 0), (.3, .1), (.8, 1.0)), ((-.1, .1), (.5, .9), (1.1, .3)), ((0, .05), (.6, .35), (1, .95)))
    for ex in ('EXTRAPOLATED', 'HORIZONTAL'):
        def rc(b, ex=ex, v=None):
            x = b.n('ShaderNodeRGBCurve', {'Fac': .8, 'Color': v or b.rgb(0)}); curves(x, CP, ex); return x.outputs[0]
        def vc(b, ex=ex, v=None):
            x = b.n('ShaderNodeVectorCurve', {'Fac': b.xyz(2), 'Vector': v or b.P(1.6)}); curves(x, (((-1, -.5), (0, .4), (1, .8)), ((-1, .9), (.2, -.3), (1, .1)), ((-.6, -.6), (.1, .5), (.7, .2))), ex); return x.outputs[0]
        def fc(b, ex=ex, v=None):
            x = b.n('ShaderNodeFloatCurve', {'Factor': .9, 'Value': v or b.xyz(0, .8)}); curves(x, (((.05, .9), (.35, .2), (.65, .8), (.95, .1)),), ex); return x.outputs[0]
        test('rgb curves ' + ex)(rc); test('vector curves ' + ex)(vc); test('float curve ' + ex)(fc)
    test('blackbody')(lambda b: b.o(b.n('ShaderNodeBlackbody', {0: b.o(b.n('ShaderNodeMath', {0: b.xyz(0, 1.0), 1: 7000.0, 2: 6000.0}, operation='MULTIPLY_ADD'))})))
    test('blackbody low')(lambda b: b.o(b.n('ShaderNodeBlackbody', {0: b.o(b.n('ShaderNodeMath', {0: b.xyz(1), 1: 500.0, 2: 1300.0}, operation='MULTIPLY_ADD'))})))
    test('wavelength')(lambda b: b.o(b.n('ShaderNodeWavelength', {0: b.o(b.n('ShaderNodeMath', {0: b.xyz(0, 1.0), 1: 250.0, 2: 560.0}, operation='MULTIPLY_ADD'))})))
    for out in ('Index', 'Random'):       # not a particle instance: particle 0
        test(f'particle info {out}')(lambda b, out=out: b.o(b.n('ShaderNodeParticleInfo'), out))
    # radial tiling
    for norm in (False, True):
        for rn in (0.0, .4, 1.0):
            for out in ('Segment Coordinates', 'Segment ID', 'Segment Width', 'Segment Rotation'):
                test(f'radial tiling {out} {rn}{" norm" if norm else ""}')(lambda b, rn=rn, out=out, norm=norm: b.o(b.n('ShaderNodeRadialTiling', {'Vector': b.P(1.3), 'Sides': 5.3, 'Roundness': rn}, normalize=norm), out))
    test('radial tiling linked')(lambda b: b.o(b.n('ShaderNodeRadialTiling', {'Vector': b.P(1.3), 'Sides': b.o(b.n('ShaderNodeMath', {0: b.xyz(0), 1: 3.0, 2: 5.0}, operation='MULTIPLY_ADD')), 'Roundness': b.xyz(1)}), 'Segment Coordinates'))
    for depth in (0, 2, 5, 10):
        test(f'magic {depth}')(lambda b, d=depth: b.o(b.n('ShaderNodeTexMagic', {'Vector': b.P(1.3), 'Scale': 2.2, 'Distortion': 1.4}, turbulence_depth=d), 'Color'))
    test('magic fac')(lambda b: b.o(b.n('ShaderNodeTexMagic', {'Vector': b.P(1.3), 'Scale': 2.2}), 1))
    test('magic generated')(lambda b: b.o(b.n('ShaderNodeTexMagic'), 'Color'))
    # vector nodes
    for rt in ('AXIS_ANGLE', 'X_AXIS', 'Y_AXIS', 'Z_AXIS', 'EULER_XYZ'):
        for inv in (False, True):
            def vr(b, rt=rt, inv=inv):
                return b.o(b.n('ShaderNodeVectorRotate', {'Vector': b.P(1.5), 'Center': (.2, -.3, .4), 'Axis': b.rgb(0), 'Angle': b.xyz(0), 'Rotation': b.rgb(1)}, rotation_type=rt, invert=inv))
            test(f'vector rotate {rt}{" invert" if inv else ""}')(vr)
    S = ('WORLD', 'OBJECT', 'CAMERA')
    for t in ('POINT', 'VECTOR', 'NORMAL'):
        for f in S:
            for to in S:
                test(f'vector transform {t} {f} {to}')(lambda b, t=t, f=f, to=to: b.o(b.n('ShaderNodeVectorTransform', {0: b.P(1.5)}, vector_type=t, convert_from=f, convert_to=to)))
    def nrm(b, out):
        x = b.n('ShaderNodeNormal', {'Normal': b.P(1.0)}); x.outputs['Normal'].default_value = (.3, -.5, .9)
        return b.o(x, out)
    test('normal node')(lambda b: nrm(b, 'Normal')); test('normal node dot')(lambda b: nrm(b, 'Dot'))
    tg = lambda b, d, **k: b.o(b.n('ShaderNodeTangent', direction_type=d, **k))
    for a in 'XYZ': test('tangent radial ' + a)(lambda b, a=a: tg(b, 'RADIAL', axis=a))
    test('tangent uv')(lambda b: tg(b, 'UV_MAP', uv_map='UVMap'))
    test('geometry tangent')(lambda b: b.geo('Tangent'))
    for px in (False, True):
        test(f'wireframe {"pixels" if px else "size"}')(lambda b, px=px: b.o(b.n('ShaderNodeWireframe', {'Size': 2.0 if px else .04}, use_pixel_size=px)))
    BR = dict(a=({}, {}), b=({'Mortar Size': .06, 'Mortar Smooth': .7, 'Bias': .3, 'Brick Width': .7, 'Row Height': .33, 'Scale': 3.3}, dict(offset=.3, offset_frequency=3, squash=1.6, squash_frequency=2)),
              c=({'Mortar Size': .02, 'Bias': -.4, 'Scale': 2.1}, dict(offset=1.0, offset_frequency=1, squash=.6, squash_frequency=3)))
    def brick(b, k, out='Color'):
        i, p = BR[k]; j = dict({'Vector': b.P(1.3, (.2, .4, .1)), 'Color1': b.rgb(0), 'Color2': (.1, .5, .9, 1), 'Mortar': (.7, .7, .6, 1), 'Scale': 2.0}, **i)
        return b.o(b.n('ShaderNodeTexBrick', j, **p), out)
    for k in BR:
        test('brick ' + k)(lambda b, k=k: brick(b, k)); test(f'brick {k} fac')(lambda b, k=k: brick(b, k, 'Fac'))
    test('brick generated')(lambda b: b.o(b.n('ShaderNodeTexBrick', {'Scale': 4.0}), 'Color'))
    # noise
    for d in ('1D', '2D', '3D', '4D'):
        for t in ('FBM', 'MULTIFRACTAL', 'HYBRID_MULTIFRACTAL', 'RIDGED_MULTIFRACTAL', 'HETERO_TERRAIN'):
            w = {} if d in ('2D', '3D') else {'W': 0.37} if d == '4D' else {}
            def noise(b, d=d, t=t, w=w, out='Fac', **k):
                i = {'Scale': 2.3, 'Detail': 4.6, 'Roughness': .55, 'Lacunarity': 2.1}
                if d != '1D': i['Vector'] = b.P(1.7, (.3, -1.1, 2.2))
                if d in ('1D', '4D'): i['W'] = b.xyz(0)
                if t in ('HYBRID_MULTIFRACTAL', 'RIDGED_MULTIFRACTAL', 'HETERO_TERRAIN'): i['Offset'] = .8
                if t in ('HYBRID_MULTIFRACTAL', 'RIDGED_MULTIFRACTAL'): i['Gain'] = 1.4
                i.update(k.pop('ins', {}))
                return b.o(b.n('ShaderNodeTexNoise', i, noise_dimensions=d, noise_type=t, **k), out)
            test(f'noise {d} {t}')(noise)
            if t == 'FBM':
                test(f'noise {d} {t} color')(lambda b, f=noise: f(b, out='Color'))
                test(f'noise {d} {t} distorted')(lambda b, f=noise: f(b, ins={'Distortion': .7}))
                test(f'noise {d} {t} raw')(lambda b, f=noise: f(b, normalize=False))
    test('noise 3D detail 10 scale 200')(lambda b: b.o(b.n('ShaderNodeTexNoise', {'Vector': b.geo('Position'), 'Scale': 200, 'Detail': 10.0, 'Roughness': .68}), 'Fac'))
    test('noise 3D linked detail')(lambda b: b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(3), 'Detail': b.xyz(0), 'Roughness': b.xyz(1)}), 'Fac'))
    # voronoi
    for d in ('2D', '3D'):
        for m in ('EUCLIDEAN', 'MANHATTAN', 'CHEBYCHEV', 'MINKOWSKI'):
            for ft in ('F1', 'F2', 'SMOOTH_F1'):
                for out in ('Distance', 'Color', 'Position') if m in ('EUCLIDEAN', 'CHEBYCHEV') else ('Distance',):
                    def vor(b, d=d, m=m, ft=ft, out=out, ins={}, **k):
                        i = {'Vector': b.P(1.3, (.2, .4, 7.3)), 'Scale': 3.1, 'Randomness': .9}
                        if m == 'MINKOWSKI': i['Exponent'] = 1.7
                        if ft == 'SMOOTH_F1': i['Smoothness'] = .6
                        i.update(ins)
                        return b.o(b.n('ShaderNodeTexVoronoi', i, voronoi_dimensions=d, distance=m, feature=ft, **k), out)
                    test(f'voronoi {d} {m} {ft} {out}')(vor)
                    if m == 'EUCLIDEAN' and out != 'Position': test(f'voronoi {d} {ft} {out} detail norm')(lambda b, f=vor: f(b, ins={'Detail': 2.4, 'Roughness': .6, 'Lacunarity': 2.2}, normalize=True))
        for ft in ('DISTANCE_TO_EDGE', 'N_SPHERE_RADIUS'):
            test(f'voronoi {d} {ft}')(lambda b, d=d, ft=ft: b.o(b.n('ShaderNodeTexVoronoi', {'Vector': b.P(1.3), 'Scale': 3.1, 'Randomness': .9}, voronoi_dimensions=d, feature=ft), 'Radius' if ft == 'N_SPHERE_RADIUS' else 'Distance'))
        test(f'voronoi {d} edge detail norm')(lambda b, d=d: b.o(b.n('ShaderNodeTexVoronoi', {'Vector': b.P(1.3), 'Scale': 3.1, 'Detail': 2.4, 'Roughness': .6, 'Lacunarity': 2.2}, voronoi_dimensions=d, feature='DISTANCE_TO_EDGE', normalize=True), 'Distance'))
    for d in ('1D', '4D'):
        def v1(b, d=d, ft='F1', m='EUCLIDEAN', out='Distance', **k):
            i = {'W': b.xyz(0, 1.7), 'Scale': 2.1, 'Randomness': .9}
            if d == '4D': i['Vector'] = b.P(1.3, (.2, .4, 7.3))
            if ft == 'SMOOTH_F1': i['Smoothness'] = .6
            if m == 'MINKOWSKI': i['Exponent'] = 1.7
            i.update(k.pop('ins', {}))
            return b.o(b.n('ShaderNodeTexVoronoi', i, voronoi_dimensions=d, distance=m, feature=ft, **k), out)
        for ft in ('F1', 'F2', 'SMOOTH_F1'):
            for out in ('Distance', 'Color', 'W') + (('Position',) if d == '4D' else ()):
                test(f'voronoi {d} {ft} {out}')(lambda b, f=v1, ft=ft, out=out: f(b, ft=ft, out=out))
                test(f'voronoi {d} {ft} {out} detail norm')(lambda b, f=v1, ft=ft, out=out: f(b, ft=ft, out=out, ins={'Detail': 1.4, 'Roughness': .6, 'Lacunarity': 2.2}, normalize=True))
        for m in ('MANHATTAN', 'CHEBYCHEV', 'MINKOWSKI') if d == '4D' else ():
            test(f'voronoi 4D {m}')(lambda b, f=v1, m=m: f(b, m=m))
        test(f'voronoi {d} DISTANCE_TO_EDGE')(lambda b, f=v1: f(b, ft='DISTANCE_TO_EDGE'))
        test(f'voronoi {d} N_SPHERE_RADIUS')(lambda b, f=v1: f(b, ft='N_SPHERE_RADIUS', out='Radius'))
        test(f'voronoi {d} edge detail norm')(lambda b, f=v1: f(b, ft='DISTANCE_TO_EDGE', ins={'Detail': 1.4, 'Roughness': .6}, normalize=True))
        test(f'bump voronoi {d}')(lambda b, f=v1, d=d: b.o(b.n('ShaderNodeBump', {'Height': f(b), 'Distance': .1})))
    for d in ('1D', '2D', '3D', '4D'):
        for out in ('Value', 'Color'):
            def wn(b, d=d, out=out):
                sn = b.o(b.n('ShaderNodeVectorMath', {0: b.P(1.0), 1: (.125,) * 3}, operation='SNAP'))
                i = {'Vector': sn} if d != '1D' else {}
                if d in ('1D', '4D'): i['W'] = b.o(b.n('ShaderNodeMath', {0: b.xyz(0), 1: .125}, operation='SNAP'))
                return b.o(b.n('ShaderNodeTexWhiteNoise', i, noise_dimensions=d), out)
            test(f'white noise {d} {out}')(wn)
    for g in [i.identifier for i in bpy.types.ShaderNodeTexGradient.bl_rna.properties['gradient_type'].enum_items]:
        test('gradient ' + g)(lambda b, g=g: b.o(b.n('ShaderNodeTexGradient', {0: b.P(.8)}, gradient_type=g), 'Fac'))
    test('checker')(lambda b: b.o(b.n('ShaderNodeTexChecker', {'Vector': b.P(1), 'Color1': (.8, .1, .2, 1), 'Color2': (.1, .9, .3, 1), 'Scale': 6}), 'Color'))
    for w, ds in (('BANDS', ('X', 'Y', 'Z', 'DIAGONAL')), ('RINGS', ('X', 'Y', 'Z', 'SPHERICAL'))):
        for i, dr in enumerate(ds):
            test(f'wave {w} {dr}')(lambda b, w=w, dr=dr, i=i: b.o(b.n('ShaderNodeTexWave', {'Vector': b.P(1), 'Scale': 1.3, 'Distortion': 2.5, 'Detail': 2.0, 'Phase Offset': .4}, wave_type=w, wave_profile=('SIN', 'SAW', 'TRI', 'SIN')[i], **{('bands' if w == 'BANDS' else 'rings') + '_direction': dr}), 'Fac'))
    # images
    for cs in ('sRGB', 'Non-Color'):
        im = bpy.data.images.new('img_' + cs, 24, 16, alpha=True); rs = np.random.RandomState(5); px = rs.randint(0, 256, (16, 24, 4)) / 255.0; px[..., 3] = 1 if cs == 'sRGB' else np.maximum(px[..., 3], .2)
        im.colorspace_settings.name = cs; im.pixels.foreach_set(px.astype('f').ravel()); im.update(); im.pack(); im.alpha_mode = 'STRAIGHT'
    I = lambda b, cs='sRGB', out='Color', v=None, **p: b.o(b.n('ShaderNodeTexImage', {'Vector': v} if v else {}, image=bpy.data.images['img_' + cs], **p), out)
    for e in ('REPEAT', 'EXTEND', 'CLIP', 'MIRROR'):
        for it in ('Linear', 'Closest', 'Cubic'): test(f'image {e} {it}')(lambda b, e=e, it=it: I(b, v=b.P(.9), extension=e, interpolation=it))
    test('image alpha')(lambda b: I(b, 'Non-Color', 'Alpha', b.P(.9)))
    test('image non-color straight alpha')(lambda b: I(b, 'Non-Color', 'Color', b.P(.9)))
    test('image default uv')(lambda b: I(b))
    test('image uvmap node')(lambda b: I(b, v=b.o(b.n('ShaderNodeUVMap', uv_map='UV2'))))
    for bl in (0., .2, .4, 1.): test(f'image box {bl}')(lambda b, bl=bl: I(b, v=b.P(.9), projection='BOX', projection_blend=bl))
    # vectors
    for t in ('POINT', 'TEXTURE', 'VECTOR', 'NORMAL'):
        i = {'Vector': None, 'Rotation': (.4, -1.1, 2.3), 'Scale': (1.5, .7, -2.0)}
        def mp(b, t=t, i=i, **k):
            j = dict(i, Vector=b.P(2), **k)
            if t in ('POINT', 'TEXTURE'): j['Location'] = (.3, -.2, 1.0)
            return b.o(b.n('ShaderNodeMapping', j, vector_type=t))
        test('mapping ' + t)(mp)
        test('mapping linked rotation ' + t)(lambda b, f=mp: f(b, Rotation=b.rgb(0)))
    # inputs
    for k in ('Position', 'Normal', 'True Normal', 'Incoming', 'Backfacing', 'Parametric'): test('geometry ' + k)(lambda b, k=k: b.geo(k))
    for k in ('Generated', 'Normal', 'UV', 'Object', 'Camera', 'Reflection'): test('texcoord ' + k)(lambda b, k=k: b.o(b.n('ShaderNodeTexCoord'), k))
    for k in ('View Distance', 'View Z Depth', 'View Vector'): test('camera ' + k)(lambda b, k=k: b.o(b.n('ShaderNodeCameraData'), k))
    for k in ('Location', 'Color', 'Alpha', 'Random'): test('object info ' + k)(lambda b, k=k: b.o(b.n('ShaderNodeObjectInfo'), k))
    for k in ('Is Camera Ray', 'Is Shadow Ray', 'Is Diffuse Ray', 'Ray Length', 'Ray Depth', 'Transparent Depth'): test('light path ' + k)(lambda b, k=k: b.o(b.n('ShaderNodeLightPath'), k))
    for a in ('f1', 'v3', 'col'):
        for k in ('Color', 'Vector', 'Fac', 'Alpha'): test(f'attribute {a} {k}')(lambda b, a=a, k=k: b.o(b.n('ShaderNodeAttribute', attribute_name=a), k))
    test('vertex color')(lambda b: b.o(b.n('ShaderNodeVertexColor')))
    test('vertex color alpha')(lambda b: b.o(b.n('ShaderNodeVertexColor', layer_name='col'), 'Alpha'))
    test('fresnel')(lambda b: b.o(b.n('ShaderNodeFresnel', {'IOR': 1.45})))
    test('fresnel ior < 1')(lambda b: b.o(b.n('ShaderNodeFresnel', {'IOR': .7})))
    for k in ('Fresnel', 'Facing'): test('layer weight ' + k)(lambda b, k=k: b.o(b.n('ShaderNodeLayerWeight', {'Blend': .3}), k))
    # normals
    nc = lambda b: b.o(b.n('ShaderNodeVectorMath', {0: b.P(1.0), 1: (.4, .3, .2), 2: (.5, .5, .8)}, operation='MULTIPLY_ADD'))
    for sp in ('TANGENT', 'OBJECT', 'WORLD', 'BLENDER_OBJECT', 'BLENDER_WORLD'):
        for st in (1.0, .4):
            test(f'normal map {sp} {st}')(lambda b, sp=sp, st=st: b.o(b.n('ShaderNodeNormalMap', {'Color': nc(b), 'Strength': st}, space=sp, **({'uv_map': 'UVMap'} if sp == 'TANGENT' else {}))))
    test('normal map DirectX')(lambda b: b.o(b.n('ShaderNodeNormalMap', {'Color': nc(b)}, uv_map='UVMap', convention='DIRECTX')))
    bump = lambda b, h, **k: b.o(b.n('ShaderNodeBump', dict({'Height': h, 'Strength': k.pop('st', 1.0), 'Distance': k.pop('di', .1)}, **k.pop('ins', {})), **k))
    nz = lambda b, s=4., **k: b.o(b.n('ShaderNodeTexNoise', dict({'Vector': b.P(1), 'Scale': s, 'Detail': 3.0}, **k)), 'Fac')
    test('bump noise')(lambda b: bump(b, nz(b)))
    test('bump noise fine')(lambda b: bump(b, nz(b, 150.), di=.004))
    test('bump strength .3 invert')(lambda b: bump(b, nz(b), st=.3, invert=True))
    test('bump filter width 1')(lambda b: bump(b, nz(b), ins={'Filter Width': 1.0}))
    test('bump strength linked')(lambda b: bump(b, nz(b), st=b.xyz(0)))
    test('bump voronoi')(lambda b: bump(b, b.o(b.n('ShaderNodeTexVoronoi', {'Vector': b.P(1), 'Scale': 5}), 'Distance')))
    test('bump voronoi edge')(lambda b: bump(b, b.o(b.n('ShaderNodeTexVoronoi', {'Vector': b.P(1), 'Scale': 5}, feature='DISTANCE_TO_EDGE'), 'Distance')))
    test('bump object coords')(lambda b: bump(b, b.o(b.n('ShaderNodeTexNoise', {'Vector': b.o(b.n('ShaderNodeTexCoord'), 'Object'), 'Scale': 3.}), 'Fac')))
    test('bump generated')(lambda b: bump(b, b.o(b.n('ShaderNodeTexNoise', {'Scale': 6.}), 'Fac')))
    test('bump image uv')(lambda b: bump(b, I(b, 'Non-Color', v=b.o(b.n('ShaderNodeUVMap', uv_map='UVMap')))))
    test('bump image default uv')(lambda b: bump(b, I(b, 'Non-Color')))
    test('bump image box')(lambda b: bump(b, I(b, 'Non-Color', v=b.P(.9), projection='BOX', projection_blend=.2)))
    test('bump attribute')(lambda b: bump(b, b.o(b.n('ShaderNodeAttribute', attribute_name='f1'), 'Fac')))
    test('bump vertex color')(lambda b: bump(b, b.o(b.n('ShaderNodeVertexColor', layer_name='col'))))
    for a in ('col', 'bcol', 'v3'):
        test(f'bump attribute {a} color')(lambda b, a=a: bump(b, b.o(b.n('ShaderNodeAttribute', attribute_name=a), 'Color')))
        test(f'bump attribute {a} fac')(lambda b, a=a: bump(b, b.o(b.n('ShaderNodeAttribute', attribute_name=a), 'Fac')))
    test('bump vertex color byte')(lambda b: bump(b, b.o(b.n('ShaderNodeVertexColor', layer_name='bcol'))))
    test('bump vertex color alpha')(lambda b: bump(b, b.o(b.n('ShaderNodeVertexColor', layer_name='col'), 'Alpha')))
    test('vertex color byte')(lambda b: b.o(b.n('ShaderNodeVertexColor', layer_name='bcol')))
    test('bump map range')(lambda b: bump(b, b.o(b.n('ShaderNodeMapRange', {'Value': nz(b), 'From Min': .4, 'From Max': .6}, interpolation_type='SMOOTHSTEP'))))
    test('bump chained')(lambda b: bump(b, nz(b, 20.), di=.03, ins={'Normal': bump(b, nz(b))}))
    test('bump over normal map')(lambda b: bump(b, nz(b), ins={'Normal': b.o(b.n('ShaderNodeNormalMap', {'Color': nc(b)}, uv_map='UVMap'))}))
    test('bump lazy mix')(lambda b: bump(b, b.o(b.n('ShaderNodeMix', {'Factor_Float': b.xyz(2), 'A_Float': nz(b, 5., Detail=8.), 'B_Float': nz(b, 9., Detail=8.)}, data_type='FLOAT'), 'Result_Float')))

    test('bump brick')(lambda b: bump(b, b.o(b.n('ShaderNodeTexBrick', {'Vector': b.P(1), 'Scale': 2.5, 'Mortar Smooth': .8, 'Mortar Size': .08}), 'Fac'), invert=True))
    test('bump rgb curves')(lambda b: bump(b, b.o(b.n('ShaderNodeRGBCurve', {'Color': b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(1), 'Scale': 4}), 'Color')}))))
    test('bump vector curves')(lambda b: bump(b, b.o(b.n('ShaderNodeVectorCurve', {'Vector': b.P(1)}))))
    test('bump float curve')(lambda b: bump(b, b.o(b.n('ShaderNodeFloatCurve', {'Value': nz(b)}))))
    test('bump magic')(lambda b: bump(b, b.o(b.n('ShaderNodeTexMagic', {'Vector': b.P(1)}), 1), di=.02))
    test('bump wavelength')(lambda b: bump(b, b.o(b.n('ShaderNodeWavelength', {0: b.o(b.n('ShaderNodeMath', {0: nz(b), 1: 300.0, 2: 400.0}, operation='MULTIPLY_ADD'))}))))
    test('bump vector rotate')(lambda b: bump(b, b.o(b.n('ShaderNodeVectorRotate', {'Vector': b.P(1), 'Angle': nz(b)}, rotation_type='Z_AXIS'))))
    test('bump vector transform')(lambda b: bump(b, b.o(b.n('ShaderNodeVectorTransform', {0: b.geo('Position')}, vector_type='POINT', convert_from='WORLD', convert_to='OBJECT'))))
    test('bump normal node')(lambda b: bump(b, b.o(b.n('ShaderNodeNormal', {'Normal': b.P(1)}), 'Dot')))
    test('bump tangent radial')(lambda b: bump(b, b.o(b.n('ShaderNodeVectorMath', {0: tg(b, 'RADIAL'), 1: b.P(1)}, operation='DOT_PRODUCT'), 'Value')))
    test('bump tangent uv')(lambda b: bump(b, b.o(b.n('ShaderNodeVectorMath', {0: tg(b, 'UV_MAP', uv_map='UVMap'), 1: b.P(1)}, operation='DOT_PRODUCT'), 'Value')))
    test('bump geometry tangent')(lambda b: bump(b, b.o(b.n('ShaderNodeVectorMath', {0: b.geo('Tangent'), 1: b.P(1)}, operation='DOT_PRODUCT'), 'Value')))
    test('bump radial tiling')(lambda b: bump(b, b.o(b.n('ShaderNodeRadialTiling', {'Vector': b.P(2), 'Sides': 6.0, 'Roundness': .3}), 'Segment Coordinates'), di=.03))
    test('bump wireframe')(lambda b: bump(b, b.o(b.n('ShaderNodeWireframe', {'Size': .08})), di=.02))
(lambda b: bump(b, b.o(b.n('ShaderNodeBlackbody', {0: b.o(b.n('ShaderNodeMath', {0: nz(b), 1: 9000.0}, operation='MULTIPLY'))}))))


DISP = []      # (name, function(b) -> (displacement socket, socket the surface reads)); one material each


def disp():
    nz = lambda b, s=4., out='Fac': b.o(b.n('ShaderNodeTexNoise', {'Vector': b.o(b.n('ShaderNodeTexCoord'), 'Object'), 'Scale': s, 'Detail': 3.0}), out)
    D = lambda b, h, space='OBJECT', mid=.5, sc=.2, **i: b.o(b.n('ShaderNodeDisplacement', dict({'Height': h, 'Midlevel': mid, 'Scale': sc}, **i), space=space))
    V = lambda b, v, space, mid=.5, sc=.2: b.o(b.n('ShaderNodeVectorDisplacement', {'Vector': v, 'Midlevel': mid, 'Scale': sc}, space=space))
    add = lambda name, d, root=lambda b: b.geo('Normal'): DISP.append(('disp ' + name, lambda b: (d(b), root(b))))
    for sp in ('OBJECT', 'WORLD'):
        add('height ' + sp, lambda b, sp=sp: D(b, nz(b), sp))
        add('height midlevel scale ' + sp, lambda b, sp=sp: D(b, nz(b), sp, mid=.1, sc=b.xyz(0, .5)))
        add('vector ' + sp, lambda b, sp=sp: V(b, nz(b, 3., 'Color'), sp))
    add('vector TANGENT', lambda b: V(b, b.o(b.n('ShaderNodeVectorMath', {0: b.P(3)}, operation='SINE')), 'TANGENT'))
    add('plain vector', lambda b: b.o(b.n('ShaderNodeVectorMath', {0: nz(b, 3., 'Color'), 'Scale': .15}, operation='SCALE')))
    add('normal input', lambda b: D(b, nz(b), Normal=b.o(b.n('ShaderNodeVectorMath', {0: b.geo('Normal'), 1: (.3, .2, .1)}, operation='ADD'))))
    add('brick', lambda b: D(b, b.o(b.n('ShaderNodeTexBrick', {'Vector': b.P(1), 'Scale': 2.5, 'Mortar Smooth': .8, 'Mortar Size': .08}), 'Fac'), sc=-.05))
    add('then bump', lambda b: D(b, nz(b)), lambda b: b.o(b.n('ShaderNodeBump', {'Height': b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(1), 'Scale': 9}), 'Fac'), 'Distance': .05})))
    nc = lambda b: b.o(b.n('ShaderNodeVectorMath', {0: b.P(1.0), 1: (.4, .3, .2), 2: (.5, .5, .8)}, operation='MULTIPLY_ADD'))
    for st in (1.0, .4):
        add(f'then normal map {st}', lambda b: D(b, nz(b)), lambda b, st=st: b.o(b.n('ShaderNodeNormalMap', {'Color': nc(b), 'Strength': st}, uv_map='UVMap')))
    add('then fresnel', lambda b: D(b, nz(b)), lambda b: b.o(b.n('ShaderNodeFresnel', {'IOR': 1.45})))
    add('then true normal', lambda b: D(b, nz(b)), lambda b: b.geo('True Normal'))
    add('then texco normal', lambda b: D(b, nz(b)), lambda b: b.o(b.n('ShaderNodeTexCoord'), 'Normal'))


def hair():
    """Curves Info and Point Info on a mesh: no strand, attributes 0. With them the shader is built with HY_HAIR, so also nodes that look at the kind."""
    add = lambda name, f: TESTS.append((name, f))
    plus = lambda b, x, v: b.o(b.n('ShaderNodeVectorMath', {0: b.P(1), 1: x}, operation='ADD')) if v else b.o(b.n('ShaderNodeMath', {0: b.xyz(0), 1: x}, operation='ADD'))
    for k, v in (('Is Strand', False), ('Intercept', False), ('Length', False), ('Thickness', False), ('Tangent Normal', True), ('Random', False)):
        add('hair info ' + k, lambda b, k=k, v=v: plus(b, b.o(b.n('ShaderNodeHairInfo'), k), v))
    for k, v in (('Position', True), ('Radius', False), ('Random', False)):
        add('point info ' + k, lambda b, k=k, v=v: plus(b, b.o(b.n('ShaderNodePointInfo'), k), v))
    add('hair info then tangent', lambda b: b.geo('Tangent'))
    add('hair info then parametric', lambda b: b.geo('Parametric'))
    add('hair info then wireframe', lambda b: b.o(b.n('ShaderNodeWireframe', {'Size': .05})))
    add('hair info then texco normal', lambda b: b.o(b.n('ShaderNodeTexCoord'), 'Normal'))


def scene():
    s = bpy.context.scene
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=1.0); ob = bpy.context.object; me = ob.data
    ob.name = 'Ball'; ob.location = (.3, -.2, .15); ob.rotation_euler = (.5, .3, 1.1); ob.scale = (1.3, 1.0, .8); ob.color = (.3, .6, .9, .7)
    for p in me.polygons: p.use_smooth = p.index % 5 != 0
    me.uv_layers[0].name = 'UVMap'; u2 = me.uv_layers.new(name='UV2'); rs = np.random.RandomState(3); n = len(me.loops); u2.data.foreach_set('uv', rs.rand(n * 2).astype('f')); me.uv_layers['UVMap'].active_render = True
    a = me.attributes.new('f1', 'FLOAT', 'POINT'); a.data.foreach_set('value', rs.rand(len(me.vertices)).astype('f'))
    a = me.attributes.new('v3', 'FLOAT_VECTOR', 'CORNER'); a.data.foreach_set('vector', rs.rand(n * 3).astype('f'))
    a = me.color_attributes.new('col', 'FLOAT_COLOR', 'CORNER'); a.data.foreach_set('color', rs.rand(n * 4).astype('f')); me.color_attributes.render_color_index = 0
    a = me.color_attributes.new('bcol', 'BYTE_COLOR', 'CORNER'); a.data.foreach_set('color_srgb', rs.rand(n * 4).astype('f'))
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); s.collection.objects.link(cam); s.camera = cam; cam.data.type = 'ORTHO'; cam.data.ortho_scale = 2.9
    cam.location = (3, -5, 4); d = ob.location - cam.location; cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    s.render.engine = 'CYCLES'; s.cycles.device = 'CPU'; s.cycles.samples = 1; s.cycles.use_adaptive_sampling = False; s.cycles.use_denoising = False; s.cycles.pixel_filter_type = 'BOX'; s.cycles.filter_width = .01; s.cycles.max_bounces = 0
    s.render.resolution_x = s.render.resolution_y = RES; s.render.resolution_percentage = 100; s.render.film_transparent = True; s.render.use_persistent_data = False; s.render.threads_mode = 'FIXED'; s.render.threads = 6
    im = s.render.image_settings
    if hasattr(im, 'media_type'): im.media_type = 'MULTI_LAYER_IMAGE'
    im.file_format = 'OPEN_EXR_MULTILAYER'; im.color_depth = '32'
    return s, ob, cam


BASE = ['Position', 'Normal', 'True Normal', 'Incoming', 'Parametric']


def render_batch(s, ob, k, tests, displaced=False):
    import OpenImageIO as oiio
    m = bpy.data.materials.new('batch%d' % k); ob.data.materials.clear(); ob.data.materials.append(m)
    if not m.node_tree: m.use_nodes = True
    nt = m.node_tree; b = B(nt); vl = s.view_layers[0]
    while vl.aovs: vl.aovs.remove(vl.aovs[0])
    trees = []
    if displaced:
        nt.nodes.clear(); out = nt.nodes.new('ShaderNodeOutputMaterial'); name, (dsock, root) = tests[0][0], tests[0][1](b); nt.links.new(dsock, out.inputs['Displacement']); nt.links.new(b.n('ShaderNodeBsdfDiffuse').outputs[0], out.inputs['Surface']); tests = [(name, lambda b, root=root: root)]
    for i, x in enumerate(BASE + [t[0] for t in tests]):
        a = vl.aovs.add(); a.name = 'a%03d' % i; a.type = 'COLOR'; n = nt.nodes.new('ShaderNodeOutputAOV'); n.aov_name = a.name; n.name = a.name
        if i < len(BASE): nt.links.new(b.geo(x), n.inputs[0]); continue
        nt.links.new(tests[i - len(BASE)][1](b), n.inputs[0])
        t = hx.Tree(nt, lambda q, n=n: n, x, img=lambda im: IM.index(im.name)); tree = t.tree
        if displaced:
            d = hx.Tree(nt, lambda q: out, x, img=lambda im: IM.index(im.name)).tree
            tree = dict(nodes=list({q['name']: q for q in tree['nodes'] + d['nodes']}.values()), links=[list(q) for q in dict.fromkeys(tuple(q) for q in tree['links'] + d['links'])])
        trees.append(dict(name=x, root=n.name, tree=tree, disp=displaced))
    s.render.filepath = os.path.join(OUT, 'b%02d.exr' % k); bpy.ops.render.render(write_still=True)
    f = oiio.ImageInput.open(s.render.filepath); D = {}; q = 0
    while f.seek_subimage(q, 0):
        sp = f.spec(); a = f.read_image(q, 0, 0, sp.nchannels, oiio.FLOAT); q += 1
        for c, nm in enumerate(sp.channelnames): D[nm] = a[..., c]
    f.close(); get = lambda n: np.stack([D['ViewLayer.%s.%s' % (n, q)] for q in 'RGB'], -1)
    V = np.stack([get('a%03d' % i) for i in range(len(BASE) + len(tests))], 0); mask = np.abs(V[2]).sum(-1) > .5
    if displaced: V[1] = BASE_N      # its own Normal AOV is already displaced
    else: globals()['BASE_N'] = V[1].copy()
    np.save(os.path.join(OUT, 'b%02d.npy' % k), V[:, mask]); json.dump(trees, open(os.path.join(OUT, 'b%02d.json' % k), 'w')); os.remove(s.render.filepath)
    print('batch', k, len(tests), 'tests', int(mask.sum()), 'pixels', flush=True)


os.makedirs(OUT, exist_ok=True); s, ob, cam = scene(); reg(); disp(); hair(); IM = [i.name for i in bpy.data.images if i.name.startswith('img_')]
pat = os.environ.get('NODE_TEST', '')
if pat: TESTS[:] = [t for t in TESTS if pat in t[0]]; DISP[:] = [t for t in DISP if pat in t[0]]
# at most 60 tests a batch and 6 with a ramp or curve table: one shader holds a limited amount of them
BATCH = [[]]
for t in TESTS:
    table = lambda q: 'ramp' in q[0] or 'curve' in q[0]
    if len(BATCH[-1]) == 60 or table(t) and sum(map(table, BATCH[-1])) == 6 or t[0] == 'hair info Is Strand': BATCH.append([])      # HY_HAIR: a shader of their own
    BATCH[-1].append(t)
for k, x in enumerate(BATCH): render_batch(s, ob, k, x)
for k, x in enumerate(DISP): render_batch(s, ob, len(BATCH) + k, [x], True)
# geometry for the shader: triangles in world and object space
dg = bpy.context.evaluated_depsgraph_get(); me = ob.data; me.calc_loop_triangles(); me.calc_tangents(uvmap='UVMap'); T = me.loop_triangles; M = np.array(ob.matrix_world); co = np.array([v.co[:] for v in me.vertices])
L = np.array([t.loops[:] for t in T]); VI = np.array([t.vertices[:] for t in T]); w = (np.c_[co, np.ones(len(co))] @ M.T)[:, :3]
corner = lambda f: np.array([f(l) for l in me.loops])[L]
at = me.attributes; flat = np.array([not me.polygons[t.polygon_index].use_smooth for t in T]); fn = np.array([me.polygons[t.polygon_index].normal[:] for t in T]); nrm = corner(lambda l: l.normal[:]); nrm[flat] = fn[flat][:, None]
bb = np.array([c[:] for c in ob.bound_box]); lo, hi = bb.min(0), bb.max(0); size = (hi - lo) / 2; mid = (hi + lo) / 2; gen = (co - mid) / size * .5 + .5
ntr = len(T); src = hx.normal_src(me, hx.ptr(T), hx.ptr(me.loop_triangle_polygons), hx.normals_mode(me))
h = hx.D.hy_tan_new(src, ntr, hx.ptr(me.uv_layers['UVMap'].uv)); q = np.empty(ntr * 12, 'i2'); hx.D.hy_tan_eval(h, src, hx.cp(q)); q = q.reshape(ntr, 3, 4) / 32767.
z = np.dstack([q[..., :2], 1 - np.abs(q[..., 0]) - np.abs(q[..., 1])]); f = z[..., 2] < 0; xy = (1 - np.abs(z[..., 1::-1])) * np.where(z[..., :2] >= 0, 1, -1); z[f, 0], z[f, 1] = xy[f, 0], xy[f, 1]; z /= np.linalg.norm(z, axis=-1, keepdims=True)
tan = np.dstack([z, q[..., 2]])
uv = lambda n: np.array([d.uv[:] + (0.,) if isinstance(d.uv[:], tuple) else tuple(d.uv) + (0.,) for d in me.uv_layers[n].data])[L]
G = dict(tri=w[VI], nrm=nrm, tan=tan, uv1=uv('UVMap'), uv2=uv('UV2'), f1=np.array([d.value for d in at['f1'].data])[VI],
         v3=np.array([d.vector[:] for d in at['v3'].data])[L], col=np.array([d.color[:] for d in at['col'].data])[L], gen=gen[VI], bcol=np.array([d.color[:] for d in at['bcol'].data])[L], o2w=M[:3], w2o=np.linalg.inv(M)[:3], cam=np.array(cam.matrix_world), dP=np.array(cam.data.ortho_scale / RES),
         random=np.array(hx.uint_to_float(hx.object_random(ob.name))), color=np.array(ob.color[:]), clip=np.array(cam.data.clip_start), images=np.stack([np.array(bpy.data.images[n].pixels[:]).reshape(16, 24, 4) for n in IM]), img_srgb=np.array([n == 'img_sRGB' for n in IM]))
np.savez(os.path.join(OUT, 'geo.npz'), **G); print('DONE', len(TESTS) + len(DISP), flush=True)
