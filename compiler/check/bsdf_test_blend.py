# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Blender side of bsdf_test.py: one sphere per closure setup, lit by a hard sun (noise free, 1 spp) and by a smooth environment.
  [BSDF_PART=0/4] blender -b --factory-startup -P bsdf_test_blend.py -- OUTDIR"""
import bpy, sys, os, json, math
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = sys.argv[sys.argv.index('--') + 1]; os.makedirs(OUT, exist_ok=True)
src = open(os.path.join(HERE, 'node_test_blend.py'), encoding='utf-8').read(); src = src[:src.index("os.makedirs(OUT")]
exec(compile(src, 'node_test_blend', 'exec'), globals())
import OpenImageIO as oiio
SPP = int(os.environ.get('BSDF_SPP', '256'))
C = []
def case(name, f, flip=False): C.append((name, f, flip))
PR = lambda b, **k: b.o(b.n('ShaderNodeBsdfPrincipled', {a.replace('_', ' '): v for a, v in k.items() if a != 'distribution'}, **({'distribution': k['distribution']} if 'distribution' in k else {})))
base = (.8, .45, .2, 1)
nz = lambda b, d=.1, s=4., n=None: b.o(b.n('ShaderNodeBump', dict({'Height': b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(1), 'Scale': s, 'Detail': 3.}), 'Fac'), 'Distance': d}, **({'Normal': n} if n else {}))))
case('diffuse', lambda b: b.o(b.n('ShaderNodeBsdfDiffuse', {'Color': base})))
case('diffuse rough .7', lambda b: b.o(b.n('ShaderNodeBsdfDiffuse', {'Color': base, 'Roughness': .7})))
case('diffuse bump', lambda b: b.o(b.n('ShaderNodeBsdfDiffuse', {'Color': base, 'Normal': nz(b, .3)})))
case('diffuse rough bump', lambda b: b.o(b.n('ShaderNodeBsdfDiffuse', {'Color': base, 'Roughness': 1., 'Normal': nz(b, .3)})))
for r in (.1, .3, .6, 1.):
    case(f'glossy ggx {r}', lambda b, r=r: b.o(b.n('ShaderNodeBsdfAnisotropic', {'Color': base, 'Roughness': r}, distribution='GGX')))
    case(f'glossy multi {r}', lambda b, r=r: b.o(b.n('ShaderNodeBsdfAnisotropic', {'Color': base, 'Roughness': r}, distribution='MULTI_GGX')))
    case(f'metal {r}', lambda b, r=r: PR(b, Base_Color=base, Metallic=1., Roughness=r))
    case(f'metal tint {r}', lambda b, r=r: PR(b, Base_Color=base, Metallic=1., Roughness=r, Specular_Tint=(.9, .3, .6, 1)))
    case(f'dielectric {r}', lambda b, r=r: PR(b, Base_Color=base, Roughness=r))
case('glossy 0', lambda b: b.o(b.n('ShaderNodeBsdfAnisotropic', {'Color': base, 'Roughness': 0.}, distribution='MULTI_GGX')))
case('dielectric 0', lambda b: PR(b, Base_Color=base, Roughness=0.))
case('dielectric level .28', lambda b: PR(b, Base_Color=base, Roughness=.4, Specular_IOR_Level=.28))
case('dielectric level 1 tint', lambda b: PR(b, Base_Color=base, Roughness=.4, Specular_IOR_Level=1., Specular_Tint=(.9, .3, .6, 1)))
case('dielectric level 0', lambda b: PR(b, Base_Color=base, Roughness=.4, Specular_IOR_Level=0.))
case('dielectric ior 1.333', lambda b: PR(b, Base_Color=base, Roughness=.25, IOR=1.333))
case('dielectric ior .8', lambda b: PR(b, Base_Color=base, Roughness=.4, IOR=.8))
case('dielectric ior linked', lambda b: PR(b, Base_Color=base, Roughness=.4, IOR=b.o(b.n('ShaderNodeMath', {0: b.xyz(0, .3), 1: 1.6}, operation='ADD'))))
case('dielectric GGX', lambda b: PR(b, Base_Color=base, Roughness=.5, distribution='GGX'))
case('metal GGX', lambda b: PR(b, Base_Color=base, Roughness=.5, Metallic=1., distribution='GGX'))
case('principled metallic .4', lambda b: PR(b, Base_Color=base, Roughness=.45, Metallic=.4))
case('principled textured', lambda b: PR(b, Base_Color=b.rgb(0), Roughness=b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(2)}), 'Fac'), Metallic=b.xyz(0)))
case('principled diffuse rough', lambda b: PR(b, Base_Color=base, Roughness=.45, Diffuse_Roughness=.8))
case('principled emission', lambda b: PR(b, Base_Color=base, Roughness=.45, Emission_Color=(.2, .5, .9, 1), Emission_Strength=.7))
case('principled bump', lambda b: PR(b, Base_Color=base, Roughness=.45, Metallic=.3, Normal=nz(b, .3)))
case('principled bump fine', lambda b: PR(b, Base_Color=base, Roughness=.3, Normal=nz(b, .02, 60.)))
case('metal .2 bump', lambda b: PR(b, Base_Color=base, Roughness=.2, Metallic=1., Normal=nz(b, .3)))
case('mix diffuse glossy', lambda b: b.o(b.n('ShaderNodeMixShader', {0: b.xyz(2), 1: b.o(b.n('ShaderNodeBsdfDiffuse', {'Color': base})), 2: b.o(b.n('ShaderNodeBsdfAnisotropic', {'Roughness': .4}))})))
case('backfacing principled bump', lambda b: PR(b, Base_Color=base, Roughness=.45, Metallic=.3, Normal=nz(b, .3)), True)
case('backfacing diffuse', lambda b: b.o(b.n('ShaderNodeBsdfDiffuse', {'Color': base})), True)
# open sheets: nothing shadows itself, 'back' has the sun behind the sheet
mixt = lambda b, fac, x: b.o(b.n('ShaderNodeMixShader', {0: fac, 1: b.o(b.n('ShaderNodeBsdfTransparent', {'Color': (.9, .9, .9, 1)})), 2: x}))
dif = lambda b, **k: b.o(b.n('ShaderNodeBsdfDiffuse', dict({'Color': base}, **k)))
trl = lambda b, **k: b.o(b.n('ShaderNodeBsdfTranslucent', dict({'Color': base}, **k)))
for q in ('front', 'back'):
    case('sheet %s translucent' % q, lambda b: trl(b), q)
    case('sheet %s translucent bump' % q, lambda b: trl(b, Normal=nz(b, .3)), q)
    case('sheet %s diffuse+translucent' % q, lambda b: b.o(b.n('ShaderNodeMixShader', {0: .4, 1: dif(b), 2: trl(b)})), q)
    case('sheet %s principled+translucent bump' % q, lambda b: b.o(b.n('ShaderNodeMixShader', {0: .4, 1: PR(b, Base_Color=base, Roughness=.4, Normal=nz(b, .3)), 2: trl(b, Normal=nz(b, .3))})), q)
    case('sheet %s transparent mix' % q, lambda b: mixt(b, b.xyz(2, .3), PR(b, Base_Color=base, Roughness=.4)), q)
    case('sheet %s principled alpha' % q, lambda b: PR(b, Base_Color=base, Roughness=.4, Alpha=.35), q)
    case('sheet %s add translucent principled emission' % q, lambda b: b.o(b.n('ShaderNodeAddShader', {0: b.o(b.n('ShaderNodeMixShader', {0: .35, 1: PR(b, Base_Color=base), 2: b.o(b.n('ShaderNodeBsdfTranslucent', {'Color': base}))})), 1: b.o(b.n('ShaderNodeEmission', {'Color': b.rgb(1), 'Strength': .3}))})), q)
E = dict(Emission_Color=(.2, .5, .9, 1), Emission_Strength=.7)
case('coat', lambda b: PR(b, Base_Color=base, Roughness=.5, Coat_Weight=1.))
case('coat rough .4 metal', lambda b: PR(b, Base_Color=base, Roughness=.3, Metallic=1., Coat_Weight=1., Coat_Roughness=.4))
case('coat .5 tint', lambda b: PR(b, Base_Color=base, Roughness=.4, Coat_Weight=.5, Coat_Tint=(.3, .8, .5, 1), Coat_Roughness=.1))
case('coat ior 2.2 tint emission', lambda b: PR(b, Base_Color=base, Roughness=.4, Coat_Weight=1., Coat_IOR=2.2, Coat_Tint=(.9, .4, .4, 1), Coat_Roughness=.2, **E))
case('coat ior 1 tint', lambda b: PR(b, Base_Color=base, Roughness=.4, Coat_Weight=1., Coat_IOR=1., Coat_Tint=(.5, .9, .5, 1)))
case('coat bump', lambda b: PR(b, Base_Color=base, Roughness=.4, Coat_Weight=1., Coat_Roughness=.15, Coat_Normal=nz(b, .3)))
case('coat over bumped base', lambda b: PR(b, Base_Color=base, Roughness=.3, Metallic=.5, Coat_Weight=1., Coat_Roughness=.15, Normal=nz(b, .3), **E))
case('coat textured', lambda b: PR(b, Base_Color=base, Roughness=.45, Coat_Weight=b.xyz(0), Coat_Roughness=b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(2)}), 'Fac'), Coat_IOR=b.o(b.n('ShaderNodeMath', {0: b.xyz(0, .3), 1: 1.6}, operation='ADD')), Coat_Tint=b.rgb(1), **E))
case('coat GGX alpha', lambda b: PR(b, Base_Color=base, Roughness=.5, Coat_Weight=.8, distribution='GGX'))
SH = lambda b, **k: b.o(b.n('ShaderNodeBsdfSheen', dict({'Color': base}, **k), distribution='MICROFIBER'))
for r in (.1, .5, 1.):
    case(f'sheen bsdf {r}', lambda b, r=r: SH(b, Roughness=r))
case('sheen bsdf bump', lambda b: SH(b, Roughness=.4, Normal=nz(b, .3)))
case('sheen principled', lambda b: PR(b, Base_Color=base, Roughness=.5, Sheen_Weight=1.))
case('sheen metal tint', lambda b: PR(b, Base_Color=base, Roughness=.4, Metallic=1., Sheen_Weight=.7, Sheen_Tint=(.3, .9, .5, 1), Sheen_Roughness=.2))
case('sheen under coat emission', lambda b: PR(b, Base_Color=base, Roughness=.5, Sheen_Weight=1., Sheen_Roughness=.3, Coat_Weight=.6, Coat_Normal=nz(b, .3), **E))
case('sheen emission bump', lambda b: PR(b, Base_Color=base, Roughness=.5, Sheen_Weight=1., Normal=nz(b, .3), **E))
case('sheen textured', lambda b: PR(b, Base_Color=base, Roughness=.5, Sheen_Weight=b.xyz(0), Sheen_Roughness=b.o(b.n('ShaderNodeTexNoise', {'Vector': b.P(2)}), 'Fac'), Sheen_Tint=b.rgb(1), **E))
GL = lambda b, d='MULTI_GGX', **k: b.o(b.n('ShaderNodeBsdfAnisotropic', dict({'Color': base}, **k), distribution=d))
for r, a in ((.3, .8), (.6, -.6), (.9, .9)):
    case(f'aniso glossy {r} {a}', lambda b, r=r, a=a: GL(b, Roughness=r, Anisotropy=a, Rotation=.1))
case('aniso glossy ggx bump', lambda b: GL(b, 'GGX', Roughness=.4, Anisotropy=.7, Normal=nz(b, .3)))
case('aniso metal', lambda b: PR(b, Base_Color=base, Roughness=.4, Metallic=1., Anisotropic=.8))
case('aniso metal rotated', lambda b: PR(b, Base_Color=base, Roughness=.35, Metallic=1., Anisotropic=1., Anisotropic_Rotation=.2, Specular_Tint=(.9, .3, .6, 1)))
case('aniso dielectric coat', lambda b: PR(b, Base_Color=base, Roughness=.3, Anisotropic=.9, Anisotropic_Rotation=.35, Coat_Weight=.5, Coat_Roughness=.3))
case('aniso linked tangent', lambda b: PR(b, Base_Color=base, Roughness=.4, Metallic=.6, Anisotropic=b.xyz(0), Anisotropic_Rotation=b.xyz(1), Tangent=b.o(b.n('ShaderNodeVectorMath', {0: b.P(1), 1: (0, 0, 1)}, operation='CROSS_PRODUCT'))))
MT = lambda b, f, d='MULTI_GGX', **k: b.o(b.n('ShaderNodeBsdfMetallic', k, fresnel_type=f, distribution=d))
for f in ('F82', 'PHYSICAL_CONDUCTOR'):
    q = dict({'Base Color': base, 'Edge Tint': (.9, .6, .4, 1)}) if f == 'F82' else dict(IOR=(.3, .9, 1.4), Extinction=(3.0, 2.4, 1.9))
    for r in (.2, .6):
        case(f'metallic {f} {r}', lambda b, f=f, q=q, r=r: MT(b, f, Roughness=r, **q))
    case(f'metallic {f} aniso', lambda b, f=f, q=q: MT(b, f, Roughness=.4, Anisotropy=.7, Rotation=.15, **q))
    case(f'metallic {f} beckmann bump', lambda b, f=f, q=q: MT(b, f, 'BECKMANN', Roughness=.45, Normal=nz(b, .3), **q))
for r in (.15, .5, .9):
    case(f'metallic glossy beckmann {r}', lambda b, r=r: GL(b, 'BECKMANN', Roughness=r))
case('metallic glossy beckmann aniso', lambda b: GL(b, 'BECKMANN', Roughness=.5, Anisotropy=.6))
# Glass on a flat sheet. 'back': the sun is behind it. 'in': seen from inside the glass (back face).
GS = lambda b, d='MULTI_GGX', **k: b.o(b.n('ShaderNodeBsdfGlass', dict({'Color': (.9, .7, .5, 1)}, **k), distribution=d))
RF = lambda b, d='GGX', **k: b.o(b.n('ShaderNodeBsdfRefraction', dict({'Color': (.9, .7, .5, 1)}, **k), distribution=d))
TR = lambda b, **k: PR(b, **dict({'Base_Color': base, 'Transmission_Weight': 1.}, **k))
for side in ('sheet', 'sheet back', 'sheet in', 'sheet in back'):
    q = side[6:]
    case(f'glass .3 {q}', lambda b: GS(b, Roughness=.3), side)
    case(f'glass ggx .5 {q}', lambda b: GS(b, 'GGX', Roughness=.5, IOR=1.33), side)
    case(f'glass beckmann .5 {q}', lambda b: GS(b, 'BECKMANN', Roughness=.5), side)
    case(f'glass 1 ior 2.2 {q}', lambda b: GS(b, Roughness=1., IOR=2.2), side)
    case(f'glass .6 ior .8 {q}', lambda b: GS(b, Roughness=.6, IOR=.8), side)
    case(f'glass bump {q}', lambda b: GS(b, Roughness=.4, Normal=nz(b, .3)), side)
    case(f'refraction .4 {q}', lambda b: RF(b, Roughness=.4), side)
    case(f'refraction beckmann .6 {q}', lambda b: RF(b, 'BECKMANN', Roughness=.6, IOR=1.2), side)
    case(f'transmission .4 {q}', lambda b: TR(b, Roughness=.4), side)
    case(f'transmission mix {q}', lambda b: TR(b, Roughness=.5, Transmission_Weight=.6, Specular_IOR_Level=.8, Specular_Tint=(.9, .5, .7, 1), Coat_Weight=.3, Coat_Roughness=.2, Metallic=.2), side)
    case(f'transmission linked {q}', lambda b: TR(b, Roughness=b.xyz(0), Transmission_Weight=b.xyz(1), distribution='GGX', IOR=1.4), side)
    case(f'thin .5 {q}', lambda b: TR(b, Roughness=.5, Thin_Wall=True, Specular_Tint=(.9, .5, .7, 1)), side)
    case(f'thin mix {q}', lambda b: TR(b, Roughness=.7, Thin_Wall=True, IOR=1.8, Transmission_Weight=.7), side)
case('glass 0', lambda b: GS(b, Roughness=0.), 'sheet')
case('glass 0 in', lambda b: GS(b, Roughness=0.), 'sheet in')
case('glass ior 1', lambda b: GS(b, Roughness=.2, IOR=1.), 'sheet')
case('refraction 0', lambda b: RF(b, Roughness=0.), 'sheet')
case('thin 0', lambda b: TR(b, Roughness=0., Thin_Wall=True), 'sheet')
# Hair closures on a flat fan of triangles ('fan', 'fan back', 'fan in'): every triangle has its own first edge, which is dPdu.
HB = lambda b, comp='Reflection', **k: b.o(b.n('ShaderNodeBsdfHair', dict({'Color': (.8, .6, .4, 1)}, **k), component=comp))
HP = lambda b, par='COLOR', model='CHIANG', **k: b.o(b.n('ShaderNodeBsdfHairPrincipled', {a.replace('_', ' '): v for a, v in k.items()}, model=model, parametrization=par))
HU = lambda b, par='COLOR', **k: HP(b, par, 'HUANG', **k)
hrand = lambda b, k: b.o(b.n('ShaderNodeMath', {0: b.xyz(k, .5), 1: .5}, operation='ADD'))      # about 0 .. 1
htan = lambda b: b.o(b.n('ShaderNodeVectorMath', {0: b.P(1), 1: (.3, .2, 1)}, operation='CROSS_PRODUCT'))
for side in ('fan', 'fan back', 'fan in', 'fan in back'):
    q = side[4:] or 'front'
    case(f'hair reflect {q}', lambda b: HB(b, RoughnessU=.3, RoughnessV=.5, Offset=.1), side)
    case(f'hair reflect tangent {q}', lambda b: HB(b, Color=b.rgb(0), Tangent=htan(b), RoughnessU=.2, RoughnessV=.6, Offset=.2), side)
    case(f'hair transmit {q}', lambda b: HB(b, 'Transmission', RoughnessU=.4, RoughnessV=.8, Offset=-.15), side)
    case(f'hair transmit tangent {q}', lambda b: HB(b, 'Transmission', Tangent=htan(b), RoughnessU=.25, RoughnessV=.5, Offset=.3), side)
    case(f'hair chiang color {q}', lambda b: HP(b, Color=base, Roughness=.3, Radial_Roughness=.4, Offset=.035), side)
    case(f'hair chiang absorption {q}', lambda b: HP(b, 'ABSORPTION', Absorption_Coefficient=(.25, .55, 1.3), Roughness=.55, Radial_Roughness=.3, IOR=1.4, Offset=.1), side)
    case(f'hair huang color {q}', lambda b: HU(b, Color=base, Roughness=.3, Offset=.035), side)
for side in ('fan', 'fan back'):
    q = side[4:] or 'front'
    case(f'hair chiang melanin random {q}', lambda b: HP(b, 'MELANIN', Melanin=.4, Melanin_Redness=.7, Tint=(.9, .7, .8, 1), Random_Color=.6, Random_Roughness=.5, Random=hrand(b, 0), Roughness=.35, Radial_Roughness=.5), side)
    case(f'hair chiang coat {q}', lambda b: HP(b, Color=b.rgb(0), Roughness=.6, Radial_Roughness=.9, Coat=.7), side)
    case(f'hair chiang sharp {q}', lambda b: HP(b, Color=base, Roughness=.08, Radial_Roughness=.12), side)
    case(f'hair huang R only {q}', lambda b: HU(b, Color=base, Roughness=.4, Offset=.1, TT_lobe=0., TRT_lobe=0.), side)
    case(f'hair huang TT only {q}', lambda b: HU(b, Color=base, Roughness=.4, R_lobe=0., TRT_lobe=0.), side)
    case(f'hair huang factors {q}', lambda b: HU(b, 'ABSORPTION', Absorption_Coefficient=(.15, .4, .9), Roughness=.5, IOR=1.4, R_lobe=.3, TT_lobe=.6, TRT_lobe=2.), side)
    case(f'hair huang melanin random {q}', lambda b: HU(b, 'MELANIN', Melanin=.3, Melanin_Redness=.4, Tint=(.9, .9, .7, 1), Random_Color=.5, Random_Roughness=.3, Random=hrand(b, 1), Roughness=.4), side)
    case(f'hair huang aspect .7 {q}', lambda b: HU(b, Color=base, Roughness=.35, Aspect_Ratio=.7), side)
    case(f'hair huang aspect 1.6 {q}', lambda b: HU(b, Color=base, Roughness=.45, Aspect_Ratio=1.6), side)
    case(f'hair huang sharp {q}', lambda b: HU(b, Color=base, Roughness=.12), side)
case('hair chiang curve random front', lambda b: HP(b, Color=base, Roughness=.4, Radial_Roughness=.4, Random_Roughness=.8), 'fan')
case('hair add reflect+transmit front', lambda b: b.o(b.n('ShaderNodeAddShader', {0: HB(b, RoughnessU=.3, RoughnessV=.5, Tangent=htan(b)), 1: HB(b, 'Transmission', RoughnessU=.3, RoughnessV=.5)})), 'fan')
case('hair mix diffuse reflect front', lambda b: b.o(b.n('ShaderNodeMixShader', {0: b.xyz(2), 1: dif(b), 2: HB(b, RoughnessU=.3, RoughnessV=.6, Offset=.1)})), 'fan')
case('hair mix diffuse chiang front', lambda b: b.o(b.n('ShaderNodeMixShader', {0: .6, 1: dif(b), 2: HP(b, Color=base, Roughness=.4)})), 'fan')
case('hair mix principled huang back', lambda b: b.o(b.n('ShaderNodeMixShader', {0: .7, 1: PR(b, Base_Color=base, Roughness=.4), 2: HU(b, Color=base, Roughness=.4)})), 'fan back')
if os.environ.get('BSDF_TEST'): C = [c for c in C if os.environ['BSDF_TEST'] in c[0]]
if os.environ.get('BSDF_PART'): a, b = map(int, os.environ['BSDF_PART'].split('/')); C = C[a::b]     # e.g. 0/4: every fourth case, to run parts side by side

s, ob, cam = scene(); ob.scale = (1, 1, 1); vl = s.view_layers[0]; vl.cycles.denoising_store_passes = True; s.cycles.light_sampling_threshold = 0; s.cycles.caustics_reflective = True; s.cycles.blur_glossy = 0.; s.cycles.sample_clamp_indirect = 0
s.cycles.pixel_filter_type = 'BLACKMAN_HARRIS'; s.cycles.filter_width = .01  # the box filter always covers the whole pixel
for i in range(len(BASE)): a = vl.aovs.add(); a.name = 'a%03d' % i; a.type = 'COLOR'
L = np.array([.35, -.75, .56]); L /= np.linalg.norm(L)
sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); s.collection.objects.link(sun); sun.data.angle = 0; sun.data.energy = 2.0
from mathutils import Vector
sun.rotation_euler = Vector(L).to_track_quat('Z', 'Y').to_euler(); bpy.context.view_layer.update(); L = np.array(sun.matrix_world.to_3x3() @ Vector((0, 0, 1)))
def aim(v): sun.rotation_euler = Vector(v).to_track_quat('Z', 'Y').to_euler(); bpy.context.view_layer.update()
view = np.array(cam.matrix_world.to_3x3() @ Vector((0, 0, 1))); Lb = np.array([.5, .3, -.2]) - view; Lb /= np.linalg.norm(Lb); aim(Lb); Lb = np.array(sun.matrix_world.to_3x3() @ Vector((0, 0, 1)))
me = bpy.data.meshes.new('sheet'); me.from_pydata([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)], [], [(0, 1, 2, 3)]); sh = bpy.data.objects.new('sheet', me); s.collection.objects.link(sh)
sh.rotation_euler = Vector(view + np.array([.25, .1, .3])).to_track_quat('Z', 'Y').to_euler(); s.render.film_transparent = True
fm = bpy.data.meshes.new('fan'); ring = [(1.3 * math.cos(2 * math.pi * i / 11), 1.3 * math.sin(2 * math.pi * i / 11), 0) for i in range(11)]
fm.from_pydata([(0, 0, 0)] + ring, [], [(0, 1 + i, 1 + (i + 1) % 11) for i in range(11)]); fan = bpy.data.objects.new('fan', fm); s.collection.objects.link(fan); fan.rotation_euler = sh.rotation_euler; bpy.context.view_layer.update()
w = bpy.data.worlds.new('w'); s.world = w
if not w.node_tree: w.use_nodes = True
nt = w.node_tree; bg = next((n for n in nt.nodes if n.type == 'BACKGROUND'), None) or nt.nodes.new('ShaderNodeBackground'); wo = next((n for n in nt.nodes if n.type == 'OUTPUT_WORLD'), None) or nt.nodes.new('ShaderNodeOutputWorld'); nt.links.new(bg.outputs[0], wo.inputs[0])
b = B(nt); nt.links.new(b.o(b.n('ShaderNodeVectorMath', {0: b.o(b.n('ShaderNodeTexCoord'), 'Generated'), 1: (.5, .5, .5), 2: (.5, .5, .5)}, operation='MULTIPLY_ADD')), bg.inputs[0])


def render(name, spp):
    s.cycles.samples = spp; s.render.filepath = os.path.join(OUT, 'tmp.exr'); bpy.ops.render.render(write_still=True); f = oiio.ImageInput.open(s.render.filepath); D = {}; q = 0
    while f.seek_subimage(q, 0):
        sp = f.spec(); a = f.read_image(q, 0, 0, sp.nchannels, oiio.FLOAT); q += 1
        for c, nm in enumerate(sp.channelnames): D[nm] = a[..., c]
    f.close(); return D
rgb = lambda D, n, q='RGB': np.stack([D['ViewLayer.%s.%s' % (n, c)] for c in q], -1)
info = []; flipped = sheet_in = fan_in = False
for k, (name, f, flip) in enumerate(C):
    sheet = isinstance(flip, str); is_fan = sheet and flip.startswith('fan'); o_ = ob; ob.hide_render = sheet; sh.hide_render = not sheet or is_fan; fan.hide_render = not is_fan; back = sheet and 'back' in flip; aim(Lb if back else L); inside = sheet and flip.split()[1:2] == ['in']
    if not sheet and flip != flipped: ob.data.flip_normals(); flipped = flip
    if is_fan:
        ob = fan
        if inside != fan_in: fm.flip_normals(); fm.update(); fan_in = inside
    elif sheet:
        ob = sh
        if inside != sheet_in: sh.data.flip_normals(); sheet_in = inside
    m = bpy.data.materials.new('c%d' % k); ob.data.materials.clear(); ob.data.materials.append(m)
    if not m.node_tree: m.use_nodes = True
    m.cycles.emission_sampling = 'NONE'; nt = m.node_tree; nt.nodes.clear(); b = B(nt); o = nt.nodes.new('ShaderNodeOutputMaterial'); nt.links.new(f(b), o.inputs[0])
    for i, x in enumerate(BASE): n = nt.nodes.new('ShaderNodeOutputAOV'); n.aov_name = 'a%03d' % i; nt.links.new(b.geo(x), n.inputs[0])
    t = hx.Tree(nt, hx.out_material, name)
    sun.hide_render = False; bg.inputs[1].default_value = 0; s.cycles.max_bounces = 0; D = render(name, 1)
    if 'huang' in name: D.update({k: v for k, v in render(name, 64).items() if k.startswith('ViewLayer.Combined.')})      # Huang hair integrates with random numbers
    if k == 0: print(sorted(D)[:80], flush=True)
    V = [rgb(D, 'a%03d' % i) for i in range(len(BASE))]; V += [rgb(D, 'Combined'), rgb(D, 'Denoising Albedo'), rgb(D, 'Denoising Normal', 'XYZ') @ np.array(cam.matrix_world.to_3x3() @ __import__('mathutils').Matrix.Diagonal((1, 1, -1))).T, rgb(D, 'Denoising Specular Albedo'), np.repeat(D['ViewLayer.Denoising Roughness.X'][..., None], 3, -1)]; mask = np.abs(V[2]).sum(-1) > .5
    sun.hide_render = True; bg.inputs[1].default_value = 1; s.cycles.max_bounces = 1; D = render(name, SPP); V += [rgb(D, 'Combined'), np.repeat(D['ViewLayer.Combined.A'][..., None], 3, -1)]
    tris = {}
    if is_fan:                                                   # world corners, in the order Cycles gets them: dPdu and dPdv
        fm.calc_loop_triangles(); tris = dict(tris=[[list(ob.matrix_world @ fm.vertices[i].co) for i in t.vertices] for t in fm.loop_triangles])
    ob = o_
    np.save(os.path.join(OUT, 'c%02d.npy' % k), np.stack(V)[:, mask]); info.append(dict(name=name, tree=t.tree, sheet=sheet, backface=bool(inside if sheet else flip), w2o=np.linalg.inv(np.array(ob.matrix_world))[:3].tolist(), sun=(Lb if back else L).tolist(), **tris)); print('case', k, name, flush=True)
json.dump(dict(cases=info, sun=L.tolist(), sun_strength=2.0, dP=cam.data.ortho_scale / RES, spp=SPP), open(os.path.join(OUT, 'cases.json'), 'w')); os.remove(os.path.join(OUT, 'tmp.exr')); print('DONE', flush=True)
