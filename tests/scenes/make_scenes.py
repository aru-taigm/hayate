# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Builds the small test scenes and their Cycles references (CPU).  blender -b --factory-startup -P make_scenes.py -- [names] [--spp N] [--noref]
Writes test_*.blend, tex/*.png and ref_*_NNNN.exr (32 bit linear, no denoise) next to this file."""
import bpy, os, sys, math, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); TEX = os.path.join(HERE, 'tex'); os.makedirs(TEX, exist_ok=True)
A = sys.argv[sys.argv.index('--')+1:] if '--' in sys.argv else []; SPP = int(A[A.index('--spp')+1]) if '--spp' in A else 2048; R = np.random.default_rng(5)

def png(name, a, cs):
    h, w = a.shape[:2]; im = bpy.data.images.new(name, w, h, alpha=a.shape[2] == 4); im.colorspace_settings.name = cs; p = np.ones((h, w, 4), 'f'); p[..., :a.shape[2]] = a; im.pixels.foreach_set(p.ravel()); im.filepath_raw = os.path.join(TEX, name+'.png'); im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)
    q = bpy.data.images.load(os.path.join(TEX, name+'.png')); q.colorspace_settings.name = cs; return q
def smooth_noise(n, k):
    g = R.random((k, k)); x = np.arange(n)/n*k; i = x.astype(int); f = x-i; f = f*f*(3-2*f); a = g[i][:, i]; b = g[i][:, (i+1) % k]; c = g[(i+1) % k][:, i]; d = g[(i+1) % k][:, (i+1) % k]; return (a*(1-f)+b*f)*(1-f[:, None])+(c*(1-f)+d*f)*f[:, None]

def reset(w=256, h=256, sky=True, elev=.6):
    bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.engine = 'CYCLES'; r = s.render; r.resolution_x, r.resolution_y, r.resolution_percentage = w, h, 100; r.fps = 30; c = s.cycles
    c.device = 'CPU'; c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transmission_bounces, c.transparent_max_bounces = 7, 3, 3, 4, 24; c.caustics_reflective = c.caustics_refractive = False; c.blur_glossy = .6; c.sample_clamp_direct, c.sample_clamp_indirect = 0, 4; c.filter_width = 1.5; r.use_motion_blur = False
    W = bpy.data.worlds.new('World'); s.world = W; W.use_nodes = True; nt = W.node_tree; nt.nodes.clear(); o = nt.nodes.new('ShaderNodeOutputWorld'); b = nt.nodes.new('ShaderNodeBackground'); nt.links.new(b.outputs[0], o.inputs[0]); b.inputs['Strength'].default_value = .1
    if sky: k = nt.nodes.new('ShaderNodeTexSky'); k.sky_type = 'MULTIPLE_SCATTERING'; k.sun_disc = True; k.sun_size = .0095; k.sun_elevation = elev; k.sun_rotation = 2.4; k.altitude = 60; k.aerosol_density = .8; nt.links.new(k.outputs[0], b.inputs[0])
    return s
def cam(s, loc, at, lens=35, dof=None):
    from mathutils import Vector
    d = bpy.data.cameras.new('Cam'); c = bpy.data.objects.new('Cam', d); s.collection.objects.link(c); s.camera = c; c.location = loc; c.rotation_euler = (Vector(at)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler(); d.lens = lens
    if dof: d.dof.use_dof = True; d.dof.focus_distance, d.dof.aperture_fstop = dof; d.dof.aperture_blades = 9
    return c
class M:
    def __init__(o, name): o.m = bpy.data.materials.new(name); o.m.use_nodes = True; o.nt = o.m.node_tree; o.nt.nodes.clear(); o.out = o.nt.nodes.new('ShaderNodeOutputMaterial')
    def n(o, t, ins={}, **k):
        x = o.nt.nodes.new('ShaderNode'+t); [setattr(x, a, v) for a, v in k.items()]
        for i, v in ins.items(): o.nt.links.new(v, x.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(x.inputs[i], 'default_value', v)
        return x
    def pbr(o, **k): b = o.n('BsdfPrincipled', {a.replace('_', ' '): v for a, v in k.items()}); return b
    def end(o, s): o.nt.links.new(s, o.out.inputs[0]); return o.m
def obj(s, name, me, loc=(0, 0, 0), rot=(0, 0, 0), sc=(1, 1, 1), mat=None, col=None):
    o = bpy.data.objects.new(name, me); o.location, o.rotation_euler, o.scale = loc, rot, sc; (col or s.collection).objects.link(o); mat and not me.materials and me.materials.append(mat); return o
def prim(op, **k):
    getattr(bpy.ops.mesh, 'primitive_'+op+'_add')(**k); o = bpy.context.object; me = o.data; bpy.data.objects.remove(o); return me
def shade(me, smooth): me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smooth)); me.update()

def spheres():
    s = reset(); cam(s, (0, -6, 2.4), (0, 0, .7), 40); g = M('ground'); obj(s, 'plane', prim('plane', size=30), mat=g.end(g.pbr(Base_Color=(.35, .33, .30, 1), Roughness=.8).outputs[0]))
    for i, (nm, k) in enumerate((('red_diffuse', dict(Base_Color=(.6, .08, .05, 1), Roughness=1., Specular_IOR_Level=0.)), ('plastic', dict(Base_Color=(.05, .2, .5, 1), Roughness=.25)), ('metal', dict(Base_Color=(.9, .7, .4, 1), Roughness=.3, Metallic=1.)))):
        q = M(nm); me = prim('uv_sphere', radius=.7, segments=48, ring_count=24); shade(me, i != 0); obj(s, nm, me, (i*1.7-1.7, 0, .7), mat=q.end(q.pbr(**k).outputs[0]))
    q = M('emit'); obj(s, 'emit', prim('cube', size=.5), (1.2, -1.6, .25), (0, 0, .4), mat=q.end(q.n('Emission', {'Color': (1, .6, .2, 1), 'Strength': 2.}).outputs[0])); return [1]
def instances():
    s = reset(); c = cam(s, (0, -9, 4.5), (0, 0, .6), 35, (9.5, 4.)); g = M('ground'); obj(s, 'plane', prim('plane', size=40), mat=g.end(g.pbr(Base_Color=(.25, .28, .22, 1), Roughness=.9).outputs[0]))
    q = M('rand'); oi = q.n('ObjectInfo'); hs = q.n('HueSaturation', {'Hue': oi.outputs['Random'], 'Color': (.6, .12, .08, 1)}); mx = q.n('Mix', {}, data_type='RGBA', blend_type='MULTIPLY'); mx.inputs[0].default_value = 1; q.nt.links.new(hs.outputs[0], mx.inputs[6]); q.nt.links.new(oi.outputs['Color'], mx.inputs[7]); rm = q.end(q.pbr(Base_Color=mx.outputs[2], Roughness=.5).outputs[0])
    q = M('island'); ge = q.n('NewGeometry'); wn = q.n('TexWhiteNoise', {'W': ge.outputs['Random Per Island']}, noise_dimensions='1D'); im = q.end(q.pbr(Base_Color=wn.outputs['Color'], Roughness=.6).outputs[0])
    mk = prim('monkey', size=.8); shade(mk, True); R1 = np.random.default_rng(2)
    for i in range(12): o = obj(s, f'suzanne.{i:03d}' if i else '猿', mk, ((i % 4-1.5)*1.6, (i//4-1)*1.7, .55), (0, 0, R1.uniform(0, 6)), ((-1 if i % 5 == 2 else 1)*(.8+.3*R1.random()), 1, 1), rm); o.color = (*R1.uniform(.4, 1, 3), 1)
    v, f = [], []                                                              # one mesh of many loose cubes, collection instanced
    for i in range(30):
        b = len(v); p = R1.uniform(-.7, .7, 3); z = R1.uniform(.06, .14); v += [tuple(p+z*np.array([x, y, w])) for x in (-1, 1) for y in (-1, 1) for w in (-1, 1)]; f += [tuple(b+j for j in q) for q in ((0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3))]
    me = bpy.data.meshes.new('bits'); me.from_pydata(v, [], f); me.materials.append(im); co = bpy.data.collections.new('Bits'); obj(s, 'bits', me, col=co)
    for i in range(3): e = bpy.data.objects.new(f'inst{i}', None); e.instance_type = 'COLLECTION'; e.instance_collection = co; e.location = (i*3-3, 3.2, 1.2); e.rotation_euler = (0, .3*i, i); e.scale = (1, 1, 1+.4*i); s.collection.objects.link(e)
    s.render.use_motion_blur = True; s.render.motion_blur_shutter = .5; c.keyframe_insert('location', frame=1); c.location.x += .5; c.keyframe_insert('location', frame=4); o = s.objects['plane']; return [1, 2, 3]
def leaf():
    s = reset(); cam(s, (0, -5, 1.6), (0, 0, .9), 40); g = M('ground'); obj(s, 'plane', prim('plane', size=30), mat=g.end(g.pbr(Base_Color=(.3, .27, .22, 1), Roughness=.9).outputs[0])); n = 256; Y, X = np.mgrid[0:n, 0:n]/(n-1.); d = np.abs(X-.5)-.40*np.sin(np.pi*np.clip(Y, 0, 1))**.8*(1-.45*Y)-.02*np.sin(Y*60); a = np.clip(.5-d*40, 0, 1); vein = np.clip(1-np.abs(X-.5)*50, 0, 1)+np.clip(1-np.abs((Y*9-np.abs(X-.5)*9) % 1-.5)*14, 0, 1)*.5; nz = smooth_noise(n, 12)
    col = png('leaf_color', np.stack([.16+.25*vein+.15*nz, .36+.25*vein+.1*nz, .06+.1*nz, a], -1).clip(0, 1), 'sRGB'); al = png('leaf_alpha', np.repeat(a[..., None], 3, 2), 'Non-Color'); gy, gx = np.gradient(vein*.02+nz*.03); nn = np.stack([-gx*n*.35, -gy*n*.35, np.ones_like(gx)], -1); nn /= np.linalg.norm(nn, axis=-1, keepdims=True); nm = png('leaf_normal', nn*.5+.5, 'Non-Color')
    q = M('leaf'); uv = q.n('UVMap', uv_map='UVMap'); tc = q.n('TexImage', {'Vector': uv.outputs[0]}); tc.image = col; col.alpha_mode = 'CHANNEL_PACKED'; ta = q.n('TexImage', {'Vector': uv.outputs[0]}); ta.image = al; tn = q.n('TexImage', {'Vector': uv.outputs[0]}); tn.image = nm; nmn = q.n('NormalMap', {'Color': tn.outputs[0]}, uv_map='UVMap'); cut = q.n('Math', {0: ta.outputs[0], 1: .42}, operation='GREATER_THAN')
    ge = q.n('NewGeometry'); hs = q.n('HueSaturation', {'Color': tc.outputs[0]}); mr = q.n('MapRange', {0: ge.outputs['Random Per Island'], 3: .6, 4: 1.4}); q.nt.links.new(mr.outputs[0], hs.inputs['Value']); b = q.pbr(Base_Color=hs.outputs[0], Roughness=.5, Normal=nmn.outputs[0]); t = q.n('BsdfTranslucent', {'Color': hs.outputs[0]}); m1 = q.n('MixShader', {0: .35, 1: b.outputs[0], 2: t.outputs[0]}); tr = q.n('BsdfTransparent'); m2 = q.n('MixShader', {0: cut.outputs[0], 1: tr.outputs[0], 2: m1.outputs[0]}); mt = q.end(m2.outputs[0])
    v, f, u = [], [], []; R1 = np.random.default_rng(9)                         # bent cards (2 x 4 quads each) standing around
    for i in range(70):
        p = R1.normal(size=3)*[.9, .7, .45]+[0, 0, 1.1]; ax = np.linalg.qr(R1.normal(size=(3, 3)))[0]; z = R1.uniform(.25, .5); b = len(v)
        for y in range(5):
            for x in range(3): v.append(tuple(p+z*(ax[0]*(x/2-.5)+ax[1]*(y/4)+ax[2]*(.25*(y/4)**2+.12*abs(x-1)))))
        for y in range(4):
            for x in range(2): f.append((b+y*3+x, b+y*3+x+1, b+y*3+x+4, b+y*3+x+3)); u += [(x/2, y/4), ((x+1)/2, y/4), ((x+1)/2, (y+1)/4), (x/2, (y+1)/4)]
    me = bpy.data.meshes.new('leaves'); me.from_pydata(v, [], f); me.uv_layers.new(name='UVMap').uv.foreach_set('vector', np.array(u, 'f').ravel()); shade(me, True); obj(s, 'leaves', me, mat=mt); return [1]
def box():
    s = reset(); cam(s, (2.6, -3.6, 2.2), (0, 0, .75), 40); n = 256; g = M('ground'); ge = g.n('NewGeometry'); no = g.n('TexNoise', {'Vector': ge.outputs['Position'], 'Scale': 3., 'Detail': 5.}); cr = g.n('ValToRGB', {0: no.outputs[0]}); e = cr.color_ramp.elements; e[0].position, e[1].position = .35, .65; e[0].color, e[1].color = (.12, .10, .08, 1), (.45, .42, .36, 1); k = e.new(.5); k.color = (.3, .22, .15, 1); bp = g.n('Bump', {'Height': no.outputs[0], 'Distance': .05}); obj(s, 'plane', prim('plane', size=30), mat=g.end(g.pbr(Base_Color=cr.outputs[0], Roughness=.7, Normal=bp.outputs[0]).outputs[0]))
    Y, X = np.mgrid[0:n, 0:n]/n; row = np.floor(Y*8); bx = (X*4+.5*(row % 2)) % 1; by = (Y*8) % 1; mort = np.clip(np.minimum(np.minimum(bx, 1-bx)*4, np.minimum(by, 1-by)*2)*10, 0, 1); nz = smooth_noise(n, 32); c = np.stack([.25+.40*mort+.1*nz, .22+.12*mort+.1*nz, .20+.05*mort+.08*nz], -1); ci = png('brick_color', c, 'sRGB'); hi = png('brick_height', np.repeat((mort*.8+.2*nz)[..., None], 3, 2), 'Non-Color')
    q = M('brick'); t1 = q.n('TexImage'); t1.image = ci; uv = q.n('TexCoord'); t2 = q.n('TexImage', {'Vector': uv.outputs['UV']}); t2.image = hi; b2 = q.n('Bump', {'Height': t2.outputs[0], 'Distance': .02, 'Strength': .9}); at = q.n('Attribute', attribute_name='dirt'); mx = q.n('Mix', data_type='RGBA'); q.nt.links.new(at.outputs['Fac'], mx.inputs[0]); q.nt.links.new(t1.outputs[0], mx.inputs[6]); mx.inputs[7].default_value = (.05, .07, .02, 1); mt = q.end(q.pbr(Base_Color=mx.outputs[2], Roughness=.65, Normal=b2.outputs[0]).outputs[0]); me = prim('cube', size=1.5)
    a = me.attributes.new('dirt', 'FLOAT', 'POINT'); a.data.foreach_set('value', np.array([.8 if v.co.z < 0 else 0. for v in me.vertices], 'f')); obj(s, 'box', me, (0, 0, .75), (0, 0, .3), mat=mt); q = M('noisy'); tc = q.n('TexCoord'); vo = q.n('TexVoronoi', {'Vector': tc.outputs['Object'], 'Scale': 6.}); ao = q.n('AmbientOcclusion', {'Distance': .5}, samples=8); m3 = q.n('Mix', data_type='RGBA', blend_type='MULTIPLY'); m3.inputs[0].default_value = 1; q.nt.links.new(vo.outputs['Color'], m3.inputs[6]); q.nt.links.new(ao.outputs['Color'], m3.inputs[7]); me = prim('uv_sphere', radius=.45, segments=32, ring_count=16); shade(me, True); obj(s, 'ball', me, (1.25, -.6, .45), mat=q.end(q.pbr(Base_Color=m3.outputs[2], Roughness=.4).outputs[0])); return [1]
def lamp(s, name, kind, loc, rot=(0, 0, 0), color=(1, 1, 1), energy=50., sc=(1, 1, 1), cam_vis=False, mis=True, **k):
    d = bpy.data.lights.new(name, kind); d.color = color; d.energy = energy; d.cycles.use_multiple_importance_sampling = mis
    for a, v in k.items(): setattr(d, a, v)
    o = bpy.data.objects.new(name, d); s.collection.objects.link(o); o.location, o.rotation_euler, o.scale = loc, rot, sc; o.visible_camera = cam_vis; return o
def stage(s, w=320, h=240, wall=True):
    """Floor, back wall, a diffuse, a plastic and a metal ball: lamp scenes without sky and without clamping."""
    s.cycles.sample_clamp_indirect = 0; s.world.node_tree.nodes['Background'].inputs['Color'].default_value = (0, 0, 0, 1)
    cam(s, (0, -7, 3.6), (0, 0, .7), 36); g = M('ground'); gm = g.end(g.pbr(Base_Color=(.4, .38, .35, 1), Roughness=.8).outputs[0]); obj(s, 'plane', prim('plane', size=14), mat=gm)
    if wall: q = M('wall'); obj(s, 'wall', prim('plane', size=14), (0, 3, 0), (math.pi/2, 0, 0), mat=q.end(q.n('BsdfDiffuse', {'Color': (.5, .5, .55, 1)}).outputs[0]))
    for i, (nm, k) in enumerate((('red', dict(Base_Color=(.6, .08, .05, 1), Roughness=1., Specular_IOR_Level=0.)), ('plastic', dict(Base_Color=(.05, .2, .5, 1), Roughness=.25)), ('metal', dict(Base_Color=(.9, .7, .4, 1), Roughness=.2, Metallic=1.)))):
        q = M(nm); me = prim('uv_sphere', radius=.6, segments=48, ring_count=24); shade(me, i != 0); obj(s, nm, me, (i*1.6-1.6, .3, .6), mat=q.end(q.pbr(**k).outputs[0]))
def lamps_point():
    s = reset(320, 240, sky=False); stage(s)
    lamp(s, 'delta', 'POINT', (-2.4, -.8, 2.2), color=(1, .5, .2), energy=80, shadow_soft_size=0)
    lamp(s, 'small', 'POINT', (0, -1.2, 2.4), color=(.9, .9, 1), energy=80, shadow_soft_size=.1, use_soft_falloff=False, cam_vis=True)
    lamp(s, 'sphere', 'POINT', (2.4, .2, 1.7), color=(.3, .6, 1), energy=80, shadow_soft_size=.5, use_soft_falloff=False, cam_vis=True)
    lamp(s, 'disk', 'POINT', (-1., 1.5, 1.8), color=(.4, 1, .4), energy=60, shadow_soft_size=.45, use_soft_falloff=True, cam_vis=True)
    lamp(s, 'nomis', 'POINT', (1.2, -1.7, .7), color=(1, .3, .6), energy=20, shadow_soft_size=.15, use_soft_falloff=True, mis=False)
    return [1]
def aim(at, loc):
    from mathutils import Vector
    return (Vector(at)-Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
def lamps_spot():
    s = reset(320, 240, sky=False); stage(s)
    for i, (blend, soft, r, col) in enumerate(((0., False, 0., (1, .4, .2)), (.15, False, .15, (.3, 1, .4)), (1., True, .25, (.4, .5, 1)))):
        p = (i*2.4-2.4, -1.5, 3.); lamp(s, f'spot{i}', 'SPOT', p, aim((i*1.8-1.8, .6, 0), p), color=col, energy=350, spot_size=math.radians(42), spot_blend=blend, shadow_soft_size=r, use_soft_falloff=soft)
    p = (0, -.5, 3.4); lamp(s, 'zoomed', 'SPOT', p, aim((0, 3, 1.6), p), energy=250, sc=(1.8, .7, 1.), spot_size=math.radians(35), spot_blend=.4, shadow_soft_size=.1, use_soft_falloff=False)
    p = (2.6, 1.2, 1.4); lamp(s, 'bulb', 'SPOT', p, aim((1.6, .3, .6), p), color=(1, .9, .5), energy=40, spot_size=math.radians(70), spot_blend=.5, shadow_soft_size=.4, use_soft_falloff=False, cam_vis=True)
    p = (-2.6, .8, 1.6); lamp(s, 'narrow', 'SPOT', p, aim((-1.6, .3, .6), p), color=(.5, 1, 1), energy=60, spot_size=math.radians(16), spot_blend=.3, shadow_soft_size=.45, use_soft_falloff=False, cam_vis=True)
    return [1]
def lamps_area():
    s = reset(320, 240, sky=False); stage(s); g = M('glossfloor'); s.objects['plane'].data.materials[0] = g.end(g.pbr(Base_Color=(.25, .25, .27, 1), Roughness=.18).outputs[0])
    for nm, shape, loc, at, col, e, sz, sy, spread, mis in (('square', 'SQUARE', (-3., -.6, 2.), (-1.6, .3, .6), (1, .5, .3), 60, .9, .9, 180, True), ('rect', 'RECTANGLE', (0, 2.2, 2.6), (0, .3, .4), (.9, .95, 1), 70, 2.4, .3, 180, True),
                                                      ('disk', 'DISK', (3., -.4, 1.8), (1.6, .3, .6), (.4, .6, 1), 50, 1., 1., 180, True), ('ellipse', 'ELLIPSE', (-1.2, -1.8, 2.6), (-.8, 0, 0), (.4, 1, .4), 40, 1.4, .5, 180, True),
                                                      ('narrow', 'RECTANGLE', (1.3, -1.2, 2.4), (.9, .2, 0), (1, .8, .3), 30, 1.1, .7, 40, True), ('narrowdisk', 'DISK', (-2.4, 1.6, 2.6), (-2.4, 1.2, 0), (1, .3, .8), 25, .9, .9, 40, True),
                                                      ('nomis', 'SQUARE', (2.6, 1.8, .9), (1.8, .8, 0), (.3, 1, 1), 10, .5, .5, 100, False)):
        o = lamp(s, nm, 'AREA', loc, aim(at, loc), color=col, energy=e, shape=shape, size=sz, spread=math.radians(spread), mis=mis, cam_vis=nm in ('rect', 'disk'))
        if shape in ('RECTANGLE', 'ELLIPSE'): o.data.size_y = sy
    p = (0, -.3, 3.4); o = lamp(s, 'raw', 'AREA', p, (0, 0, .4), energy=4, shape='RECTANGLE', size=.8, sc=(1.5, .6, 1), normalize=False); o.data.size_y = .6
    return [1]
def lamps_sun():
    s = reset(320, 240, sky=False); stage(s, wall=False); g = M('glossfloor'); s.objects['plane'].data.materials[0] = g.end(g.pbr(Base_Color=(.3, .28, .25, 1), Roughness=.15).outputs[0])
    s.world.node_tree.nodes['Background'].inputs['Color'].default_value = (.3, .4, .6, 1)
    lamp(s, 'sharp', 'SUN', (0, 0, 5), (math.radians(50), 0, math.radians(-40)), color=(1, .9, .75), energy=1.5, angle=0.)
    lamp(s, 'soft', 'SUN', (0, 0, 5), (math.radians(-62), 0, math.radians(15)), color=(1, .5, .3), energy=1.2, angle=math.radians(5))
    lamp(s, 'wide', 'SUN', (0, 0, 5), (math.radians(35), 0, math.radians(80)), color=(.4, .6, 1), energy=.6, angle=math.radians(30))
    return [1]
def lamps_negative():
    """Lamps below 0, as some use them to take light away: a point lamp and an area lamp next to ordinary ones."""
    s = reset(320, 240, sky=False); stage(s)
    lamp(s, 'key', 'AREA', (-2.5, -2., 3.), (.6, -.5, 0), (1, .9, .8), 300., size=1.5); lamp(s, 'fill', 'POINT', (2.5, -1.5, 2.), color=(.6, .7, 1), energy=150., shadow_soft_size=.3)
    lamp(s, 'dark', 'POINT', (.3, -.8, 1.2), color=(1, .6, .4), energy=-60., shadow_soft_size=.2); lamp(s, 'cool', 'AREA', (1.5, .5, 2.2), (.4, .5, 0), (.4, .6, 1), -80., size=.8); return [1]
def lamps_many():
    """60 lamps of all kinds in a closed room, with the rarer switches: semi transparent and cut shadows, no shadow, ray visibility, max bounces, emission nodes, temperature."""
    s = reset(320, 240, sky=False); s.cycles.sample_clamp_indirect = 0; cam(s, (0, -3.8, 2.6), (0, 0, .9), 22); R1 = np.random.default_rng(11)
    def diff(nm, col): q = M(nm); return q.end(q.n('BsdfDiffuse', {'Color': col}).outputs[0])
    g = M('floor'); obj(s, 'floor', prim('plane', size=8), mat=g.end(g.pbr(Base_Color=(.4, .38, .35, 1), Roughness=.3).outputs[0]))
    for nm, loc, rot, col in (('ceil', (0, 0, 4), (math.pi, 0, 0), (.7, .7, .7, 1)), ('back', (0, 4, 2), (math.pi/2, 0, 0), (.6, .6, .65, 1)), ('front', (0, -4, 2), (-math.pi/2, 0, 0), (.6, .6, .6, 1)), ('left', (-4, 0, 2), (0, math.pi/2, 0), (.6, .2, .15, 1)), ('right', (4, 0, 2), (0, -math.pi/2, 0), (.15, .45, .2, 1))): obj(s, nm, prim('plane', size=8), loc, rot, mat=diff(nm, col))
    for i, (nm, k) in enumerate((('plastic', dict(Base_Color=(.05, .2, .5, 1), Roughness=.25)), ('metal', dict(Base_Color=(.9, .7, .4, 1), Roughness=.15, Metallic=1.)), ('white', dict(Base_Color=(.7, .7, .7, 1), Roughness=.6)))):
        q = M(nm); me = prim('uv_sphere', radius=.55, segments=48, ring_count=24); shade(me, True); obj(s, nm, me, (i*1.6-1.6, .6, .55), mat=q.end(q.pbr(**k).outputs[0]))
    q = M('veil'); tr = q.n('BsdfTransparent', {'Color': (.8, .5, .9, 1)}); df = q.n('BsdfDiffuse', {'Color': (.3, .3, .3, 1)}); obj(s, 'veil', prim('plane', size=1.6), (-1.9, -.4, 1.7), (.3, .5, 0), mat=q.end(q.n('MixShader', {0: .25, 1: tr.outputs[0], 2: df.outputs[0]}).outputs[0]))
    q = M('holes'); uv = q.n('TexCoord'); ch = q.n('TexChecker', {'Vector': uv.outputs['UV'], 'Scale': 6.}); obj(s, 'holes', prim('plane', size=1.6), (1.9, -.3, 1.7), (.2, -.5, 0), mat=q.end(q.n('MixShader', {0: ch.outputs['Fac'], 1: q.n('BsdfTransparent').outputs[0], 2: q.n('BsdfDiffuse', {'Color': (.5, .5, .2, 1)}).outputs[0]}).outputs[0]))
    for i in range(60):
        kind = ('POINT', 'SPOT', 'AREA', 'POINT', 'AREA', 'SPOT')[i % 6]; p = (R1.uniform(-3.4, 3.4), R1.uniform(-3.2, 3.4), R1.uniform(1.9, 3.6)); col = tuple(R1.uniform(.2, 1, 3)); e = R1.uniform(3, 14); k = {}
        at = (p[0]+R1.uniform(-1, 1), p[1]+R1.uniform(-1, 1), 0)
        if kind != 'AREA': k = dict(shadow_soft_size=float(R1.choice([0., .05, .15])), use_soft_falloff=bool(i % 4 < 2))
        if kind == 'SPOT': k.update(spot_size=R1.uniform(.7, 2.4), spot_blend=R1.uniform(0, 1))
        if kind == 'AREA': k = dict(shape=('SQUARE', 'RECTANGLE', 'DISK', 'ELLIPSE')[(i//6) % 4], size=R1.uniform(.15, .6), spread=R1.uniform(1.0, math.pi))
        o = lamp(s, f'l{i:02d}', kind, p, aim(at, p), col, e, cam_vis=i % 3 == 0, mis=i % 7 != 3, **k); d = o.data
        if i % 11 == 1: d.use_shadow = False
        if i % 9 == 2: o.visible_diffuse = False; d.energy *= 3
        if i % 9 == 5: o.visible_glossy = False; d.energy *= 3
        if i % 13 == 4: d.cycles.max_bounces = 0; d.energy *= 3
        if i % 10 == 6: d.use_temperature = True; d.temperature = 2700.; d.exposure = .7
        if i % 8 == 7:
            nt = d.node_tree; em = next(n for n in nt.nodes if n.type == 'EMISSION'); em.inputs['Strength'].default_value = 2.5
            if i % 16 == 15: bb = nt.nodes.new('ShaderNodeBlackbody'); bb.inputs[0].default_value = 8000; nt.links.new(bb.outputs[0], em.inputs['Color'])
            else: em.inputs['Color'].default_value = (.2, 1, .8, 1)
    return [1]
def behind():
    """Flat faces whose bump from displacement tilts the normal far enough to see light from behind the face, and an emitter that is itself hidden."""
    s = reset(192, 192); cam(s, (0, -40, 0), (0, 0, 0), 100)
    for j in range(9):
        a, b = ((-1.7, 0), (-.6, 0), (0, -.6), (0, 0), (.6, 0), (1.7, 0), (0, .6), (0, 1.7), (-1, 1))[j]; q = M(f'd{j}'); co = q.n('TexCoord').outputs['Object']
        h = q.n('VectorMath', {0: co, 1: (-a, -b, 0)}, operation='DOT_PRODUCT').outputs['Value']; q.nt.links.new(q.n('Displacement', {'Height': h, 'Midlevel': 0., 'Scale': 1.}).outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'BUMP'
        obj(s, f't{j}', prim('plane', size=4.4), ((j % 3-1)*4.4, 0, (j//3-1)*4.4), (math.pi/2, 0, 0), mat=q.end(q.n('BsdfDiffuse', {'Color': (.8, .8, .8, 1)}).outputs[0]))
    q = M('bit'); m = q.end(q.n('BsdfDiffuse', {'Color': (.5, .1, .05, 1)}).outputs[0]); e = obj(s, 'emitter', prim('plane', size=9), (0, -3, 0), (math.pi/2, 0, 0), mat=m); e.instance_type = 'VERTS'; e.show_instancer_for_render = False
    o = obj(s, 'bit', prim('cube', size=.8), mat=m); o.parent = e
    return [1]
GLASS = dict(caustics_reflective=True, caustics_refractive=True, blur_glossy=0., sample_clamp_indirect=0., max_bounces=12, glossy_bounces=8, transmission_bounces=12)
def cyc(s, **k): [setattr(s.cycles, a, v) for a, v in k.items()]
def ball(s, name, loc, mat, r=.6, seg=64): me = prim('uv_sphere', radius=r, segments=seg, ring_count=seg//2); shade(me, True); return obj(s, name, me, loc, mat=mat)
def floor(s, name='floor'):
    g = M(name); ch = g.n('TexChecker', {'Vector': g.n('NewGeometry').outputs['Position'], 'Color1': (.6, .55, .5, 1), 'Color2': (.12, .15, .2, 1), 'Scale': 1.3}); obj(s, name, prim('plane', size=30), mat=g.end(g.pbr(Base_Color=ch.outputs[0], Roughness=.7).outputs[0]))
def glass():
    """Glass and refraction nodes and the Principled transmission under sky and sun, caustics off as in most scenes."""
    s = reset(320, 200); cyc(s, max_bounces=10, glossy_bounces=6, transmission_bounces=10); cam(s, (0, -8, 3), (0, .3, .6), 40); floor(s)
    col = (.9, .75, .6, 1); q = [M(f'g{i}') for i in range(8)]
    m = [q[0].n('BsdfGlass', {'Color': (1, 1, 1, 1), 'Roughness': 0.}), q[1].n('BsdfGlass', {'Color': col, 'Roughness': .35}), q[2].n('BsdfGlass', {'Color': col, 'Roughness': .5, 'IOR': 1.33}, distribution='BECKMANN'), q[3].n('BsdfRefraction', {'Color': col, 'Roughness': .2}),
         q[4].pbr(Base_Color=col, Transmission_Weight=1., Roughness=.1), q[5].pbr(Base_Color=(.3, .6, .9, 1), Transmission_Weight=.7, Roughness=.3, Coat_Weight=.4), q[6].n('BsdfGlass', {'Color': col, 'Roughness': .8, 'IOR': 1.8}), None]
    n = q[7].n('TexNoise', {'Scale': 6.}); m[7] = q[7].n('BsdfGlass', {'Color': (1, 1, 1, 1), 'Roughness': .05, 'Normal': q[7].n('Bump', {'Height': n.outputs[0], 'Distance': .05}).outputs[0]})
    for i in range(8): ball(s, f'b{i}', ((i % 4-1.5)*1.6, (i//4)*2-.4, .6), q[i].end(m[i].outputs[0]))
    return [1]
def glass_even():
    """Rough glass with caustics in even light, which Cycles does not sample: tells apart what refraction can really reach."""
    s = reset(320, 200, sky=False); cyc(s, **GLASS); cam(s, (0, -8, 3), (0, .3, .6), 40); floor(s)
    for i, (r, ior, d) in enumerate(((.5, 1.45, 'MULTI_GGX'), (1., 1.45, 'MULTI_GGX'), (.7, 1.8, 'GGX'), (.6, .8, 'MULTI_GGX'), (.6, 1.2, 'BECKMANN'), (.4, 1.45, None), (.6, 1.33, 0), (0., 1.5, 'GGX'))):
        q = M(f'e{i}'); c = (.95, .9, .8, 1); b = q.pbr(Base_Color=c, Transmission_Weight=1., Roughness=r, IOR=ior) if d == 0 else q.n('BsdfRefraction', {'Color': c, 'Roughness': r, 'IOR': ior}) if d is None else q.n('BsdfGlass', {'Color': c, 'Roughness': r, 'IOR': ior}, distribution=d)
        if i % 2: obj(s, f'b{i}', prim('cube', size=1.), ((i % 4-1.5)*1.6, (i//4)*2-.4, .7), (.3, .2, .5+i), mat=q.end(b.outputs[0]))
        else: ball(s, f'b{i}', ((i % 4-1.5)*1.6, (i//4)*2-.4, .6), q.end(b.outputs[0]))
    return [1]
def water():
    """A pool with waves (geometry and bump), things below and above the surface."""
    s = reset(320, 200, elev=.9); cyc(s, max_bounces=8, glossy_bounces=5, transmission_bounces=8); cam(s, (0, -6, 3.2), (0, .2, -.3), 38); floor(s, 'ground'); s.objects['ground'].location.z = -1.2
    q = M('water'); n = q.n('TexNoise', {'Vector': q.n('NewGeometry').outputs['Position'], 'Scale': 5., 'Detail': 3.}); b = q.pbr(Base_Color=(.75, .92, .95, 1), Roughness=.02, IOR=1.333, Transmission_Weight=1., Normal=q.n('Bump', {'Height': n.outputs[0], 'Distance': .04}).outputs[0]); me = prim('grid', x_subdivisions=90, y_subdivisions=90, size=12)
    for v in me.vertices: v.co.z = .05*math.sin(v.co.x*3+.7*v.co.y)+.04*math.sin(v.co.y*4.1-v.co.x)
    shade(me, True); obj(s, 'surface', me, mat=q.end(b.outputs[0])); r = M('stone'); r = r.end(r.pbr(Base_Color=(.5, .3, .2, 1), Roughness=.9).outputs[0])
    for i in range(5): ball(s, f's{i}', (i*1.1-2.2, .6*math.sin(i*2.), -.8+.3*i), r, .35, 24)
    return [1]
def thin():
    """Thin walled panes in front of lamps and sky: clear ones let shadow rays through, frosted ones do not."""
    s = reset(320, 200, elev=.5); cyc(s, max_bounces=10, glossy_bounces=6, transmission_bounces=10, sample_clamp_indirect=0.); cam(s, (0, -8, 2.6), (0, 0, .9), 38); floor(s); r = M('red'); r = r.end(r.pbr(Base_Color=(.6, .1, .05, 1), Roughness=.6).outputs[0])
    for i, k in enumerate((dict(Roughness=0., Base_Color=(1, 1, 1, 1)), dict(Roughness=0., Base_Color=(.3, .8, .4, 1), IOR=1.8), dict(Roughness=.5, Base_Color=(.9, .8, .6, 1)), dict(Roughness=.2, Base_Color=(.5, .7, .9, 1), Transmission_Weight=.6))):
        q = M(f'pane{i}'); p = dict(Transmission_Weight=1., Thin_Wall=True); p.update(k); obj(s, f'p{i}', prim('plane', size=1.5), (i*1.8-2.7, 0, .8), (math.pi/2, 0, .25-.15*i), mat=q.end(q.pbr(**p).outputs[0])); ball(s, f's{i}', (i*1.8-2.7, 1.3, .4), r, .4, 32)
    lamp(s, 'back', 'POINT', (0, 4, 2.5), energy=250., shadow_soft_size=.3); return [1]
def ray_visibility():
    """Objects hidden from some kinds of rays, between a mirror, a glass ball and a floor."""
    s = reset(320, 240); cyc(s, transmission_bounces=7, glossy_bounces=5); stage(s, 320, 240); s.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0; q = M('mirror'); w = s.objects['wall']; w.data.materials.clear(); w.data.materials.append(q.end(q.n('BsdfAnisotropic', {'Color': (.8, .8, .8, 1), 'Roughness': .1}).outputs[0]))
    lamp(s, 'key', 'AREA', (-2.5, -3, 4.5), (.6, -.45, 0), energy=300., size=1.5, cam_vis=True); q = M('g'); gl = q.end(q.n('BsdfGlass', {'Color': (1, 1, 1, 1), 'Roughness': .1}).outputs[0]); ball(s, 'glass', (-.8, -1.6, .5), gl, .5)
    for i, v in enumerate(('camera', 'diffuse', 'glossy', 'transmission', 'shadow')):
        q = M(v); o = obj(s, v, prim('cube', size=.55), (i*1.2-2.4, -.7, .3), (0, 0, .3*i), mat=q.end(q.n('Emission', {'Color': (.9, .8-.15*i, .2+.15*i, 1), 'Strength': .8}).outputs[0] if v == 'diffuse' else q.pbr(Base_Color=(.8, .75-.15*i, .1+.15*i, 1), Roughness=.6).outputs[0])); setattr(o, 'visible_'+v, False)
    return [1]
def bigfloor():
    """Two triangles of 800 m and, further right, of 8 km, slightly tilted and off the origin: rays that start on them must not hit them again."""
    s = reset(320, 160); g = M('floor'); f = g.end(g.pbr(Base_Color=(.18, .17, .16, 1), Roughness=.6).outputs[0]); cam(s, (0, -9, 2.2), (0, 0, .7), 24)
    obj(s, 'floor', prim('plane', size=800), mat=f); obj(s, 'slope', prim('plane', size=8000), loc=(3000, 2500, 40), rot=(.013, -.012, .3), mat=f)
    q = M('ball'); me = prim('uv_sphere', radius=1, segments=48, ring_count=24); shade(me, True); obj(s, 'ball', me, (0, 0, 1), mat=q.end(q.pbr(Base_Color=(.5, .3, .2, 1), Roughness=.4).outputs[0]))
    return [1]
def coat_sheen():
    """Coat, sheen, anisotropy, the Metallic node and Beckmann: balls on a floor with a textured coat."""
    s = reset(320, 240); cam(s, (0, -7.4, 4.6), (0, .1, .35), 42)
    def noise(q, scale, lo=0., hi=1.):
        t = q.n('TexNoise', {'Vector': q.n('NewGeometry').outputs['Position'], 'Scale': scale, 'Detail': 2.}); r = q.n('MapRange', {'Value': t.outputs['Fac'], 'From Min': .4, 'From Max': .6, 'To Min': lo, 'To Max': hi}); return r.outputs[0]
    def bump(q, scale, d): return q.n('Bump', {'Height': noise(q, scale), 'Distance': d}).outputs[0]
    g = M('ground'); obj(s, 'plane', prim('plane', size=30), mat=g.end(g.pbr(Base_Color=(.3, .28, .26, 1), Roughness=.7, Coat_Weight=noise(g, 1.3), Coat_Roughness=noise(g, 2.1, .02, .4)).outputs[0]))
    node = lambda t, ins, **k: lambda q: q.n(t, {a: (v(q) if callable(v) else v) for a, v in ins.items()}, **k)
    pbr = lambda **k: node('BsdfPrincipled', {a.replace('_', ' '): v for a, v in k.items()})
    E = dict(Emission_Color=(.2, .5, .9, 1), Emission_Strength=.5)
    around_z = lambda q: q.n('VectorMath', {0: q.n('NewGeometry').outputs['Normal'], 1: (.3, 0, 1)}, operation='CROSS_PRODUCT').outputs[0]
    balls = (
        pbr(Base_Color=(.5, .03, .02, 1), Roughness=.5, Metallic=.5, Coat_Weight=1., Coat_Roughness=.05),
        pbr(Base_Color=(.8, .6, .3, 1), Roughness=.4, Metallic=1., Coat_Weight=1., Coat_Roughness=.2, Coat_IOR=2., Coat_Tint=(.4, .8, .6, 1)),
        pbr(Base_Color=(.05, .2, .5, 1), Roughness=.4, Coat_Weight=lambda q: noise(q, 3.), Coat_Roughness=.15, Coat_Normal=lambda q: bump(q, 7., .08)),
        pbr(Base_Color=(.25, .04, .3, 1), Roughness=.8, Sheen_Weight=lambda q: noise(q, 3.), Sheen_Roughness=.3, Sheen_Tint=(.9, .7, 1, 1)),
        node('BsdfSheen', {'Color': (.7, .5, .3, 1), 'Roughness': lambda q: noise(q, 4., .2, .8)}, distribution='MICROFIBER'),
        pbr(Base_Color=(.3, .3, .3, 1), Roughness=.5, Sheen_Weight=1., Sheen_Roughness=.4, Coat_Weight=.7, Coat_Tint=(.9, .5, .4, 1), Coat_Normal=lambda q: bump(q, 5., .08), **E),
        pbr(Base_Color=(.9, .7, .4, 1), Roughness=.35, Metallic=1., Anisotropic=.9, Anisotropic_Rotation=lambda q: noise(q, 2., 0., .5)),
        node('BsdfAnisotropic', {'Color': (.7, .75, .8, 1), 'Roughness': .35, 'Anisotropy': -.7, 'Tangent': around_z}, distribution='MULTI_GGX'),
        node('BsdfMetallic', {'Base Color': (.9, .5, .3, 1), 'Edge Tint': (.9, .8, .6, 1), 'Roughness': .35, 'Anisotropy': .8, 'Rotation': .25}, fresnel_type='F82', distribution='MULTI_GGX'),
        node('BsdfMetallic', {'IOR': (.3, .9, 1.4), 'Extinction': (3., 2.4, 1.9), 'Roughness': .4}, fresnel_type='PHYSICAL_CONDUCTOR', distribution='BECKMANN'),
        node('BsdfAnisotropic', {'Color': (.3, .7, .4, 1), 'Roughness': .3}, distribution='BECKMANN'))
    me = prim('uv_sphere', radius=.55, segments=48, ring_count=24); shade(me, True)
    for i, f in enumerate(balls):
        row = i//4; q = M(f'ball{i:02d}'); b = me.copy(); obj(s, f'ball{i:02d}', b, ((i % 4-1.5)*1.3+(.0 if row < 2 else .65), (1-row)*1.35, .55), mat=q.end(f(q).outputs[0]))
    return [1]
def nodes_bump():
    """Brick wall and floor with bump from the displacement output; curves, wireframe, radial tangent, tiling, 4D Voronoi and particle instances."""
    s = reset(320, 240); cam(s, (0, -7, 2.6), (0, 0, 1.1), 36)
    def curve(x, i, pts):
        cv = x.mapping.curves[i]
        while len(cv.points) < len(pts): cv.points.new(0, 0)
        for q, v in zip(cv.points, pts): q.location = v
        x.mapping.update()
    q = M('bricks'); co = q.n('TexCoord').outputs['Object']; mp = q.n('Mapping', {'Vector': co, 'Scale': (9, 9, 9)}).outputs[0]
    br = q.n('TexBrick', {'Vector': mp, 'Color1': (.45, .12, .06, 1), 'Color2': (.3, .08, .05, 1), 'Mortar': (.5, .48, .42, 1), 'Scale': 1.3, 'Mortar Size': .03, 'Mortar Smooth': .2})
    cu = q.n('RGBCurve', {'Color': br.outputs['Color']}); curve(cu, 3, [(0, 0), (.4, .52), (1, 1)]); cu.mapping.update()
    q.end(q.n('BsdfDiffuse', {'Color': cu.outputs[0]}).outputs[0])
    fc = q.n('FloatCurve', {'Value': br.outputs['Fac']}); curve(fc, 0, [(0, 1), (.5, .8), (1, 0)])
    q.nt.links.new(q.n('Displacement', {'Height': fc.outputs[0], 'Midlevel': 0., 'Scale': .06}).outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'BUMP'
    obj(s, 'wall', prim('plane', size=10), (0, 2, 0), (math.pi/2, 0, 0), mat=q.m)
    q = M('floor'); co = q.n('TexCoord').outputs['Object']; t = q.n('RadialTiling', {'Vector': q.n('VectorMath', {0: co, 'Scale': 1.5}, operation='SCALE').outputs[0], 'Sides': 6., 'Roundness': .3})
    wl = q.n('Wavelength', {'Wavelength': q.n('MapRange', {'Value': t.outputs['Segment ID'], 'From Max': 6., 'To Min': 450., 'To Max': 650.}).outputs[0]})
    mx = q.n('VectorMath', {0: wl.outputs[0], 'Scale': .25}, operation='SCALE')
    q.end(q.n('BsdfDiffuse', {'Color': mx.outputs[0]}).outputs[0]); obj(s, 'floor', prim('plane', size=10), mat=q.m)
    def ball(name, x, build, smooth=True, seg=48):
        q = M(name); me = prim('uv_sphere', radius=.65, segments=seg, ring_count=seg//2); shade(me, smooth); c = build(q); q.end(q.pbr(Base_Color=c, Roughness=.55).outputs[0]); return obj(s, name, me, (x, 0, .75), mat=q.m)
    def wire(q):
        w = q.n('Wireframe', {'Size': .02}); return q.n('Mix', {0: w.outputs[0], 6: (.1, .25, .5, 1), 7: (.9, .85, .3, 1)}, data_type='RGBA').outputs[2]
    def radial(q): return q.n('VectorMath', {0: q.n('Tangent', direction_type='RADIAL', axis='Z').outputs[0], 1: (.45, .45, .45), 2: (.5, .5, .5)}, operation='MULTIPLY_ADD').outputs[0]
    def cells(q):
        v = q.n('TexVoronoi', {'Vector': q.n('TexCoord').outputs['Object'], 'W': .7, 'Scale': 3.}, voronoi_dimensions='4D'); return v.outputs['Color']
    ball('wire', -1.7, wire, False, 20); ball('radial', 0, radial); ball('cells', 1.7, cells)
    q = M('particle'); info = q.n('ParticleInfo'); h = q.n('CombineColor', {'Red': info.outputs['Random'], 'Green': .7, 'Blue': .8}, mode='HSV')
    q.end(q.n('BsdfDiffuse', {'Color': h.outputs[0]}).outputs[0]); bit = obj(s, 'bit', prim('cube', size=1), (0, 0, -30), mat=q.m)
    em = obj(s, 'emitter', prim('grid', x_subdivisions=8, y_subdivisions=2, size=1), (0, -1.6, .12), sc=(4.6, .5, 1))
    em.modifiers.new('p', 'PARTICLE_SYSTEM'); ps = em.particle_systems[0].settings; ps.count = 16; ps.frame_start = ps.frame_end = 1; ps.lifetime = 100; ps.emit_from = 'VERT'; ps.use_emit_random = False
    ps.physics_type = 'NO'; ps.render_type = 'OBJECT'; ps.instance_object = bit; ps.particle_size = .16; em.show_instancer_for_render = em.show_instancer_for_viewport = False
    return [2]
def displace():
    """Displacement that moves the vertices, alone and with bump: smooth, flat and sharp-edged meshes, two materials on one mesh, normal maps, vector displacement, world space, an animated height."""
    s = reset(384, 288); cam(s, (0, -8.4, 4.6), (0, -.1, .55), 40)
    n = 128; y, x = np.mgrid[0:n, 0:n]/n; h = .5+.25*np.sin(6.2832*(3*x+y))+.25*smooth_noise(n, 16); dx, dy = np.roll(h, -1, 1)-np.roll(h, 1, 1), np.roll(h, -1, 0)-np.roll(h, 1, 0); v = np.dstack([-dx*8, -dy*8, np.ones_like(h)]); v /= np.linalg.norm(v, axis=2)[..., None]
    hi = png('disp_height', np.repeat(h[::8, ::8, None], 3, 2), 'Non-Color'); ni = png('disp_normal', v*.5+.5, 'Non-Color')
    def height(q, height, scale, method='DISPLACEMENT', **k): q.nt.links.new(q.n('Displacement', {'Height': height, 'Scale': scale}, **k).outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = method
    def noise(q, scale, detail=1., out='Object'): return q.n('TexNoise', {'Vector': q.n('TexCoord').outputs[out], 'Scale': scale, 'Detail': detail}).outputs[0]
    def pbr(q, c, **k): return q.pbr(Base_Color=(*c, 1), Roughness=.5, **k)
    def ball(name, i, c, seg=40, smooth=True, z=0): q = M(name); me = prim('uv_sphere', radius=.55, segments=seg, ring_count=seg//2); shade(me, smooth); q.end(pbr(q, c).outputs[0]); return q, obj(s, name, me, (i, z, .75), (.3, .2, .4*i), mat=q.m)
    q = M('ground'); tx = q.n('TexImage', {'Vector': q.n('Mapping', {'Vector': q.n('TexCoord').outputs['UV'], 'Scale': (5, 5, 5)}).outputs[0]}, interpolation='Cubic'); tx.image = hi; q.end(pbr(q, (.3, .28, .25)).outputs[0]); height(q, tx.outputs[0], .5)
    g = prim('grid', size=16, x_subdivisions=150, y_subdivisions=150); shade(g, True); obj(s, 'ground', g, (0, 0, -.1), mat=q.m)
    q, o = ball('true', -2.6, (.5, .12, .08)); height(q, noise(q, 3.), .5)
    q, o = ball('flat', -1.3, (.1, .35, .15), 20, False); height(q, noise(q, 2.5), .6)
    q, o = ball('both', 0, (.12, .2, .5), 24); height(q, noise(q, 4., 5.), .4, 'BOTH')
    q, o = ball('both_flat', 1.3, (.5, .4, .1), 16, False); height(q, noise(q, 4., 4.), .4, 'BOTH'); o.scale = (1, .7, 1.3)
    q, o = ball('world', 2.6, (.4, .1, .4)); w = q.n('NewGeometry').outputs['Position']; height(q, q.n('TexWave', {'Vector': w, 'Scale': 1.2}, bands_direction='Z').outputs[1], .25, space='WORLD'); o.scale = (.8, 1.2, 1)
    def cube(name, i, c, method, base):
        q = M(name); me = prim('cube', size=.9); bpy.context.view_layer.update(); o = obj(s, name, me, (i, -1.9, .75), (.2, .3, .5+i), mat=q.m); m = o.modifiers.new('sub', 'SUBSURF'); m.subdivision_type = 'SIMPLE'; m.levels = m.render_levels = 4
        shade(me, True); me.attributes.new('sharp_edge', 'BOOLEAN', 'EDGE').data.foreach_set('value', np.ones(len(me.edges), bool)); t = q.n('TexImage'); t.image = ni; nm = q.n('NormalMap', {'Color': t.outputs[0], 'Strength': .8}, base=base); q.end(pbr(q, c, Normal=nm.outputs[0]).outputs[0]); height(q, noise(q, 3.), .35, method); return o
    cube('sharp', -1.95, (.45, .3, .2), 'DISPLACEMENT', 'DISPLACED'); cube('original', -.65, (.2, .4, .45), 'DISPLACEMENT', 'ORIGINAL'); cube('sharp_both', .65, (.4, .4, .4), 'BOTH', 'DISPLACED')
    q, o = ball('half', 1.95, (.6, .5, .4), 32, True, -1.9); height(q, noise(q, 3.), .5); r = M('other'); o.data.materials.append(r.end(pbr(r, (.05, .3, .3)).outputs[0])); o.data.polygons.foreach_set('material_index', [int(p.center.z > .1) for p in o.data.polygons])
    q, o = ball('vector', -1.95, (.5, .5, .1), 40, True, 1.7); vn = q.n('TexNoise', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 2.5}); q.nt.links.new(q.n('VectorDisplacement', {'Vector': vn.outputs[1], 'Midlevel': .5, 'Scale': .8}, space='TANGENT').outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'DISPLACEMENT'
    q, o = ball('animated', 1.95, (.15, .15, .5), 40, True, 1.7); va = q.n('Value'); height(q, noise(q, 3.), va.outputs[0], 'BOTH')
    for f, x in ((1, .2), (2, .7)): va.outputs[0].default_value = x; va.outputs[0].keyframe_insert('default_value', frame=f)
    return [1, 2]
def motion():
    """Motion blur of objects: moving, turning, growing, bending, instanced, cut out, see-through, on a moving parent, without blur; a moving camera and a lamp."""
    from mathutils import Matrix
    s = reset(384, 288); c = cam(s, (0, -9, 4.4), (0, 0, .7), 40); s.render.use_motion_blur = True; s.render.motion_blur_shutter = .8; floor(s)
    def key(o, path, a, b):
        for f, v in ((1, a), (3, b)): setattr(o, path, v); o.keyframe_insert(path, frame=f)
        ad = o.id_data.animation_data; cv = [q for l in ad.action.layers for st in l.strips for bag in st.channelbags for q in bag.fcurves]
        for q in cv:
            for p in q.keyframe_points: p.interpolation = 'LINEAR'
    def mat(name, c, **k): q = M(name); return q.end(q.pbr(Base_Color=(*c, 1), Roughness=.4, **k).outputs[0])
    n = 64; y, x = np.mgrid[0:n, 0:n]; chk = png('motion_checker', np.repeat(((x//8+y//8) % 2*.7+.15)[..., None], 3, 2).astype('f'), 'sRGB')
    q = M('checker'); t = q.n('TexImage'); t.image = chk; checker = q.end(q.pbr(Base_Color=t.outputs[0], Roughness=.5).outputs[0])
    o = ball(s, 'move', (-2.6, 1, .7), mat('red', (.6, .1, .05))); key(o, 'location', (-3.2, 1, .7), (-1.6, 1.2, .9))
    o = obj(s, 'turn', prim('cube', size=1), (-.7, 1, .8), mat=checker); key(o, 'rotation_euler', (0, 0, 0), (.6, .3, 2.4)); o.cycles.motion_steps = 3
    o = ball(s, 'grow', (1, 1.2, .7), mat('blue', (.08, .2, .6))); key(o, 'scale', (.4, 1, 1), (1.3, .7, 1.1))
    q = M('bend'); me = prim('grid', size=1.4, x_subdivisions=24, y_subdivisions=24); shade(me, True); o = obj(s, 'bend', me, (2.7, 1, .9), (1.2, 0, -.4), mat=q.end(q.pbr(Base_Color=(.2, .5, .15, 1), Roughness=.35).outputs[0])); o.shape_key_add(name='a'); k = o.shape_key_add(name='b')
    for v, w in zip(k.data, me.vertices): v.co = (w.co.x*.8, w.co.y, .5*math.sin(w.co.x*4)+.2*w.co.y)
    key(k, 'value', 0., 1.); o.cycles.motion_steps = 2
    Y, X = np.mgrid[0:n, 0:n]/(n-1.); al = (np.hypot(X-.5, Y-.5) < .45)*(np.hypot(X-.5, Y-.5) > .22); ring = png('motion_ring', np.dstack([np.full((n, n), .8), np.full((n, n), .5), np.full((n, n), .1), al]), 'sRGB')
    q = M('ring'); t = q.n('TexImage', interpolation='Closest'); t.image = ring; cut = q.end(q.pbr(Base_Color=t.outputs[0], Alpha=t.outputs[1], Roughness=.6).outputs[0])
    o = obj(s, 'cut', prim('plane', size=1.2), (-2.5, -1, .8), (1.3, 0, 0), mat=cut); key(o, 'rotation_euler', (1.3, 0, 0), (1.3, 1.2, .5))
    q = M('veil'); w = q.n('MixShader', {0: .5, 1: q.n('BsdfTransparent', {'Color': (.9, .6, .6, 1)}).outputs[0], 2: q.n('BsdfDiffuse', {'Color': (.3, .3, .8, 1)}).outputs[0]}); o = obj(s, 'veil', prim('plane', size=1.1), (-1., -1, .8), (1.2, 0, .3), mat=q.end(w.outputs[0])); key(o, 'location', (-1.2, -1, .8), (-.6, -1, 1.))
    co = bpy.data.collections.new('Set'); obj(s, 'bit', prim('cube', size=.35), (0, 0, 0), (.4, .5, 0), mat=mat('gold', (.8, .5, .15), Metallic=1.), col=co); obj(s, 'bit2', prim('cube', size=.3), (.5, 0, .2), mat=mat('white', (.7, .7, .7)), col=co)
    e = bpy.data.objects.new('group', None); e.instance_type = 'COLLECTION'; e.instance_collection = co; e.location = (.5, -1.2, .5); s.collection.objects.link(e); key(e, 'rotation_euler', (0, 0, 0), (0, 0, 1.5))
    p = bpy.data.objects.new('parent', None); s.collection.objects.link(p); key(p, 'location', (1.6, -1.1, .5), (2., -1.1, .9)); o = ball(s, 'child', (0, 0, 0), mat('green', (.1, .5, .3)), .3); o.parent = p
    o = ball(s, 'sharp', (2.9, -1.1, .4), mat('grey', (.4, .4, .4)), .4); key(o, 'location', (2.6, -1.3, .4), (3.2, -.9, .4)); o.cycles.use_motion_blur = False
    lamp(s, 'lamp', 'AREA', (-3, -4, 5), (.7, 0, -.6), (1, .8, .6), 250., size=1.); key(c, 'location', (0, -9, 4.4), (.3, -9, 4.5)); return [1, 2]
def particles():
    """Particle systems that show fewer particles in the viewport than in a render; children; a hidden emitter."""
    s = reset(); cam(s, (0, -6, 3.2), (0, 0, .4), 40); floor(s)
    def mat(name, c): q = M(name); i = q.n('ParticleInfo'); r = q.n('ValToRGB'); r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = (*c, 1), (.8, .8, .8, 1); q.nt.links.new(i.outputs['Random'], r.inputs[0]); return q.end(q.pbr(Base_Color=r.outputs[0], Roughness=.5).outputs[0])
    co = bpy.data.collections.new('Library'); s.collection.children.link(co); a = obj(s, 'leaf', prim('cone', radius1=.12, depth=.3, vertices=8), (0, 30, 0), mat=mat('leaf', (.1, .5, .1)), col=co); b = obj(s, 'nut', prim('ico_sphere', radius=.1, subdivisions=2), (2, 30, 0), mat=mat('nut', (.6, .2, .05)), col=co)
    for i, (x, src, child, show) in enumerate(((-1.6, a, 'NONE', True), (0, b, 'SIMPLE', False), (1.6, a, 'INTERPOLATED', True))):
        o = obj(s, f'emitter{i}', prim('uv_sphere', radius=.6, segments=24, ring_count=12), (x, 0, .7), mat=mat(f'skin{i}', (.3, .3, .6))); m = o.modifiers.new('leaves', 'PARTICLE_SYSTEM'); p = m.particle_system.settings
        p.type = 'HAIR'; p.use_advanced_hair = True; p.count = 60 if child == 'NONE' else 12; p.render_type = 'OBJECT'; p.instance_object = src; p.particle_size = .8; p.size_random = .5; p.display_percentage = 20; p.child_type = child; p.child_percent = 1; p.rendered_child_count = 5; o.show_instancer_for_render = show; o.show_instancer_for_viewport = not show
        if i == 2: p.display_method = 'NONE'
    return [1]
def lamps_sky():
    """Lamps of all kinds under a sky, on coarse smooth shaded balls: where light reaches the back of a face, Cycles' result depends on how often it picks the sky and not a lamp."""
    s = reset(320, 240, sky=False); stage(s, wall=False); s.cycles.max_bounces = 3; [bpy.data.objects.remove(s.objects[i]) for i in ('red', 'plastic', 'metal')]
    nt = s.world.node_tree; g = nt.nodes.new('ShaderNodeTexGradient'); t = nt.nodes.new('ShaderNodeTexCoord'); m = nt.nodes.new('ShaderNodeMapping'); m.inputs['Rotation'].default_value = (.5, 1.1, .3); r = nt.nodes.new('ShaderNodeValToRGB'); r.color_ramp.elements[0].color = (.1, .12, .2, 1); r.color_ramp.elements[1].color = (.7, .9, 1.4, 1)
    for x, y in ((t.outputs['Generated'], m.inputs[0]), (m.outputs[0], g.inputs[0]), (g.outputs[0], r.inputs[0]), (r.outputs[0], nt.nodes['Background'].inputs[0])): nt.links.new(x, y)
    nt.nodes['Background'].inputs['Strength'].default_value = 1.
    q = M('leafy'); b = q.pbr(Base_Color=(.2, .5, .1, 1), Roughness=.45); leafy = q.end(q.n('MixShader', {0: .6, 1: b.outputs[0], 2: q.n('BsdfTranslucent', {'Color': (.3, .6, .1, 1)}).outputs[0]}).outputs[0]); q = M('clay'); clay = q.end(q.pbr(Base_Color=(.6, .3, .2, 1), Roughness=.7).outputs[0]); q = M('ice'); ice = q.end(q.n('BsdfGlass', {'Color': (.9, .95, 1, 1), 'Roughness': .5, 'IOR': 1.3}).outputs[0])
    for j in range(2):
        for i, mt in enumerate((leafy, clay, ice)): me = prim('uv_sphere', radius=.6, segments=7, ring_count=5); shade(me, True); obj(s, f'{mt.name}{j}', me, (i*1.7-1.7, j*1.7-.8, .65), (.2*i, .3*j, .5), mat=mt)
    s.objects['clay1'].visible_shadow = False
    lamp(s, 'point', 'POINT', (-2.6, -1.6, 2.), color=(1, .6, .3), energy=60, shadow_soft_size=.2, use_soft_falloff=False); lamp(s, 'soft', 'POINT', (2.6, 1.6, 1.6), color=(.5, 1, .6), energy=40, shadow_soft_size=.3, use_soft_falloff=True)
    p = (.6, -2.2, 2.6); lamp(s, 'spot', 'SPOT', p, aim((0, 0, .5), p), color=(1, .9, .5), energy=150, spot_size=math.radians(50), spot_blend=.5, shadow_soft_size=.1); p = (-.8, 2.8, 2.4); lamp(s, 'area', 'AREA', p, aim((0, 0, .5), p), color=(.5, .6, 1), energy=70, shape='RECTANGLE', size=1.2, spread=math.radians(120)).data.size_y = .5
    lamp(s, 'sun', 'SUN', (0, 0, 5), (math.radians(50), 0, math.radians(-40)), color=(1, .9, .75), energy=1., angle=math.radians(8)); return [1]
def inst_attrs():
    """Attribute nodes that read objects, instancers and the view layer: geometry nodes (one and two levels, with and without ids, inside a collection), particles, custom and built in properties."""
    s = reset(); cam(s, (0, -8, 5), (0, .3, .3), 40); floor(s)
    def mat(name, kind, attr, out='Color'):
        q = M(name); a = q.n('Attribute', attribute_type=kind, attribute_name=attr); return q.end(q.n('BsdfDiffuse', {'Color': a.outputs[out]}).outputs[0])
    def tree(name, build):
        g = bpy.data.node_groups.new(name, 'GeometryNodeTree'); g.interface.new_socket('Geometry', in_out='INPUT', socket_type='NodeSocketGeometry'); g.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry')
        def n(t, ins={}, **k):
            x = g.nodes.new(t); [setattr(x, a, v) for a, v in k.items()]
            for i, v in ins.items(): g.links.new(v, x.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(x.inputs[i], 'default_value', v)
            return x
        out = n('NodeGroupOutput'); g.links.new(build(n, n('NodeGroupInput').outputs[0]), out.inputs[0]); return g
    def store(n, geo, name, kind, lo, hi, seed):
        r = n('FunctionNodeRandomValue', data_type=kind); f = [x for x in r.inputs if x.enabled]; f[0].default_value, f[1].default_value = lo, hi; [setattr(x, 'default_value', seed) for x in f if x.name == 'Seed']; v = next(x for x in r.outputs if x.enabled)
        return n('GeometryNodeStoreNamedAttribute', {0: geo, 'Name': name, 'Value': v}, data_type=kind, domain='INSTANCE').outputs[0]
    cone = lambda n, m, r=.1: n('GeometryNodeSetMaterial', {0: n('GeometryNodeMeshCone', {'Vertices': 7, 'Radius Bottom': r, 'Depth': .3}).outputs[0], 'Material': m}).outputs[0]
    vec, fac = mat('vec', 'INSTANCER', 'tint'), mat('fac', 'INSTANCER', 'tint', 'Fac'); mats = {}
    def flat(ids, m):
        def b(n, geo):
            p = n('GeometryNodeDistributePointsOnFaces', {0: geo, 'Density': 14.}).outputs[0] if ids else n('GeometryNodeMeshToPoints', {0: geo}).outputs[0]
            i = store(n, n('GeometryNodeInstanceOnPoints', {0: p, 'Instance': cone(n, m)}).outputs[0], 'tint', 'FLOAT_VECTOR', (0, 0, 0), (1, 1, 1), 3); return n('GeometryNodeJoinGeometry', {0: i}).outputs[0]
        return b
    def nested(n, geo):                                                   # the inner level has its own values, the outer one a second name
        small = store(n, n('GeometryNodeInstanceOnPoints', {0: n('GeometryNodeMeshLine', {'Count': 3}).outputs[0], 'Instance': cone(n, vec, .07)}).outputs[0], 'tint', 'FLOAT_VECTOR', (0, 0, 0), (1, 1, 1), 5); mix = n('GeometryNodeJoinGeometry', {0: cone(n, mat('outer', 'INSTANCER', 'level', 'Fac'), .2)})
        mix.id_data.links.new(small, mix.inputs[0]); return store(n, n('GeometryNodeInstanceOnPoints', {0: n('GeometryNodeMeshToPoints', {0: geo}).outputs[0], 'Instance': mix.outputs[0]}).outputs[0], 'level', 'FLOAT', .1, .9, 7)
    def gn(name, loc, build, size=1.2):
        o = obj(s, name, prim('grid', size=size, x_subdivisions=4, y_subdivisions=4), loc); o.modifiers.new('gn', 'NODES').node_group = tree(name, build); return o
    gn('ids', (-2.4, 1.6, .2), flat(True, vec)); gn('order', (-.8, 1.6, .2), flat(False, fac)); gn('nested', (1.6, 1.4, .1), nested, 2.)
    lib = bpy.data.collections.new('Library'); s.collection.children.link(lib); x = gn('inside', (0, 40, 0), flat(True, vec)); s.collection.objects.unlink(x); lib.objects.link(x); s.view_layers[0].layer_collection.children['Library'].exclude = True
    for i in range(2): e = bpy.data.objects.new(f'copy{i}', None); s.collection.objects.link(e); e.instance_type = 'COLLECTION'; e.instance_collection = lib; e.location = (i*1.5-2.4, -40-.2, .2)
    for i in range(3): o = obj(s, f'custom{i}', prim('cube', size=.6), (i*.9, -.4, .3), mat=bpy.data.materials.get('paint') or mat('paint', 'OBJECT', 'paint')); o['paint'] = [.9-.4*i, .2+.3*i, .1]
    o = obj(s, 'mesh_prop', prim('cube', size=.5), (2.7, -.4, .25), mat=mat('meshprop', 'OBJECT', 'wear', 'Fac')); o.data['wear'] = .7; obj(s, 'rna', prim('cube', size=.5), (3.4, -.4, .25), mat=mat('rna', 'OBJECT', 'color')).color = (.1, .4, .8, 1)
    obj(s, 'none', prim('cube', size=.5), (3.4, .4, .25), mat=mat('none', 'OBJECT', 'nothing')); s.view_layers[0]['layer_tint'] = [.7, .3, .6]; obj(s, 'layer', prim('cube', size=.5), (2.7, .4, .25), mat=mat('layer', 'VIEW_LAYER', 'layer_tint')); s['scene_grey'] = .35; obj(s, 'scene', prim('cube', size=.5), (3.4, -1.2, .25), mat=mat('scene', 'VIEW_LAYER', 'scene_grey', 'Fac'))
    co = bpy.data.collections.new('Hidden'); s.collection.children.link(co); a = obj(s, 'nut', prim('ico_sphere', radius=.1, subdivisions=2), (2, 30, 0), mat=mat('nut', 'INSTANCER', 'nut'), col=co); e = obj(s, 'emitter', prim('uv_sphere', radius=.4, segments=16, ring_count=8), (-2, -1.6, .5)); p = e.modifiers.new('p', 'PARTICLE_SYSTEM').particle_system.settings
    p.type = 'HAIR'; p.use_advanced_hair = True; p.count = 40; p.render_type = 'OBJECT'; p.instance_object = a; p.particle_size = 1.; p['nut'] = [.8, .5, .1]; e['nut'] = [0., 0., 1.]; return [1]
def world_rays():
    """A world that looks different for every kind of ray (Light Path), with a sky that only lights and a sun disc."""
    s = reset(320, 240); cyc(s, transmission_bounces=7, glossy_bounces=5, max_bounces=6); stage(s, wall=False); [bpy.data.objects.remove(s.objects[i]) for i in ('red', 'plastic', 'metal')]; W = s.world; nt = W.node_tree; bg = nt.nodes['Background']; bg.inputs['Strength'].default_value = 1.; sky = next(n for n in nt.nodes if n.type == 'TEX_SKY'); sky.sun_size = math.radians(4)
    def n(t, ins={}, **k):
        x = nt.nodes.new('ShaderNode'+t); [setattr(x, a, v) for a, v in k.items()]
        for i, v in ins.items(): nt.links.new(v, x.inputs[i]) if isinstance(v, bpy.types.NodeSocket) else setattr(x.inputs[i], 'default_value', v)
        return x
    lp = n('LightPath'); c = n('TexCoord'); ch = n('TexChecker', {'Vector': c.outputs['Generated'], 'Color1': (.9, .5, .3, 1), 'Color2': (.2, .3, .7, 1), 'Scale': 6.}).outputs[0]; dim = n('VectorMath', {0: sky.outputs[0], 3: .08}, operation='SCALE').outputs[0]
    for out, col in (('Is Diffuse Ray', dim), ('Is Glossy Ray', (.15, .7, .3, 1)), ('Is Transmission Ray', (.8, .2, .7, 1)), ('Is Camera Ray', ch)): dim = n('MixRGB', {0: lp.outputs[out], 1: dim, 2: col}).outputs[0]
    nt.links.new(dim, bg.inputs[0])
    for i, (nm, sh) in enumerate((('white', lambda q: q.n('BsdfDiffuse', {'Color': (.7, .7, .7, 1)})), ('mirror', lambda q: q.n('BsdfAnisotropic', {'Color': (.9, .9, .9, 1), 'Roughness': 0.})), ('brushed', lambda q: q.n('BsdfAnisotropic', {'Color': (.9, .9, .9, 1), 'Roughness': .3})), ('glass', lambda q: q.n('BsdfGlass', {'Color': (1, 1, 1, 1), 'Roughness': 0.})), ('paper', lambda q: q.n('BsdfTranslucent', {'Color': (.7, .7, .7, 1)})))): q = M(nm); ball(s, nm, (i*1.15-2.3, -.3, .5), q.end(sh(q).outputs[0]), .5)
    q = M('veil'); obj(s, 'veil', prim('plane', size=1.2), (0, 1.8, 1.6), (math.pi/2, 0, 0), mat=q.end(q.n('MixShader', {0: .4, 1: q.n('BsdfTransparent').outputs[0], 2: q.n('BsdfDiffuse', {'Color': (.8, .4, .2, 1)}).outputs[0]}).outputs[0])); return [1]
def adaptive():
    """Adaptive subdivision: a large sea and a wall with displacement, smooth and flat shading, Catmull-Clark, triangles and polygons with many corners, steps in object space, corner data."""
    s = reset(384, 288); cam(s, (0, -8.4, 2.6), (0, 0, .8), 40); s.cycles.dicing_rate = 1.
    def height(q, h, scale, method='DISPLACEMENT'): q.nt.links.new(q.n('Displacement', {'Height': h, 'Scale': scale}).outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = method
    def noise(q, scale, out='Object', detail=2.): return q.n('TexNoise', {'Vector': q.n('TexCoord').outputs[out], 'Scale': scale, 'Detail': detail}).outputs[0]
    def pbr(q, c, **k): return q.pbr(Base_Color=c if isinstance(c, bpy.types.NodeSocket) else (*c, 1), Roughness=.4, **k)
    def dice(o, kind='SIMPLE', **k): m = o.modifiers.new('dice', 'SUBSURF'); m.subdivision_type = kind; m.levels = 0; m.render_levels = 2; m.use_adaptive_subdivision = True; [setattr(m, a, v) for a, v in k.items()]; return o
    q = M('sea'); h = q.n('Math', {0: noise(q, .9), 1: q.n('MapRange', {'Value': noise(q, .05), 'To Min': .3, 'To Max': 1.}).outputs[0]}, operation='MULTIPLY').outputs[0]; q.end(pbr(q, (.05, .16, .2)).outputs[0]); height(q, h, .7)
    g = prim('grid', size=400, x_subdivisions=6, y_subdivisions=6); shade(g, True); dice(obj(s, 'sea', g, (0, 150, -.5), mat=q.m), adaptive_pixel_size=1.5)
    q = M('stones'); b = q.n('TexVoronoi', {'Vector': q.n('TexCoord').outputs['UV'], 'Scale': 7.}); q.end(pbr(q, b.outputs['Color']).outputs[0]); height(q, b.outputs['Distance'], -.25, 'BOTH'); w = prim('plane', size=2.6); shade(w, True); dice(obj(s, 'wall', w, (-2.6, 1.2, 1.2), (math.pi/2, 0, .3), mat=q.m))
    q = M('smooth'); q.end(pbr(q, (.5, .15, .08)).outputs[0]); dice(obj(s, 'smooth', prim('cube', size=1.5), (-1.6, -1.6, .75), (0, 0, .4), mat=q.m), 'CATMULL_CLARK')
    q = M('bumpy'); q.end(pbr(q, noise(q, 4., 'Generated')).outputs[0]); height(q, noise(q, 4., 'Generated'), .35); me = prim('cube', size=1.5); shade(me, True); o = obj(s, 'bumpy', me, (.2, -1.5, .75), (.2, 0, .4), mat=q.m); m = o.modifiers.new('twist', 'SIMPLE_DEFORM'); m.deform_method = 'TWIST'; m.deform_axis = 'Z'; dice(o, 'CATMULL_CLARK')
    q = M('low'); q.end(pbr(q, (.2, .4, .15)).outputs[0]); me = prim('uv_sphere', radius=.65, segments=8, ring_count=6); shade(me, True); dice(obj(s, 'low', me, (1.7, -1.6, .75), mat=q.m))
    q = M('disc'); q.end(pbr(q, q.n('VertexColor', layer_name='tint').outputs[0]).outputs[0]); height(q, noise(q, 3.), .3); me = prim('circle', radius=1.1, vertices=7, fill_type='NGON'); a = me.color_attributes.new('tint', 'FLOAT_COLOR', 'CORNER'); [setattr(d, 'color', (.15+.7*(i % 2), .2, .8-.1*i, 1)) for i, d in enumerate(a.data)]; dice(obj(s, 'disc', me, (1.1, 1., 1.6), (1.2, 0, 0), mat=q.m), adaptive_space='OBJECT', adaptive_object_edge_length=.02)
    q = M('two'); q.end(pbr(q, noise(q, 3.)).outputs[0]); height(q, noise(q, 3.), .4); me = prim('ico_sphere', radius=.6, subdivisions=1); shade(me, False); dice(obj(s, 'flat', me, (3., 0, 1.2), mat=q.m))
    for f, x, y in ((1, .8, -8.4), (2, 1.6, -7.6)): m.angle = x; m.keyframe_insert('angle', frame=f); s.camera.location.y = y; s.camera.keyframe_insert('location', frame=f)      # the camera comes nearer and one of the meshes twists
    return [1, 2]
def subsurface():
    """Subsurface scattering in all four variants, as a node and in the Principled BSDF, with a lamp behind; thin objects, bump, a zero radius, two materials on one mesh, an instance with another scale."""
    s = reset(360, 240, elev=.5); cyc(s, max_bounces=8, diffuse_bounces=4, sample_clamp_indirect=0.); cam(s, (0, -8, 3.2), (0, 0, .75), 38); floor(s); s.world.node_tree.nodes['Background'].inputs['Strength'].default_value *= .5
    lamp(s, 'back', 'POINT', (1.5, 3, 2.5), energy=300., shadow_soft_size=.2); skin = (.8, .45, .32, 1); R = (1., .35, .18)
    def P(name, **k): q = M(name); m = k.pop('method', 'RANDOM_WALK'); b = q.pbr(**k); b.subsurface_method = m; q.end(b.outputs[0]); return q.m
    def N(name, kind, normal=None, **k): q = M(name); k = {a.replace('_', ' '): v for a, v in k.items()}; k.update({'Normal': q.n('Bump', {'Height': q.n('TexNoise', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 6.}).outputs[0], 'Strength': .6, 'Distance': .1}).outputs[0]} if normal else {}); q.end(q.n('SubsurfaceScattering', k, falloff=kind).outputs[0]); return q.m
    ball(s, 'walk', (-2.8, -.6, .55), P('walk', Base_Color=skin, Roughness=.35, Subsurface_Weight=1., Subsurface_Radius=R, Subsurface_Scale=.15), .55, 48)
    ball(s, 'skin', (-1.4, -.6, .55), P('skin', Base_Color=skin, Roughness=.4, Subsurface_Weight=.7, Subsurface_Radius=R, Subsurface_Scale=.3, Subsurface_Anisotropy=.8, method='RANDOM_WALK_SKIN'), .55, 48)
    ball(s, 'legacy', (0, -.6, .55), N('legacy', 'RANDOM_WALK_LEGACY', Color=(.5, .7, .3, 1), Scale=1., Radius=R, Roughness=1., IOR=1.4), .55, 48)
    ball(s, 'burley', (1.4, -.6, .55), N('burley', 'BURLEY', Color=(.7, .6, .4, 1), Scale=.8, Radius=R), .55, 48)
    ball(s, 'bumped', (2.8, -.6, .55), N('bumped', 'RANDOM_WALK', True, Color=(.75, .75, .85, 1), Scale=.1, Radius=(1, .6, 0), Anisotropy=.6), .55, 48)
    me = prim('cube', size=1.); me.materials.append(P('wax', Base_Color=(.85, .75, .5, 1), Roughness=.5, Subsurface_Weight=1., Subsurface_Radius=(1, .8, .5), Subsurface_Scale=.2)); q = M('band'); me.materials.append(q.end(q.pbr(Base_Color=(.05, .1, .4, 1), Roughness=.6).outputs[0])); me.polygons[2].material_index = me.polygons[5].material_index = 1
    obj(s, 'block', me, (-2.2, 1.2, .52), (0, 0, .5)); obj(s, 'slab', me, (-.6, 1.3, .72), (0, 0, -.3), (1.1, .12, 1.4)); o = obj(s, 'mirrored', me, (3., 1.2, .53), (0, 0, .3), (-.8, .8, 1.))
    leaf = P('thin', Base_Color=(.3, .6, .15, 1), Roughness=.5, Subsurface_Weight=.9, Subsurface_Anisotropy=.3, Thin_Wall=True); obj(s, 'leaf', prim('plane', size=1.3), (.7, 1.1, .8), (1.3, 0, .2), mat=leaf)
    obj(s, 'leaf2', prim('plane', size=1.1), (1.9, 1.3, .7), (1.4, 0, -.2), mat=P('thin2', Base_Color=(.7, .5, .2, 1), Roughness=.5, Diffuse_Roughness=.7, Subsurface_Weight=1., Subsurface_Anisotropy=-.2, Thin_Wall=True)); return [1]
def vol(name, kind, surface=None, emit=None, **k):
    """A material with one volume node: kind is the type of the node, with the phase function after a dot."""
    q = M(name); t, _, ph = kind.partition('.'); a = {**({'phase': ph} if ph else {})}; b = q.n(t, {x.replace('_', ' '): v for x, v in k.items()}, **a).outputs[0]
    if emit: b = q.n('AddShader', {0: b, 1: q.n('Emission', {'Color': emit, 'Strength': 1.}).outputs[0]}).outputs[0]
    q.nt.links.new(b, q.out.inputs['Volume']); surface and q.nt.links.new(surface(q), q.out.inputs['Surface']); return q.m
def fog():
    """The camera inside a box of fog, sky and lamps; glass, a half transparent card and a cut-out one in it; one scattering."""
    s = reset(320, 240, elev=.35); cyc(s, max_bounces=6, volume_bounces=1, sample_clamp_indirect=0.); cam(s, (0, -6, 1.8), (0, 0, .9), 32); floor(s); s.world.node_tree.nodes['Background'].inputs['Strength'].default_value *= .5
    obj(s, 'air', prim('cube', size=1.), (0, 0, 2.4), sc=(16, 18, 6), mat=vol('air', 'VolumePrincipled', Color=(.8, .87, .95, 1), Density=.06, Anisotropy=.3))
    lamp(s, 'bulb', 'POINT', (-1.8, 1., 2.), color=(1, .6, .3), energy=120., shadow_soft_size=.15, cam_vis=True); lamp(s, 'spot', 'SPOT', (2.6, 1.5, 3.4), (.5, .5, 0), color=(.5, .7, 1), energy=500., shadow_soft_size=.05, spot_size=.7)
    q = M('red'); ball(s, 'red', (-1.1, .2, .6), q.end(q.pbr(Base_Color=(.6, .1, .06, 1), Roughness=.6).outputs[0])); q = M('glass'); ball(s, 'glass', (.5, -.2, .6), q.end(q.n('BsdfGlass', {'Roughness': 0., 'IOR': 1.45}).outputs[0]))
    q = M('half'); b = q.n('MixShader', {0: .5, 1: q.n('BsdfTransparent', {'Color': (.9, .6, .3, 1)}).outputs[0], 2: q.n('BsdfDiffuse', {'Color': (.2, .5, .3, 1)}).outputs[0]}); obj(s, 'half', prim('plane', size=1.6), (1.8, .4, .85), (1.4, 0, .4), mat=q.end(b.outputs[0]))
    q = M('holes'); ch = q.n('TexChecker', {'Vector': q.n('TexCoord').outputs['UV'], 'Scale': 6.}); b = q.pbr(Base_Color=(.3, .3, .6, 1), Alpha=ch.outputs['Fac']); obj(s, 'holes', prim('plane', size=1.6), (-2.4, .2, 1.), (1.3, 0, -.4), mat=q.end(b.outputs[0])); return [1]
def fog_clamped():
    """The fog with limits on direct and indirect light: in Cycles a light sample in a volume is cut off by how likely Cycles' own sampling finds it."""
    r = fog(); cyc(bpy.context.scene, sample_clamp_direct=1.5, sample_clamp_indirect=.5); return r
def volumes():
    """Every volume node and phase function on objects seen from outside: scaled, mirrored, overlapping, inside glass, glowing, hidden from some rays."""
    s = reset(400, 260, elev=.6); cyc(s, max_bounces=8, volume_bounces=4, transmission_bounces=8, sample_clamp_indirect=0.); cam(s, (0, -8.5, 3.4), (0, .2, .8), 40); floor(s); s.world.node_tree.nodes['Background'].inputs['Strength'].default_value *= .5
    lamp(s, 'back', 'AREA', (0, 5, 3.5), (-1.1, 0, 0), color=(1, .85, .7), energy=300., shape='RECTANGLE', size=2., size_y=1.)
    kinds = (('hg', dict(Color=(.9, .6, .3, 1), Density=2.5, Anisotropy=.6), 'HENYEY_GREENSTEIN'), ('rayleigh', dict(Color=(.35, .55, .9, 1), Density=2.), 'RAYLEIGH'), ('draine', dict(Color=(.6, .8, .5, 1), Density=2., Anisotropy=-.3, Alpha=2.), 'DRAINE'), ('ff', dict(Color=(.5, .7, .8, 1), Density=3., IOR=1.33, Backscatter=.1), 'FOURNIER_FORAND'), ('mie', dict(Color=(.8, .8, .8, 1), Density=3., Diameter=4.), 'MIE'))
    for i, (n, k, ph) in enumerate(kinds): ball(s, n, (i*1.35-2.7, -.9, .62), vol(n, 'VolumeScatter.'+ph, **k), .55, 48)
    glass = lambda q: q.n('BsdfGlass', {'Roughness': 0., 'IOR': 1.4}).outputs[0]; cube = lambda: prim('cube', size=1.)
    obj(s, 'ink', cube(), (-3., 1., .55), (0, 0, .4), mat=vol('ink', 'VolumeAbsorption', glass, Color=(.2, .6, .9, 1), Density=2.)); ball(s, 'milk', (-1.6, 1., .62), vol('milk', 'VolumeScatter.HENYEY_GREENSTEIN', glass, Color=(.9, .85, .7, 1), Density=4., Anisotropy=.2), .55, 48)
    obj(s, 'long', cube(), (-.2, 1.2, .5), (0, 0, .3), (1.4, .6, -.9), mat=vol('long', 'VolumePrincipled', Color=(.7, .3, .5, 1), Density=3., Anisotropy=0., Absorption_Color=(.3, .1, .05, 1), Emission_Strength=.15, Emission_Color=(.2, .4, 1, 1)))
    obj(s, 'under', cube(), (.4, 1., .5), (0, 0, -.2), (.9, .7, .7), mat=vol('under', 'VolumeCoefficients.DRAINE', Absorption_Coefficients=(.2, 1., 2.), Scatter_Coefficients=(1., .8, .4), Emission_Coefficients=(.02, .05, .01), Anisotropy=.5, Alpha=1.))
    ball(s, 'hot', (1.9, 1.1, .6), vol('hot', 'VolumePrincipled', Color=(.3, .3, .3, 1), Density=1., Blackbody_Intensity=1., Temperature=1100., Blackbody_Tint=(1, .8, .6, 1)), .5, 48)
    o = ball(s, 'unseen', (3.1, 1., .6), vol('unseen', 'VolumeScatter.HENYEY_GREENSTEIN', emit=(.05, .02, .1, 1), Color=(.5, .9, .6, 1), Density=3.), .55, 48); o.visible_glossy = o.visible_shadow = False; return [1]
def world_fog():
    """A world full of fog and lamps of every kind in it, direct light only (no volume bounces); a box with thicker fog and one lamp that does not light volumes.
    The round lamp has no MIS: with it Cycles loses 1 % of the light in a world volume (its picture with and without MIS differs, ours does not)."""
    s = reset(320, 240, sky=False); stage(s); cyc(s, max_bounces=5, volume_bounces=0); q = s.world.node_tree; k = q.nodes.new('ShaderNodeVolumeScatter'); k.inputs['Density'].default_value = .05; k.inputs['Anisotropy'].default_value = .4; k.inputs['Color'].default_value = (.9, .8, .7, 1); q.links.new(k.outputs[0], q.nodes['World Output'].inputs['Volume'])
    lamp(s, 'spot', 'SPOT', (-2.6, .5, 3.2), (0, -.6, 0), color=(1, .7, .4), energy=700., shadow_soft_size=.05, spot_size=.6, spot_blend=.3); lamp(s, 'sphere', 'POINT', (2.4, .2, 1.9), color=(.3, .6, 1), energy=60., shadow_soft_size=.3, use_soft_falloff=False, cam_vis=True, mis=False)
    lamp(s, 'delta', 'POINT', (.2, -1.6, 1.), color=(.5, 1, .5), energy=15., shadow_soft_size=0); lamp(s, 'area', 'AREA', (.4, 1.6, 3.), (0, 0, 0), color=(1, .9, .8), energy=60., shape='DISK', size=1., cam_vis=True, spread=1.2)
    o = lamp(s, 'surface', 'POINT', (-1., -2.2, 1.6), color=(1, .2, .6), energy=30., shadow_soft_size=.2); o.visible_volume_scatter = False
    obj(s, 'thick', prim('cube', size=1.), (1.6, -1.4, .6), (0, 0, .4), mat=vol('thick', 'VolumeScatter.HENYEY_GREENSTEIN', Color=(.8, .8, .9, 1), Density=1.2)); return [1]
def clouds():
    """Volumes that vary in space: noise in object, world and generated coordinates, coloured, glowing, scaled copies, a hard edge, one inside another, all in thin even fog."""
    s = reset(360, 240, elev=.5); cyc(s, max_bounces=6, volume_bounces=3, sample_clamp_indirect=0.); cam(s, (0, -8, 2.6), (0, 0, 1.), 40); floor(s); s.world.node_tree.nodes['Background'].inputs['Strength'].default_value *= .5
    def noisy(name, where, scale=2., lo=.42, hi=.65, top=6., bsdf=None, **k):
        q = M(name); c = q.n('NewGeometry').outputs['Position'] if where == 'Position' else q.n('TexCoord').outputs[where]; x = q.n('TexNoise', {'Vector': c, 'Scale': scale, 'Detail': 3.}); r = q.n('MapRange', {0: x.outputs[0], 1: lo, 2: hi, 3: 0., 4: top})
        v = q.n('VolumePrincipled', {a.replace('_', ' '): b for a, b in k.items()}); q.nt.links.new(r.outputs[0], v.inputs['Density']); q.nt.links.new(v.outputs[0], q.out.inputs[1]); return q, v, x
    q, v, x = noisy('puff', 'Object', Color=(.9, .9, .95, 1), Anisotropy=.4); [ball(s, 'puff%d' % i, p, q.m, r, 32) for i, (p, r) in enumerate((((-2.6, .4, 1.), .8), ((-1.4, 1.6, 1.6), .5)))]
    q, v, x = noisy('mist', 'Position', 1.3, .4, .7, 1.2, Color=(.7, .8, .95, 1)); obj(s, 'mist', prim('cube', size=1.), (0, 0, .35), sc=(7, 5, .6), mat=q.m)
    q, v, x = noisy('tint', 'Generated', 4., .35, .6, 5., Absorption_Color=(.4, .1, .05, 1)); q.nt.links.new(x.outputs[1], v.inputs['Color']); obj(s, 'tint', prim('cube', size=1.), (.2, .9, 1.3), (.2, .1, .5), (1.2, .9, 1.3), mat=q.m)
    q, v, x = noisy('fire', 'Object', 2.5, .45, .7, 2.5, Color=(.2, .2, .2, 1), Emission_Color=(1., .35, .08, 1)); q.nt.links.new(q.nt.nodes['Map Range'].outputs[0], v.inputs['Emission Strength']); ball(s, 'fire', (2.1, .2, 1.), q.m, .75, 32)
    q = M('edge'); c = q.n('TexChecker', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 3.}); v = q.n('VolumeScatter', {'Color': (.8, .5, .3, 1)}); r = q.n('Math', {0: c.outputs['Fac'], 1: 6.}, operation='MULTIPLY'); q.nt.links.new(r.outputs[0], v.inputs['Density']); q.nt.links.new(v.outputs[0], q.out.inputs[1]); obj(s, 'edge', prim('cube', size=1.), (3.4, 1.2, .7), (0, 0, .5), mat=q.m)
    obj(s, 'air', prim('cube', size=1.), (0, 0, 2.4), sc=(16, 18, 6), mat=vol('air', 'VolumePrincipled', Color=(.8, .87, .95, 1), Density=.02)); g = M('solid'); ball(s, 'solid', (-.9, -.9, .45), g.end(g.pbr(Base_Color=(.5, .12, .06, 1), Roughness=.5).outputs[0]), .45, 32)
    lamp(s, 'bulb', 'POINT', (.8, -1.2, 2.2), color=(1, .7, .4), energy=120., shadow_soft_size=.1); lamp(s, 'spot', 'SPOT', (-3.4, -1.5, 3.4), (.4, -.7, 0), color=(.6, .75, 1), energy=500., shadow_soft_size=.05, spot_size=.8); return [1]
def grids():
    """Volumes from grids: an OpenVDB sequence (also rotated, scaled, cubic), geometry nodes, a gas simulation with smoke and fire. Attributes read by Principled Volume and by Attribute nodes."""
    import openvdb, shutil, numpy as np
    s = reset(360, 240, elev=.5); cyc(s, max_bounces=6, volume_bounces=3, sample_clamp_indirect=0.); cam(s, (0, -8, 2.6), (0, 0, 1.), 40); floor(s); s.world.node_tree.nodes['Background'].inputs['Strength'].default_value *= .5; fr = [4, 9]
    X = np.stack(np.meshgrid(*[np.arange(48.)]*3, indexing='ij'), -1); rng = np.random.default_rng(3); wave = [(rng.uniform(-.45, .45, 3), rng.uniform(0, 6)) for _ in range(12)]
    for f in range(1, fr[1]+1):
        d = 24-np.linalg.norm((X-23.5)*(1, 1, 1.3), axis=-1)-f*.4+1.4*sum(np.sin(X@k+p+f*.1) for k, p in wave); d = np.clip(d/7, 0, 1).astype('f4'); G = []
        for n, a, T in (('density', d, openvdb.FloatGrid), ('color', np.where(d[..., None] > 0, .3+.65*X/47, 0).astype('f4'), openvdb.Vec3SGrid), ('heat', (d*(X[..., 2] < 20)).astype('f4'), openvdb.FloatGrid)):
            g = T(); g.name = n; g.copyFromArray(a, ijk=(-24, -24, 3)); g.transform = openvdb.createLinearTransform(voxelSize=.04); G.append(g)
        openvdb.write(os.path.join(HERE, f'test_grids_{f:04d}.vdb'), grids=G)
    def cloud(name, loc, rot=(0, 0, 0), sc=1., space='OBJECT', **k):
        v = bpy.data.volumes.new(name); v.filepath = os.path.join(HERE, f'test_grids_0001.vdb'); v.is_sequence = True; v.frame_start = 1; v.frame_duration = max(fr); v.render.space = space; q = M(name); b = q.n('VolumePrincipled', {a.replace('_', ' '): x for a, x in k.items()}); q.nt.links.new(b.outputs[0], q.out.inputs[1])
        v.materials.append(q.m); o = bpy.data.objects.new(name, v); s.collection.objects.link(o); o.location = loc; o.rotation_euler = rot; o.scale = (sc,)*3; return q, b, o
    cloud('white', (-2.2, .5, .1), Color=(.9, .9, .95, 1), Density=9., Anisotropy=.4); q, b, o = cloud('colours', (-.9, -1.2, .1), (.5, .3, .8), .45, 'WORLD', Density=25.); b.inputs['Color Attribute'].default_value = 'color'; q.m.cycles.volume_interpolation = 'CUBIC'
    q, b, o = cloud('nodes', (.1, 1.6, .3), (0, .4, 0), .7, Color=(.8, .8, .8, 1)); b.inputs['Density Attribute'].default_value = ''; a = q.n('Attribute', attribute_name='density'); r = q.n('MapRange', {0: a.outputs['Fac'], 1: .3, 2: .5, 3: 0., 4: 12.}); q.nt.links.new(r.outputs[0], b.inputs['Density'])
    a = q.n('Attribute', attribute_name='color'); q.nt.links.new(a.outputs['Color'], b.inputs['Color']); a = q.n('Attribute', attribute_name='heat'); r = q.n('Math', {0: a.outputs['Fac'], 1: 6.}, operation='MULTIPLY'); q.nt.links.new(r.outputs[0], b.inputs['Emission Strength']); b.inputs['Emission Color'].default_value = (1, .4, .1, 1)
    ng = bpy.data.node_groups.new('grid', 'GeometryNodeTree'); ng.interface.new_socket('Geometry', in_out='OUTPUT', socket_type='NodeSocketGeometry'); N = ng.nodes.new; L = ng.links.new; o = N('NodeGroupOutput'); vc = N('GeometryNodeVolumeCube'); t = N('ShaderNodeTexNoise'); t.inputs['Scale'].default_value = 3.; m = N('ShaderNodeMapRange'); st = N('GeometryNodeSetMaterial')
    for i, x in ((1, .45), (2, .6), (4, 8.)): m.inputs[i].default_value = x
    q = M('gn'); b = q.n('VolumePrincipled', {'Color': (.5, .7, .95, 1)}); q.nt.links.new(b.outputs[0], q.out.inputs[1]); st.inputs['Material'].default_value = q.m; vc.inputs['Min'].default_value = (-.5, -.5, -.4); vc.inputs['Max'].default_value = (.5, .5, .4); [setattr(vc.inputs['Resolution '+a], 'default_value', 24) for a in 'XYZ']
    L(t.outputs[0], m.inputs[0]); L(m.outputs[0], vc.inputs['Density']); L(vc.outputs[0], st.inputs[0]); L(st.outputs[0], o.inputs[0]); o = obj(s, 'gn', prim('cube', size=.1), (.9, -1.3, .5), (0, 0, .5)); o.modifiers.new('n', 'NODES').node_group = ng
    dom = obj(s, 'dom', prim('cube', size=2.), (2.3, .4, 1.3), sc=(.8, .8, 1.3)); em = obj(s, 'em', prim('cube', size=.5), (2.3, .4, .4)); em.hide_render = True; f = em.modifiers.new('f', 'FLUID'); f.fluid_type = 'FLOW'; f = f.flow_settings; f.flow_type = 'BOTH'; f.flow_behavior = 'INFLOW'; f.smoke_color = (.9, .5, .3)
    q = M('smoke'); b = q.n('VolumePrincipled', {'Density': 6., 'Blackbody Intensity': 1., 'Temperature': 1300.}); b.inputs['Color Attribute'].default_value = 'color'; b.inputs['Temperature Attribute'].default_value = 'temperature'; q.nt.links.new(b.outputs[0], q.out.inputs[1]); dom.data.materials.append(q.m)
    d = dom.modifiers.new('f', 'FLUID'); d.fluid_type = 'DOMAIN'; d = d.domain_settings; d.domain_type = 'GAS'; d.resolution_max = 32; d.use_adaptive_domain = True; d.cache_directory = os.path.join(HERE, 'test_grids_cache'); shutil.rmtree(d.cache_directory, ignore_errors=True); d.cache_type = 'ALL'; d.cache_frame_start = 1; d.cache_frame_end = max(fr); s.frame_start = 1; s.frame_end = max(fr)
    bpy.ops.object.select_all(action='DESELECT'); dom.select_set(True); bpy.context.view_layer.objects.active = dom; bpy.ops.fluid.bake_all()
    lamp(s, 'bulb', 'POINT', (.8, -1.2, 2.2), color=(1, .7, .4), energy=120., shadow_soft_size=.1); lamp(s, 'spot', 'SPOT', (-3.4, -1.5, 3.4), (-.6, -.3, .6), color=(.6, .75, 1), energy=700., shadow_soft_size=.05, spot_size=.9); return fr
def volume_motion():
    """Volumes that move while the shutter is open: even ones in moving, turning, bending objects, coloured glass, a noise cloud that turns, smoke that brings its velocity, a moving camera."""
    import openvdb, numpy as np
    s = reset(384, 256, elev=.5); cyc(s, max_bounces=8, volume_bounces=3, sample_clamp_indirect=0., volume_biased=True, volume_step_rate=.3); c = cam(s, (0, -8, 2.4), (0, 0, .9), 40); floor(s); s.world.node_tree.nodes['Background'].inputs['Strength'].default_value *= .5
    s.render.use_motion_blur = True; s.render.motion_blur_shutter = .7
    def key(o, path, a, b, at=(1, 3)):
        for f, v in zip(at, (a, b)): setattr(o, path, v); o.keyframe_insert(path, frame=f)
        for q in [q for l in o.id_data.animation_data.action.layers for st in l.strips for bag in st.channelbags for q in bag.fcurves]:
            for p in q.keyframe_points: p.interpolation = 'LINEAR'
    o = obj(s, 'slide', prim('cube', size=.9), (-2.6, .6, .6), mat=vol('milk', 'VolumeScatter', Color=(.8, .85, .95, 1), Density=3.)); key(o, 'location', (-3., .6, .6), (-2., .8, .9)); key(o, 'rotation_euler', (0, 0, 0), (.4, .2, .9))
    o = ball(s, 'glass', (-1.1, -.9, .5), vol('amber', 'VolumeAbsorption', lambda q: q.n('BsdfGlass', {'IOR': 1.4, 'Roughness': .25}).outputs[0], Color=(.9, .4, .1, 1), Density=3.), r=.45); key(o, 'location', (-1.3, -.9, .5), (-.7, -1.1, .6))
    me = prim('cylinder', radius=.35, depth=1.6, vertices=24); import bmesh; b = bmesh.new(); b.from_mesh(me); bmesh.ops.subdivide_edges(b, edges=[e for e in b.edges if abs(e.verts[0].co.z-e.verts[1].co.z) > 1], cuts=9); b.to_mesh(me); b.free()
    o = obj(s, 'bend', me, (-.2, 1.1, .85), mat=vol('smoke', 'VolumePrincipled', Color=(.5, .8, .5, 1), Density=4.)); m = o.modifiers.new('b', 'SIMPLE_DEFORM'); m.deform_method = 'BEND'; m.deform_axis = 'Y'; key(m, 'angle', -.6, 1.2); o.cycles.motion_steps = 2
    q = M('noise'); g = q.n('TexCoord').outputs['Object']; n = q.n('MapRange', {0: q.n('TexNoise', {'Vector': g, 'Scale': 3.}).outputs[0], 1: .42, 2: .6, 3: 0., 4: 9.}); b = q.n('VolumePrincipled', {'Color': (.9, .75, .6, 1), 'Density': n.outputs[0]}); q.nt.links.new(b.outputs[0], q.out.inputs[1])
    o = obj(s, 'cloud', prim('cube', size=1.1), (1.2, -.6, .7), mat=q.m); key(o, 'rotation_euler', (0, 0, .1), (0, .5, 1.3)); key(o, 'location', (1.1, -.6, .7), (1.4, -.6, .8))
    X = np.stack(np.meshgrid(*[np.arange(40.)]*3, indexing='ij'), -1)-19.5; d = np.clip((13-np.linalg.norm(X, axis=-1)+1.5*np.sin(X@(.5, .3, .4))*np.sin(X@(-.2, .6, .1)))/4, 0, 1).astype('f4'); v = np.stack([-X[..., 1]*.5, X[..., 0]*.5, 5+X[..., 0]*.2], -1)*.04*24*(np.linalg.norm(X, axis=-1) < 17)[..., None]; G = []
    for n, a, T in (('density', d, openvdb.FloatGrid), ('velocity', v.astype('f4'), openvdb.Vec3SGrid)): g = T(); g.name = n; g.copyFromArray(a, ijk=(-20, -20, -20)); g.transform = openvdb.createLinearTransform(voxelSize=.04); G.append(g)
    f = os.path.join(HERE, 'test_volume_motion.vdb'); openvdb.write(f, grids=G); v = bpy.data.volumes.new('swirl'); v.filepath = f; v.velocity_grid = 'velocity'; v.velocity_unit = 'SECOND'; v.velocity_scale = 1.5; o = bpy.data.objects.new('swirl', v); s.collection.objects.link(o); o.location = (2.6, .8, 1.); o.rotation_euler = (0, .3, 0); v.materials.append(vol('puff', 'VolumePrincipled', Color=(.95, .95, .95, 1), Density=8.))
    key(c, 'location', (-.06, -8, 2.4), (.06, -8, 2.4)); lamp(s, 'bulb', 'POINT', (.2, -1.6, 2.6), color=(1, .7, .4), energy=150., shadow_soft_size=.1); return [2]
def tufts(s, name, loc, mat, n=60, keys=6, length=1., radius=(.012, .003), seed=1, spread=.35, curl=.12, sc=(1, 1, 1), rot=(0, 0, 0)):
    """A Curves object: n strands that grow from a disk, with every attribute that the tests read."""
    r = np.random.default_rng(seed); k = keys+r.integers(0, 3, n); d = bpy.data.hair_curves.new(name); d.add_curves([int(x) for x in k]); t = np.concatenate([np.arange(x)/(x-1) for x in k]); c = np.repeat(np.arange(n), k)
    a = r.uniform(0, 6.283, n); q = np.sqrt(r.random(n))*spread; b = np.stack([np.cos(a)*q, np.sin(a)*q, 0*q], 1); f = r.uniform(0, 6.283, n); L = length*r.uniform(.6, 1., n)
    P = b[c]+np.stack([curl*t*np.cos(f[c]+4*t)+.5*q[c]*np.cos(a[c])*t, curl*t*np.sin(f[c]+4*t)+.5*q[c]*np.sin(a[c])*t, L[c]*(t-.25*t*t)], 1)
    d.position_data.foreach_set('vector', P.astype('f').ravel()); w = d.attributes.new('radius', 'FLOAT', 'POINT'); w.data.foreach_set('value', (radius[0]+(radius[1]-radius[0])*t).astype('f'))
    w = d.attributes.new('tint', 'FLOAT_COLOR', 'CURVE'); w.data.foreach_set('color', np.concatenate([r.random((n, 3)), np.ones((n, 1))], 1).astype('f').ravel()); w = d.attributes.new('surface_uv_coordinate', 'FLOAT2', 'CURVE'); w.data.foreach_set('vector', (b[:, :2]/spread*.5+.5).astype('f').ravel())
    w = d.attributes.new('bright', 'FLOAT', 'POINT'); w.data.foreach_set('value', (.2+.8*t).astype('f')); return obj(s, name, d, loc, rot, sc, mat)
def hair_plain(shape='RIBBONS', sub=2):
    s = reset(320, 240, elev=.7); cam(s, (0, -5, 1.6), (0, 0, .55), 45); floor(s); s.cycles_curves.shape = shape; s.cycles_curves.subdivisions = sub; g = M('strand'); m = g.end(g.n('BsdfDiffuse', {'Color': (.55, .4, .25, 1)}).outputs[0])
    tufts(s, 'thin', (-1.4, 0, 0), m, 300, radius=(.006, .002)); tufts(s, 'thick', (0, 0, 0), m, 40, radius=(.05, .02), seed=2); tufts(s, 'wide', (1.4, 0, 0), m, 12, 4, .8, (.14, .05), 3, sc=(1.2, 1.2, 1.2), rot=(.2, 0, .5)); obj(s, 'bare', prim('uv_sphere', radius=.35), (-.7, .6, .35)); return [1]      # no material: Cycles' default
def hair_plain_thick(): return hair_plain('THICK')
def hair_plain_linear(): return hair_plain('THICK_LINEAR')
def fur(s, name, me, loc, mats, n=200, kids=0, length=.5, **k):
    """An object with particle hair. k: settings of the particle system."""
    o = obj(s, name, me, loc); [me.materials.append(m) for m in mats if m.name not in me.materials]; m = o.modifiers.new('hair', 'PARTICLE_SYSTEM'); p = m.particle_system.settings; p.type = 'HAIR'; p.count = n; p.hair_length = length; p.root_radius, p.tip_radius, p.radius_scale = 1., .2, .02
    if kids: p.child_type = 'INTERPOLATED'; p.child_percent = 2; p.rendered_child_count = kids
    for a, v in k.items(): setattr(p, a, v)
    return o
def points(s, name, loc, mat, n=200, r=(.02, .09), seed=1, sc=(1, 1, 1), rot=(0, 0, 0)):
    q = np.random.default_rng(seed); d = bpy.data.pointclouds.new(name); d.resize(n); d.attributes['position'].data.foreach_set('vector', (q.random((n, 3))*(1, 1, .9)-(.5, .5, -.05)).astype('f').ravel())
    if r: w = d.attributes.get('radius') or d.attributes.new('radius', 'FLOAT', 'POINT'); w.data.foreach_set('value', q.uniform(*r, n).astype('f'))
    w = d.attributes.new('tint', 'FLOAT_COLOR', 'POINT'); w.data.foreach_set('color', q.random((n, 4)).astype('f').ravel()); return obj(s, name, d, loc, rot, sc, mat)
def hair_points():
    s = reset(320, 240, elev=.7); cam(s, (0, -5, 1.6), (0, 0, .55), 45); floor(s); g = M('grey'); m = g.end(g.n('BsdfDiffuse', {'Color': (.55, .4, .25, 1)}).outputs[0]); q = M('tint'); t = q.end(q.pbr(Base_Color=q.n('Attribute', attribute_name='tint').outputs[0], Roughness=.4).outputs[0])
    points(s, 'plain', (-1.4, 0, 0), m); points(s, 'tinted', (0, 0, 0), t, 60, (.05, .15), 2, (1.2, 1.2, 1.2), (.1, .2, .5)); points(s, 'default', (1.4, 0, 0), m, 4000, None, 3); return [1]
def hair_fur():
    s = reset(320, 240, elev=.7); cam(s, (0, -5, 1.6), (0, 0, .55), 45); floor(s); g = M('strand'); m = g.end(g.n('BsdfDiffuse', {'Color': (.55, .4, .25, 1)}).outputs[0]); q = M('skin'); k = q.end(q.n('BsdfDiffuse', {'Color': (.3, .1, .1, 1)}).outputs[0]); b = lambda: prim('uv_sphere', radius=.35, segments=32, ring_count=16)
    fur(s, 'plain', b(), (-1.4, 0, .5), (k, m), 400, material=2, shape=.4); fur(s, 'kids', b(), (0, 0, .5), (k, m), 60, 20, material=2, shape=-.5, use_close_tip=False, kink='CURL', kink_amplitude=.03); fur(s, 'spiral', b(), (1.4, 0, .5), (k, m), 80, 3, .35, material=2, kink='SPIRAL', render_step=4, radius_scale=.05); return [1]
def hair_motion(shape='RIBBONS'):
    """Hair that moves while the shutter is open: whole objects, bending strands (geometry nodes), hair on a mesh that deforms, points, a velocity attribute."""
    s = reset(320, 240, elev=.7); cam(s, (0, -5, 1.6), (0, 0, .55), 45); floor(s); s.cycles_curves.shape = shape; s.render.use_motion_blur = True; s.render.motion_blur_shutter = .7; g = M('strand'); m = g.end(g.n('BsdfDiffuse', {'Color': (.55, .4, .25, 1)}).outputs[0])
    def linear(ad): 
        for q in [q for l in ad.action.layers for st in l.strips for bag in st.channelbags for q in bag.fcurves]:
            for p in q.keyframe_points: p.interpolation = 'LINEAR'
    def key(o, path, a, b):
        for f, v in zip((1, 3), (a, b)): setattr(o, path, v); o.keyframe_insert(path, frame=f)
        linear(o.id_data.animation_data)
    o = tufts(s, 'flow', (0, 1.2, .5), m, 60, radius=(.02, .01)).data; n = len(o.points); w = o.attributes.new('velocity', 'FLOAT_VECTOR', 'POINT'); w.data.foreach_set('vector', np.stack([np.arange(n) % 3*2.-2, 0.*np.arange(n), np.full(n, 3.)], 1).astype('f').ravel())
    o = tufts(s, 'turn', (-1.6, 0, 0), m, 60, radius=(.02, .01)); key(o, 'rotation_euler', (0, 0, 0), (.2, .1, .6))
    ng = bpy.data.node_groups.new('bend', 'GeometryNodeTree'); [ng.interface.new_socket('Geometry', in_out=x, socket_type='NodeSocketGeometry') for x in ('INPUT', 'OUTPUT')]; N = ng.nodes.new; L = ng.links.new; a, b, sp, po, xy, cm, ml = [N(t) for t in ('NodeGroupInput', 'NodeGroupOutput', 'GeometryNodeSetPosition', 'GeometryNodeInputPosition', 'ShaderNodeSeparateXYZ', 'ShaderNodeCombineXYZ', 'ShaderNodeMath')]
    ml.operation = 'MULTIPLY'; L(a.outputs[0], sp.inputs[0]); L(sp.outputs[0], b.inputs[0]); L(po.outputs[0], xy.inputs[0]); L(xy.outputs[2], ml.inputs[0]); L(ml.outputs[0], cm.inputs[0]); L(cm.outputs[0], sp.inputs['Offset'])
    for f, v in ((1, -.4), (3, .5)): ml.inputs[1].default_value = v; ml.inputs[1].keyframe_insert('default_value', frame=f)
    linear(ng.animation_data); o = tufts(s, 'bend', (-.5, 0, 0), m, 60, radius=(.03, .01), seed=2); o.modifiers.new('g', 'NODES').node_group = ng
    me = prim('uv_sphere', radius=.3, segments=32, ring_count=16); o = fur(s, 'emitter', me, (.6, 0, .5), (m,), 200); o.shape_key_add(name='Basis'); k = o.shape_key_add(name='wide'); [setattr(k.data[v.index], 'co', v.co*1.5) for v in me.vertices]; o.modifiers.move(0, 0); key(k, 'value', 0., 1.)
    o = points(s, 'points', (1.6, 0, 0), m, 80, (.04, .08)); key(o, 'location', (1.5, 0, 0), (1.8, 0, .2)); return [2]
def hair_motion_thick(): return hair_motion('THICK')
def hair(shape='RIBBONS'):
    """Hair shaders on strands: Principled Hair (Chiang) by melanin and by colour, Hair BSDF, Curves Info, UV and attributes of the strands, particle hair with an image, lamps."""
    s = reset(384, 256, elev=.6); cam(s, (0, -5, 1.6), (0, 0, .5), 42); floor(s); cyc(s, sample_clamp_indirect=0.); s.cycles_curves.shape = shape; k = dict(radius=(.012, .003), length=.9, spread=.3)
    q = M('melanin'); tufts(s, 'melanin', (-1.75, 0, 0), q.end(q.n('BsdfHairPrincipled', {'Melanin': .6, 'Melanin Redness': .7, 'Random Color': .5, 'Random Roughness': .4, 'Roughness': .3, 'Radial Roughness': .35}, model='CHIANG', parametrization='MELANIN').outputs[0]), 250, seed=1, **k)
    q = M('colour'); a = q.n('Attribute', attribute_name='tint'); tufts(s, 'colour', (-.9, 0, 0), q.end(q.n('BsdfHairPrincipled', {'Color': a.outputs['Color'], 'Coat': .4, 'Roughness': .4}, model='CHIANG', parametrization='COLOR').outputs[0]), 250, seed=2, **k)
    q = M('bsdf'); r = q.n('BsdfHair', {'Color': (.8, .6, .4, 1), 'RoughnessU': .2, 'RoughnessV': .6}, component='Reflection'); t = q.n('BsdfHair', {'Color': (.7, .3, .1, 1), 'RoughnessU': .3, 'RoughnessV': .7}, component='Transmission'); h = q.n('HairInfo' if hasattr(bpy.types, 'ShaderNodeHairInfo') else 'CurvesInfo')
    tufts(s, 'bsdf', (0, 0, 0), q.end(q.n('MixShader', {0: h.outputs['Intercept'], 1: r.outputs[0], 2: t.outputs[0]}).outputs[0]), 250, seed=3, **k)
    q = M('info'); h = q.n('HairInfo'); u = q.n('UVMap'); x = q.n('CombineColor', {0: h.outputs['Random'], 1: h.outputs['Length'], 2: h.outputs['Intercept']}); m = q.n('Mix', {0: .5, 6: x.outputs[0], 7: u.outputs[0]}, data_type='RGBA'); d = q.n('BsdfDiffuse', {'Color': m.outputs[2], 'Normal': h.outputs['Tangent Normal']}); w = q.n('Math', {0: h.outputs['Thickness'], 1: 60.}, operation='MULTIPLY'); e = q.n('BsdfGlossy', {'Color': w.outputs[0], 'Roughness': .3})
    tufts(s, 'info', (.9, 0, 0), q.end(q.n('AddShader', {0: d.outputs[0], 1: e.outputs[0]}).outputs[0]), 250, seed=4, **k)
    n = 64; Y, X = np.mgrid[0:n, 0:n]; im = png('hair_uv', np.stack([.2+.7*(X//8 % 2), .3+.5*(Y//8 % 2), np.full((n, n), .3)], -1), 'sRGB'); q = M('fur'); c = q.n('TexImage', {'Vector': q.n('UVMap', uv_map='UVMap').outputs[0]}); c.image = im; b = q.n('BsdfHairPrincipled', {'Color': c.outputs[0]}, model='CHIANG', parametrization='COLOR')
    fur(s, 'fur', prim('uv_sphere', radius=.25, segments=32, ring_count=16, calc_uvs=True), (1.8, 0, .45), (q.end(b.outputs[0]),), 300, 8, .3, radius_scale=.012)
    lamp(s, 'bulb', 'POINT', (.8, -1.6, 1.8), color=(1, .7, .4), energy=60., shadow_soft_size=.1); lamp(s, 'back', 'AREA', (-1, 2.5, 2.2), (0, 0, .4), color=(.6, .75, 1), energy=150., size=1.); return [1]
def hair_thick(): return hair('THICK')
def hair_huang(shape='RIBBONS'):
    """Principled Hair (Huang): round, elliptical, every lobe on its own, seen from near and far."""
    s = reset(384, 256, elev=.6); cam(s, (0, -5, 1.6), (0, 0, .5), 42); floor(s); cyc(s, sample_clamp_indirect=0.); s.cycles_curves.shape = shape; k = dict(length=.9, spread=.3)
    for i, (nm, r, ins) in enumerate((('brown', (.012, .003), {'Melanin': .7}), ('oval', (.012, .003), {'Melanin': .4, 'Aspect Ratio': .5}), ('tubes', (.06, .03), {'Melanin': .3, 'Roughness': .35, 'Random Roughness': .5}), ('tt', (.02, .01), {'Melanin': .2, 'R lobe': 0., 'TRT lobe': 0.}), ('trt', (.02, .01), {'Melanin': .2, 'R lobe': .3, 'TT lobe': 0.}))):
        q = M(nm); tufts(s, nm, (i*.9-1.8, 0, 0), q.end(q.n('BsdfHairPrincipled', {'Roughness': .3, **ins}, model='HUANG', parametrization='MELANIN').outputs[0]), 30 if i == 2 else 200, seed=i+1, radius=r, **k)
    lamp(s, 'bulb', 'POINT', (.8, -1.6, 1.8), color=(1, .7, .4), energy=60., shadow_soft_size=.1); return [1]
def animated():
    """Key frames and drivers on the inputs of nodes: colours, numbers, vectors, group inputs with conversions, emission from zero, cutouts, bump, displacement, glass, fog, subsurface, hair."""
    s = reset(384, 256, elev=.6); cam(s, (0, -6.5, 2.4), (0, 0, .75), 40); floor(s); cyc(s, sample_clamp_indirect=0.)
    def key(x, a, b, p='default_value'):
        for f, v in ((1, a), (3, b)): setattr(x, p, v); x.keyframe_insert(p, frame=f)
    def at(i): return (i % 5*1.15-2.3, i//5*1.5-1., .5)
    def put(i, nm, sh, r=.45): return ball(s, nm, at(i), sh, r, 48)
    q = M('pbr'); b = q.pbr(Base_Color=(.6, .1, .05, 1), Roughness=.1, Coat_Roughness=.2); [key(b.inputs[n], u, v) for n, u, v in (('Base Color', (.6, .1, .05, 1), (.05, .3, .6, 1)), ('Roughness', .1, .6), ('Metallic', 0., .8), ('Coat Weight', 0., .7))]; put(0, 'pbr', q.end(b.outputs[0]))
    q = M('emit'); b = q.pbr(Base_Color=(.2, .2, .2, 1)); b.inputs['Emission Color'].default_value = (1, .5, .2, 1); key(b.inputs['Emission Strength'], 0., 3.); put(1, 'emit', q.end(b.outputs[0]))
    q = M('mapped'); tc = q.n('TexCoord'); mp = q.n('Mapping', {'Vector': tc.outputs['Object']}); key(mp.inputs['Location'], (0, 0, 0), (.3, .1, .7)); key(mp.inputs['Rotation'], (0, 0, 0), (.4, .8, 0)); n = q.n('TexNoise', {'Vector': mp.outputs[0], 'Scale': 4.}, noise_dimensions='4D'); d = n.inputs['W'].driver_add('default_value').driver; d.expression = 'frame*.37'; key(n.inputs['Detail'], 1., 4.5); bp = q.n('Bump', {'Height': n.outputs[0], 'Distance': .1}); key(bp.inputs['Strength'], .1, .9); put(2, 'mapped', q.end(q.pbr(Base_Color=n.outputs[1], Normal=bp.outputs[0]).outputs[0]))
    q = M('cutout'); w = q.n('TexWave', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 2.}); g = q.n('Math', {0: w.outputs[1]}, operation='GREATER_THAN'); key(g.inputs[1], .2, .6); t = q.n('BsdfTransparent'); put(3, 'cutout', q.end(q.n('MixShader', {0: g.outputs[0], 1: t.outputs[0], 2: q.pbr(Base_Color=(.3, .5, .1, 1)).outputs[0]}).outputs[0]))
    q = M('faded'); b = q.pbr(Base_Color=(.5, .4, .1, 1)); key(b.inputs['Alpha'], 1., .35); put(4, 'faded', q.end(b.outputs[0]))
    q = M('glass'); b = q.n('BsdfGlass', {'IOR': 1.45}); key(b.inputs['Color'], (1, 1, 1, 1), (.4, .8, .5, 1)); key(b.inputs['Roughness'], 0., .3); put(5, 'glass', q.end(b.outputs[0]))
    q = M('displaced'); n = q.n('TexNoise', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 3.}); d = q.n('Displacement', {'Height': n.outputs[0], 'Midlevel': .5}); key(d.inputs['Scale'], .1, .6); q.nt.links.new(d.outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'BOTH'; put(6, 'displaced', q.end(q.pbr(Base_Color=(.4, .35, .3, 1)).outputs[0]), .35)
    q = M('fog'); v = q.n('VolumePrincipled'); key(v.inputs['Density'], .5, 5.); key(v.inputs['Color'], (.8, .8, .8, 1), (.9, .4, .2, 1)); q.nt.links.new(v.outputs[0], q.out.inputs['Volume']); put(7, 'fog', q.m)
    ng = bpy.data.node_groups.new('grouped', 'ShaderNodeTree'); [ng.interface.new_socket(a, in_out=x, socket_type='NodeSocket'+t) for a, x, t in (('Tint', 'INPUT', 'Color'), ('Amount', 'INPUT', 'Float'), ('Color', 'OUTPUT', 'Color'))]; a = ng.nodes.new('NodeGroupInput'); e = ng.nodes.new('NodeGroupOutput'); mx = ng.nodes.new('ShaderNodeMix'); mx.data_type = 'RGBA'; ng.links.new(a.outputs['Amount'], mx.inputs[0]); ng.links.new(a.outputs['Tint'], mx.inputs[6]); ng.links.new(a.outputs['Amount'], mx.inputs[7]); ng.links.new(mx.outputs[2], e.inputs[0])
    q = M('group'); g = q.nt.nodes.new('ShaderNodeGroup'); g.node_tree = ng; key(g.inputs['Tint'], (.7, .2, .1, 1), (.1, .2, .7, 1)); key(g.inputs['Amount'], .1, .5); r = q.n('RGB'); key(r.outputs[0], (.9, .9, .9, 1), (.4, .9, .5, 1)); m = q.n('Mix', {6: g.outputs[0], 7: r.outputs[0]}, data_type='RGBA', blend_type='MULTIPLY'); key(m.inputs[0], .2, 1.); put(8, 'group', q.end(q.pbr(Base_Color=m.outputs[2]).outputs[0]))
    q = M('skin'); b = q.pbr(Base_Color=(.8, .5, .4, 1)); key(b.inputs['Subsurface Weight'], 0., 1.); b.inputs['Subsurface Radius'].default_value = (1, .4, .2); key(b.inputs['Subsurface Scale'], .05, .3); put(9, 'skin', q.end(b.outputs[0]))
    k = s.world.node_tree.nodes['Sky Texture']; key(k, .7, .35, 'sun_elevation'); key(k, 2.4, 2.9, 'sun_rotation'); key(s.world.node_tree.nodes['Background'].inputs['Strength'], .1, .16)
    q = M('strand'); b = q.n('BsdfHairPrincipled', model='CHIANG', parametrization='MELANIN'); key(b.inputs['Melanin'], .2, .9); key(b.inputs['Roughness'], .2, .5); tufts(s, 'tuft', (0, -1.8, 0), q.end(b.outputs[0]), 150, radius=(.012, .003), length=.6, spread=.4); return [1, 3]
def sequences():
    """Image sequences: colour, cutout, light, displacement and the environment, every node with its own range of frames."""
    s = reset(384, 256, sky=False); cam(s, (0, -6, 2.2), (0, 0, .7), 40); floor(s); n = 128; Y, X = np.mgrid[0:n, 0:n]/n; W = s.world.node_tree
    def seq(name, f, cs='sRGB'):
        for i in range(1, 6): bpy.data.images.remove(png(f'{name}_{i:03d}', f(i), cs))
        im = bpy.data.images.load(os.path.join(TEX, name+'_001.png')); im.colorspace_settings.name = cs; im.source = 'SEQUENCE'; return im
    def tex(q, im, start=1, n=5, offset=0, cyclic=False, kind='TexImage', **k):
        t = q.n(kind, k); t.image = im; u = t.image_user; u.frame_start, u.frame_duration, u.frame_offset, u.use_cyclic = start, n, offset, cyclic; return t
    A = seq('seq_color', lambda i: np.stack([.1+.8*((X*(2+i)).astype(int) % 2), .15*i+0*X, .1+.8*Y], -1)); B = seq('seq_ring', lambda i: np.repeat(np.clip((.12+.05*i-np.abs(np.hypot(X-.5, Y-.5)-.06*i))*12, 0, 1)[..., None], 4, 2)); H = seq('seq_height', lambda i: np.repeat((.5+.5*np.sin(X*6*i)*np.cos(Y*12))[..., None], 3, 2), 'Non-Color')
    def card(nm, sh, x, z=.8): return obj(s, nm, prim('plane', size=1.3, calc_uvs=True), (x, 0, z), (1.35, 0, 0), mat=sh)
    q = M('colour'); card('colour', q.end(q.pbr(Base_Color=tex(q, A).outputs[0], Roughness=.6).outputs[0]), -2.1)
    q = M('cut'); t = tex(q, B, start=-1, n=5); g = q.n('Math', {0: t.outputs[1], 1: .5}, operation='GREATER_THAN'); card('cut', q.end(q.n('MixShader', {0: g.outputs[0], 1: q.n('BsdfTransparent').outputs[0], 2: q.pbr(Base_Color=(.6, .3, .1, 1)).outputs[0]}).outputs[0]), -.7)
    q = M('screen'); card('screen', q.end(q.n('Emission', {'Color': tex(q, A, offset=1, n=2, cyclic=True).outputs[0], 'Strength': 1.5}).outputs[0]), .7)
    q = M('relief'); d = q.n('Displacement', {'Height': tex(q, H, offset=2, n=3).outputs[0], 'Scale': .25}); q.nt.links.new(d.outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'BOTH'; g = prim('grid', size=1.3, x_subdivisions=48, y_subdivisions=48, calc_uvs=True); shade(g, True); obj(s, 'relief', g, (2.1, 0, .8), (1.35, 0, 0), mat=q.end(q.pbr(Base_Color=(.4, .45, .5, 1)).outputs[0]))
    E = seq('seq_sky', lambda i: np.stack([.2+.6*(np.abs(X-.15*i) < .08), .3+.4*Y, .35+.1*i*Y], -1)); w = M.__new__(M); w.nt = W; b = W.nodes['Background']; t = tex(w, E, kind='TexEnvironment'); W.links.new(t.outputs[0], b.inputs[0]); b.inputs['Strength'].default_value = 1.; return [1, 3]
def collections():
    """Objects that only exist in an instanced collection: their render settings count, not those of the viewport."""
    s = reset(384, 256); cam(s, (0, -7, 2.6), (0, 0, .7), 40); floor(s); co = bpy.data.collections.new('Library')
    q = M('shell'); m = q.end(q.pbr(Base_Color=(.55, .22, .1, 1), Roughness=.4).outputs[0]); q = M('leafy'); h = q.end(q.pbr(Base_Color=(.12, .4, .15, 1), Roughness=.6).outputs[0])
    o = obj(s, 'smooth', prim('cube', size=1.2), (-1.8, 0, .7), mat=m, col=co); d = o.modifiers.new('sub', 'SUBSURF'); d.levels = 0; d.render_levels = 3
    o = obj(s, 'unseen', prim('monkey', size=.7), (0, 0, .7), mat=h, col=co); o.hide_viewport = True                   # hidden in the viewport, rendered
    o = obj(s, 'gone', prim('cube', size=1), (0, -1.5, .5), mat=h, col=co); o.hide_render = True                       # shown in the viewport, not rendered
    o = obj(s, 'row', prim('cube', size=.35), (1.3, 0, .3), mat=m, col=co); d = o.modifiers.new('row', 'ARRAY'); d.count = 4; d.show_viewport = False
    o = obj(s, 'furry', prim('uv_sphere', segments=16, ring_count=8, radius=.35), (1.9, 0, 1.3), mat=h, col=co); p = o.modifiers.new('fur', 'PARTICLE_SYSTEM').particle_system.settings; p.type = 'HAIR'; p.count = 300; p.hair_length = .25; p.child_type = 'SIMPLE'; p.child_percent = 0; p.rendered_child_count = 6
    for i, (x, a) in enumerate(((0, 0), (.6, .5))): e = bpy.data.objects.new(f'copy{i}', None); e.instance_type = 'COLLECTION'; e.instance_collection = co; e.location = (x, i*2.6, 0); e.rotation_euler = (0, 0, a); s.collection.objects.link(e)
    return [1]
def no_uv():
    """Normal maps on meshes without a UV map: Cycles makes tangents up from the Generated coordinates. Also a deforming one, and a map name that does not exist."""
    s = reset(384, 256); cam(s, (0, -6.5, 2.6), (0, 0, .7), 40); floor(s); n = 128; Y, X = np.mgrid[0:n, 0:n]/n; a = .5*np.cos(X*2*np.pi*8); b = .5*np.sin(Y*2*np.pi*8); im = png('ripples', np.stack([.5+.5*a, .5+.5*b, np.sqrt(np.clip(1-a*a-b*b, 0, 1))*.5+.5], -1), 'Non-Color')
    def mat(name, uv='', **k): q = M(name); t = q.n('TexImage', {'Vector': q.n('TexCoord').outputs['Object']}, projection='BOX', projection_blend=.2); t.image = im; q.nt.nodes; return q.end(q.pbr(Roughness=.3, Normal=q.n('NormalMap', {'Color': t.outputs[0]}, uv_map=uv).outputs[0], **k).outputs[0])
    A = mat('plain', Base_Color=(.5, .2, .1, 1)); B = mat('named', 'nowhere', Base_Color=(.1, .3, .5, 1)); g = prim('monkey', size=1.5); shade(g, True); h = prim('cube', size=1); v = np.empty(24, 'f'); h.vertices.foreach_get('co', v); v = v.reshape(8, 3)+(.6, -.3, .2); h.vertices.foreach_set('co', v.ravel().astype('f')); h.update()
    obj(s, 'head', g, (-1.9, 0, .9), (0, 0, .4), mat=A); obj(s, 'offset cube', h, (-.9, .3, .4), (0, 0, .5), (1, .7, 1.2), mat=A); obj(s, 'slab', prim('cube', size=1), (0, -1.6, .2), (0, 0, .2), (3, .8, .3), mat=B)
    t = prim('torus', major_radius=.6, minor_radius=.25); shade(t, True); o = obj(s, 'bent', t, (1.9, 0, .8), (1.2, 0, 0), mat=A); d = o.modifiers.new('bend', 'SIMPLE_DEFORM'); d.deform_method = 'BEND'
    for f, a in ((1, .2), (3, 1.4)): d.angle = a; d.keyframe_insert('angle', frame=f)
    for o in s.objects:
        if o.type == 'MESH' and o.name in ('head', 'offset cube', 'slab', 'bent'):
            while o.data.uv_layers: o.data.uv_layers.remove(o.data.uv_layers[0])
    return [1, 3]
def covers():
    """Lamps and sky behind what only some rays see: layered cards with a patterned alpha, and a ceiling that casts no shadow under two suns and a lamp. What a reflected ray cannot reach is weighted by how Cycles picks its lights."""
    s = reset(384, 256, elev=.5); cyc(s, blur_glossy=0., sample_clamp_indirect=0., transparent_max_bounces=8); cam(s, (0, -7, 2.2), (0, 0, 1.), 38); floor(s); [setattr(k, 'sun_disc', False) if k.type == 'TEX_SKY' else setattr(k.inputs['Strength'], 'default_value', .3) for k in s.world.node_tree.nodes if k.type in ('TEX_SKY', 'BACKGROUND')]; n = 128; Y, X = np.mgrid[0:n, 0:n]/n; im = png('cover_alpha', np.repeat((.15+.8*(.5+.5*np.sin(X*25)*np.sin(Y*25)))[..., None], 3, 2), 'Non-Color')
    q = M('card'); t = q.n('TexImage', {'Vector': q.n('UVMap', uv_map='UVMap').outputs[0]}); t.image = im; card = q.end(q.pbr(Base_Color=(.4, .35, .3, 1), Roughness=.6, Metallic=.4, Alpha=t.outputs[0]).outputs[0]); pl = prim('plane', size=2.4, calc_uvs=True)
    for i in range(3): obj(s, f'card{i}', pl, (-2., .5+.12*i, 1.25), (math.pi/2, 0, .1*i), mat=card)
    q = M('wall'); w = q.end(q.pbr(Base_Color=(.5, .5, .5, 1), Roughness=.8).outputs[0]); obj(s, 'wall', prim('plane', size=3), (-2., 1.1, 1.5), (math.pi/2, 0, 0), mat=w)
    for i, r in enumerate((.2, .35, .6)): q = M(f'ball{i}'); ball(s, f'ball{i}', (.4+1.3*i, 0, .55), q.end(q.pbr(Base_Color=(.05, .05, .06, 1), Roughness=r).outputs[0]), .55, 48)
    q = M('ceiling'); o = obj(s, 'ceiling', prim('plane', size=16), (3.6, 0, 4.), mat=q.end(q.pbr(Base_Color=(.2, .25, .35, 1), Roughness=1.).outputs[0])); o.visible_shadow = False
    lamp(s, 'sun a', 'SUN', (0, 0, 9), (.5, .35, 0), (1, .8, .6), 8.4, angle=.12); lamp(s, 'sun b', 'SUN', (0, 0, 9), (-.4, .2, 0), (.6, .7, 1), 3., angle=.2)
    lamp(s, 'point', 'POINT', (-2.6, -1.6, 2.2), (0, 0, 0), (1, .5, .3), 360., shadow_soft_size=.25); lamp(s, 'spot', 'SPOT', (1.5, -2.5, 3.), (.7, 0, 0), (.5, 1, .7), 720., shadow_soft_size=.15); return [1]
def simplify():
    """Simplify: subdivisions, child particles and image sizes with a limit, objects outside of the picture or far away left out (also from shadows and reflections)."""
    s = reset(320, 240, elev=.6); c = cam(s, (0, -6, 1.8), (0, 0, .8), 40); floor(s); n = 300; Y, X = np.mgrid[0:n*2//3, 0:n]; a = np.stack([.1+.8*((X//3+Y//3) % 2), .5+.4*np.sin(X/2.), .2+.6*Y/Y.max(), .25+.75*(X//20 % 2)], -1)
    r = s.render; r.use_simplify = True; r.simplify_subdivision_render = 1; r.simplify_child_particles_render = .3; cyc(s, texture_limit_render='128', use_camera_cull=True, camera_cull_margin=.05, use_distance_cull=True, distance_cull_margin=9.)
    for i, (nm, im) in enumerate((('straight', png('limit_alpha', a, 'sRGB')), ('data', png('limit_data', a[..., :3], 'Non-Color')))):
        q = M(nm); t = q.n('TexImage', {'Vector': q.n('UVMap', uv_map='UVMap').outputs[0]}, interpolation='Closest' if i else 'Linear'); t.image = im; b = q.pbr(Base_Color=t.outputs[0], Roughness=.6); i or q.nt.links.new(t.outputs[1], b.inputs['Alpha']); me = prim('plane', size=1.5, calc_uvs=True); obj(s, nm, me, (i*1.7-.8, .4, .9), (1.3, 0, 0), mat=q.end(b.outputs[0])).cycles.use_camera_cull = True
    q = M('mirror'); mm = q.end(q.pbr(Base_Color=(.9, .9, .9, 1), Metallic=1., Roughness=.05).outputs[0]); obj(s, 'mirror', prim('plane', size=3), (0, 2.6, 1.5), (math.pi/2, 0, 0), mat=mm)
    q = M('glow'); gl = q.end(q.n('Emission', {'Color': (1, .5, .2, 1), 'Strength': 2.}).outputs[0]); q = M('red'); rd = q.end(q.pbr(Base_Color=(.6, .1, .08, 1), Roughness=.5).outputs[0]); cube = prim('cube', size=.8)
    for nm, at, m, k in (('behind', (.6, -8.5, 1.6), rd, 1), ('behind kept', (-1., -8.5, 1.6), rd, 0), ('left', (-4.2, .4, 1.), gl, 1), ('edge', (2.75, -.2, .5), rd, 1), ('far', (2., 9., 1.), rd, 2), ('far kept', (-2.6, 9., 1.4), rd, 0), ('both', (2.9, 5., 1.6), rd, 3)):
        o = obj(s, nm, cube.copy(), at, (0, 0, .4), mat=m); o.cycles.use_camera_cull = bool(k & 1); o.cycles.use_distance_cull = bool(k & 2)
    o = obj(s, 'subdivided', prim('cube', size=.8), (-2.1, -.5, .45), mat=rd); m = o.modifiers.new('s', 'SUBSURF'); m.levels = m.render_levels = 4
    fur(s, 'fur', prim('uv_sphere', radius=.22, segments=32, ring_count=16), (.1, -1.2, .35), (rd,), 150, 20, .25)
    from mathutils import Euler
    c.keyframe_insert('rotation_euler', frame=1); e = c.rotation_euler; c.rotation_euler = Euler((e.x, e.y, e.z+.35)); c.keyframe_insert('rotation_euler', frame=2); return [1, 2]
def worn(q, a, b, lo=.46, hi=.56, src=None, **k):
    """Two colours by Pointiness, the usual way to show worn edges."""
    c = q.n('ValToRGB', {0: src or q.n('NewGeometry').outputs['Pointiness']}); e = c.color_ramp.elements; e[0].position, e[1].position = lo, hi; e[0].color, e[1].color = (*a, 1), (*b, 1); return q.pbr(Base_Color=c.outputs[0], **k)
def rough(name, n=20, k=.09, seed=3, **q):
    """A ball with bumps: Pointiness differs from vertex to vertex."""
    g = prim('ico_sphere', subdivisions=4, radius=.6, **q); v = np.empty(len(g.vertices)*3, 'f'); g.vertices.foreach_get('co', v); v = v.reshape(-1, 3); r = np.random.default_rng(seed); d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1)[:, None]; u = v/np.linalg.norm(v, axis=1)[:, None]; v = v*(1+k*np.cos(np.arccos(np.clip(u@d.T, -1, 1))*9).sum(1)/3)[:, None]; g.vertices.foreach_set('co', v.ravel().astype('f')); shade(g, True); g.name = name; return g
def pointiness():
    """Geometry > Pointiness: smooth, flat and split meshes, copies, modifiers, bump and cut-outs made of it, displacement that reads it."""
    s = reset(480, 320, elev=.7); cam(s, (0, -8.5, 3.2), (0, 0, .75), 42); floor(s); A, B = (.10, .16, .22), (.75, .55, .30)
    q = M('worn'); m = q.end(worn(q, A, B, Roughness=.5).outputs[0]); h = prim('monkey', size=1.3); shade(h, True); obj(s, 'head', h, (-3., .2, .8), (-.2, 0, .3), mat=m)
    g = rough('stone'); obj(s, 'stone', g, (-1.6, .4, .6), mat=m); obj(s, 'stone copy', g, (-1.75, -1.3, .3), (.4, .2, 1), (.6, .4, .4), mat=m)
    v, f = [], []                                                             # every face has its own vertices; two pyramids tip to tip, whose normals cancel out
    e = prim('cube', size=.9); bm = [[tuple(e.vertices[i].co) for i in p.vertices] for p in e.polygons]
    for c in bm: b = len(v); v += c; f.append(tuple(range(b, b+4)))
    for z in (.45, -.45): b = len(v); v += [(0, 0, .95), *((x, y, .95+z) for x, y in ((-.35, -.35), (.35, -.35), (.35, .35), (-.35, .35)))]; f += [(b, b+1+i, b+1+(i+1) % 4) if z < 0 else (b, b+1+(i+1) % 4, b+1+i) for i in range(4)]
    me = bpy.data.meshes.new('split'); me.from_pydata(v, [], f); q = M('named'); obj(s, 'split', me, (0, .6, .46), (0, 0, .5), mat=q.end(worn(q, (.05, .3, .1), (.9, .8, .3), .60, .70, q.n('Attribute', attribute_name='pointiness').outputs['Fac'], Roughness=.6).outputs[0]))
    q = M('bumpy'); w = q.n('MapRange', {0: q.n('NewGeometry').outputs['Pointiness'], 1: .4, 2: .6}); obj(s, 'bumpy', rough('bumpy', 30, .04, 5), (1.5, .4, .6), mat=q.end(q.pbr(Base_Color=(.5, .2, .12, 1), Roughness=.35, Normal=q.n('Bump', {'Height': w.outputs[0], 'Distance': .08, 'Strength': .8}).outputs[0]).outputs[0]))
    q = M('holes'); w = q.n('Math', {0: q.n('NewGeometry').outputs['Pointiness'], 1: .485}, operation='GREATER_THAN'); obj(s, 'holes', rough('holes', 24, .08, 7), (2.95, .4, .6), mat=q.end(q.n('MixShader', {0: w.outputs[0], 1: q.n('BsdfTransparent').outputs[0], 2: q.pbr(Base_Color=(.2, .45, .15, 1), Roughness=.7).outputs[0]}).outputs[0]))
    q = M('swollen'); d = q.n('Displacement', {'Height': q.n('NewGeometry').outputs['Pointiness'], 'Midlevel': .5, 'Scale': .8}); q.nt.links.new(d.outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'DISPLACEMENT'; obj(s, 'swollen', rough('swollen', 18, .05, 9), (.1, -1.3, .45), sc=(.7, .7, .7), mat=q.end(worn(q, A, B, Roughness=.5).outputs[0]))
    for i, k in enumerate(('BEVEL', 'SUBSURF')): e = prim('cube' if k == 'BEVEL' else 'monkey', size=.9); shade(e, bool(i)); o = obj(s, 'made '+k.lower(), e, (1.4+1.4*i, -1.4, .5), (-.3*i, 0, .3), mat=m); d = o.modifiers.new('d', k); setattr(d, *(('width', .12) if k == 'BEVEL' else ('render_levels', 2)))
    return [1]
def pointiness_moves():
    """Pointiness of meshes that change their shape: it is made again for every frame, from the shape in its middle, also with motion blur. Cut-outs and displacement that read it."""
    s = reset(384, 256, elev=.7); cam(s, (0, -7, 2.4), (0, 0, .7), 42); floor(s); s.render.use_motion_blur = True; s.render.motion_blur_shutter = .5; A, B = (.10, .16, .22), (.8, .5, .25)
    q = M('worn'); m = q.end(worn(q, A, B, Roughness=.5).outputs[0]); q = M('holes'); w = q.n('Math', {0: q.n('NewGeometry').outputs['Pointiness'], 1: .49}, operation='GREATER_THAN'); h = q.end(q.n('MixShader', {0: w.outputs[0], 1: q.n('BsdfTransparent').outputs[0], 2: q.pbr(Base_Color=(.2, .45, .15, 1), Roughness=.7).outputs[0]}).outputs[0])
    q = M('swollen'); d = q.n('Displacement', {'Height': q.n('NewGeometry').outputs['Pointiness'], 'Midlevel': .5, 'Scale': .7}); q.nt.links.new(d.outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'DISPLACEMENT'; d = q.end(worn(q, (.3, .05, .05), (.8, .75, .6), Roughness=.5).outputs[0])
    for i, (nm, mt) in enumerate((('waves', m), ('waves cut', h), ('waves moved', d))):
        o = obj(s, nm, rough(nm, 12, .05, 11+i), (1.7*i-1.7, 0, .75), mat=mt); a = rough(nm+' to', 26, .16, 21+i); o.shape_key_add(name='rest'); k = o.shape_key_add(name='bumps'); v = np.empty(len(a.vertices)*3, 'f'); a.vertices.foreach_get('co', v); k.points.foreach_set('co', v); bpy.data.meshes.remove(a)
        for f, x in ((1, 0.), (4, 1.)): k.value = x; k.keyframe_insert('value', frame=f)
    return [1, 3]
def hdri(name, w, sun, deg, peak):
    """A panorama (EXR, 32 bit) of a dim sky with a small, very bright sun: it falls to 1/e in deg degrees."""
    import OpenImageIO as oiio
    h = w//2; el = (.5-(np.arange(h)+.5)/h)*math.pi; ph = math.pi-2*math.pi*(np.arange(w)+.5)/w; a = np.empty((h, w, 3), 'f4'); a[:] = (np.array((.035, .05, .08))*(.4+.6*np.abs(np.sin(el)))[:, None])[:, None]
    e, r = sun; c = np.sin(el)[:, None]*math.sin(e)+np.cos(el)[:, None]*math.cos(e)*np.cos(ph-r); k = np.exp(-np.degrees(np.arccos(np.clip(c, -1, 1)))/deg)*peak; a += (k*(k > 1e-4))[..., None]*np.array((1., .85, .6), 'f4')
    p = os.path.join(TEX, name+'.exr'); o = oiio.ImageOutput.create(p); d = oiio.ImageSpec(w, h, 3, 'float'); d.attribute('compression', 'zip'); o.open(p, d); o.write_image(a); o.close(); return bpy.data.images.load(p)
def sky_photo(w, deg, peak, turn=0.):
    """A pool under a photographed sky: nearly all of the light comes from a sun of a few texels."""
    s = reset(256, 160, sky=False); cyc(s, sample_clamp_indirect=3.); cam(s, (0, -9, 4.5), (0, 1.5, 0), 35); W = M.__new__(M); W.nt = s.world.node_tree; b = W.nt.nodes['Background']; b.inputs['Strength'].default_value = .5
    v = W.n('Mapping', {'Vector': W.n('TexCoord').outputs['Generated']}); v.inputs['Rotation'].default_value = (0, 0, turn); t = W.n('TexEnvironment', {'Vector': v.outputs[0]}); t.image = hdri(f'sky_{w}_{int(peak)}', w, (math.radians(27), math.radians(90)+turn), deg, peak); W.nt.links.new(t.outputs[0], b.inputs[0])
    q = M('sea'); n = q.n('TexNoise', {'Vector': q.n('NewGeometry').outputs['Position'], 'Scale': 2., 'Detail': 3.}); obj(s, 'sea', prim('plane', size=60), mat=q.end(q.pbr(Base_Color=(.02, .05, .06, 1), Roughness=.3, IOR=1.333, Normal=q.n('Bump', {'Height': n.outputs[0], 'Distance': .03}).outputs[0]).outputs[0]))
    q = M('buoy'); ball(s, 'buoy', (1.8, 0, .5), q.end(q.pbr(Base_Color=(.7, .3, .1, 1), Roughness=.5).outputs[0]), .6); return [1]
def sky_things():
    """CG on a floor and on a shadow catcher under a photographed sky with a tiny, very bright sun, Clamping > Indirect 4: how much is cut off the sun in a mirror depends on the probabilities of the map, so they are those of Cycles."""
    s = reset(360, 220, sky=False); W = M.__new__(M); W.nt = s.world.node_tree; b = W.nt.nodes['Background']; b.inputs['Strength'].default_value = .5; t = W.n('TexEnvironment'); t.image = hdri('sky_4096_140000', 4096, (math.radians(35), math.radians(110)), .08, 1.4e5); W.nt.links.new(t.outputs[0], b.inputs[0])
    cam(s, (0, -7, 2.8), (0, 0, .5), 38); rgba(); floor(s); catch_floor(s, 3., name='ground', z=.001); s.objects['ground'].location.x = 2.; catch_things(s); return [1]
def sky_bright():
    """A sun brighter than a half float can hold."""
    return sky_photo(4096, .05, 1e6)
def sky_large():
    """A panorama of 8192 x 4096 with a sun of a few texels, turned."""
    return sky_photo(8192, .025, 6e4, .3341)
def sky_rays():
    """The sun of a photographed sky is only there for glossy rays, next to lamps: how bright its reflection is depends on how Cycles samples the world."""
    r = sky_photo(4096, .1, 3e4); s = bpy.context.scene; W = M.__new__(M); W.nt = s.world.node_tree; b = W.nt.nodes['Background']; t = next(n for n in W.nt.nodes if n.type == 'TEX_ENVIRONMENT'); lp = W.n('LightPath'); b.inputs['Strength'].default_value = 1.
    k = W.n('MixRGB', {0: lp.outputs['Is Glossy Ray'], 1: (.02, .02, .02, 1), 2: (1, 1, 1, 1)}); W.nt.links.new(W.n('MixRGB', {0: 1., 1: t.outputs[0], 2: k.outputs[0]}, blend_type='MULTIPLY').outputs[0], b.inputs[0])
    for i, e in enumerate((300., 900.)): lamp(s, f'deck{i}', 'AREA', (-5+9*i, 2, 3), (.3, 0, 0), (1, .9, .8), e, shape='RECTANGLE', size=3.).data.size_y = 1.
    return r
def black_picture(name='black', lit=None):
    """A panorama of a dark studio: exactly 0 below the horizon, at the top and in a band between, elsewhere a dim wall and two soft boxes. lit: exactly 0 but for these texels."""
    import OpenImageIO as oiio
    h, w = 256, 512; a = np.zeros((h, w, 3), 'f4'); a[20:h//2] = (.05, .06, .08); a[60:84] = 0; a[30:60, 40:120] = (6., 5.2, 4.2); a[88:110, 300:420] = (1.5, 2.2, 3.); a[100:h//2, 200:260] = 0
    if lit: a[:] = 0; a[lit] = 400.
    if name == 'black_neg': a[140:175, 80:420] = (-.3, -.15, -.45); a[30:60, 300:330] = -2.   # Cycles takes texels below 0 (light.cpp: average(fabs(colour)))
    p = os.path.join(TEX, name+'.exr'); o = oiio.ImageOutput.create(p); d = oiio.ImageSpec(w, h, 3, 'float'); d.attribute('compression', 'zip'); o.open(p, d); o.write_image(a); o.close(); return bpy.data.images.load(p)
def black_world(rays, *picture):
    """Balls over nothing and an object without a shadow, so that the engine samples the world as Cycles does. Rays that leave where the picture is black still find light there: a sun lamp from below, or another sky for glossy rays."""
    s = reset(300, 200, sky=False); cyc(s, sample_clamp_indirect=0); cam(s, (0, -7, .6), (0, 0, .3), 38); W = M.__new__(M); W.nt = s.world.node_tree; b = W.nt.nodes['Background']; b.inputs['Strength'].default_value = 1.; t = W.n('TexEnvironment'); t.image = black_picture(*picture); c = t.outputs[0]
    if rays: c = W.n('MixRGB', {0: W.n('LightPath').outputs['Is Glossy Ray'], 1: c, 2: (.25, .5, .2, 1)}).outputs[0]
    W.nt.links.new(c, b.inputs[0])
    for i, (nm, k) in enumerate((('white', dict(Base_Color=(.7, .7, .7, 1), Roughness=1., Specular_IOR_Level=0.)), ('rough', dict(Base_Color=(.9, .8, .6, 1), Roughness=.6, Metallic=1.)), ('metal', dict(Base_Color=(.9, .9, .9, 1), Roughness=.25, Metallic=1.)), ('plastic', dict(Base_Color=(.05, .2, .5, 1), Roughness=.3)))): q = M(nm); ball(s, nm, (i*1.35-2., 0, .9-.5*(i % 2)), q.end(q.pbr(**k).outputs[0]), .62)
    q = M('red'); o = obj(s, 'cube', prim('cube', size=.7), (.1, -.9, -.7), (.4, .3, .5), mat=q.end(q.pbr(Base_Color=(.6, .08, .05, 1), Roughness=.6).outputs[0])); o.visible_shadow = False
    if not rays: lamp(s, 'below', 'SUN', (0, 0, -5), (math.radians(150), 0, .5), color=(1, .7, .4), energy=1.5, angle=math.radians(25))
    return [1]
def black_sky(): return black_world(False)
def black_rays(): return black_world(True)
def black_spot():
    """One light of 10 x 4 texels: Cycles samples the world more finely than the picture is."""
    return black_world(True, 'black_spot', np.s_[40:44, 100:110])
def black_neg():
    """The studio with texels below 0, in a band below the horizon and next to a soft box: Cycles draws such a picture, the light there takes away."""
    return black_world(True, 'black_neg')
def black_neg_plain():
    """The same picture for all rays: the map is the mean of its texels."""
    return black_world(False, 'black_neg')
def foliage(at=(0, 0), limit=32):
    """A dense ball of alpha mapped leaves that fills the picture: Principled + Translucent with a normal map, under a sun, an area lamp and a sky that glossy rays see differently."""
    s = reset(192, 160, sky=False); cam(s, (0, -2.7, 1.6), (0, 0, 1.4), 60); cyc(s, max_bounces=8, transmission_bounces=8, transparent_max_bounces=limit, sample_clamp_indirect=3., blur_glossy=1.); n = 256; Y, X = np.mgrid[0:n, 0:n]/(n-1.)
    W = M.__new__(M); W.nt = s.world.node_tree; b = W.nt.nodes['Background']; b.inputs['Color'].default_value = (.8, .9, 1.1, 1); b.inputs['Strength'].default_value = 1.6; b2 = W.n('Background', {'Color': (1.2, 1.6, 2.2, 1)}); W.nt.links.new(W.n('MixShader', {0: W.n('LightPath').outputs['Is Glossy Ray'], 1: b.outputs[0], 2: b2.outputs[0]}).outputs[0], next(x for x in W.nt.nodes if x.type == 'OUTPUT_WORLD').inputs[0])
    a = np.clip(.5-30*(np.abs(X-.5)-.34*np.sin(np.pi*Y)**.8*(1-.35*Y)), 0, 1); vein = np.clip(1-np.abs(X-.5)*50, 0, 1)+np.clip(1-np.abs((Y*9-np.abs(X-.5)*9) % 1-.5)*14, 0, 1)*.5; nz = smooth_noise(n, 12); gy, gx = np.gradient(vein*.02+nz*.03); nn = np.stack([-gx*n*.5, -gy*n*.5, np.ones_like(gx)], -1); nn /= np.linalg.norm(nn, axis=-1, keepdims=True)
    q = M('foliage'); uv = q.n('TexCoord').outputs['UV']; tex = lambda t: (lambda x: (setattr(x, 'image', t), x.outputs[0])[1])(q.n('TexImage', {'Vector': uv})); hs = q.n('HueSaturation', {'Color': tex(png('foliage_color', np.stack([.30+.2*vein+.1*nz, .50+.2*vein+.1*nz, .16+.1*nz], -1).clip(0, 1), 'sRGB'))}); q.nt.links.new(q.n('MapRange', {0: q.n('NewGeometry').outputs['Random Per Island'], 3: .8, 4: 1.2}).outputs[0], hs.inputs['Value'])
    al = tex(png('foliage_alpha', np.repeat(a[..., None], 3, 2), 'sRGB')); no = q.n('NormalMap', {'Color': tex(png('foliage_normal', nn*.5+.5, 'Non-Color'))}).outputs[0]; pb = q.n('BsdfPrincipled', {'Base Color': hs.outputs[0], 'Roughness': .55, 'IOR': 1.45, 'Specular IOR Level': .2, 'Alpha': al, 'Normal': no}, distribution='GGX')
    mt = q.end(q.n('AddShader', {0: q.n('MixShader', {0: q.n('Math', {0: al, 1: .45}, operation='MULTIPLY').outputs[0], 2: q.n('BsdfTranslucent', {'Color': hs.outputs[0], 'Normal': no}).outputs[0]}).outputs[0], 1: pb.outputs[0]}).outputs[0]); v, f, u = [], [], []; R1 = np.random.default_rng(9)
    for i in range(2600):
        o = R1.normal(size=3); p = o*(.35+.75*R1.random()**.5)/np.linalg.norm(o)+[0, 0, 1.4]; ax = np.linalg.qr(R1.normal(size=(3, 3)))[0]; z = R1.uniform(.12, .2); b = len(v); v += [tuple(p+z*(ax[0]*(x/2-.5)+ax[1]*(y/2)+ax[2]*.3*((y/2)**2+.5*abs(x-1)))) for y in range(3) for x in range(3)]
        for y in range(2):
            for x in range(2): f.append((b+y*3+x, b+y*3+x+1, b+y*3+x+4, b+y*3+x+3)); u += [(x/2, y/2), ((x+1)/2, y/2), ((x+1)/2, (y+1)/2), (x/2, (y+1)/2)]
    me = bpy.data.meshes.new('foliage'); me.from_pydata(v, [], f); me.uv_layers.new(name='UVMap').uv.foreach_set('vector', np.array(u, 'f').ravel()); shade(me, True); obj(s, 'foliage', me, mat=mt); g = M('ground'); obj(s, 'ground', prim('plane', size=30), mat=g.end(g.pbr(Base_Color=(.2, .19, .18, 1), Roughness=.9).outputs[0]))
    lamp(s, 'sun', 'SUN', (0, 0, 5), (math.radians(48), 0, math.radians(-50)), color=(1, .96, .9), energy=3., angle=.07); lamp(s, 'deck', 'AREA', (40, 30, 9), (0, 0, .3), (1, .98, .95), 6000., shape='RECTANGLE', size=45.).data.size_y = 17.
    for o in s.objects: o.location.x += at[0]; o.location.y += at[1]
    return [1]
def tree_far():
    """Foliage 600 m from the origin: rays must not step over leaves that lie close to the one they start on."""
    return foliage(at=(534, 297))
def leaf_pairs():
    """Leaves in pairs, .1 to 1 mm apart, a kilometre from the origin: light must not get in between without passing the outer one."""
    r = foliage(at=(890, 640)); me = bpy.data.meshes['foliage']; n = len(me.vertices); V = np.empty(n*3, 'f'); me.vertices.foreach_get('co', V); V = V.reshape(-1, 3); N = np.empty(n*3, 'f'); me.vertices.foreach_get('normal', N); F = [tuple(p.vertices) for p in me.polygons]
    U = np.empty(len(me.loops)*2, 'f'); me.uv_layers[0].uv.foreach_get('vector', U); gap = np.repeat(np.random.default_rng(4).uniform(.0001, .001, n//9), 9)[:, None]; two = bpy.data.meshes.new('pairs')
    two.from_pydata(np.concatenate([V, V-N.reshape(-1, 3)*gap]).tolist(), [], F+[tuple(i+n for i in f) for f in F]); two.uv_layers.new(name='UVMap').uv.foreach_set('vector', np.concatenate([U, U])); shade(two, True); two.materials.append(me.materials[0]); bpy.data.objects['foliage'].data = two; return r
def picture_alpha():
    """Pictures with an alpha of their own, in files of 8 and 16 bits. Cycles divides the colour by the alpha only where the Alpha output is used too: alone, connected to nothing that counts, as a mask, on a second equal node, projected as a box, as a mask next to a bump of the colour, on a second node that is equal up to the nodes in front of it, or only where a mix never shows it."""
    import OpenImageIO as oiio
    s = reset(420, 200); cam(s, (0, -8, 3.2), (0, 0, 1.3), 29); g = M('ground'); obj(s, 'ground', prim('plane', size=40), mat=g.end(g.pbr(Base_Color=(.3, .3, .3, 1), Roughness=.9).outputs[0])); n = 64; Y, X = np.mgrid[0:n, 0:n]/(n-1.)
    a = np.clip(1.3-2.4*np.hypot(X-.5, Y-.5)+.5*smooth_noise(n, 7), 0, 1); a[:, :8] = 0; a[:6] = .02; p = np.stack([.5+.4*smooth_noise(n, 5), .7-.4*Y, .3+.3*X, a], -1).astype('f'); I = []
    for b in ('uint8', 'uint16'):
        q = os.path.join(TEX, f'alpha_{b}.png'); o = oiio.ImageOutput.create(q); d = oiio.ImageSpec(n, n, 4, b); d.attribute('oiio:UnassociatedAlpha', 1); o.open(q, d); o.write_image(p); o.close(); im = bpy.data.images.load(q); im.alpha_mode = 'STRAIGHT'; I.append(im)
    def tex(q, k, **o): t = q.n('TexImage', {'Vector': q.n('TexCoord').outputs['Generated' if o else 'UV']}, **o); t.image = I[k]; return t
    def alone(q, k): return tex(q, k).outputs[0]
    def dangling(q, k): t = tex(q, k); q.n('Math', {0: t.outputs[1]}); return t.outputs[0]
    def mask(q, k): t = tex(q, k); return q.n('MixRGB', {0: t.outputs[1], 1: (.05, .1, .4, 1), 2: t.outputs[0]}).outputs[0]
    def twice(q, k): c = q.n('TexCoord').outputs['UV']; t, u = (q.n('TexImage', {'Vector': c}) for _ in 'ab'); t.image = u.image = I[k]; return q.n('MixRGB', {0: u.outputs[1], 1: (.05, .1, .4, 1), 2: t.outputs[0]}).outputs[0]
    def box(q, k): return tex(q, k, projection='BOX', projection_blend=.3).outputs[0]
    def bumped(q, k): t = tex(q, k); q.up = q.n('Bump', {'Height': t.outputs[0], 'Distance': .1}).outputs[0]; return q.n('MixRGB', {0: t.outputs[1], 1: (.4, .4, .4, 1), 2: (.6, .5, .3, 1)}).outputs[0]
    def mapped(q, k):
        t, u = (q.n('TexImage', {'Vector': q.n('Mapping', {'Vector': q.n('TexCoord').outputs['UV'], 'Scale': (.8, .9, 1)}).outputs[0]}) for _ in 'ab'); t.image = u.image = I[k]
        return q.n('MixRGB', {0: u.outputs[1], 1: (.05, .1, .4, 1), 2: t.outputs[0]}).outputs[0]
    def unseen(q, k): t = tex(q, k); return q.n('MixRGB', {0: 0., 1: t.outputs[0], 2: t.outputs[1]}).outputs[0]
    for k in range(2):
        for i, h in enumerate((alone, dangling, mask, twice, mapped, unseen, box, bumped)):
            q = M(f'{h.__name__}{k}'); q.up = None; c = h(q, k); d = q.n('BsdfDiffuse', {'Color': c, **({'Normal': q.up} if q.up else {})}); obj(s, q.m.name, prim('cube' if h is box else 'plane', size=1.1), (i*1.25-4.4, .5-k, .75+1.5*(1-k)), (1.2, 0, 0), mat=q.end(d.outputs[0]))
    return [1]
def tree_limit():
    """Paths through more transparent surfaces than allowed."""
    return foliage(limit=8)
def glow_scene():
    """Rough metal under a sky that is much darker for glossy rays than for light samples: how bright it is depends on how often a light sample goes to the sky."""
    s = reset(256, 144, sky=False); cyc(s, max_bounces=2, sample_clamp_indirect=0.); cam(s, (0, -9, 1.6), (0, 0, .5), 35); W = M.__new__(M); W.nt = s.world.node_tree; b = W.nt.nodes['Background']; b.inputs['Strength'].default_value = 2.
    up = W.n('TexGradient', {'Vector': W.n('TexCoord').outputs['Generated']}).outputs[0]; W.nt.links.new(W.n('MixRGB', {0: 1., 1: (.8, .9, 1.1, 1), 2: up}, blend_type='ADD').outputs[0], b.inputs[0])
    W.nt.links.new(W.n('MixShader', {0: W.n('LightPath').outputs['Is Glossy Ray'], 1: b.outputs[0], 2: W.n('Background', {'Color': (.3, .24, .15, 1)}).outputs[0]}).outputs[0], next(x for x in W.nt.nodes if x.type == 'OUTPUT_WORLD').inputs[0])
    g = M('ground'); obj(s, 'ground', prim('plane', size=60), mat=g.end(g.pbr(Base_Color=(.6, .6, .6, 1), Roughness=.7, Metallic=1.).outputs[0]))
    for i, r in enumerate((.3, .6, .9)): q = M(f'ball{i}'); ball(s, f'ball{i}', (i*2.2-2.2, 0, .8), q.end(q.pbr(Base_Color=(.5, .6, .8, 1), Roughness=r, Metallic=1.).outputs[0]), .8, 48)
    return s
def glow_sea():
    """A lamp and a sea of 8 km whose material fades into a glowing haze far away: Cycles counts the sea among the lights, though nothing near glows."""
    s = glow_scene(); lamp(s, 'deck', 'AREA', (4, 3, 5), (.2, 0, 0), (1, .9, .8), 200., shape='RECTANGLE', size=3.).data.size_y = 1.; q = M('sea'); far = q.n('MapRange', {0: q.n('CameraData').outputs['View Distance'], 1: 2500., 2: 10000., 3: 0., 4: .92}).outputs[0]
    obj(s, 'sea', prim('plane', size=8000.), (0, 0, -1), mat=q.end(q.n('MixShader', {0: far, 1: q.pbr(Base_Color=(.01, .02, .04, 1), Roughness=.05).outputs[0], 2: q.n('Emission', {'Color': (.5, .58, .66, 1), 'Strength': 1.}).outputs[0]}).outputs[0])); return [1]
def glow_panels():
    """Glowing meshes and no lamp: one alone and stretched, instances of another, one that shines to the front only, one that is too weak to count."""
    s = glow_scene()
    def glow(name, k, side='AUTO'): q = M(name); m = q.end(q.n('Emission', {'Color': (1, .7, .4, 1), 'Strength': k}).outputs[0]); m.cycles.emission_sampling = side; return m
    obj(s, 'wide', prim('plane', size=1.), (0, 6, 3.), (1.3, 0, 0), (9, 2, 1), mat=glow('wide', 1.2)); me = prim('plane', size=1.); m = glow('small', .9)
    for i in range(4): obj(s, f'small{i}', me, (i*2.6-3.9, -1.8, .3), (.9, 0, .5*i), (.5, .5, .5), mat=m)
    obj(s, 'front', prim('plane', size=1.6), (-5, 1, 2), (0, 1.2, 0), mat=glow('front', 1.5, 'FRONT')); obj(s, 'weak', prim('plane', size=3.), (5, 1, 2), (0, -1.2, 0), mat=glow('weak', .3)); return [1]
def rgba():
    """The reference gets an alpha channel."""
    bpy.app.handlers.render_pre.append(lambda s, *a: setattr(s.render.image_settings, 'color_mode', 'RGBA'))
def half(name, c=(.2, .5, .3, 1), f=.5, tint=(1, 1, 1, 1)): q = M(name); return q.end(q.n('MixShader', {0: f, 1: q.n('BsdfTransparent', {'Color': tint}).outputs[0], 2: q.n('BsdfDiffuse', {'Color': c}).outputs[0]}).outputs[0])
def film_clear():
    """Film > Transparent: out of focus edges, tinted and cut-out cards, a stack of sheets, glass that hides the background, fog, hair, lamps in the picture."""
    s = reset(360, 220); s.render.film_transparent = True; cam(s, (0, -8, 2.4), (0, 0, 1.), 38, (8., .4)); cyc(s, transparent_max_bounces=8, volume_bounces=2); rgba()
    q = M('red'); ball(s, 'red', (-2.6, 0, .7), q.end(q.pbr(Base_Color=(.6, .1, .06, 1), Roughness=.4).outputs[0])); q = M('near'); ball(s, 'near', (-1.2, -4.5, 1.2), q.end(q.pbr(Base_Color=(.2, .3, .6, 1), Roughness=.6).outputs[0]), .35)
    q = M('glass'); ball(s, 'glass', (-1.1, .4, .7), q.end(q.n('BsdfGlass', {'Roughness': .1, 'IOR': 1.45}).outputs[0])); obj(s, 'card', prim('plane', size=1.5), (.4, .3, .9), (1.4, 0, .3), mat=half('card', f=.4, tint=(.9, .5, .2, 1)))
    q = M('holes'); ch = q.n('TexChecker', {'Vector': q.n('TexCoord').outputs['UV'], 'Scale': 6.}); obj(s, 'holes', prim('plane', size=1.3), (-2.4, 1.5, 2.3), (1.3, 0, -.4), mat=q.end(q.pbr(Base_Color=(.3, .3, .6, 1), Alpha=ch.outputs['Fac']).outputs[0])); me = prim('plane', size=1.2); me.materials.append(half('sheet', (.7, .6, .2, 1), .2))
    for i in range(12): obj(s, f'sheet{i}', me, (2.+.05*i, .1*i, .5+.07*i), (1.5, 0, 0))
    ball(s, 'fog', (3.5, .2, 2.4), vol('fog', 'VolumePrincipled', Color=(.7, .8, .9, 1), Density=1.6), .6, 48); tufts(s, 'tuft', (.1, .2, 1.9), q.m, n=80)
    lamp(s, 'bulb', 'POINT', (1.4, 1., 2.6), color=(1, .7, .4), energy=40., shadow_soft_size=.25, use_soft_falloff=False, cam_vis=True); lamp(s, 'deck', 'AREA', (-.4, 2., 2.7), (1.2, 0, 0), energy=20., size=.6, cam_vis=True); return [1]
def holdouts():
    """Holdouts in front of a sky that stays: whole objects, half transparent and glowing ones, the shader, collections and instances, seen in a mirror, through glass and through more sheets than allowed. One collection is only seen indirectly."""
    s = reset(360, 220, elev=.5); cam(s, (0, -8, 2.6), (0, 0, .9), 36); cyc(s, transparent_max_bounces=4, transmission_bounces=6); rgba(); floor(s); vl = s.view_layers[0]; q = M('red'); red = q.end(q.pbr(Base_Color=(.6, .1, .06, 1), Roughness=.5).outputs[0])
    ball(s, 'hole', (-3., .3, .6), red).is_holdout = True; obj(s, 'mirror', prim('plane', size=2.), (-1.7, 2.2, 1.), (1.5, 0, .5), mat=(lambda q: q.end(q.pbr(Base_Color=(.9, .9, .9, 1), Metallic=1., Roughness=.02).outputs[0]))(M('mirror')))
    q = M('shine'); m = q.end(q.n('AddShader', {0: q.n('MixShader', {0: .6, 1: q.n('BsdfTransparent', {'Color': (.9, .7, .5, 1)}).outputs[0], 2: q.n('BsdfDiffuse').outputs[0]}).outputs[0], 1: q.n('Emission', {'Color': (.3, .5, 1, 1), 'Strength': .4}).outputs[0]}).outputs[0]); obj(s, 'shine', prim('plane', size=1.2), (-1.8, -.3, .7), (1.4, 0, 0), mat=m).is_holdout = True
    q = M('shader'); n = q.n('TexNoise', {'Scale': 3.}); m = q.end(q.n('AddShader', {0: q.n('MixShader', {0: n.outputs[0], 1: q.n('Holdout').outputs[0], 2: q.n('BsdfDiffuse', {'Color': (.7, .5, .2, 1)}).outputs[0]}).outputs[0], 1: q.n('Emission', {'Color': (.1, .6, .2, 1), 'Strength': .1}).outputs[0]}).outputs[0]); ball(s, 'shader', (-.4, -.2, .6), m)
    for nm, x, k in (('Cut', 1., 'holdout'), ('Aside', 3.4, 'indirect_only')): co = bpy.data.collections.new(nm); s.collection.children.link(co); obj(s, nm, prim('cube', size=.8), (x, .4, .4), (0, 0, .4), mat=red, col=co); setattr(vl.layer_collection.children[nm], k, True)
    co = bpy.data.collections.new('Bits'); obj(s, 'bit', prim('cube', size=.4), mat=red, col=co); obj(s, 'bit2', prim('cube', size=.3), (0, 0, .5), mat=red, col=co).is_holdout = True
    for i in range(2): e = bpy.data.objects.new(f'inst{i}', None); e.instance_type = 'COLLECTION'; e.instance_collection = co; e.location = (2.+.8*i, -.8, .2); e.is_holdout = i == 1; s.collection.objects.link(e)
    q = M('glass'); ball(s, 'glass', (3., -1., 1.7), q.end(q.n('BsdfGlass', {'Roughness': 0., 'IOR': 1.3}).outputs[0]), .5); ball(s, 'behind', (3.6, 1., 1.7), red, .4).is_holdout = True; me = prim('plane', size=.9); me.materials.append(half('sheet', (.7, .6, .2, 1), .2))
    for i in range(6): obj(s, f'sheet{i}', me, (.4+.1*i, -.4+.1*i, 1.7+.05*i), (1.5, 0, 0))
    ball(s, 'last', (1., .6, 1.9), red, .5).is_holdout = True; return [1]
def clear_glass():
    """Film > Transparent > Transparent Glass: only glass up to a roughness of .3 lets the background out, also through several balls; a holdout behind glass."""
    s = reset(360, 200); s.render.film_transparent = True; s.cycles.film_transparent_glass = True; s.cycles.film_transparent_roughness = .3; cam(s, (0, -8, 1.6), (0, 0, 1.), 40); cyc(s, max_bounces=12, glossy_bounces=6, transmission_bounces=12, sample_clamp_indirect=0.); next(n for n in s.world.node_tree.nodes if n.type == 'TEX_SKY').sun_disc = False; lamp(s, 'panel', 'AREA', (-2., -3., 5.), (-.7, -.3, 0), energy=300., size=2.); rgba(); col = (.9, .75, .6, 1)
    for i, r in enumerate((0., .2, .3, .32, .6)): q = M(f'g{i}'); ball(s, f'g{i}', (i*1.4-2.8, 0, .6), q.end(q.n('BsdfGlass', {'Color': col, 'Roughness': r, 'IOR': 1.4}).outputs[0]), .62)
    for i, k in enumerate((dict(Roughness=.1), dict(Roughness=.5), dict(Roughness=.25, Transmission_Weight=.6, Coat_Weight=.3))): q = M(f'p{i}'); ball(s, f'p{i}', (i*1.4-2.8, .3, 1.9), q.end(q.pbr(**{'Base_Color': col, 'Transmission_Weight': 1., **k}).outputs[0]), .55)
    q = M('refraction'); ball(s, 'refraction', (1.4, .3, 1.9), q.end(q.n('BsdfRefraction', {'Color': col, 'Roughness': .15}).outputs[0]), .55); q = M('front'); ball(s, 'front', (2.1, -1.6, 1.2), q.end(q.n('BsdfGlass', {'Roughness': 0., 'IOR': 1.2}).outputs[0]), .4)
    q = M('red'); red = q.end(q.pbr(Base_Color=(.6, .1, .06, 1), Roughness=.5).outputs[0]); ball(s, 'cut', (-3.1, 1.6, .8), red, .4).is_holdout = True; ball(s, 'red', (-1.2, 1.6, 1.), red, .4); return [1]
def drift(c, a, b, turn=0., n=8):
    """The camera moves evenly over the frames 0..n, with motion blur."""
    r = bpy.context.scene.render; r.use_motion_blur = True; r.motion_blur_shutter = .8; e = c.rotation_euler.copy()
    for f, p, z in ((0, a, 0.), (n, b, turn)): c.location = p; c.rotation_euler = (e.x, e.y, e.z+z); c.keyframe_insert('location', frame=f); c.keyframe_insert('rotation_euler', frame=f)
    for fc in curves(c): [setattr(k, 'interpolation', 'LINEAR') for k in fc.keyframe_points]
def curves(x): return [fc for l in x.animation_data.action.layers for t in l.strips for b in t.channelbags for fc in b.fcurves]
def around(s):
    """Things on all sides of the origin: bumps, a gradient of the distance to the camera, thin sheets, glass, a lamp."""
    floor(s); C = ((.6, .1, .06, 1), (.2, .3, .6, 1), (.6, .5, .2, 1), (.2, .5, .3, 1))
    q = M('bumps'); n = q.n('TexNoise', {'Scale': 7.}); bumps = q.end(q.pbr(Base_Color=(.5, .4, .3, 1), Roughness=.5, Normal=q.n('Bump', {'Height': n.outputs[0], 'Distance': .1}).outputs[0]).outputs[0])
    q = M('depth'); d = q.n('CameraData'); z = q.n('Math', {0: d.outputs['View Z Depth'], 1: .4}, operation='FRACT'); w = q.n('Math', {0: d.outputs['View Distance'], 1: .5}, operation='PINGPONG'); depth = q.end(q.n('BsdfDiffuse', {'Color': q.n('CombineColor', {0: q.n('Math', {0: z.outputs[0], 1: .6}, operation='MULTIPLY').outputs[0], 1: w.outputs[0], 2: .2}).outputs[0]}).outputs[0])
    q = M('eye'); eye = q.end(q.n('BsdfDiffuse', {'Color': q.n('TexChecker', {'Vector': q.n('TexCoord').outputs['Camera'], 'Color1': C[1], 'Color2': C[2], 'Scale': 3.}).outputs[0]}).outputs[0]); q = M('glass'); glass = q.end(q.n('BsdfGlass', {'Roughness': 0., 'IOR': 1.4}).outputs[0])
    for i in range(12):
        a = i*math.pi/6+.2; r = 2.6+1.4*(i % 3); q = M(f'plain{i}'); ball(s, f'ball{i}', (r*math.cos(a), r*math.sin(a), .5+.5*(i % 4)), [bumps, depth, eye, glass, q.end(q.pbr(Base_Color=C[i % 4], Roughness=.4).outputs[0])][i % 5], .5, 48)
    for i in range(3): obj(s, f'sheet{i}', prim('plane', size=1.6), (2.4*math.cos(2.1*i), 2.4*math.sin(2.1*i), 1.9), (1.3, 0, 2.1*i+1.57), mat=half(f'sheet{i}', C[i], .6))
    lamp(s, 'bulb', 'POINT', (.3, -1.5, 3.2), color=(1, .7, .4), energy=150., shadow_soft_size=.2, use_soft_falloff=False, cam_vis=True)
def ortho():
    """Orthographic camera: shift, depth of field, near clipping through a ball, a moving camera, tall and wide sensors, a scale with key frames."""
    s = reset(320, 220); around(s); c = cam(s, (4.5, -7., 4.5), (0, 0, .8), dof=(9.3, 6.)); d = c.data; d.type = 'ORTHO'; d.shift_x, d.shift_y = .06, -.03; d.clip_start = 5.2; d.clip_end = 40.; drift(c, (4.3, -7.1, 4.5), (4.8, -6.8, 4.6), .03); s.render.pixel_aspect_y = 1.2
    for f, k in ((1, 8.), (5, 5.)): d.ortho_scale = k; d.keyframe_insert('ortho_scale', frame=f)
    d.sensor_fit = 'VERTICAL'; d.keyframe_insert('sensor_fit', frame=1); d.sensor_fit = 'AUTO'; d.keyframe_insert('sensor_fit', frame=5); return [1, 5]
PANORAMAS = ('EQUIRECTANGULAR', 'EQUIANGULAR_CUBEMAP_FACE', 'MIRRORBALL', 'FISHEYE_EQUIDISTANT', 'FISHEYE_EQUISOLID', 'FISHEYE_LENS_POLYNOMIAL', 'CENTRAL_CYLINDRICAL')
def panoramas():
    """One frame for each kind of panorama, with depth of field, shift and a moving, tilted camera."""
    s = reset(260, 180); around(s); next(n for n in s.world.node_tree.nodes if n.type == 'TEX_SKY').sun_disc = False      # a sun of two pixels is only noise
    bpy.data.objects['ball0'].material_slots[0].material = bpy.data.materials['plain4']      # Cycles loses the samples of a bump map whose next pixel is outside of a round picture (its ray differential is not a number)
    c = cam(s, (0, 0, 1.5), (0, 3, 1.2), dof=(3., .5)); d = c.data; d.type = 'PANO'; d.shift_x, d.shift_y = .03, -.02; d.clip_start = .3; drift(c, (0, 0, 1.4), (.3, .5, 1.6), .15); s.render.pixel_aspect_x = 1.1
    d.longitude_min, d.longitude_max, d.latitude_min, d.latitude_max = -2.8, 2.6, -1.3, 1.4; d.fisheye_fov = 3.4; d.fisheye_lens = 9.
    d.fisheye_polynomial_k0, d.fisheye_polynomial_k1, d.fisheye_polynomial_k2, d.fisheye_polynomial_k3, d.fisheye_polynomial_k4 = -.01, -.08, -.0005, -.00001, 0.
    d.central_cylindrical_range_u_min, d.central_cylindrical_range_u_max, d.central_cylindrical_range_v_min, d.central_cylindrical_range_v_max, d.central_cylindrical_radius = -2.4, 2.8, -.9, 1.1, 1.2
    for f, k in enumerate(PANORAMAS, 1): d.panorama_type = k; d.keyframe_insert('panorama_type', frame=f)
    return list(range(1, 8))
def pace(o, path, *v, frames=(0, 2, 4)):
    """Even movement through the values, one for each frame of the list."""
    for f, x in zip(frames, v): setattr(o, path, x); o.keyframe_insert(path, frame=f)
    [setattr(p, 'interpolation', 'LINEAR') for l in o.id_data.animation_data.action.layers for st in l.strips for b in st.channelbags for q in b.fcurves for p in q.keyframe_points]
def shutters(where, zoom):
    """Things that move, bend, change their light and their colour (which Cycles takes from the frame and not from the middle of the shutter); the camera moves and its lens may too."""
    s = reset(320, 220, elev=.5); r = s.render; r.use_motion_blur = True; r.motion_blur_shutter = 1.2; r.motion_blur_position = where; floor(s); c = cam(s, (0, -8, 3), (0, 0, .8), 38, (7.5, 4.)); pace(c, 'location', (-.3, -8, 3), (0, -8, 3), (.1, -7.6, 3.1))
    if zoom: pace(c.data, 'lens', 38., 40., 47.); pace(c.data, 'shift_x', -.05, 0., .1)
    red = M('red'); pace(ball(s, 'red', (0, 0, 0), red.end(red.pbr(Base_Color=(.6, .1, .06, 1), Roughness=.4).outputs[0]), .5), 'location', (-3.2, .5, .6), (-2., .8, .9), (-1.4, .8, 1.6))
    q = M('glow'); v = q.n('Value'); pace(v.outputs[0], 'default_value', 0., 1., 4.); pace(obj(s, 'glow', prim('cube', size=.6), (0, 0, 0), mat=q.end(q.n('AddShader', {0: q.n('BsdfDiffuse', {'Color': (.2, .5, .3, 1)}).outputs[0], 1: q.n('Emission', {'Color': (1, .6, .2, 1), 'Strength': v.outputs[0]}).outputs[0]}).outputs[0])), 'rotation_euler', (0, 0, 0), (.5, .2, 1.), (1.5, .3, 1.2)); s.objects['glow'].location = (0, -.6, .8)
    q = M('bend'); me = prim('grid', size=1.4, x_subdivisions=16, y_subdivisions=16); shade(me, True); o = obj(s, 'bend', me, (1.9, .4, 1.), (1.2, 0, -.3), mat=q.end(q.pbr(Base_Color=(.2, .3, .6, 1), Roughness=.35).outputs[0])); o.shape_key_add(name='a'); k = o.shape_key_add(name='b'); o.cycles.motion_steps = 2
    for p, w in zip(k.data, me.vertices): p.co = (w.co.x*.8, w.co.y, .5*math.sin(w.co.x*4)+.2*w.co.y)
    pace(k, 'value', 0., .5, 1.); L = lamp(s, 'bulb', 'POINT', (0, 0, 0), color=(1, .5, .3), energy=200., shadow_soft_size=.15, use_soft_falloff=False, cam_vis=True); pace(L, 'location', (2.2, -2., 1.), (2.6, -1.6, 1.6), (3., -1., 3.)); pace(L.data, 'energy', 50., 200., 700.)
    return s
def shutter_start():
    """Motion blur that starts on the frame, with a shutter that opens fast and closes slowly, and a zoom."""
    s = shutters('START', True); c = s.render.motion_blur_shutter_curve; k = c.curves[0]
    for x, y in ((.15, 1.), (.4, .5)): k.points.new(x, y)
    k.points[0].location = (0, 0); k.points[-1].location = (1, 0); c.update(); return [2]
def shutter_end():
    """Motion blur that ends on the frame, with a rolling shutter."""
    s = shutters('END', False); s.cycles.rolling_shutter_type = 'TOP'; s.cycles.rolling_shutter_duration = .25; return [2]
def override():
    """Material and world override of the view layer: a mesh with two materials, one from the object, none at all, hair, a lamp; volume objects stay hidden."""
    s = reset(320, 220); vl = s.view_layers[0]; cam(s, (0, -8, 3), (0, 0, .8), 38); floor(s); q = M('over'); n = q.n('TexNoise', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 4.}); a = q.n('ObjectInfo')
    vl.material_override = q.end(q.pbr(Base_Color=q.n('CombineColor', {0: n.outputs[0], 1: a.outputs['Random'], 2: .4}).outputs[0], Roughness=.4, Alpha=q.n('Math', {0: n.outputs[0], 1: .8}, operation='ADD').outputs[0]).outputs[0]); q = M('light'); light = q.end(q.n('Emission', {'Strength': 9.}).outputs[0]); q = M('red'); red = q.end(q.pbr(Base_Color=(.8, .05, .05, 1)).outputs[0])
    me = prim('uv_sphere', radius=.7, segments=32, ring_count=16); me.materials.append(light); me.materials.append(red); me.polygons.foreach_set('material_index', [i % 2 for i in range(len(me.polygons))]); obj(s, 'two', me, (-2.4, 0, .7)); o = obj(s, 'own', prim('cube', size=1.1), (-.6, .3, .6), (0, 0, .5)); o.data.materials.append(light); o.material_slots[0].link = 'OBJECT'; o.material_slots[0].material = red
    obj(s, 'none', prim('torus', major_radius=.5, minor_radius=.2), (1.1, 0, .6), (1., 0, .4)); tufts(s, 'tuft', (2.6, 0, 0), red, n=80); lamp(s, 'bulb', 'POINT', (0, -2.5, 3.), color=(1, .7, .4), energy=300., shadow_soft_size=.3)
    W = bpy.data.worlds.new('Other'); W.node_tree.nodes.clear() if W.node_tree else None; nt = W.node_tree; b = nt.nodes.new('ShaderNodeBackground'); g = nt.nodes.new('ShaderNodeTexGradient'); t = nt.nodes.new('ShaderNodeTexCoord'); nt.links.new(t.outputs['Generated'], g.inputs[0]); nt.links.new(g.outputs[0], b.inputs[0]); nt.links.new(b.outputs[0], nt.nodes.new('ShaderNodeOutputWorld').inputs[0]); vl.world_override = W
    ball(s, 'fog', (.2, -1.6, .5), vol('fog', 'VolumeScatter', Color=(.7, .8, .9, 1), Density=4.), .5); return [1]
def filters():
    """A view layer that leaves out surfaces and the world: hair, lamps, points and a volume object stay."""
    s = reset(320, 220); vl = s.view_layers[0]; vl.use_solid = False; vl.use_sky = False; cam(s, (0, -6, 2), (0, 0, .7), 40); floor(s); q = M('red'); red = q.end(q.pbr(Base_Color=(.6, .2, .1, 1), Roughness=.4).outputs[0]); ball(s, 'gone', (0, 0, .7), red); tufts(s, 'tuft', (-.8, 0, 0), red, n=120)
    lamp(s, 'bulb', 'POINT', (1.2, -.8, 1.6), color=(1, .7, .4), energy=200., shadow_soft_size=.2, use_soft_falloff=False, cam_vis=True); return [1]
def udim():
    """UDIM tiles of different sizes and kinds, missing ones, places left of and below the first tile, every projection and interpolation that reads them, a cutout, a normal map, a displacement."""
    s = reset(400, 260, sky=False); s.world.node_tree.nodes['Background'].inputs[1].default_value = .4; cam(s, (0, -7, 2.6), (0, 0, .95), 40); floor(s); lamp(s, 'key', 'SUN', (0, 0, 5), (.7, .3, 0), energy=2.5, angle=.05)
    def tiled(name, mark, cs, f, L=((1001, 64, 64, 3), (1002, 96, 48, 4), (1011, 33, 70, 3), (1013, 32, 32, 4))):
        for t, w, h, c in L: n = (t-1001) % 10, (t-1001)//10; Y, X = np.mgrid[0:h, 0:w]; X = X/w; Y = Y/h; bpy.data.images.remove(png(name+mark.replace('<UDIM>', str(t)).replace('<UVTILE>', f'u{n[0]+1}_v{n[1]+1}'), f(X, Y, *n)[..., :c], cs))
        im = bpy.data.images.load(os.path.join(TEX, name+mark.replace('<UDIM>', '1001').replace('<UVTILE>', 'u1_v1')+'.png')); im.source = 'TILED'; im.filepath = os.path.join(TEX, name+mark+'.png'); im.colorspace_settings.name = cs
        for t, *_ in L[1:]: im.tiles.new(t)
        return im
    A = tiled('udim', '.<UDIM>', 'sRGB', lambda X, Y, u, v: np.stack([.15+.35*u+.1*X, .2+.6*((X*5).astype(int)+(Y*4).astype(int) & 1), .8-.5*v-.2*Y, np.clip(.2+1.5*np.hypot(X-.5, Y-.5), 0, 1)], -1))
    B = tiled('udim_n', '_<UVTILE>', 'Non-Color', lambda X, Y, u, v: np.stack([.5+.25*np.sin(X*(12+9*u)), .5+.25*np.cos(Y*(14+6*v)), .9+0*X, 1+0*X], -1))
    def card(nm, sh, x, z, k=(3.4, 2.5), at=(-.35, -.25), n=12):
        g = prim('grid', size=1.5, x_subdivisions=n, y_subdivisions=n); u = g.uv_layers.new(name='uv') if not g.uv_layers else g.uv_layers[0]; P = [g.vertices[i.vertex_index].co for i in g.loops]; [setattr(u.data[i], 'uv', ((p.x/1.5+.5)*k[0]+at[0], (p.y/1.5+.5)*k[1]+at[1])) for i, p in enumerate(P)]; return obj(s, nm, g, (x, 0, z), (1.4, 0, 0), mat=sh)
    for i, (nm, e, it) in enumerate((('linear', 'REPEAT', 'Linear'), ('closest', 'EXTEND', 'Closest'), ('cubic', 'CLIP', 'Cubic'))): q = M(nm); t = q.n('TexImage', interpolation=it, extension=e); t.image = A; card(nm, q.end(q.pbr(Base_Color=t.outputs[0], Roughness=.6).outputs[0]), i*1.7-2.55, .9)
    q = M('cut'); t = q.n('TexImage'); t.image = A; g = q.n('Math', {0: t.outputs[1], 1: .5}, operation='GREATER_THAN'); card('cut', q.end(q.n('MixShader', {0: g.outputs[0], 1: q.n('BsdfTransparent').outputs[0], 2: q.pbr(Base_Color=t.outputs[0]).outputs[0]}).outputs[0]), 2.55, .9)
    q = M('box'); t = q.n('TexImage', {'Vector': q.n('Mapping', {'Vector': q.n('TexCoord').outputs['Object'], 'Location': (.9, .8, .9), 'Scale': (1.5, 1.5, 1.5)}).outputs[0]}, projection='BOX', projection_blend=.3); t.image = A; ball(s, 'box', (-1.7, -1.6, .5), q.end(q.pbr(Base_Color=t.outputs[0]).outputs[0]), .5)
    q = M('bumps'); t = q.n('TexImage'); t.image = B; card('bumps', q.end(q.pbr(Base_Color=(.5, .45, .4, 1), Roughness=.35, Normal=q.n('NormalMap', {'Color': t.outputs[0]}).outputs[0]).outputs[0]), 0, .35, (1.9, .9), (.02, .02)).location.y = -1.5
    q = M('relief'); t = q.n('TexImage'); t.image = A; d = q.n('Displacement', {'Height': t.outputs[0], 'Scale': .3}); q.nt.links.new(d.outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'BOTH'; o = card('relief', q.end(q.pbr(Base_Color=(.3, .5, .6, 1)).outputs[0]), 1.8, .5, (1.9, .9), (.02, .02), 40); o.location.y = -1.4; o.scale = (.7,)*3; shade(o.data, True); return [1]
def moving_ramps():
    """Colour ramps with key frames: colours, places (one stop overtakes another), every kind of interpolation, in a group, for a cutout, a light, a fog, a displacement and the sky."""
    s = reset(400, 260, sky=False); cam(s, (0, -7, 2.6), (0, 0, .95), 40); floor(s); lamp(s, 'key', 'SUN', (0, 0, 5), (.7, .3, 0), energy=2., angle=.05); two = dict(frames=(1, 3))
    def ramp(q, fac, kind, stops):
        """stops: place and colour at frame 1, the same at frame 3"""
        r = q.n('ValToRGB', {0: fac}); c = r.color_ramp; c.interpolation = kind; [c.elements.new(.5) for _ in stops[2:]]
        for e, (p, a, p2, b) in zip(c.elements, stops): e.position = p; e.color = a
        for e, (p, a, p2, b) in zip(c.elements, stops): (p != p2) and pace(e, 'position', p, p2, **two); (a != b) and pace(e, 'color', a, b, **two)
        return r
    r, g, b, w, k, o = (.8, .1, .05, 1), (.1, .6, .15, 1), (.1, .2, .8, 1), (.9, .9, .9, 1), (.02, .02, .02, 1), (.9, .5, .1, 0)
    def along(q, a='X'): return q.n('SeparateXYZ', {0: q.n('TexCoord').outputs['Generated']}).outputs[a]
    def card(nm, sh, x, z=.9, n=1, y=0.): m = prim('grid', size=1.2, x_subdivisions=n, y_subdivisions=n); shade(m, True); return obj(s, nm, m, (x, y, z), (1.4, 0, 0), mat=sh)
    for i, (t, L) in enumerate((('LINEAR', ((.1, r, .1, b), (.4, g, .8, g), (.6, w, .5, k))), ('EASE', ((.2, k, .4, r), (.7, w, .9, w))), ('B_SPLINE', ((0., r, .3, g), (.5, g, .5, w), (1., b, .8, b))), ('CONSTANT', ((0., g, 0., g), (.3, r, .6, r), (.7, b, .8, w))))):
        q = M(t); card(t, q.end(q.pbr(Base_Color=ramp(q, along(q), t, L).outputs[0], Roughness=.6).outputs[0]), i*1.4-2.1, 1.35)
    q = M('cut'); t = ramp(q, along(q), 'CARDINAL', ((.2, (1, 1, 1, 0), .5, (1, 1, 1, 0)), (.5, (1, 1, 1, 1), .8, (1, 1, 1, 1)))); card('cut', q.end(q.n('MixShader', {0: q.n('Math', {0: t.outputs[1], 1: .5}, operation='GREATER_THAN').outputs[0], 1: q.n('BsdfTransparent').outputs[0], 2: q.pbr(Base_Color=r).outputs[0]}).outputs[0]), -2.2, .6, y=-1.3)
    q = M('light'); card('light', q.end(q.n('Emission', {'Color': ramp(q, along(q, 'Y'), 'LINEAR', ((.3, k, .1, r), (.7, w, .6, o))).outputs[0], 'Strength': 4.}).outputs[0]), -.75, .6, y=-1.3).scale = (.7,)*3
    q = M('relief'); d = q.n('Displacement', {'Height': ramp(q, along(q), 'EASE', ((.2, k, .5, k), (.5, w, .8, w))).outputs[0], 'Scale': .3}); q.nt.links.new(d.outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'BOTH'; card('relief', q.end(q.pbr(Base_Color=(.4, .45, .5, 1)).outputs[0]), .7, .6, 40, -1.3).scale = (.8,)*3
    q = M('fog'); q.nt.links.new(q.n('VolumePrincipled', {'Density': 4., 'Color': ramp(q, along(q, 'Z'), 'LINEAR', ((.2, r, .6, w), (.8, w, .9, b))).outputs[0]}).outputs[0], q.out.inputs['Volume']); ball(s, 'fog', (2.1, -1.3, .55), q.m, .5)
    W = s.world.node_tree; q = M.__new__(M); q.nt = W; q.m = None; W.links.new(ramp(q, along(q, 'Z'), 'LINEAR', ((.4, (.3, .25, .2, 1), .3, (.1, .1, .3, 1)), (.6, (.3, .5, .8, 1), .9, (.9, .5, .3, 1)))).outputs[0], W.nodes['Background'].inputs[0]); return [1, 3]
def mixed():
    """Many things at once: transparent film with glass, an orthographic and then a fisheye camera with depth of field, a shutter that starts on the frame, holdout hair, subsurface, uneven fog, adaptive subdivision, moving ramps and lamps."""
    s = reset(360, 240, elev=.7); next(n for n in s.world.node_tree.nodes if n.type == 'TEX_SKY').sun_disc = False; rgba(); r = s.render; r.film_transparent = True; cyc(s, film_transparent_glass=True, film_transparent_roughness=.2, sample_clamp_indirect=0., volume_bounces=1, caustics_reflective=False, caustics_refractive=False); floor(s); s.objects['floor'].scale = (.12, .12, 1)
    c = cam(s, (0, -6, 2.8), (0, 0, .6), dof=(6., .8)); d = c.data; d.ortho_scale = 6.; d.fisheye_fov = 1.; drift(c, (0, -6, 2.8), (.6, -5.6, 3.), .1, 4); r.motion_blur_position = 'START'
    for f, k in ((1, 'ORTHO'), (2, 'PANO')): d.type = k; d.panorama_type = 'FISHEYE_EQUIDISTANT'; d.keyframe_insert('type', frame=f); d.keyframe_insert('panorama_type', frame=f)
    q = M('skin'); pace(ball(s, 'skin', (0, 0, 0), q.end(q.pbr(Base_Color=(.8, .5, .4, 1), Subsurface_Weight=1., Subsurface_Radius=(1., .4, .2), Subsurface_Scale=.15).outputs[0]), .5), 'location', (-1.9, -.6, .5), (-1.6, -.5, .7), (-1.2, -.5, .7), frames=(0, 2, 4))
    q = M('smoke'); n = q.n('TexNoise', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 3.}); q.nt.links.new(q.n('VolumePrincipled', {'Color': (.8, .85, .9, 1), 'Density': q.n('Math', {0: n.outputs[0], 1: 6.}, operation='MULTIPLY').outputs[0]}).outputs[0], q.out.inputs['Volume']); ball(s, 'smoke', (.3, -1., .6), q.m, .55)
    q = M('cut'); tuft = q.end(q.n('Holdout').outputs[0]); tufts(s, 'tuft', (1.6, -.9, 0), tuft, n=90); q = M('glass'); ball(s, 'glass', (1.9, .6, .6), q.end(q.n('BsdfGlass', {'Roughness': .1, 'IOR': 1.3}).outputs[0]), .55); obj(s, 'sheet', prim('plane', size=1.6), (-.4, 1.2, 1.3), (1.4, 0, .2), mat=half('sheet', f=.6))
    q = M('stone'); t = q.n('ValToRGB', {0: q.n('TexNoise', {'Vector': q.n('TexCoord').outputs['Object'], 'Scale': 4.}).outputs[0]}); e = t.color_ramp.elements; e[0].color = (.5, .2, .1, 1); pace(e[0], 'position', .3, .5, frames=(1, 2)); pace(e[1], 'color', (.9, .8, .6, 1), (.3, .5, .8, 1), frames=(1, 2))
    q.nt.links.new(q.n('Displacement', {'Height': t.outputs[0], 'Scale': .25}).outputs[0], q.out.inputs['Displacement']); q.m.displacement_method = 'DISPLACEMENT'; o = obj(s, 'stone', prim('cube', size=1.1), (-.4, .4, .5), (0, 0, .5), mat=q.end(q.pbr(Base_Color=t.outputs[0], Roughness=.6).outputs[0])); m = o.modifiers.new('sub', 'SUBSURF'); m.use_adaptive_subdivision = True
    L = lamp(s, 'bulb', 'POINT', (0, 0, 0), color=(1, .6, .3), energy=150., shadow_soft_size=.6, use_soft_falloff=False, cam_vis=True); pace(L, 'location', (1.4, -.6, 2.6), (1., -.6, 2.8), (.6, -.4, 3.), frames=(0, 2, 4)); return [1, 2]
def catcher(o): o.is_shadow_catcher = True; return o
def catch_things(s):
    """What stands on the shadow catchers: colours that shine onto the floor, a mirror, glass, a half transparent card, a glowing cube."""
    q = M('red'); ball(s, 'red', (-1.7, .1, .6), q.end(q.pbr(Base_Color=(.7, .07, .04, 1), Roughness=.5).outputs[0])); q = M('blue'); obj(s, 'blue', prim('cube', size=.9), (-.3, .7, .45), (0, 0, .5), mat=q.end(q.pbr(Base_Color=(.05, .2, .6, 1), Roughness=.3).outputs[0]))
    q = M('metal'); ball(s, 'metal', (.8, -.1, .45), q.end(q.pbr(Base_Color=(.9, .8, .6, 1), Metallic=1., Roughness=.15).outputs[0]), .45); q = M('glass'); ball(s, 'glass', (1.9, .2, .5), q.end(q.n('BsdfGlass', {'Roughness': .05, 'IOR': 1.4}).outputs[0]), .5)
    obj(s, 'card', prim('plane', size=1.), (-.9, -.9, .5), (1.4, 0, .4), mat=half('card', (.2, .6, .2, 1), .5, (.9, .8, .6, 1))); q = M('glow'); obj(s, 'glow', prim('cube', size=.3), (.2, -1.1, .15), (0, 0, .4), mat=q.end(q.n('Emission', {'Color': (1, .5, .15, 1), 'Strength': 1.2}).outputs[0]))
def catch_floor(s, size=7., rough=.7, name='ground', z=0.):
    g = M(name); ch = g.n('TexChecker', {'Vector': g.n('NewGeometry').outputs['Position'], 'Color1': (.5, .45, .4, 1), 'Color2': (.2, .22, .25, 1), 'Scale': 1.3}); return catcher(obj(s, name, prim('plane', size=size), (0, 0, z), mat=g.end(g.pbr(Base_Color=ch.outputs[0], Roughness=rough).outputs[0])))
def catch_clear():
    """Shadow catcher on a transparent film: sky and sun, contact, colours on the floor, glass and a half transparent card in front of it."""
    s = reset(360, 220, elev=.7); s.render.film_transparent = True; cam(s, (0, -7, 2.8), (0, 0, .5), 38); rgba(); catch_floor(s); catch_things(s); return [1]
def catch_film():
    """Shadow catchers in front of a sky that stays: the plain and a glossy one, out of focus, with a sun lamp and an area lamp."""
    s = reset(360, 220, elev=.7); next(n for n in s.world.node_tree.nodes if n.type == 'TEX_SKY').sun_disc = False; cam(s, (0, -7, 2.8), (0, 0, .5), 38, (6.5, .6)); rgba(); catch_floor(s, 9., .25); catch_things(s); lamp(s, 'sun', 'SUN', (0, 0, 5), (.7, .2, .4), energy=2., angle=.05); lamp(s, 'panel', 'AREA', (-2.5, -1.5, 3.), (.5, -.6, 0), (1, .8, .6), energy=60., size=1.); return [1]
def catch_apart():
    """The shadow as a pass of its own, as the compositor needs it."""
    s = reset(360, 220, elev=.7); s.render.film_transparent = True; cam(s, (.5, -7, 2.4), (0, 0, .5), 38); s.view_layers[0].cycles.use_pass_shadow_catcher = True; catch_floor(s); catch_things(s)
    def keep(s, *a): i = s.render.image_settings; i.media_type = 'MULTI_LAYER_IMAGE'; i.file_format = 'OPEN_EXR_MULTILAYER'; i.color_depth = '32'
    bpy.app.handlers.render_pre.append(keep); return [1]
def catch_none():
    """The pass Shadow Catcher without a shadow catcher: white, or a compositor that multiplies with it makes the picture black."""
    s = reset(200, 140, elev=.7); cam(s, (.5, -7, 2.4), (0, 0, .5), 38); s.view_layers[0].cycles.use_pass_shadow_catcher = True; rgba(); catch_floor(s).is_shadow_catcher = False; catch_things(s)
    def keep(s, *a): i = s.render.image_settings; i.media_type = 'MULTI_LAYER_IMAGE'; i.file_format = 'OPEN_EXR_MULTILAYER'; i.color_depth = '32'
    bpy.app.handlers.render_pre.append(keep); return [1]
def catch_many():
    """Several catchers over and behind each other, as parts of collections and children, with holes, half transparent and hidden from some rays; holdouts in front and behind; lamps that do not light the catchers; a little fog and hair."""
    s = reset(360, 240, elev=.6); s.render.film_transparent = True; cam(s, (0, -8, 3.2), (0, 0, .8), 36); cyc(s, transparent_max_bounces=6, volume_bounces=1); rgba(); next(n for n in s.world.node_tree.nodes if n.type == 'TEX_SKY').sun_disc = False
    catch_floor(s, 5.); catch_floor(s, 3., name='rug', z=.02).location.x = 1.5; o = catch_floor(s, 4., name='wall'); o.location, o.rotation_euler = (-.5, 2.4, 1.5), (1.5, 0, .1); o.visible_shadow = False; q = M('red'); red = q.end(q.pbr(Base_Color=(.7, .07, .04, 1), Roughness=.5).outputs[0])
    q = M('fence'); ch = q.n('TexChecker', {'Vector': q.n('TexCoord').outputs['UV'], 'Scale': 6.}); catcher(obj(s, 'fence', prim('plane', size=1.6), (2.3, .9, .8), (1.5, 0, -.3), mat=q.end(q.pbr(Base_Color=(.6, .6, .5, 1), Alpha=ch.outputs['Fac']).outputs[0]))); catcher(obj(s, 'veil', prim('plane', size=1.3), (-2.4, -1., .7), (1.4, 0, .2), mat=half('veil', (.5, .5, .5, 1), .4)))
    co = bpy.data.collections.new('Set'); obj(s, 'step', prim('cube', size=.7), (0, 0, .35), mat=red, col=co); catcher(obj(s, 'slab', prim('cube', size=.5), (.8, 0, .25), mat=red, col=co))
    for i in range(2): e = bpy.data.objects.new(f'set{i}', None); e.instance_type = 'COLLECTION'; e.instance_collection = co; e.location = (-1.9+1.6*i, .7-.6*i, 0); e.is_shadow_catcher = i == 1; s.collection.objects.link(e)
    ball(s, 'ball', (.6, 1.2, .6), red); ball(s, 'cut', (1.5, -1.2, .4), red, .4).is_holdout = True; catcher(ball(s, 'both', (-.2, -1.7, .3), red, .3)).is_holdout = True; ball(s, 'behind', (-1.4, 3.4, 1.4), red, .6); q = M('hair'); tufts(s, 'tuft', (2.5, -.2, 0), q.end(q.pbr(Base_Color=(.2, .5, .1, 1)).outputs[0]), n=80); ball(s, 'fog', (-.4, -.6, 1.6), vol('fog', 'VolumePrincipled', Color=(.7, .8, .9, 1), Density=1.2), .6, 48)
    lamp(s, 'both_see', 'POINT', (2., -2., 3.), color=(1, .7, .4), energy=120., shadow_soft_size=.3); lamp(s, 'only_things', 'SPOT', (-2.5, -2.5, 3.5), (.6, -.6, 0), (.4, .6, 1), energy=400., spot_size=1.2, shadow_soft_size=.1).is_shadow_catcher = False; return [1]
def catch_thin(s, clear):
    """Catchers with a lot of edges and half transparent ones, hard shadows on them, nothing but the sky behind."""
    s.render.film_transparent = clear; rgba(); next(n for n in s.world.node_tree.nodes if n.type == 'TEX_SKY').sun_disc = False; cam(s, (0, -8, 1.6), (0, 0, 1.6), 40, (8., 2.)); lamp(s, 'sun', 'SUN', (0, 0, 5), (.9, .1, .3), energy=3., angle=.01); q = M('red'); red = q.end(q.pbr(Base_Color=(.7, .07, .04, 1), Roughness=.5).outputs[0])
    for i, f in enumerate((.4, .75)): catcher(obj(s, f'veil{i}', prim('plane', size=1.5), (-2.4+1.7*i, 0, 2.6), (1.45, 0, 0), mat=half(f'veil{i}', (.5, .5, .5, 1), f)))
    q = M('cut'); mix = q.n('MixShader', {0: .5, 1: q.n('BsdfDiffuse', {'Color': (.5, .5, .5, 1)}).outputs[0], 2: q.n('Holdout').outputs[0]}); catcher(obj(s, 'cut', prim('plane', size=1.5), (1., 0, 2.6), (1.45, 0, 0), mat=q.end(mix.outputs[0]))); ball(s, 'behind', (-.4, 1., 2.7), red, .4); obj(s, 'front', prim('plane', size=.7), (-2.6, -.6, 2.2), (1.45, 0, 0), mat=half('front', (.2, .6, .2, 1), .5, (.9, .8, .6, 1)))
    q = M('grey'); grey = q.end(q.pbr(Base_Color=(.5, .5, .5, 1), Roughness=.8).outputs[0])
    for i in range(14): catcher(obj(s, f'bar{i}', prim('cube', size=1.), (-2.9+.22*i, 0, .85), (0, .15, 0), (.05, .05, 1.3), mat=grey))
    q = M('net'); ch = q.n('TexChecker', {'Vector': q.n('TexCoord').outputs['UV'], 'Scale': 16.}); catcher(obj(s, 'net', prim('plane', size=1.5), (1.2, 0, .85), (1.45, 0, 0), mat=q.end(q.pbr(Base_Color=(.6, .6, .5, 1), Alpha=ch.outputs['Fac']).outputs[0]))); catcher(tufts(s, 'tuft', (2.7, 0, .2), grey, n=90, length=3.))
    for i in range(5): o = obj(s, f'block{i}', prim('cube', size=.45), (-2.5+1.15*i, -1.5, 3.3-1.6*(i % 2)), (.3, .4, 0), mat=red); o.visible_camera = False
def catch_edges():
    s = reset(360, 260, elev=.5); catch_thin(s, True); return [1]
def catch_edges_sky():
    s = reset(360, 260, elev=.5); catch_thin(s, False); return [1]
def catch_haze():
    """Fog in the whole world and in a ball: in the picture without other objects there is none, so it darkens the catchers. The limits only cut off single huge samples that Cycles finds in fog."""
    s = reset(300, 200, sky=False); s.render.film_transparent = True; cam(s, (0, -7, 2.8), (0, 0, .5), 38); cyc(s, volume_bounces=1, sample_clamp_direct=100, sample_clamp_indirect=100); rgba(); catch_floor(s); catch_things(s); W = s.world.node_tree; W.nodes['Background'].inputs['Strength'].default_value = 0.; v = W.nodes.new('ShaderNodeVolumePrincipled'); v.inputs['Density'].default_value = .04; W.links.new(v.outputs[0], W.nodes['World Output'].inputs['Volume'])
    ball(s, 'fog', (-.4, -.6, 1.6), vol('fog', 'VolumePrincipled', Color=(.7, .8, .9, 1), Density=1.2), .6, 48); lamp(s, 'key', 'POINT', (2.6, -3.5, 5.), color=(1, .7, .4), energy=700., shadow_soft_size=.3); lamp(s, 'panel', 'AREA', (-2.5, -1.5, 3.), (.5, -.6, 0), (.6, .8, 1), energy=200., size=1.); return [1]
def catch_moves():
    """As over a real shot: a moving camera and a moving ball with motion blur, a picture as the sky, an object that becomes a catcher, a displaced catcher."""
    s = reset(360, 220); s.render.film_transparent = True; rgba(); W = s.world.node_tree; n = 128; Y, X = np.mgrid[0:n, 0:2*n]/n; a = np.stack([.25+.3*Y, .3+.3*Y, .4+.35*Y], -1)*(.6+.5*smooth_noise(2*n, 8)[:n, :, None]); a += 60*np.exp(-((X-.6)**2+(Y-.75)**2)*900)[..., None]*[1, .85, .6]
    im = bpy.data.images.new('studio', 2*n, n, float_buffer=True); im.pixels.foreach_set(np.concatenate([a, np.ones((n, 2*n, 1))], -1).astype('f').ravel()); im.filepath_raw = os.path.join(TEX, 'studio.exr'); im.file_format = 'OPEN_EXR'; im.save(); e = W.nodes.new('ShaderNodeTexEnvironment'); e.image = bpy.data.images.load(os.path.join(TEX, 'studio.exr')); W.links.new(e.outputs[0], W.nodes['Background'].inputs[0]); W.nodes['Background'].inputs[1].default_value = 1.
    c = cam(s, (-.5, -7, 2.6), (0, 0, .5), 38); drift(c, (-1., -7, 2.6), (1.4, -6.6, 2.9), .1); g = M('ground'); t = g.n('TexNoise', {'Vector': g.n('TexCoord').outputs['Object'], 'Scale': 1.5}); g.nt.links.new(g.n('Displacement', {'Height': t.outputs[0], 'Scale': .3, 'Midlevel': .6}).outputs[0], g.out.inputs['Displacement']); g.m.displacement_method = 'BOTH'; catcher(obj(s, 'ground', prim('grid', size=7., x_subdivisions=80, y_subdivisions=80), mat=g.end(g.pbr(Base_Color=(.4, .38, .35, 1), Roughness=.6).outputs[0])))
    catch_things(s); o = s.objects['red']; pace(o, 'location', (-2.2, -.2, .9), (-1.4, .1, .7), (-.9, -.2, 1.), frames=(0, 2, 4)); o = s.objects['blue']
    for f, k in ((1, False), (2, True)): o.is_shadow_catcher = k; o.keyframe_insert('is_shadow_catcher', frame=f)
    return [1, 2]
OPEN_ENDS = ('hair_thick', 'hair_plain_thick')      # on the CPU, Cycles shows the inside of a cut thick strand; on the GPU it does not, and neither does Hayate
def clamped(make, limit=4.):
    """A scene with Clamping > Indirect Light: how much is cut off a light sample depends on how likely that light is chosen, so the light tree and the share of the sky have to be those of Cycles."""
    fr = make(); cyc(bpy.context.scene, sample_clamp_indirect=limit); return fr
def clear_glass_clamped(): return clamped(clear_glass)
def hair_clamped(): return clamped(hair)
def lamps_many_clamped(): return clamped(lamps_many)
S = dict(sky_things=sky_things, lamps_negative=lamps_negative, fog_clamped=fog_clamped, black_neg=black_neg, black_neg_plain=black_neg_plain, black_sky=black_sky, black_rays=black_rays, black_spot=black_spot, clear_glass_clamped=clear_glass_clamped, hair_clamped=hair_clamped, lamps_many_clamped=lamps_many_clamped, catch_clear=catch_clear, catch_film=catch_film, catch_apart=catch_apart, catch_none=catch_none, catch_many=catch_many, catch_haze=catch_haze, catch_edges=catch_edges, catch_edges_sky=catch_edges_sky, catch_moves=catch_moves, mixed=mixed, udim=udim, moving_ramps=moving_ramps, shutter_start=shutter_start, shutter_end=shutter_end, override=override, filters=filters, ortho=ortho, panoramas=panoramas, film_clear=film_clear, holdouts=holdouts, clear_glass=clear_glass, glow_sea=glow_sea, glow_panels=glow_panels, tree_far=tree_far, leaf_pairs=leaf_pairs, picture_alpha=picture_alpha, tree_limit=tree_limit, sky_bright=sky_bright, sky_large=sky_large, sky_rays=sky_rays, pointiness=pointiness, pointiness_moves=pointiness_moves, covers=covers, collections=collections, no_uv=no_uv, sequences=sequences, animated=animated, simplify=simplify, hair=hair, hair_thick=hair_thick, hair_huang=hair_huang, hair_motion=hair_motion, hair_motion_thick=hair_motion_thick, hair_points=hair_points, hair_fur=hair_fur, hair_plain=hair_plain, hair_plain_thick=hair_plain_thick, hair_plain_linear=hair_plain_linear, volume_motion=volume_motion, grids=grids, clouds=clouds, fog=fog, volumes=volumes, world_fog=world_fog, subsurface=subsurface, adaptive=adaptive, world_rays=world_rays, inst_attrs=inst_attrs, lamps_sky=lamps_sky, particles=particles, motion=motion, displace=displace, glass=glass, glass_even=glass_even, water=water, thin=thin, ray_visibility=ray_visibility, behind=behind, nodes_bump=nodes_bump, coat_sheen=coat_sheen, bigfloor=bigfloor, spheres=spheres, instances=instances, leaf=leaf, box=box, lamps_point=lamps_point, lamps_spot=lamps_spot, lamps_area=lamps_area, lamps_sun=lamps_sun, lamps_many=lamps_many)
for nm in [x for x in A if x in S] or list(S):
    fr = S[nm](); s = bpy.context.scene; bpy.ops.file.pack_all if 0 else None; p = os.path.join(HERE, f'test_{nm}.blend'); s.cycles.samples = SPP; s.frame_start, s.frame_end = min(fr), max(fr); bpy.ops.wm.save_as_mainfile(filepath=p); bpy.ops.file.make_paths_relative(); bpy.ops.wm.save_mainfile()
    if '--noref' in A: continue
    c = s.cycles; c.use_adaptive_sampling = False; c.use_denoising = False; i = s.render.image_settings; i.media_type = 'IMAGE'; i.file_format = 'OPEN_EXR'; i.color_mode = 'RGB'; i.color_depth = '32'; s.render.use_file_extension = False
    if nm in OPEN_ENDS:
        p = bpy.context.preferences.addons['cycles'].preferences; p.compute_device_type = 'OPTIX'; p.get_devices(); c.device = 'GPU'
        for d in p.devices: d.use = d.type == 'OPTIX'
    for f in fr: t = time.time(); s.frame_set(f); s.render.filepath = os.path.join(HERE, f'ref_{nm}_{f:04d}.exr'); bpy.ops.render.render(write_still=True); print('[ref]', nm, f, f'{time.time()-t:.1f}s', flush=True)
