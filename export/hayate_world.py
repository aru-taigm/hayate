# SPDX-FileCopyrightText: 2011-2026 Blender Foundation
# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""World export: the environment is baked through Cycles itself (panoramic camera, 1 sample at the texel centre), the sun disc is measured through Cycles and fitted to the
formula of kernel/svm/sky.h. Directions follow Cycles' direction_to_equirectangular; row 0 is the bottom."""
import bpy, os, math, time
import numpy as np
from mathutils import Matrix
import hayate_export as H

PANO = Matrix(((0, 0, -1, 0), (-1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 0, 1)))      # makes the Cycles panorama frame equal to the world frame

def read_exr(p):
    import OpenImageIO as oiio
    i = oiio.ImageInput.open(p); s = i.spec(); a = np.asarray(i.read_image('float')).reshape(s.height, s.width, s.nchannels)[:, :, :3]; i.close(); return a[::-1].copy()

class Stage:
    """Empty scene with one camera; renders the world with the CPU."""
    def __init__(o, world, tmp):
        f = bpy.context.scene.frame_current; o.s = bpy.data.scenes.new('__hayate_world__'); o.s.frame_current = f; o.s.world = world; o.cd = bpy.data.cameras.new('__hayate_world__'); o.c = bpy.data.objects.new('__hayate_world__', o.cd); o.s.collection.objects.link(o.c); o.s.camera = o.c; o.tmp = tmp; o.obs = []
        s = o.s; s.render.engine = 'CYCLES'; c = s.cycles; c.device = 'CPU'; c.samples = 1; c.use_adaptive_sampling = False; c.use_denoising = False; c.pixel_filter_type = 'BLACKMAN_HARRIS'; c.filter_width = .01; c.sample_clamp_direct = c.sample_clamp_indirect = 0; c.film_exposure = 1; c.use_auto_tile = False
        if H.Images.limit: s.render.use_simplify = True; c.texture_limit_render = str(H.Images.limit)      # it also holds for the sky texture
        r = s.render; r.resolution_percentage = 100; r.use_motion_blur = False; r.film_transparent = False; r.use_compositing = False; r.use_sequencer = False; r.use_file_extension = False; i = r.image_settings
        if hasattr(i, 'media_type'): i.media_type = 'IMAGE'
        i.file_format = 'OPEN_EXR'; i.color_mode = 'RGB'; i.color_depth = '32'; i.exr_codec = 'NONE'; o.cd.clip_start = 1e-3; o.cd.clip_end = 1e6
    def render(o, w, h):
        r = o.s.render; r.resolution_x, r.resolution_y = w, h; r.filepath = o.tmp; bpy.ops.render.render(scene=o.s.name, write_still=True); a = read_exr(o.tmp); os.remove(o.tmp)
        if a.shape[:2] != (h, w): raise RuntimeError(f'world bake: size {a.shape}')
        return a
    def pano(o, w, h, lat=(-math.pi/2, math.pi/2)):
        d = o.cd; d.type = 'PANO'; d.panorama_type = 'EQUIRECTANGULAR'; d.latitude_min, d.latitude_max = lat; d.longitude_min, d.longitude_max = -math.pi, math.pi; o.c.matrix_world = PANO; return o.render(w, h)
    def persp(o, m, fov, w, h):
        d = o.cd; d.type = 'PERSP'; d.sensor_fit = 'HORIZONTAL'; d.sensor_width = 36; d.lens = 18/math.tan(fov/2); o.c.matrix_world = Matrix(m); return o.render(w, h)
    def close(o): bpy.data.scenes.remove(o.s); bpy.data.objects.remove(o.c); bpy.data.cameras.remove(o.cd)

def look(d):
    """Camera matrix looking along d."""
    z = -np.asarray(d, 'f8'); z /= np.linalg.norm(z); up = np.array([0, 0, 1.]) if abs(z[2]) < .999 else np.array([0, 1., 0]); x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x); m = np.eye(4); m[:3, 0], m[:3, 1], m[:3, 2] = x, y, z; return m
def persp_dirs(m, fov, w, h):
    t = math.tan(fov/2); x = ((np.arange(w)+.5)/w*2-1)*t; y = ((np.arange(h)+.5)/h*2-1)*t*h/w; X, Y = np.meshgrid(x, y); d = np.stack([X, Y, -np.ones_like(X)], -1)@m[:3, :3].T; return d/np.linalg.norm(d, axis=-1, keepdims=True)
def pano_dirs(w, h, lat=(-math.pi/2, math.pi/2)):
    ph = math.pi-2*math.pi*(np.arange(w)+.5)/w; e = lat[0]+(lat[1]-lat[0])*(np.arange(h)+.5)/h; return np.stack([np.cos(e)[:, None]*np.cos(ph), np.cos(e)[:, None]*np.sin(ph), np.repeat(np.sin(e)[:, None], w, 1)], -1)

def sun_dir(node):
    e, r = node.sun_elevation, node.sun_rotation; return np.array([math.cos(e)*math.sin(r), math.cos(e)*math.cos(r), math.sin(e)])
def sun_eval(sun, d):
    """Radiance of the exported sun for unit directions."""
    s = np.array(sun['dir']); r = sun['angular_radius']; a = 2*np.arcsin(np.clip(np.linalg.norm(d-s, axis=-1)/2, 0, 1)); el = np.arcsin(np.clip(d[..., 2], -1, 1)); es = math.asin(s[2]); y = ((el-es)/(2*r)+.5)[..., None]
    L = (np.array(sun['radiance_bottom'])*(1-y)+np.array(sun['radiance_top'])*y)*(1-sun['limb']*(1-np.sqrt(np.clip(1-(a/r)**2, 0, 1))))[..., None]; return np.where(((a < r) & (el > sun['horizon']))[..., None], L, 0)
def env_eval(env, d):
    """Bilinear lookup like Cycles (repeat in u, clamp in v)."""
    h, w = env.shape[:2]; u = (.5-np.arctan2(d[..., 1], d[..., 0])/(2*math.pi))*w-.5; v = (1-np.arccos(np.clip(d[..., 2], -1, 1))/math.pi)*h-.5; i, j = np.floor(u).astype(int), np.floor(v).astype(int); fu, fv = (u-i)[..., None], (v-j)[..., None]; g = lambda y, x: env[np.clip(y, 0, h-1), x % w]
    return (g(j, i)*(1-fu)+g(j, i+1)*fu)*(1-fv)+(g(j+1, i)*(1-fu)+g(j+1, i+1)*fu)*fv

def measure_sun(st, node):
    """Difference sun on / off through a tele camera, fitted to the kernel's formula."""
    R = node.sun_size/2; d = sun_dir(node); es = math.asin(d[2]); alt = node.altitude; hor = -math.acos(6360000.0/(6360000.0+alt)) if alt > 0 else 0.0; m = look(d); fov = 2.6*R; n = 256; node.sun_disc = True; on = st.persp(m, fov, n, n); node.sun_disc = False; off = st.persp(m, fov, n, n); D = on-off; Q = persp_dirs(m, fov, n, n)
    a = 2*np.arcsin(np.linalg.norm(Q-d, axis=-1)/2); el = np.arcsin(Q[..., 2]); out = a > R*1.02
    if D[out].max() > D.max()*1e-4: raise RuntimeError('sun: light outside the expected disc, direction or size is wrong')
    k = (a < R*.985) & (el > hor+R*.02)
    if k.sum() < 50: return None, off
    if not D.max() > 0: return dict(dir=d.tolist(), angular_radius=R, radiance_bottom=[0, 0, 0], radiance_top=[0, 0, 0], radiance_rgb_center=[0, 0, 0], limb=.6, horizon=hor, fit_error=0, irradiance_normal=[0, 0, 0]), off      # this kind of ray does not see it
    y = (el-es)/(2*R)+.5; l = 1-.6*(1-np.sqrt(1-(a[k]/R)**2)); A = np.c_[l*(1-y[k]), l*y[k]]; X, *_ = np.linalg.lstsq(A, D[k], rcond=None); res = float(np.abs(A@X-D[k]).max()/D.max())
    if res > 5e-3: raise RuntimeError(f'sun: the measured disc does not follow the formula (largest error {res:.3g} of the peak)')
    sun = dict(dir=d.tolist(), angular_radius=R, radiance_bottom=X[0].tolist(), radiance_top=X[1].tolist(), radiance_rgb_center=X.mean(0).tolist(), limb=.6, horizon=hor, fit_error=res)
    r = (np.arange(400)+.5)/400*R; w = 2*math.pi*np.sin(r)*np.cos(r)*R/400*(1-.6*(1-np.sqrt(1-(r/R)**2))); sun['irradiance_normal'] = (X.mean(0)*w.sum()).tolist(); return sun, off

# What Light Path says to the world, per kind of ray. The first is light sampling (Cycles asks without any flag), the others are rays that leave the scene; miss.hlsl computes the same numbers.
KINDS = [set(), {'Camera'}, {'Diffuse', 'Reflection'}, {'Diffuse', 'Transmission'}, {'Glossy', 'Reflection'}, {'Glossy', 'Reflection', 'Singular'}, {'Glossy', 'Transmission'}, {'Glossy', 'Transmission', 'Singular'}, {'Volume Scatter'}]
def ray_kinds(tree, live):
    """Outputs of Light Path nodes that the world uses."""
    S = {l[1] for l in tree['links'] if live.get(l[0]) == 'LIGHT_PATH'}; bad = sorted(x for x in S if not (x.startswith('Is ') and x.endswith(' Ray')))
    if bad: raise H.Unsupported(f'world: Light Path output {bad}')
    return sorted({x[3:-4] for x in S})
def settle(tree, kind, groups):
    """Replaces the Light Path nodes of a copied tree by constants."""
    for n in list(tree.nodes):
        if n.type == 'GROUP' and n.node_tree:
            k = n.node_tree
            if k.name not in groups: c = groups[k.name] = k.copy(); groups[c.name] = c; settle(c, kind, groups)
            n.node_tree = groups[k.name]
        if n.type != 'LIGHT_PATH': continue
        for s in n.outputs:
            for l in list(s.links): v = tree.nodes.new('ShaderNodeValue'); v.outputs[0].default_value = float(s.name[3:-4] in kind); tree.links.new(v.outputs[0], l.to_socket)

def volume_material(ex, w, t):
    """The volume of the world as one more material without a surface. Returns its number."""
    N = {n['name']: n for n in t.tree['nodes']}; out = next(n for n in N.values() if n['type'] == 'OUTPUT_WORLD'); links = [l for l in t.tree['links'] if l[2] != out['name'] or l[3] == 'Volume']; seen = {out['name']}; todo = [out['name']]
    while todo:
        k = todo.pop()
        for a, _, b, _ in links:
            if b == k and a not in seen: seen.add(a); todo.append(a)
    tree = dict(nodes=[dict(n, type='OUTPUT_MATERIAL') if n is out else n for k, n in N.items() if k in seen], links=[l for l in links if l[2] in seen])
    ex.mats.append(dict(name='*world volume', tree=tree, transparent_shadow=True, cycles={}, _needs=set(), _moves=None)); ex.trees.append(t); return len(ex.mats)-1

def export(ex, w):
    """ex: hayate_export.Exporter. Returns scene.json's world. rays: number of the map (0: this one, else maps[i-1]) for every kind of ray, when they differ. volume: number of the material that fills the world."""
    out = w and w.node_tree and H.out_world(w.node_tree)
    if not out or not out.inputs['Volume'].is_linked: return export_surface(ex, w)
    t = H.Tree(w.node_tree, H.out_world, 'world', None); z = w.copy(); T = z.node_tree
    try:
        for l in list(H.out_world(T).inputs['Volume'].links): T.links.remove(l)
        r = export_surface(ex, z)
    finally: bpy.data.worlds.remove(z)
    ex.world_tree = t; r['tree'] = t.tree; r['volume'] = volume_material(ex, w, t); return r

def again(ex, w, prefix):
    """The sky of another frame: the same as export() without the volume, which is a material. prefix: of the files."""
    t = ex.world_tree; z = w; out = H.out_world(w.node_tree); ex.world_prefix = prefix
    try:
        if out.inputs['Volume'].is_linked:
            z = w.copy()
            for l in list(H.out_world(z.node_tree).inputs['Volume'].links): z.node_tree.links.remove(l)
        r = export_surface(ex, z)
    finally:
        ex.world_tree = t; ex.world_prefix = ''
        if z is not w: bpy.data.worlds.remove(z)
    if ex.world_volume is not None: r['volume'] = ex.world_volume
    return {k: v for k, v in r.items() if k not in ('tree', 'check')}

def export_surface(ex, w):
    if w is None or not w.node_tree: return bake(ex, w, None, '')
    t = H.Tree(w.node_tree, H.out_world, 'world', None); used = ray_kinds(t.tree, {n['name']: n['type'] for n in t.tree['nodes']}); hide = not w.cycles_visibility.camera
    if not used and not hide: return bake(ex, w, None, '')
    keys = [tuple(x in k for x in used) for k in KINDS]; keys[1] = None if hide else keys[1]; first = list(dict.fromkeys(keys)); r = bake(ex, w, KINDS[0], ''); r['maps'] = []
    for i, k in enumerate(first[1:], 1): r['maps'].append(dict(env=None, sun=None) if k is None else {a: b for a, b in bake(ex, w, KINDS[keys.index(k)], f'_{i}').items() if a in ('env', 'env_horizon', 'sun', 'check')})
    r['rays'] = [first.index(k) for k in keys]; return r

def estimate(tree, output='OUTPUT_WORLD'):
    """How strong Cycles takes the shader of the world to be before it looks at it (output_estimate_emission()): colour times strength, 1 for what is linked. Its light tree multiplies the average radiance, which holds the strength already, with this. Materials: glow()."""
    N = {n['name']: n for n in tree['nodes']}; L = {(l[2], l[3]): l[0] for l in tree['links']}
    OP = dict(ADD=np.add, SUBTRACT=np.subtract, MULTIPLY=np.multiply, DIVIDE=lambda a, b: np.where(b == 0, 0, a/np.where(b == 0, 1, b)), POWER=lambda a, b: np.abs(a)**b)
    def const(k):                                                               # Blender works out nodes that only have constants before Cycles sees them
        n = N[k]
        if n['type'] in ('VALUE', 'RGB', 'ANIM'): return next(iter(n['outs'].values()), None)
        if n['type'] != 'MATH' or n['props'].get('operation') not in OP: return None
        a, b = (const(L[k, x]) if (k, x) in L else n['ins'].get(x) for x in ('Value', 'Value_001'))
        if a is None or b is None: return None
        r = OP[n['props']['operation']](*(np.mean(x[:3]) if isinstance(x, (list, tuple)) else x for x in (a, b))); return float(np.clip(r, 0, 1) if n['props'].get('use_clamp') else r)
    def value(n, k):
        s = L.get((n['name'], k)); v = n['ins'].get(k) if s is None else const(s)
        return np.array(v[:3], 'd') if isinstance(v, (list, tuple)) else np.full(3, 1. if v is None else v, 'd')
    def shader(k):
        n = N.get(k); t = n and n['type']
        if t in ('BACKGROUND', 'EMISSION'): return value(n, 'Color')*value(n, 'Strength')
        if t in ('ADD_SHADER', 'MIX_SHADER'):
            i = [x for x in n['in_types'] if n['in_types'][x] == 'SHADER']; a, b = (shader(L.get((k, x))) for x in i); f = next((x for x in n['in_types'] if x not in i), None)
            if f is None or (k, f) in L: return a+b
            f = min(max(float(value(n, f)[0]), 0.), 1.); return a*(1-f)+b*f
        if t == 'BSDF_PRINCIPLED': return value(n, 'Emission Color')*value(n, 'Emission Strength')
        return np.zeros(3) if n is None or output != 'OUTPUT_WORLD' else np.ones(3)
    r = shader(next((l[0] for l in tree['links'] if N[l[2]]['type'] == output and l[3] == 'Surface' and N[l[2]]['props'].get('is_active_output', True)), None)); return float(r.mean()) if output == 'OUTPUT_WORLD' else r
def glow(tree, sampling):
    """A material that Cycles counts among the lights (Shader::estimate_emission()): its strength for the light tree and the sides that shine, or None."""
    e = np.abs(estimate(tree, 'OUTPUT_MATERIAL'))
    if not e.any() or sampling == 'NONE' or (sampling == 'AUTO' and e.max() <= .5): return None
    return dict(strength=float(e.mean()), sides=dict(FRONT=1, BACK=2).get(sampling, 3))
MAX_WIDTH = 8192
def map_width(tree, least):
    """Width of the baked map. It must not be coarser than the pictures in the world: a sun of a few texels would fall between the points that are looked up, or count too often."""
    k = [n['img']['size'][0] for n in tree['nodes'] if n['type'] == 'TEX_ENVIRONMENT' and n.get('img')]; k = [2**math.ceil(math.log2(x)) for x in k if x > 0]; return min(max([least]+k), 2*MAX_WIDTH)
def sampling_size(w, tree):
    """Size of the map from which Cycles samples the world (LightManager::device_update_background)."""
    if getattr(w.cycles, 'sampling_method', 'AUTOMATIC') == 'MANUAL': n = w.cycles.sample_map_resolution; return n, n//2
    k = [n['img']['size'] for n in tree['nodes'] if n['type'] == 'TEX_ENVIRONMENT' and n.get('img')]+[(512, 256) for n in tree['nodes'] if n['type'] == 'TEX_SKY' and n['props'].get('sun_disc')]
    if sum(1 for n in tree['nodes'] if n['type'] == 'TEX_SKY' and n['props'].get('sun_disc')) != 1: k.append((4096, 2048))      # not exactly one sun (Cycles counts every Sky with sun_disc, whatever its type)
    return max(x for x, _ in k), max(y for _, y in k)
def panorama(st, n):
    """The map, n texels wide; above MAX_WIDTH every 2 x 2 texels become their mean."""
    a = st.pano(n, n//2); return a if n <= MAX_WIDTH else (a[::2, ::2]+a[1::2, ::2]+a[::2, 1::2]+a[1::2, 1::2])*.25
def bake(ex, w, kind, tag):
    """One map: the world as the given kind of ray sees it."""
    ex.world_tree = None
    if w is None: return dict(tree=dict(nodes=[], links=[]), env=None, sun=None, color=[0, 0, 0])
    t = H.Tree(w.node_tree, H.out_world, 'world', None); ex.world_tree = t; bad = [n['type'] for n in t.tree['nodes'] if n['type'] in ('CAMERA', 'SCRIPT', 'AMBIENT_OCCLUSION')]
    if bad: raise H.Unsupported(f'world: {bad} (the environment must only depend on the direction)')
    W = w.copy(); W.cycles_visibility.camera = True; groups = {}
    if kind is not None: settle(W.node_tree, kind, groups)
    st = Stage(W, os.path.join(ex.out, '_world.exr')); live = {n['name'] for n in t.tree['nodes']}; sky = [n for n in W.node_tree.nodes if n.type == 'TEX_SKY' and n.name in live and n.sky_type in ('SINGLE_SCATTERING', 'MULTIPLE_SCATTERING') and n.sun_disc]
    if any(n['type'] == 'TEX_SKY' and '/' in n['name'] and n['props'].get('sun_disc') for n in t.tree['nodes']): raise H.Unsupported('world: sky with a sun disc inside a node group')
    if len(sky) > 1: raise H.Unsupported('world: more than one sun disc')
    sun = None
    try:
        if sky:
            if any(l.is_valid for l in sky[0].inputs[0].links): raise H.Unsupported('world: the Sky vector is linked')
            sun, _ = measure_sun(st, sky[0]); sky[0].sun_disc = False
        pre = getattr(ex, 'world_prefix', ''); N = map_width(t.tree, ex.a.env_width); env = panorama(st, N); N = env.shape[1]; env.astype('<f4').tofile(os.path.join(ex.out, f'{pre}env{tag}.bin')); r = dict(tree=t.tree, env=dict(file=f'{pre}env{tag}.bin', w=N, h=N//2), sun=sun)
        if any(n['type'] == 'TEX_SKY' for n in t.tree['nodes']):                 # the sky changes fast next to the horizon
            la = math.radians(1.5); hs = st.pano(4096, 512, (-la, la)); hs.astype('<f4').tofile(os.path.join(ex.out, f'{pre}env_horizon{tag}.bin')); r['env_horizon'] = dict(file=f'{pre}env_horizon{tag}.bin', w=4096, h=512, elev_min=-la, elev_max=la)
        if not tag:                                                              # the engine needs it where the picture depends on how the world is sampled
            a, b = sampling_size(w, t.tree); r['mis'] = dict(w=a, h=b)
            c = getattr(ex.s, 'cycles', None); clamps = bool(c) and (c.sample_clamp_direct > 0 or c.sample_clamp_indirect > 0)      # only then (or when the kinds of rays see different worlds) does the engine read it
            if (a, b) != (N, N//2) and a <= MAX_WIDTH and (kind is not None or clamps or any(n['type'] == 'TEX_ENVIRONMENT' for n in t.tree['nodes'])):      # Cycles' own points, a procedural sky included
                st.pano(a, b).astype('<f4').tofile(os.path.join(ex.out, f'{pre}env_mis.bin')); r['mis']['file'] = f'{pre}env_mis.bin'
        r['estimate'] = estimate(t.tree); r['sampled'] = getattr(w.cycles, 'sampling_method', 'AUTOMATIC') != 'NONE'
        if not ex.a.no_world_check and not pre: r['check'] = check(st, env, sun, sky[0] if sky else None)
    finally:
        st.close(); bpy.data.worlds.remove(W); [bpy.data.node_groups.remove(g) for g in {x.as_pointer(): x for x in groups.values()}.values()]
    return r

def check(st, env, sun, node):
    """Compare env + sun with what a Cycles camera sees in a few directions."""
    if node: node.sun_disc = True
    out = {}; views = [('up', (0.02, .01, 1), 1.2), ('horizon', (.8, .6, .02), 1.2), ('back', (-.7, -.6, .3), 1.2)]
    if sun: views.append(('sun', sun['dir'], .35))
    for nm, d, fov in views:
        m = look(d); a = st.persp(m, fov, 256, 256); q = persp_dirs(m, fov, 256, 256); b = env_eval(env, q); k = np.ones(a.shape[:2], bool)
        if sun: b = b+sun_eval(sun, q); g = np.linalg.norm(q-np.array(sun['dir']), axis=-1); k = abs(g-sun['angular_radius']) > .002
        out[nm] = dict(mean_rel=float(abs(a[k].mean()-b[k].mean())/max(abs(a[k]).mean(), 1e-9)), p99_rel=float(np.quantile((np.abs(a-b).max(-1)/np.maximum(abs(a).max(-1), 1e-6))[k], .99)))      # abs: a world can have values below 0
    return out
