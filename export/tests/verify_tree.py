# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Flattened node trees (groups in groups, reroutes, muted nodes, conversions at group sockets) evaluated in python against Cycles.  blender -b --factory-startup -P verify_tree.py -- OUTDIR"""
import bpy, sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True
import hayate_export as H, hayate_world as W
OUT = sys.argv[sys.argv.index('--')+1]; os.makedirs(OUT, exist_ok=True); g = np.random.default_rng(int(os.environ.get('SEED', 5))); GREY = np.array([.2126729, .7151522, .0721750])
TY = {'NodeSocketFloat': 'VALUE', 'NodeSocketColor': 'RGBA', 'NodeSocketVector': 'VECTOR'}; KINDS = list(TY)
def leafs(t):
    c = t.nodes.new('ShaderNodeRGB'); c.outputs[0].default_value = (*g.uniform(.05, .95, 3), 1); v = t.nodes.new('ShaderNodeValue'); v.outputs[0].default_value = g.uniform(.05, .95); x = t.nodes.new('ShaderNodeCombineXYZ'); [setattr(i, 'default_value', g.uniform(.05, .95)) for i in x.inputs]; return [(c, 0), (v, 0), (x, 0)]                             # (node, output index): socket pointers die when a reroute changes its type
def group(depth):
    t = bpy.data.node_groups.new('g', 'ShaderNodeTree'); I = [t.interface.new_socket(f'i{j}', in_out='INPUT', socket_type=KINDS[g.integers(3)]) for j in range(3)]; O = [t.interface.new_socket(f'o{j}', in_out='OUTPUT', socket_type=KINDS[g.integers(3)]) for j in range(2)]; i = t.nodes.new('NodeGroupInput'); o = t.nodes.new('NodeGroupOutput'); S = [(i, 0), (i, 1), (i, 2)]+leafs(t); fill(t, S, 6, depth); [t.links.new(at(S[-1-j]), o.inputs[j]) for j in range(2) if g.random() < .85]; return t
at = lambda s: s[0].outputs[s[1]]
def fill(t, S, n, depth):
    pick = lambda: at(S[g.integers(max(0, len(S)-6), len(S))])
    for _ in range(n):
        k = g.integers(6 if depth else 5); N = t.nodes.new
        if k == 0: x = N('ShaderNodeMath'); x.operation = 'MULTIPLY_ADD'; [setattr(i, 'default_value', g.uniform(.1, .5)) for i in x.inputs]
        elif k == 1: x = N('ShaderNodeVectorMath'); x.operation = 'MULTIPLY_ADD'; [setattr(i, 'default_value', g.uniform(.1, .5, 3)) for i in x.inputs if i.type == 'VECTOR']
        elif k == 2: x = N('NodeReroute')
        elif k == 3: x = N('ShaderNodeInvert'); x.inputs['Fac'].default_value = .7 if 'Fac' in x.inputs else 0
        elif k == 4: x = N('ShaderNodeSeparateXYZ')
        else: x = N('ShaderNodeGroup'); x.node_tree = group(depth-1); [setattr(i, 'default_value', g.uniform(.1, .9) if i.type == 'VALUE' else g.uniform(.1, .9, len(i.default_value))) for i in x.inputs]
        [t.links.new(pick(), i) for i in x.inputs if i.enabled and g.random() < (.93 if k == 2 else .75)]
        if k != 2 and g.random() < .2: x.mute = True
        S += [(x, j) for j, s in enumerate(x.outputs) if s.enabled]
def conv(v, a, b):
    if a == b: return v
    if b == 'VALUE': return float(v[:3]@GREY) if a == 'RGBA' else float(np.mean(v[:3]))
    return np.repeat(v, 3) if a == 'VALUE' else v[:3]
def evaluate(tree, name):
    N = {n['name']: n for n in tree['nodes']}; L = {(l[2], l[3]): (l[0], l[1]) for l in tree['links']}; memo = {}
    def inp(n, i):
        if (n['name'], i) in L: a, s = L[n['name'], i]; return conv(out(a, s), N[a]['out_types'][s], n['in_types'][i])
        v = n['ins'][i]; return v if n['in_types'][i] == 'VALUE' else np.array(v[:3], 'f8')
    def out(k, s):
        if (k, s) in memo: return memo[k, s]
        n = N[k]; t = n['type']; p = n['props']
        if t in ('RGB', 'VALUE'): v = n['outs'][s]; v = v if t == 'VALUE' else np.array(v[:3])
        elif t in ('MATH', 'VECT_MATH'): b = 'Value' if t == 'MATH' else 'Vector'; v = inp(n, b)*inp(n, b+'_001')+inp(n, b+'_002') if p['operation'] == 'MULTIPLY_ADD' else inp(n, b)+inp(n, b+'_001')
        elif t == 'INVERT': c, f = inp(n, 'Color'), inp(n, 'Fac'); v = c+(1-c-c)*f
        elif t == 'GAMMA': v = inp(n, 'Color')
        elif t == 'COMBXYZ': v = np.array([inp(n, q) for q in 'XYZ'])
        elif t == 'SEPXYZ': v = float(inp(n, 'Vector')['XYZ'.index(s)])
        else: raise SystemExit('evaluator: '+t)
        memo[k, s] = v; return v
    e = next(n for n in tree['nodes'] if n['type'] == 'EMISSION'); return inp(e, 'Color'), inp(e, 'Strength')
bpy.ops.wm.read_factory_settings(use_empty=True); s = bpy.context.scene; s.render.engine = 'CYCLES'; s.cycles.device = 'CPU'; s.cycles.samples = 1; s.cycles.use_denoising = False; s.cycles.use_adaptive_sampling = False; n = 12
c = bpy.data.objects.new('c', bpy.data.cameras.new('c')); s.collection.objects.link(c); s.camera = c; c.data.type = 'ORTHO'; c.data.ortho_scale = n; c.location = (n/2-.5, n/2-.5, 5); r = s.render; r.resolution_x = r.resolution_y = n*8; r.resolution_percentage = 100; s.cycles.pixel_filter_type = 'BOX'; r.use_file_extension = False; i = r.image_settings; i.media_type = 'IMAGE'; i.file_format = 'OPEN_EXR'; i.color_mode = 'RGB'; i.color_depth = '32'; r.filepath = OUT+'/tree.exr'
me = bpy.data.meshes.new('p'); me.from_pydata([(x+a, y+b, 0) for y in range(n) for x in range(n) for a, b in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))], [], [tuple(range(4*k, 4*k+4)) for k in range(n*n)]); o = bpy.data.objects.new('p', me); s.collection.objects.link(o)
for k in range(n*n):
    m = bpy.data.materials.new(f'm{k:03d}'); m.use_nodes = True; t = m.node_tree; t.nodes.clear(); S = leafs(t); fill(t, S, 14, 2); e = t.nodes.new('ShaderNodeEmission'); t.links.new(at(S[-1]), e.inputs[0]); t.links.new(at(S[-2]), e.inputs[1]) if g.random() < .5 else None; t.links.new(e.outputs[0], t.nodes.new('ShaderNodeOutputMaterial').inputs[0]); me.materials.append(m); me.polygons[k].material_index = k
bpy.ops.wm.save_as_mainfile(filepath=OUT+'/tree.blend'); bpy.ops.render.render(write_still=True); ref = W.read_exr(r.filepath)
bad = 0; conv_n = 0
for k in range(n*n):
    m = bpy.data.materials[f'm{k:03d}']; T = H.Tree(m.node_tree, H.out_material, m.name).tree; c, st = evaluate(T, m.name); v = c*st; q = ref[(k//n)*8+4, (k % n)*8+4]; d = float(np.abs(v-q).max()/max(1e-2, np.abs(q).max())); conv_n += sum('/conv' in x['name'] for x in T['nodes'])
    if d > 1e-4: bad += 1; print('[tree] BAD', m.name, 'package', v, 'Cycles', q, flush=True) if bad < 8 else None
print('[tree]', n*n, 'random trees,', len(bpy.data.node_groups), 'groups,', conv_n, 'conversion nodes, wrong:', bad, flush=True)
