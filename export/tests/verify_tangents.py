# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""hyexp tangents against Blender's own mikktspace on triangulated meshes (float32, per loop).  blender -b --factory-startup -P verify_tangents.py -- x"""
import bpy, sys, os, math, numpy as np, ctypes, bmesh
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True
import hayate_export as H
def oct(a): p = a.astype('f8')/32767; z = 1-np.abs(p[..., 0])-np.abs(p[..., 1]); t = np.maximum(-z, 0); x = p[..., 0]-np.copysign(t, p[..., 0]); y = p[..., 1]-np.copysign(t, p[..., 1]); v = np.stack([x, y, z], -1); return v/np.linalg.norm(v, axis=-1, keepdims=True)
def one(name, me, smooth):
    b = bmesh.new(); b.from_mesh(me); bmesh.ops.triangulate(b, faces=b.faces); b.to_mesh(me); b.free(); me.polygons.foreach_set('use_smooth', np.full(len(me.polygons), smooth)); me.update(); me.calc_loop_triangles(); nt = len(me.loop_triangles); u = me.uv_layers[0]; s = H.normal_src(me, H.ptr(me.loop_triangles), H.ptr(me.loop_triangle_polygons), H.normals_mode(me)); h = H.D.hy_tan_new(s, nt, H.ptr(u.uv)); v = np.empty(nt*12, 'i2'); H.D.hy_tan_eval(h, s, H.cp(v)); H.D.hy_tan_free(h); v = v.reshape(-1, 4)
    me.calc_tangents(uvmap=u.name); T = np.empty(nt*9, 'f'); g = np.empty(nt*3, 'f'); me.loops.foreach_get('tangent', T); me.loops.foreach_get('bitangent_sign', g); T = T.reshape(-1, 3); c = H.view(H.ptr(me.loop_triangles), 'i4', nt*3); T, g = T[c], g[c]; a = np.degrees(2*np.arcsin(np.clip(np.linalg.norm(oct(v[:, :2])-T, axis=1)/2, 0, 1))); print('[tan]', name, 'smooth' if smooth else 'flat', nt, 'angle error deg: median %.4f p99 %.4f max %.3f' % (np.median(a), np.quantile(a, .99), a.max()), 'sign differs', int((np.sign(v[:, 2]) != np.sign(g)).sum()), flush=True)
if __name__ == '__main__':
    for op, k in (('uv_sphere', {}), ('monkey', {}), ('torus', {}), ('grid', {}), ('cone', {})):
        for sm in (True, False):
            bpy.ops.wm.read_factory_settings(use_empty=True); getattr(bpy.ops.mesh, 'primitive_'+op+'_add')(**k); one(op, bpy.context.object.data, sm)
