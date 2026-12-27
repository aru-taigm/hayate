# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Exported image files against Blender's own pixels.  blender -b [FILE.blend] -P verify_images.py -- OUTDIR   (without a file: packed and external 8/16 bit and float images)"""
import bpy, sys, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); sys.dont_write_bytecode = True
import hayate_export as H
OUT = sys.argv[sys.argv.index('--')+1]; os.makedirs(OUT, exist_ok=True); g = np.random.default_rng(0)
if not bpy.data.filepath:
    import OpenImageIO as oiio
    for ext, ty, c in (('png', 'uint8', 4), ('png', 'uint8', 3), ('png', 'uint8', 1), ('png', 'uint16', 3), ('png', 'uint16', 1), ('jpg', 'uint8', 3), ('exr', 'half', 4), ('tif', 'uint8', 4), ('tga', 'uint8', 3)):
        p = f'{OUT}/i_{ty}_{c}.{ext}'; o = oiio.ImageOutput.create(p); s = oiio.ImageSpec(37, 21, c, ty); s.attribute('oiio:UnassociatedAlpha', 1); o.open(p, s); o.write_image(g.random((21, 37, c)).astype('f')); o.close(); a = bpy.data.images.load(p); a.name = 'file '+os.path.basename(p); b = bpy.data.images.load(p, check_existing=False); b.name = 'packed '+os.path.basename(p); b.pack()
    x = bpy.data.images.new('generated', 16, 16, alpha=True); x.pixels.foreach_set(g.random(1024).astype('f')); x.update()
I = H.Images(OUT); bad = n = 0
for im in bpy.data.images:
    if im.source not in ('FILE', 'GENERATED') or not im.has_data and not im.size[0] or im.type != 'IMAGE': continue
    J = I.list[I.add(im)]; a = np.fromfile(f'{OUT}/{J["file"]}', {'u8': 'u1', 'u16': 'u2', 'f32': 'f4'}[J['format']]).reshape(J['h'], J['w'], J['channels']).astype('f8')/{'u8': 255, 'u16': 65535, 'f32': 1}[J['format']]
    if J['format'] == 'u16' and J['colorspace'] == 'sRGB': k = min(3, J['channels']) if J['channels'] != 2 else 1; q = a[..., :k]; a[..., :k] = np.where(q <= .04045, q/12.92, ((q+.055)/1.055)**2.4)      # Blender's pixels[] of 16 bit images are already linear
    b = np.empty(J['w']*J['h']*im.channels, 'f'); im.pixels.foreach_get(b); b = b.reshape(J['h'], J['w'], im.channels).astype('f8'); c = J['channels']; a4 = np.dstack([a[..., 0]]*3+[np.ones(a.shape[:2])] if c == 1 else [a[..., :3], np.ones(a.shape[:2])] if c == 3 else [a[..., 0]]*3+[a[..., 1]] if c == 2 else [a]); e = float(np.abs(a4[..., :3]-b[..., :3]).max()); ea = float(np.abs(a4[..., 3]-b[..., 3]).max()) if im.channels == 4 else 0.; n += 1
    ok = e < 2e-3 and ea < 2e-3; bad += not ok; print('[img]', 'ok ' if ok else 'BAD', im.name, J['format'], f'{J["w"]}x{J["h"]}x{c}', 'packed' if im.packed_file else '', J['colorspace'], im.alpha_mode, f'colour {e:.1e} alpha {ea:.1e}', flush=True)
print('[img]', n, 'images,', len(I.files), 'files, wrong', bad, 'left over', [x for x in os.listdir(OUT+'/images') if x[0] == '_'], flush=True)
