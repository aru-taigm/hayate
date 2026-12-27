# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Contact sheet of EXRs: blender -b --factory-startup -P sheet.py -- OUT.png A.exr B.exr ..."""
import sys, os, numpy as np; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); import hayate_world as W, OpenImageIO as oiio
a = sys.argv[sys.argv.index('--')+1:]; I = [np.clip(W.read_exr(p), 0, None)[::-1] for p in a[1:]]; I = np.hstack([np.where((y := x/(1+x)*1.6) <= .0031308, y*12.92, 1.055*np.maximum(y, 1e-9)**(1/2.4)-.055) for x in I]); im = (np.clip(I, 0, 1)*255+.5).astype('u1'); o = oiio.ImageOutput.create(a[0]); o.open(a[0], oiio.ImageSpec(im.shape[1], im.shape[0], 3, 'uint8')); o.write_image(np.ascontiguousarray(im)); o.close()
