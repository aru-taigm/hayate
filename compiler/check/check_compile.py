# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Compiles every generated material with dxc (cs_6_8 -O3) against stub_engine.hlsl; prints time and DXIL size.
  python check_compile.py DIR [--only NAME ...] [--jobs N] [--modes eval,transparency,emission]"""
import argparse, glob, json, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
H = os.path.dirname(os.path.abspath(__file__))
DXC = max(glob.glob(r'C:\Program Files (x86)\Windows Kits\10\bin\10.0.*\x64\dxc.exe'), default='dxc')      # the newest SDK
ap = argparse.ArgumentParser(); ap.add_argument('dir'); ap.add_argument('--only', nargs='*'); ap.add_argument('--jobs', type=int, default=6); ap.add_argument('--modes', default='eval'); ap.add_argument('--top', type=int, default=12)
a = ap.parse_args(); a.dir = os.path.abspath(a.dir)
M = [m for m in json.load(open(os.path.join(a.dir, 'materials_meta.json'), encoding='utf-8'))['materials'] if not a.only or m['name'] in a.only]


def run(job):
    m, mode = job
    out = os.path.join(a.dir, m['file'][:-5] + ('' if mode == 'eval' else '_' + mode))
    t = time.time()
    r = subprocess.run([DXC, '-nologo', '-T', 'cs_6_8', '-E', 'main', '-O3', '-HV', '2021', '-I', os.path.join(H, '..', '..', 'shaders'), '-I', a.dir, '-D', 'HY_MATERIAL_FILE="%s"' % m['file'],
                        '-D', 'MODE_%s=1' % mode.upper(), '-Fo', out + '.dxil', '-Fc', out + '.ll', os.path.join(H, 'stub_engine.hlsl')], capture_output=True, text=True, encoding='utf-8', errors='replace')
    t = time.time() - t
    n = 0
    if r.returncode == 0:
        body = open(out + '.ll', encoding='utf-8', errors='replace').read(); body = body[body.index('define void @main'):]
        body = body[:body.index('\n}')]; n = sum(1 for l in body.split('\n')[1:] if l.startswith('  '))
        os.remove(out + '.ll')
    return m['name'], mode, r.returncode, t, n, r.stderr.strip()


t0 = time.time(); bad = 0; R = []
with ThreadPoolExecutor(a.jobs) as ex:
    for r in ex.map(run, [(m, o) for m in M for o in a.modes.split(',')]):
        R.append(r)
        if r[2]: bad += 1; print('FAIL', r[0], r[1], r[5][:1500])
        elif r[5]: print('WARN', r[0], r[5][:600])
print(f'{len(R)} compiled, {bad} failed, wall {time.time()-t0:.1f} s, sum {sum(r[3] for r in R):.1f} s, DXIL instructions total {sum(r[4] for r in R)}')
for r in sorted(R, key=lambda r: -r[4])[:a.top]: print(f'  {r[0]:28s} {r[1]:12s} {r[3]:6.1f} s  {r[4]:7d} instr')
sys.exit(1 if bad else 0)
