# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Hayate で動画（または静止画）を描く。普通の Python で動く。途中で止めても、同じコマンドをもう一度打てば続きから描く。

  python hayate_render.py 場面.blend --frames 1-1360 --out 出力フォルダ [--hook フック.py] [--spp 128] [--denoise temporal|oidn|none]

出力は 出力フォルダ\\NNNN.exr（リニアの RGB、半精度。「フィルム > 透過」やホールドアウト、シャドウキャッチャーがあれば RGBA で、色はアルファを掛けた値。パス「シャドウキャッチャー」がオンなら Shadow Catcher の RGB も入る）。全部の指定は --help。
Blender（書き出し係、画面なし）と hayate.exe（描画係）を同時に動かし、コマごとの形を受け渡しながら進める。"""
import sys, os, re, json, time, math, struct, shutil, hashlib, argparse, subprocess, threading, ctypes, glob, collections
ROOT = os.path.dirname(os.path.abspath(__file__)); WIN = os.name == 'nt'
FLAGS = (subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW) if WIN else 0        # Ctrl+C は親だけが受けて、子を順に止める


class HayateError(RuntimeError):
    """利用者にそのまま見せてよい日本語の文。detail は元の文。"""
    def __init__(o, text, detail=''): super().__init__(text); o.detail = detail


# ---------------------------------------------------------------- 言葉
JA = [(r'lamp .*: node', 'ランプのノード（放射ノードの色と強さの定数、黒体だけが使えます）'), (r'lamp .*: portal', 'ポータルのランプ'), (r'area spread below', '広がりが1度未満のエリアランプ'), (r'lamps, more than', '1コマに256個を超えるランプ'), (r'Pointiness with adaptive', '適応サブディビジョンと Pointiness の組み合わせ（Cycles 5.2 でも描くたびに値が変わります。「適応サブディビジョン」をオフにすると描けます）'), (r'camera type (\w+)', r'カメラの種類 \1（透視投影・平行投影・パノラマだけ使えます）'), (r'adaptive subdivision (of|makes)', '面の数や属性が変わるメッシュ、または細かくなりすぎるメッシュの適応サブディビジョン（モディファイアーの「適応サブディビジョン」をオフにすると、決まった段数で描けます）'), (r'world: Light Path output', 'ワールドの中の、レイの長さや深さを使うライトパス（「カメラレイ」などのレイの種類だけ使えます）'), (r'Generated coordinates', 'この物体の「生成」座標（頂点を作り直すモディファイアーや、カーブ・テキストでは使えません）'), (r'displacement.*attribute|attribute.*displacement', 'ディスプレイスメントのあるマテリアルでの、物体・インスタンサーの属性'), (r'attribute .* (of|on) instances|attribute .*order of the instances', '入れ子になった複製や、番号の重なった複製の属性'), (r'Particle Info output', 'パーティクル情報の、番号とランダム以外の出力'), (r'volume object with a surface shader', 'ボリュームの物体に付けた、サーフェスのあるマテリアル（ボリュームの出力だけ使えます）'), (r'volume that brings velocities, with a hook', 'フックを使う場面での、速度を持つ煙のモーションブラー（--allow-object-motion を付けると、ぶれなしで描きます）'), (r'velocity that is split into three grids', 'X・Y・Z に分かれた速度グリッドによる煙のモーションブラー（モーションブラーをオフにすると描けます）'), (r'cannot load the grids', '読めない VDB ファイル（ファイルがあるか確かめてください）'), (r'spans .* voxels, too large|span too many voxels|voxels along one side', '大きすぎる煙や VDB のグリッド（1辺は2048まで。解像度を下げてください）'), (r'fluid modifier is on for only one', '流体モディファイアーがビューポートとレンダーの片方だけでオンになっている煙（両方オンにしてください）'), (r'grids? .*(different transforms|non-linear|non-zero background|not finite|not made of vectors)', 'この VDB ファイルのグリッドの種類（濃さのグリッドだけ使えます。レベルセットや、グリッドごとに違う座標は使えません）'), (r'volume of the world varies in space', '場所によって濃さや色が変わる、ワールドの霧（大きな箱に入れた霧なら使えます）'), (r'volume varies in space \(Generated', '形が変わる物体の中の、「生成」座標を使った霧'), (r'volume varies in space', 'メッシュの属性で濃さが変わる霧'), (r'input of the volume', '霧や煙のノードで使えない入力（法線やカメラからの距離など）'), (r'(Displacement|Volume) output', r'マテリアルの \1 出力'), (r'OSL script', 'OSL スクリプト'),
      (r'move inside the shutter', 'フックを使う場面で、シャッターが開いている間に動く物体（フックを使うときに動けるのはカメラだけ。--allow-object-motion を付けると、ぶれなしで描きます）'), (r'topology changes at frame (\d+)', r'コマ \1 で面の数が変わるメッシュ（毎コマ形が変わるのは、点の位置だけ使えます）'),
      (r'material inputs are animated', 'キーフレームやドライバーを使わずに（スクリプトなどで）変わるマテリアルの値'), (r'the node setting (.+) is animated', r'アニメーションしているノードの設定（\1）。動かせるのは入力の値です'), (r'the world is animated', 'アニメーションしているワールド'), (r'is a shadow catcher at frame (\d+)', r'コマ \1 で急にシャドウキャッチャーになる物体（キーフレームで切り替えれば描けます）'), (r'shadow catcher with a volume', 'ボリュームのある物体をシャドウキャッチャーにすること'), (r'is a holdout at frame (\d+)', r'コマ \1 で急にホールドアウトになる物体（キーフレームで切り替えれば描けます）'), (r'light linking', 'ライトリンク'),
      (r'shadow caustics', 'シャドウコースティクス（ライトの設定をオフにしてください）'), (r'image .*source (\w+)', r'種類が \1 の画像（環境テクスチャでは UDIM は使えません）'), (r'UDIM tiles that are not saved', '保存していない UDIM タイル（画像を保存してください）'), (r'file not found', '見つからない画像ファイル'),
      (r'no camera', 'カメラがないシーン'), (r'stereo \(multiview\)', 'ステレオ（マルチビュー）'), (r'shutter position \w+ with a hook', 'フックを使う場面で、シャッターの位置が「フレームの中央」以外'), (r'shutter curve', 'シャッターカーブの変更'), (r'type (\w+)$', r'種類が \1 の物体'), (r'appears at frame', '最初のコマにはなく、途中から現れる物体'), (r'shadow terminator', '物体ごとに違う影の境目のずらし（shadow terminator）'),
      (r'Principled Hair \(Huang\) with a varying IOR', 'IOR にノードをつないだプリンシプルヘアー（Huang）'), (r'more than (\d+) different IORs of Principled Hair', r'1 つのマテリアルに IOR の違うプリンシプルヘアー（Huang）が \1 個より多い'), (r'Random is not linked and not 0', 'プリンシプルヘアーの「ランダム」に、つながずに入れた 0 以外の値'), (r'Principled Hair on a point cloud', '点群に付けたプリンシプルヘアー BSDF（Cycles でも正しく計算されません）'), (r'volume on hair', '髪や点群に付けたボリュームの質感'), (r'displacement on hair', '髪や点群に付けた、形を変えるディスプレイスメント（「バンプのみ」なら使えます）'), (r'number of strands or keys changes at frame (\d+)', r'コマ \1 で毛や点の数が変わる物体'),
      (r'attribute (\S+) of the emitter on its hair', r'発生元の属性「\1」を読む髪（UV マップと色属性だけ使えます）'), (r'more than 4 curve subdivisions', 'カーブの分割数が 4 を超える設定'), (r'point cloud with uneven scale', '縦横で違う倍率に拡大縮小した点群（倍率を適用してください）'),
      (r'no node tree', 'ノードのないマテリアル'), (r'Random Per Island|not supported|Unsupported|unsupported', '対応していない機能')]

def explain(text):
    """部品が出した英語のエラーを、何を直せばよいか分かる日本語にする。元の文も残す。"""
    t = str(text).strip(); m = re.search(r'--size (\w+) has another aspect ratio than the scene \((\w+)\): try (\w+)', t)
    if m: return f'--size {m[1]} は、場面の大きさ {m[2]} と縦横の比が違うので、絵が歪みます。--size {m[3]} なら描けます。'
    M = re.findall(r'^material "(.*?)", node "(.*?)" \((\w+)\): (.*)$', t, re.M)
    if M:
        ja = lambda s: next((q.expand(r) for p, r in JA for q in [re.search(p, s)] if q), '対応していない機能')
        return 'この場面には、Hayate がまだ描けないマテリアルがあります:' + ''.join(f'\n  マテリアル「{a}」のノード「{b}」: {ja(x)}（{x}）' for a, b, _, x in M[:8]) + (f'\n  ほか {len(M)-8} 件' if len(M) > 8 else '')
    for p, r in JA:
        m = re.search(p, t)
        if m: return f'この場面には、Hayate がまだ描けないものがあります: {m.expand(r)}\n  場所: {t}'
    return t

def clock(s):
    s = int(max(s, 0)+.5); h, m = divmod(s//60, 60); return f'{h}時間{m:02d}分' if h else f'{m}分{s%60:02d}秒' if m else f'{s}秒'


# ---------------------------------------------------------------- コマの並び
def frame_list(t):
    o = []
    for p in str(t).split(','):
        p, st = (p.strip().split(':')+['1'])[:2]; a, b = p.split('-') if '-' in p else (p, p); o += range(int(a), int(b)+1, int(st))
    return list(dict.fromkeys(o))

def spell(fr):
    """[1,2,3,7] -> '1-3,7'"""
    o = []; i = 0
    while i < len(fr):
        j = i
        while j+1 < len(fr) and fr[j+1] == fr[j]+1: j += 1
        o.append(f'{fr[i]}-{fr[j]}' if j > i else str(fr[i])); i = j+1
    return ','.join(o)

def runs(todo, wanted, pad, join=8):
    """まだ無いコマを、続きの区間にまとめる。前後のコマを使うノイズ取りのときは、両側に pad コマ足す（足した分の絵は捨てる）。
    こうすると、途中から描き直しても、通しで描いたときと同じ絵になる。"""
    W = set(wanted); R = []
    for f in sorted(todo):
        if pad and R and f-R[-1][1] <= 2*pad+join and all(x in W for x in range(R[-1][1], f)): R[-1][1] = f
        elif R and f == R[-1][1]+1: R[-1][1] = f
        else: R.append([f, f])
    out = []
    for a, b in R:
        lo, hi = a, b
        while pad and lo > a-pad and lo-1 in W: lo -= 1
        while pad and hi < b+pad and hi+1 in W: hi += 1
        out.append((lo, hi))
    return out


# ---------------------------------------------------------------- EXR が最後まで書けているか
def exr_size(p):
    """完全な（全部の行がそろった）EXR なら (幅, 高さ)、そうでなければ None。1枚もの・走査線の形だけ。"""
    try:
        n = os.path.getsize(p)
        with open(p, 'rb') as f:
            b = f.read(65536)
            if len(b) < 16 or struct.unpack_from('<I', b)[0] != 20000630: return None
            i = 8; at = {}
            while b[i]:
                e = b.index(0, i); k = b[i:e]; e2 = b.index(0, e+1); z, = struct.unpack_from('<i', b, e2+1); at[k] = b[e2+5:e2+5+z]; i = e2+5+z
            i += 1; x0, y0, x1, y1 = struct.unpack('<4i', at[b'dataWindow']); h = y1-y0+1; L = {0: 1, 1: 1, 2: 1, 3: 16, 4: 32, 5: 16, 6: 32, 7: 32, 8: 32, 9: 256}[at[b'compression'][0]]; k = (h+L-1)//L
            f.seek(i); t = f.read(8*k)
            if len(t) != 8*k: return None
            o = struct.unpack(f'<{k}Q', t); m = max(o)
            if min(o) < i+8*k or m+8 > n: return None
            f.seek(m); _, z = struct.unpack('<2i', f.read(8)); return (x1-x0+1, h) if m+8+z == n else None
    except (OSError, KeyError, ValueError, IndexError, struct.error): return None


# ---------------------------------------------------------------- Windows の道具
if WIN:
    from ctypes import wintypes as W
    k32 = ctypes.WinDLL('kernel32', use_last_error=True); k32.CreateJobObjectW.restype = W.HANDLE; k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, W.LPCWSTR]; k32.SetInformationJobObject.argtypes = [W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD]; k32.AssignProcessToJobObject.argtypes = [W.HANDLE, W.HANDLE]; k32.CloseHandle.argtypes = [W.HANDLE]
    class Mem(ctypes.Structure): _fields_ = [('n', W.DWORD), ('load', W.DWORD)]+[(k, ctypes.c_uint64) for k in ('total', 'free', 'ptotal', 'pfree', 'vt', 'vf', 'ex')]

def new_job():
    """この箱に入れた子は、親が（強制終了でも）消えると必ず一緒に消える。"""
    if not WIN: return None
    class Basic(ctypes.Structure): _fields_ = [('a', ctypes.c_int64), ('b', ctypes.c_int64), ('flags', W.DWORD), ('mn', ctypes.c_size_t), ('mx', ctypes.c_size_t), ('np', W.DWORD), ('af', ctypes.c_size_t), ('pr', W.DWORD), ('sc', W.DWORD)]
    class Ext(ctypes.Structure): _fields_ = [('basic', Basic), ('io', ctypes.c_uint64*6), ('m', ctypes.c_size_t*4)]
    j = k32.CreateJobObjectW(None, None); e = Ext(); e.basic.flags = 0x2000; k32.SetInformationJobObject(j, 9, ctypes.byref(e), ctypes.sizeof(e)); return j

def keep_awake(on):
    """描いている間は PC を眠らせない（画面は消えてよい）。終わったら元に戻る。設定は変えない。"""
    if WIN: k32.SetThreadExecutionState(ctypes.c_uint(0x80000000 | (1 if on else 0)))

def free_ram():
    if not WIN: return 1e18
    m = Mem(); m.n = ctypes.sizeof(m); k32.GlobalMemoryStatusEx(ctypes.byref(m)); return m.free

def gpu_memory():
    """(空き, 全体) MB。分からなければ None"""
    try: r = subprocess.run(['nvidia-smi', '--query-gpu=memory.free,memory.total', '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW if WIN else 0).stdout; return tuple(int(x) for x in r.splitlines()[0].split(','))
    except Exception: return None

def running(names):
    try: t = subprocess.run(['tasklist', '/fo', 'csv', '/nh'], capture_output=True, text=True, errors='replace', creationflags=subprocess.CREATE_NO_WINDOW).stdout.lower()
    except Exception: return None
    return next((n for n in names if n.lower() in t), None)


def find_blender(p=''):
    if p:
        if os.path.exists(p): return p
        raise HayateError(f'Blender が見つかりません: {p}')
    for q in (os.environ.get('HAYATE_BLENDER', ''), *sorted(glob.glob(r'C:\Program Files\Blender Foundation\Blender *\blender.exe'), key=lambda x: [int(n) for n in re.findall(r'\d+', os.path.basename(os.path.dirname(x)))], reverse=True)):
        if q and os.path.exists(q): return q
    raise HayateError('Blender が見つかりません。--blender で blender.exe の場所を指定してください。')

def blender_python(b):
    q = glob.glob(os.path.join(os.path.dirname(b), '*', 'python', 'bin', 'python*.exe')); return q[0] if q else sys.executable


# ---------------------------------------------------------------- 子プロセス
class Child:
    """子を1つ動かし、出力を1行ずつ記録する。"""
    def __init__(o, name, cmd, log, job, cwd=None, on_line=None):
        o.name = name; o.log = log; o.tail = collections.deque(maxlen=60); o.on_line = on_line; o.t0 = time.time(); log(f'$ {subprocess.list2cmdline(cmd)}', show=False)
        e = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8'); o.p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=cwd, creationflags=FLAGS, env=e); job and k32.AssignProcessToJobObject(job, int(o.p._handle)); o.th = threading.Thread(target=o.read, daemon=True); o.th.start()
    def read(o):
        for b in o.p.stdout:
            s = b.decode('utf-8', 'replace').rstrip(); o.tail.append(s); o.log(f'[{o.name}] {s}', show=False)
            if o.on_line:
                try: o.on_line(s)
                except Exception as e: o.log(f'[{o.name}] on_line: {e!r}', show=False)
    def code(o): return o.p.poll()
    def stop(o, wait=20):
        if o.p.poll() is None:
            if WIN: subprocess.run(['taskkill', '/T', '/F', '/PID', str(o.p.pid)], capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)      # 自分が始めた子とその子だけ
            else: o.p.terminate()
        try: o.p.wait(wait)
        except subprocess.TimeoutExpired: o.p.kill()
        o.th.join(5)
    def error(o):
        """最後に出た ERROR の行"""
        o.th.join(3); T = list(o.tail); e = [s for s in T if 'ERROR' in s or s.startswith(('Unsupported', 'compile_materials'))]
        m = [s.strip() for s in T if re.match(r'\s*material ".*", node ', s)] if e and 'unsupported material' in e[-1] else []      # which ones: the lines after it
        if m: return '\n'.join(m)
        return (e[-1] if e else '\n'.join(list(o.tail)[-6:])).replace('[export] ERROR ', '').replace('ERROR: ', '')


def file_mark(p):
    s = os.stat(p); return [os.path.abspath(p), s.st_size, s.st_mtime_ns]


def spread(spp):
    """サンプルを画素ごとに配分するときの引数。平均は spp のまま、1画素は平均の 1/4（16以上）から4倍まで。"""
    return ['--adaptive', f'{max(16, spp//8*2)}-{spp*4}']


class Session:
    """1つの場面の、書き出し（Blender）・材質の翻訳・描画・ノイズ取りをまとめて動かす。コマンドとアドオンの両方が使う。
    start() のあと poll() を呼び続けると、できたコマの番号が順に返る。終わると done が真になる。stop() でいつでも止められる。"""
    def __init__(o, blend, frames, out, hook='', spp=128, denoise='none', window=4, size='', crop=None, pkg='', ahead=6, blender='', engine='', mat='', engine_args=(), export_args=(), dynamic='', log=None, fresh=False, wanted=None, adaptive=False):
        o.blend = os.path.abspath(blend); o.out = os.path.abspath(out); o.hook = os.path.abspath(hook) if hook else ''; o.spp = spp; o.adaptive = adaptive; o.denoise = denoise; o.window = window; o.size = size; o.crop = crop; o.ahead = max(ahead, 4); o.blender = find_blender(blender); o.engine = os.path.abspath(engine or os.path.join(ROOT, 'engine', 'hayate.exe')); o.engine_args = list(engine_args); o.export_args = list(export_args); o.log = log or (lambda s, show=True: show and print(s, flush=True)); o.fresh = fresh
        for p, n in ((o.blend, '.blend'), (o.engine, 'hayate.exe（engine\\build.bat で作ります）'), *(((o.hook, 'フック'),) if o.hook else ())):
            if not os.path.exists(p): raise HayateError(f'{n} が見つかりません: {p}')
        o.key = hashlib.sha1('|'.join([o.blend.lower(), o.hook.lower()]).encode()).hexdigest()[:8]; o.pkg = os.path.abspath(pkg) if pkg else os.path.join(ROOT, 'out', 'packages', f'{os.path.splitext(os.path.basename(o.blend))[0]}-{o.key}'); o.mat = os.path.abspath(mat) if mat else os.path.join(o.pkg, 'mat')
        o.todo = sorted(set(frames)); o.wanted = sorted(set(wanted or frames)); o.integrated = o.engine_can_denoise(); o.pad = 0 if denoise != 'temporal' else (window+2 if window else 0)      # 窓 K と、仕上げの K2=2
        o.runs = runs(o.todo, o.wanted, o.pad); o.work = os.path.join(o.out, '.hayate'); o.tmp = os.path.join(o.work, 'exr'); o.aov = os.path.join(o.work, 'aov'); o.left = set(o.todo); o.phase = 'new'; o.job = None; o.exp = o.eng = o.comp = o.den = None; o.dyn = {x for x in dynamic.split(',') if x}; o.info_path = os.path.join(o.pkg, 'driver.json'); o.waiting = 0.; o.engine_log = []; o.frame_time = {}; o.chunks = []; o.vram = 0
    @property
    def done(o): return o.phase == 'done'
    def engine_can_denoise(o):
        if o.denoise == 'none': return True
        try: t = subprocess.run([o.engine], capture_output=True, timeout=60, creationflags=subprocess.CREATE_NO_WINDOW if WIN else 0); t = (t.stdout+t.stderr).decode('utf-8', 'replace')
        except Exception as e: raise HayateError('hayate.exe を起動できません', repr(e))
        return '--denoise' in t and 'not part of this program' not in t

    # ------------------------------------------------ 場面データの使い回し
    def signature(o): 
        S = [file_mark(o.blend), [file_mark(p) for p in (o.hook,) if p], [hashlib.sha1(open(os.path.join(ROOT, 'export', n), 'rb').read()).hexdigest() for n in ('hayate_export.py', 'hayate_world.py', 'hayate_dice.py', 'volume_grids.py', 'hyexp.dll')], [x for x in o.export_args]]; return hashlib.sha1(json.dumps(S).encode()).hexdigest()
    def info(o):
        try: return json.load(open(o.info_path, encoding='utf-8'))
        except (OSError, ValueError): return {}
    def save_info(o, **k): d = dict(o.info(), **k); json.dump(d, open(o.info_path+'.tmp', 'w', encoding='utf-8'), ensure_ascii=False); os.replace(o.info_path+'.tmp', o.info_path)
    def static_ok(o): i = o.info(); return not o.fresh and i.get('signature') == o.signature() and os.path.exists(os.path.join(o.pkg, 'scene.json')) and os.path.exists(os.path.join(o.pkg, 'geometry.bin'))

    # ------------------------------------------------ 段取り
    def start(o):
        if not o.todo: o.phase = 'done'; return
        os.makedirs(o.pkg, exist_ok=True); shutil.rmtree(o.work, ignore_errors=True); os.makedirs(o.tmp, exist_ok=True); o.job = new_job(); reuse = o.static_ok(); o.dyn |= set(o.info().get('dynamic', [])) if reuse else set(); fr = ','.join(spell(range(a, b+1)) for a, b in o.runs)
        for f in ('export_status.json',):
            p = os.path.join(o.pkg, f); os.path.exists(p) and os.remove(p)
        cmd = [o.blender, '-b', o.blend, '-P', os.path.join(ROOT, 'export', 'hayate_export.py'), '--', '--out', o.pkg, '--frames', fr, '--ahead', str(o.ahead), '--ring-timeout', '86400', '--temp-frames']
        if o.hook: cmd += ['--hook', o.hook]
        if o.size: cmd += ['--height', o.size.lower().split('x')[1]]
        if o.dyn: cmd += ['--dynamic', ','.join(sorted(o.dyn))]
        if reuse: cmd += ['--attach']
        o.reuse = reuse; o.phase = 'export'; o.t0 = time.time(); o.exp = Child('書き出し', cmd+o.export_args, o.log, o.job); o.log('Blender で場面を開いています（'+('前回の場面データを使います' if reuse else '初回は場面データの書き出しもします')+'）')
    def status(o):
        try: return json.load(open(os.path.join(o.pkg, 'export_status.json'), encoding='utf-8'))
        except (OSError, ValueError): return {}
    def check_exporter(o):
        c = o.exp.code() if o.exp else 0
        if c in (None, 0): return
        s = o.status(); e = s.get('error') or o.exp.error(); o.stop_children()
        if s.get('late'): raise Late(s['late'])
        raise HayateError(explain(e), '\n'.join(o.exp.tail))
    def compile(o):
        """材質を GPU のプログラムに翻訳する。scene.json の材質と翻訳係が前と同じなら何もしない。"""
        J = json.load(open(os.path.join(o.pkg, 'scene.json'), encoding='utf-8')); src = [open(p, 'rb').read() for p in sorted(glob.glob(os.path.join(ROOT, 'compiler', '*.py'))+glob.glob(os.path.join(ROOT, 'shaders', '*.hlsli')))]
        h = hashlib.sha1(json.dumps([J['materials'], J['render'], J['images'], [[m['materials'], sorted(m['streams'])] for m in J['meshes']]], sort_keys=True).encode()+b''.join(src)).hexdigest(); o.res = (J['render']['w'], J['render']['h'])
        if J['render'].get('alpha') and o.denoise != 'none' and not o.integrated: raise HayateError('透明な背景やホールドアウト、シャドウキャッチャーのある場面は、この hayate.exe ではノイズ取りができません。--denoise none にしてください。')
        if o.info().get('mat_hash') == h and os.path.exists(os.path.join(o.mat, 'materials_meta.json')): return None
        o.mat_hash = h; return Child('材質', [blender_python(o.blender), os.path.join(ROOT, 'compiler', 'compile_materials.py'), o.pkg, '--out', o.mat], o.log, o.job)
    def start_engine(o):
        a, b = o.runs.pop(0); o.run = (a, b); cmd = [o.engine, 'render', '--pkg', o.pkg, '--mat', o.mat, '--frames', f'{a}-{b}', '--spp', str(o.spp), '--consume', '--wait', '86400']+(spread(o.spp) if o.adaptive else [])
        if o.size: cmd += ['--size', o.size]
        if o.crop: cmd += ['--crop', *map(str, o.crop)]
        if o.denoise == 'none': cmd += ['--out', o.tmp]
        elif o.integrated: cmd += ['--out', o.tmp, '--denoise', o.denoise, '--oidn', os.path.join(os.path.dirname(o.blender), 'blender.shared')]+(['--window', str(o.window)] if o.denoise == 'temporal' else [])
        else: cmd += ['--dump-aov', o.aov]; os.makedirs(o.aov, exist_ok=True); o.chunks = o.plan_chunks(a, b)
        o.eng = Child('描画', cmd+o.engine_args, o.log, o.job, on_line=o.engine_line); o.eng.at = time.time()
    def engine_line(o, s):
        m = re.match(r'\[frame (\d+)\] ([\d.]+) s', s)
        if m: o.frame_time[int(m[1])] = float(m[2])
        m = re.search(r'process uses (\d+) MB', s) or re.search(r'vram (\d+) MB', s)
        if m: o.vram = max(o.vram, int(m[1]))

    # ------------------------------------------------ 描画係がまだノイズ取りをできないとき: 描いた素材を区切って hayate_denoise.exe に渡す
    def plan_chunks(o, a, b, n=32):
        L = []; x = a
        while x <= b: y = min(b, x+n-1); y = b if b-y < n//2 else y; L.append((x, y)); x = y+1
        return [(x, y, max(a, x-o.pad), min(b, y+o.pad)) for x, y in L]
    def denoise_step(o):
        if o.den:
            c = o.den.code()
            if c is None: return
            if c: e = o.den.error(); o.stop_children(); raise HayateError('ノイズ取りが失敗しました: '+e, '\n'.join(o.den.tail))
            x, y, lo, hi = o.chunk; q = os.path.join(o.work, 'den'); o.den = None
            for f in range(x, y+1): os.replace(f'{q}/{f:04d}.exr', f'{o.tmp}/{f:04d}.exr')
            keep = o.chunks[0][2] if o.chunks else 1 << 30
            for f in range(lo, min(hi+1, keep)): [os.path.exists(p) and os.remove(p) for p in (f'{o.aov}/{f:04d}.json', f'{o.aov}/{f:04d}.bin')]
        if o.chunks and all(os.path.exists(f'{o.aov}/{f:04d}.json') for f in range(o.chunks[0][2], o.chunks[0][3]+1)):
            t = f'{o.aov}/{o.chunks[0][3]:04d}.json'
            if time.time()-os.path.getmtime(t) < .3: return
            o.chunk = o.chunks.pop(0); _, _, lo, hi = o.chunk; q = os.path.join(o.work, 'den'); os.makedirs(q, exist_ok=True); o.den = Child('ノイズ取り', [os.path.join(ROOT, 'denoise', 'bin', 'hayate_denoise.exe'), '--aov', o.aov, '--frames', f'{lo}-{hi}', '--out', q, '--mode', o.denoise]+(['--set', f'K={o.window}'] if o.denoise == 'temporal' else []), o.log, o.job)

    # ------------------------------------------------ 進める
    def collect(o, final=False):
        """できあがった EXR を出力フォルダへ移す。書きかけは移さない。"""
        got = []
        try: L = sorted(x for x in os.listdir(o.tmp) if x.endswith('.exr'))
        except OSError: return got
        for x in L:
            p = os.path.join(o.tmp, x); f = int(x[:-4])
            if exr_size(p) is None: continue
            if f in o.left:
                try: os.replace(p, os.path.join(o.out, x))
                except PermissionError: continue                                   # まだ書いている途中
                o.left.discard(f); got.append(f)
            else:
                try: os.remove(p)                                                 # 足しただけの前後のコマ
                except OSError: pass
        return got
    def poll(o):
        """できたコマの番号の一覧。エラーは HayateError。"""
        if o.phase in ('done', 'new', 'stopped'): return []
        if o.phase == 'export':
            c = o.exp.code(); o.check_exporter(); s = o.status()                 # 終了を先に見る（短い書き出しは、すぐ 'done' になる）
            if s.get('phase') == 'frames':
                o.export_time = time.time()-o.t0; o.save_info(signature=o.signature(), dynamic=s.get('dynamic', [])); o.log(f'場面の準備 {clock(o.export_time)}'); o.phase = 'compile'; o.t1 = time.time(); o.comp = o.compile()
            elif c == 0: raise HayateError('書き出しが途中で終わりました', '\n'.join(o.exp.tail))
            return []
        if o.phase == 'compile':
            o.check_exporter()
            if o.comp and o.comp.code() is None: return []
            if o.comp and o.comp.code(): e = o.comp.error(); o.stop_children(); raise HayateError(explain(e), '\n'.join(o.comp.tail))
            if o.comp: o.save_info(mat_hash=o.mat_hash); o.log(f'材質の翻訳 {clock(time.time()-o.t1)}')
            o.phase = 'render'; o.start_engine(); return []
        o.check_exporter(); c = o.eng.code(); ext = o.denoise != 'none' and not o.integrated
        if ext: o.denoise_step()
        if c is not None: o.eng.th.join(5)
        got = o.collect()
        if c is None or (ext and (o.den or o.chunks) and c == 0): return got
        if c: e = o.eng.error(); o.stop_children(); raise EngineFailed(explain(e), '\n'.join(o.eng.tail), c)
        miss = [f for f in o.left if o.run[0] <= f <= o.run[1]]
        if miss: o.stop_children(); raise HayateError(f'描画は終わりましたが、できていないコマがあります: {spell(sorted(miss))}', '\n'.join(o.eng.tail))
        if o.runs: o.start_engine()
        else: o.vram and o.save_info(vram=o.vram); o.exp and o.exp.p.wait(60); o.cleanup(); o.phase = 'done'
        return got
    def stop_children(o):
        for c in (o.eng, o.den, o.comp, o.exp): c and c.stop()
    def cleanup(o):
        shutil.rmtree(o.work, ignore_errors=True)
        for p in glob.glob(os.path.join(o.pkg, 'frames', '*')):
            try: os.remove(p)
            except OSError: pass
        if o.job: k32.CloseHandle(o.job); o.job = None
    def stop(o):
        """全部止めて、できているコマだけ残す。"""
        if o.phase in ('done', 'new', 'stopped'): return []
        o.stop_children(); g = o.collect(); o.cleanup(); o.phase = 'stopped'; return g

class Late(Exception): pass
class EngineFailed(HayateError):
    def __init__(o, text, detail, code): super().__init__(text, detail); o.code = code


# ---------------------------------------------------------------- コマンド
def ask_range(blender, blend):
    r = subprocess.run([blender, '-b', blend, '--python-expr', "import bpy;s=bpy.context.scene;print('HYRANGE',s.frame_start,s.frame_end,s.frame_step)"], capture_output=True, text=True, errors='replace').stdout; m = re.search(r'HYRANGE (\d+) (\d+) (\d+)', r)
    if not m: raise HayateError('コマの範囲を読めませんでした。--frames で指定してください。', r[-2000:])
    return f'{m[1]}-{m[2]}:{m[3]}'

def main(argv=None):
    q = argparse.ArgumentParser(prog='hayate_render.py', description='Hayate で描く。止めても、同じコマンドで続きから描ける。', formatter_class=argparse.ArgumentDefaultsHelpFormatter); A = q.add_argument
    A('blend', help='場面の .blend'); A('--out', required=True, help='EXR を置くフォルダ'); A('--frames', default='', help='1-100,120,200-300:2 の形。省くと .blend の範囲'); A('--hook', default='', help='コマごとに場面を動かす Python（load() と set_frame(f) を持つファイル）')
    A('--spp', type=int, default=128, help='1ピクセルのサンプル数'); A('--adaptive', action='store_true', help='サンプルを画素ごとに配分する。--spp は平均になり、ノイズが残りやすい所に多く使う（動画で --spp 64 --adaptive など。24以上）'); A('--denoise', default='temporal', choices=['temporal', 'oidn', 'none'], help='ノイズ取り: 前後のコマも使う / 1コマだけ / なし'); A('--window', type=int, default=4, help='temporal が使う前後のコマ数'); A('--size', default='', help='幅x高さ（試し描き用）'); A('--crop', nargs=4, type=float, metavar=('左', '右', '下', '上'), help='一部だけ描く（0〜1）')
    A('--pkg', default='', help='場面データの置き場所（使い回す。省くと out\\packages の下）'); A('--fresh', action='store_true', help='場面データを作り直す'); A('--overwrite', action='store_true', help='もうあるコマも描き直す'); A('--ahead', type=int, default=6, help='書き出しが先に進んでよいコマ数'); A('--pause-while', default='', help='このプログラムが動いている間は止めて待つ（例 game.exe）')
    A('--allow-object-motion', action='store_true', help='物体のモーションブラーを省く（カメラのぶれだけにする）'); A('--dynamic', default='', help='形が変わるメッシュの名前（ふつうは自動）'); A('--blender', default='', help='blender.exe の場所'); A('--engine', default='', help='hayate.exe の場所'); A('--mat', default='', help=argparse.SUPPRESS); A('--engine-arg', action='append', default=[], help='hayate.exe にそのまま渡す指定（--engine-arg=--stats など。何度でも）'); A('--export-arg', action='append', default=[], help='hayate_export.py にそのまま渡す指定')
    a = q.parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        try: s.reconfigure(encoding='utf-8', errors='replace', line_buffering=True)
        except Exception: pass
    out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True); L = open(os.path.join(out, 'hayate_render.log'), 'a', encoding='utf-8', buffering=1); lk = threading.Lock()
    def log(s, show=True):
        with lk: L.write(time.strftime('%m/%d %H:%M:%S ')+s+'\n'); show and print(s, flush=True)
    log('---- '+time.strftime('%Y-%m-%d %H:%M:%S')+' '+subprocess.list2cmdline(sys.argv), show=False); ses = None; awake = False
    try:
        if a.allow_object_motion: a.export_arg.append('--allow-object-motion')
        if a.spp < 2 and a.denoise != 'none': raise HayateError('ノイズ取りには --spp 2 以上が必要です')
        if a.adaptive and a.spp < 24: raise HayateError('--adaptive には --spp 24 以上が必要です')
        b = find_blender(a.blender); os.path.exists(a.blend) or (_ for _ in ()).throw(HayateError(f'.blend が見つかりません: {a.blend}')); W_ = frame_list(a.frames or ask_range(b, a.blend))
        # 前と違う設定の絵が混ざらないようにする
        hk = file_mark(os.path.abspath(a.hook)) if a.hook and os.path.exists(a.hook) else a.hook; J = dict(blend=file_mark(a.blend), hook=hk, spp=a.spp, adaptive=a.adaptive, denoise=a.denoise, window=a.window if a.denoise == 'temporal' else 0, size=a.size, crop=a.crop); jp = os.path.join(out, 'hayate_job.json'); have = [f for f in W_ if exr_size(os.path.join(out, f'{f:04d}.exr'))]
        if have and not a.overwrite:
            try: old = json.load(open(jp, encoding='utf-8'))
            except (OSError, ValueError): raise HayateError(f'出力先に、Hayate の記録のない EXR があります（{len(have)} 枚）。別のフォルダを --out で指定するか、描き直すなら --overwrite を付けてください。')
            diff = [k for k in J if json.loads(json.dumps(J[k])) != old.get(k, False if k == 'adaptive' else None)]
            if diff: n = dict(blend='場面', hook='フック', spp='サンプル数', adaptive='サンプルの配分', denoise='ノイズ取り', window='前後のコマ数', size='大きさ', crop='範囲'); raise HayateError('出力先の絵は、今と違う設定で描かれています（違うもの: '+'、'.join(n[k] for k in diff)+'）。別のフォルダを --out で指定するか、描き直すなら --overwrite を付けてください。')
        if a.overwrite:
            for f in have: os.remove(os.path.join(out, f'{f:04d}.exr'))
            have = []
        json.dump(J, open(jp+'.tmp', 'w', encoding='utf-8'), ensure_ascii=False); os.replace(jp+'.tmp', jp)
        for f in W_:                                                                  # 途中で切れたファイルは残さない
            p = os.path.join(out, f'{f:04d}.exr'); f not in set(have) and os.path.exists(p) and (os.remove(p), log(f'{f:04d}.exr は途中で切れていたので描き直します'))
        todo = [f for f in W_ if f not in set(have)]
        if not todo: log(f'全部できています（{len(W_)} コマ）: {out}'); return 0
        log(f'{len(W_)} コマのうち {len(have)} コマは済み。残り {len(todo)} コマを描きます（{"平均 " if a.adaptive else ""}{a.spp} サンプル、ノイズ取り {a.denoise}）'); keep_awake(True); awake = True; games = [x for x in a.pause_while.split(',') if x]
        # 空き
        d = shutil.disk_usage(out).free; need = len(todo)*12.5e6+2.5e9
        if d < need: log(f'注意: ディスクの空きが {d/1e9:.0f} GB です。{need/1e9:.0f} GB ほど要ります')
        if d < 3e9: raise HayateError(f'ディスクの空きが足りません（{d/1e9:.1f} GB）')
        done0 = len(have); total = len(W_); fails = 0; dyn = {x for x in a.dynamic.split(',') if x}; first = True; tw = time.time(); times = collections.deque(maxlen=60)
        while todo:
            while games and running(games): first and log(f'{running(games)} が動いているので待っています'); first = False; time.sleep(20)
            ses = Session(a.blend, todo, out, hook=a.hook, spp=a.spp, denoise=a.denoise, window=a.window, size=a.size, crop=a.crop, pkg=a.pkg, ahead=a.ahead, blender=b, engine=a.engine, mat=a.mat, adaptive=a.adaptive, engine_args=a.engine_arg, export_args=a.export_arg, dynamic=','.join(sorted(dyn)), log=log, fresh=a.fresh, wanted=W_); a.fresh = False
            g = gpu_memory(); want = ses.info().get('vram', 2500)
            if g and g[0] < want: log(f'注意: GPU のメモリの空きが {g[0]} MB です（全体 {g[1]} MB、前回は {want} MB 使用）。ほかの 3D のアプリやゲームを閉じると安全です')
            if ses.pad: log(f'前後のコマを使うため、区間の両端で最大 {ses.pad} コマ余分に描きます（絵は残しません）: {", ".join(f"{x}-{y}" for x, y in ses.runs)}', show=len(ses.runs) < 6)
            try:
                ses.start(); last = time.time(); paused = False; tg = time.time()
                while not ses.done:
                    for f in ses.poll():
                        t = time.time(); (len(times) or done0 != len(have)) and times.append(t-last); last = t; done0 += 1; fails = 0; todo.remove(f); av = sum(times)/len(times) if times else 0; et = av*len(todo)
                        log(f'[{f:04d}] '+(f'描画 {ses.frame_time[f]:.1f}秒  ' if f in ses.frame_time else '')+f'{done0}/{total} ({done0/total*100:.1f}%)'+(f'  平均 {av:.1f}秒/コマ  残り 約{clock(et)}（{time.strftime("%m/%d %H:%M", time.localtime(t+et))} ごろ）' if times and todo else ''))
                    if games and time.time()-tg > 5:
                        tg = time.time(); g = running(games)
                        if g: log(f'{g} が始まったので、いったん止めて GPU とメモリを空けます（終わると自動で続きを描きます）'); paused = True; first = True; break
                    time.sleep(.05)
                if paused:
                    for f in ses.stop(): todo.remove(f); done0 += 1
                    times.clear()
            except Late as e:
                new = set(e.args[0])-dyn
                if not new: raise HayateError(f'形が変わるメッシュの扱いに失敗しました: {sorted(e.args[0])}')
                dyn |= new; names = sorted(new-{'*motion*'}); log((f'途中で形が変わるメッシュが見つかりました（{", ".join(names)}）' if names else '途中で動き出す物体が見つかりました')+'。覚えて続きからやり直します')
                for f in ses.stop(): todo.remove(f); done0 += 1
            except EngineFailed as e:
                for f in ses.stop(): todo.remove(f); done0 += 1; fails = 0
                fails += 1; log(f'描画が止まりました: {e}')
                if fails >= 3 or re.search('対応していない|描けない', str(e)): raise
                log(f'続きからやり直します（{fails} 回目）'); times.clear(); time.sleep(3)
        log(f'終わりました。{total} コマ → {out}（今回 {clock(time.time()-tw)}）'); return 0
    except KeyboardInterrupt:
        log('止めています…'); n = 0
        if ses:
            try: n = len(ses.stop())
            except KeyboardInterrupt: ses.stop_children()
        log('止めました。同じコマンドをもう一度実行すると、続きから描きます。'); return 130
    except HayateError as e:
        ses and ses.stop(); log(f'エラー: {e}'); e.detail and log('---- 詳しい記録\n'+e.detail, show=False); log(f'詳しい記録: {os.path.join(out, "hayate_render.log")}'); return 1
    finally:
        if awake: keep_awake(False)
        if ses and ses.phase not in ('done', 'stopped', 'new'): ses.stop()
        L.close()

if __name__ == '__main__': sys.exit(main())
