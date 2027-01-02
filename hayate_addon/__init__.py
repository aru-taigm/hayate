# SPDX-FileCopyrightText: 2026 Hayate authors
# SPDX-License-Identifier: Apache-2.0
"""Hayate をレンダーエンジンとして Blender から使う。中身の仕事は hayate_render.py の Session がする（書き出し係の Blender と hayate.exe を別に動かす）。"""
bl_info = {'name': 'Hayate', 'author': 'Hayate', 'version': (0, 1, 0), 'blender': (5, 2, 0), 'location': 'プロパティ > レンダー > レンダーエンジン', 'category': 'Render'}
import bpy, sys, os, time, shutil, tempfile, hashlib, traceback
from bpy.app.handlers import persistent

HERE = os.path.dirname(os.path.abspath(__file__)); DEFAULT = os.path.dirname(HERE) if os.path.exists(os.path.join(os.path.dirname(HERE), 'hayate_render.py')) else ''
S = {}                                                                       # 動いている Session: ses, key, out, ready, dynamic


def root():
    a = bpy.context.preferences.addons.get(__package__ or 'hayate_addon'); return bpy.path.abspath(a.preferences.root) if a and a.preferences else os.environ.get('HAYATE_ROOT', DEFAULT)

def driver():
    r = root()
    if not os.path.exists(os.path.join(r, 'hayate_render.py')): raise RuntimeError(f'Hayate のフォルダが違います: {r}（アドオンの設定で指定してください）')
    if r not in sys.path: sys.path.append(r)
    w = sys.dont_write_bytecode; sys.dont_write_bytecode = True
    try: import hayate_render
    finally: sys.dont_write_bytecode = w
    return hayate_render


def shadow_pass(view_layer):
    """影を別のパスにする設定（Cycles の「ビューレイヤー > パス > ライト > シャドウキャッチャー」）か。"""
    return bool(getattr(getattr(view_layer, 'cycles', None), 'use_pass_shadow_catcher', False))


def read_picture(p, w, h):
    """EXR -> RGBA と、あれば Shadow Catcher の RGB。どちらも float の一列（Blender の並び: 下の行が先）。load_from_file は層の名前がない EXR を読まないので、自分で読む。"""
    import numpy as np, OpenImageIO as oiio
    i = oiio.ImageInput.open(p)
    if not i: raise RuntimeError(f'できた絵を読めません: {p}')
    a = i.read_image(format='float'); i.close()
    out = np.ones((h, w, 4), 'f4'); out[..., :min(a.shape[2], 4)] = a[::-1, :, :4]
    return out.ravel(), a[::-1, :, 4:7].ravel() if a.shape[2] == 7 else None


def stop():
    ses = S.pop('ses', None)
    if ses:
        try: ses.stop()
        except Exception: traceback.print_exc()
    out = S.pop('out', None); out and shutil.rmtree(out, ignore_errors=True); S.clear()


class HayatePreferences(bpy.types.AddonPreferences):
    bl_idname = __package__ or 'hayate_addon'
    root: bpy.props.StringProperty(name='Hayate のフォルダ', subtype='DIR_PATH', default=DEFAULT)
    def draw(o, context): o.layout.prop(o, 'root')


class HayateSettings(bpy.types.PropertyGroup):
    samples: bpy.props.IntProperty(name='サンプル数', default=64, min=1, max=4096, description='1ピクセルのサンプル数')
    adaptive: bpy.props.BoolProperty(name='サンプルを配分', default=False, description='ノイズが残りやすい所に多く使う。サンプル数は平均になるので、前より減らして使う（動画で 128 のかわりに 64 など）。24 以上')
    denoise: bpy.props.EnumProperty(name='ノイズ取り', default='temporal', items=[('temporal', '前後のコマも使う', '動画向き。静止画では「1コマだけ」になります'), ('oidn', '1コマだけ', 'OpenImageDenoise'), ('none', 'なし', '')])
    window: bpy.props.IntProperty(name='前後のコマ数', default=4, min=1, max=8, description='ノイズ取りで前と後ろに使うコマの数')


class HayateEngine(bpy.types.RenderEngine):
    bl_idname = 'HAYATE'; bl_label = 'Hayate'; bl_use_preview = False; bl_use_postprocess = True

    def update_render_passes(o, scene, view_layer):
        o.register_pass(scene, view_layer, 'Combined', 4, 'RGBA', 'COLOR')
        if shadow_pass(view_layer): o.register_pass(scene, view_layer, 'Shadow Catcher', 3, 'RGB', 'COLOR')

    def render(o, depsgraph):
        try: o._render(depsgraph.scene)
        except Exception as e:
            stop(); H = sys.modules.get('hayate_render'); known = isinstance(e, RuntimeError) or (H and isinstance(e, H.HayateError))
            if not known: traceback.print_exc()
            msg = str(e) if known else f'Hayate の中でエラーが起きました: {e!r}（詳しくはシステムコンソール）'
            if H and getattr(e, 'detail', ''): print(e.detail)
            print('[Hayate] エラー:', msg, flush=True); S['error'] = msg; o.report({'ERROR'}, msg); o.error_set(msg)

    def _render(o, scene):
        H = driver(); r = scene.render; h = scene.hayate; f = scene.frame_current; blend = bpy.data.filepath
        if not blend: raise RuntimeError('先に .blend を保存してください（Hayate は保存したファイルを読んで描きます）')
        if bpy.data.is_dirty: raise RuntimeError('保存していない変更があります。保存してから描いてください')
        if r.use_border and not r.use_crop_to_border: raise RuntimeError('レンダー範囲を使うときは「範囲で切り抜く」もオンにしてください')
        if r.use_multiview: raise RuntimeError('ステレオ（マルチビュー）は描けません')
        if sum(l.use for l in scene.view_layers) > 1: raise RuntimeError('ビューレイヤーは1つだけにしてください')
        anim = o.is_animation; den = h.denoise if anim or h.denoise != 'temporal' else 'oidn'
        if h.samples < 2 and den != 'none': raise RuntimeError('ノイズ取りには、サンプル数が 2 以上必要です')
        if h.adaptive and h.samples < 24: raise RuntimeError('サンプルの配分には、サンプル数が 24 以上必要です')
        crop = [r.border_min_x, r.border_max_x, r.border_min_y, r.border_max_y] if r.use_border else None
        allf = list(range(scene.frame_start, scene.frame_end+1, scene.frame_step)) if anim else [f]
        key = (blend, os.stat(blend).st_mtime_ns, h.samples, h.adaptive, den, h.window, r.resolution_x, r.resolution_y, r.resolution_percentage, str(crop), anim, scene.frame_end, scene.frame_step)
        ses = S.get('ses')
        if not ses or S.get('key') != key or (f not in S['ready'] and f not in ses.left):
            stop(); S.update(key=key, ready=set(), dynamic=set(), out=tempfile.mkdtemp(prefix='hayate_'), todo=[x for x in allf if x >= f], all=allf); o._start(H, scene, den, crop)
        t = time.time(); shown = None
        while f not in S['ready']:
            if o.test_break(): stop(); return
            try: S['ready'].update(S['ses'].poll())
            except H.Late as e:
                new = set(e.args[0])-S['dynamic']
                if not new: raise RuntimeError(f'形が変わるメッシュの扱いに失敗しました: {sorted(e.args[0])}')
                S['dynamic'] |= new; S['ready'].update(S['ses'].stop()); o._start(H, scene, den, crop)
            if f not in S['ready']:
                if S['ses'].done: raise RuntimeError(f'コマ {f} ができませんでした')
                text = {'export': '場面を書き出しています', 'compile': '材質を翻訳しています'}.get(S['ses'].phase, '描いています')
                if (text, int(time.time()-t)) != shown: shown = (text, int(time.time()-t)); o.update_stats('Hayate', f'{text}（{H.clock(time.time()-t)}）')
                time.sleep(.05)
        p = os.path.join(S['out'], f'{f:04d}.exr'); size = H.exr_size(p)
        if not size: raise RuntimeError(f'できた絵を読めません: {p}')
        rgba, shadow = read_picture(p, *size)
        if shadow is not None: o.add_pass('Shadow Catcher', 3, 'RGB')
        res = o.begin_result(0, 0, *size); P = res.layers[0].passes; P['Combined'].rect.foreach_set(rgba)
        if shadow is not None: P['Shadow Catcher'].rect.foreach_set(shadow)
        o.end_result(res)
        if not anim: stop()

    def _start(o, H, scene, den, crop):
        h = scene.hayate; todo = [x for x in S['todo'] if x not in S['ready']]
        def log(s, show=True): show and print('[Hayate]', s, flush=True)
        ses = H.Session(bpy.data.filepath, todo, S['out'], spp=h.samples, adaptive=h.adaptive, denoise=den, window=h.window, crop=crop, blender=bpy.app.binary_path, engine=os.environ.get('HAYATE_ENGINE', ''),
                        dynamic=','.join(sorted(S['dynamic'])) if S['dynamic'] else '', export_args=os.environ.get('HAYATE_EXPORT_ARGS', '').split(), log=log, wanted=S['all'])
        S['ses'] = ses; ses.start()


class HAYATE_PT_render(bpy.types.Panel):
    bl_label = 'Hayate'; bl_space_type = 'PROPERTIES'; bl_region_type = 'WINDOW'; bl_context = 'render'
    @classmethod
    def poll(cls, context): return context.scene.render.engine == 'HAYATE'
    def draw(o, context):
        L = o.layout; L.use_property_split = True; h = context.scene.hayate
        L.prop(h, 'samples'); L.prop(h, 'adaptive'); L.prop(h, 'denoise'); c = L.column(); c.enabled = h.denoise == 'temporal'; c.prop(h, 'window')
        if S.get('error'): b = L.box(); b.alert = True; b.label(text='前回のエラー'); [b.label(text=S['error'][i:i+40]) for i in range(0, len(S['error']), 40)]
        L.label(text='保存した .blend を描きます。反射回数などは Cycles の設定を使います'); L.label(text='ビューポートの「レンダー」表示には対応していません')


@persistent
def on_end(*a):
    e = S.get('error'); stop()
    if e: S['error'] = e

CLASSES = (HayatePreferences, HayateSettings, HayateEngine, HAYATE_PT_render); HANDLERS = ('render_complete', 'render_cancel', 'load_pre')

def register():
    for c in CLASSES: bpy.utils.register_class(c)
    bpy.types.Scene.hayate = bpy.props.PointerProperty(type=HayateSettings)
    for n in HANDLERS: getattr(bpy.app.handlers, n).append(on_end)

def unregister():
    stop()
    for n in HANDLERS:
        l = getattr(bpy.app.handlers, n); on_end in l and l.remove(on_end)
    del bpy.types.Scene.hayate
    for c in reversed(CLASSES): bpy.utils.unregister_class(c)
