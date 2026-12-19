"""Compare float / PTQ / QAT at several bit widths for both models, using the notebook's own code.
Writes compare_models.json. Run from the project folder: python tools/compare_models.py"""
import json, sys, os, io, contextlib
sys.path.insert(0, os.getcwd())
nb = json.load(open('project_models.ipynb', encoding='utf-8'))
src = [''.join(c['source']) for c in nb['cells']]
g = {}
for i in (1, 3, 4, 6): exec(src[i], g)
exec("""
from team_audio import CLASSES, clip_list, get_clip, test_clip_list, get_test_clip
from features import features
f = lambda x: features(x, 16000, 480, 320, 512, 40, 13).astype(np.float32)
Xw = np.array([f(get_clip(TEAM, c, 16000, antialias=True, variant=v)) for v in range(5) for c, _ in clip_list(TEAM)])
yw = np.array([CLASSES.index(l) for v in range(5) for _, l in clip_list(TEAM)])
Xwt = np.array([f(get_test_clip(TEAM, t)) for t, _ in test_clip_list(TEAM)]); ywt = np.array([CLASSES.index(l) for _, l in test_clip_list(TEAM)])
MU_W, SD_W = Xw.mean(axis=(0, 1)).astype(np.float32), Xw.std(axis=(0, 1)).astype(np.float32)
nw = lambda A: ((A - MU_W) / SD_W).reshape(len(A), -1).astype(np.float32)
from team_motion import GESTURES, train_list, test_list, get_window
Xg = np.array([get_window(TEAM, w) for w, _ in train_list(TEAM)]).astype(np.float32); yg = np.array([GESTURES.index(g) for _, g in train_list(TEAM)])
Xgt = np.array([get_window(TEAM, w, test=True) for w, _ in test_list(TEAM)]).astype(np.float32); ygt = np.array([GESTURES.index(g) for _, g in test_list(TEAM)])
MU_G, SD_G = Xg.mean(axis=(0, 1)).astype(np.float32), Xg.std(axis=(0, 1)).astype(np.float32)
ng = lambda A: ((A - MU_G) / SD_G).reshape(len(A), -1).astype(np.float32)
""", g)
np = g['np']
print('word train/test', g['Xw'].shape, g['Xwt'].shape, ' gesture train/test', g['Xg'].shape, g['Xgt'].shape, flush=True)
res = {}
for role, X, y, Xt, yt, n in (('word', g['nw'](g['Xw']), g['yw'], g['nw'](g['Xwt']), g['ywt'], 637),
                               ('gesture', g['ng'](g['Xg']), g['yg'], g['ng'](g['Xgt']), g['ygt'], 600)):
    for method, bits in (('float', 32), ('ptq', 8), ('ptq', 4), ('ptq', 2), ('qat', 8), ('qat', 4), ('qat', 2)):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            kind, M = g['make_model'](X, y, Xt, yt, [n, 64, 32, 6], method, bits, g['TEAM'])
        if kind == 'float': s = g['float_forward'](M, Xt)
        else: s = g['int_forward'](M, g['quantise_input'](Xt, M[0]['in_scale']))
        e = np.exp(s - s.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
        ok = p.argmax(1) == yt
        r = dict(acc=round(float(ok.mean()), 4), mean_top_prob_correct=round(float(p.max(1)[ok].mean()), 3),
                 frac_correct_above_0_8=round(float((p.max(1)[ok] > 0.8).mean()), 3))
        res[f'{role}_{method}{bits}'] = r
        print(role, method, bits, r, out.getvalue().strip().replace('\n', ' | '), flush=True)
json.dump(res, open('compare_models.json', 'w'), indent=1)
