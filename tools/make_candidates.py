"""Train and save candidate models (same notebook code, same seeds) into models/."""
import json, sys, os, io, contextlib
sys.path.insert(0, os.getcwd())
os.makedirs('models', exist_ok=True)
nb = json.load(open('project_models.ipynb', encoding='utf-8'))
src = [''.join(c['source']) for c in nb['cells']]
g = {}
for i in (1, 3, 4, 6): exec(src[i], g)
exec(open('tools/compare_models.py').read().split('exec("""')[1].split('""", g)')[0], g)
for role, X, y, Xt, yt, n, mu, sd in (('word', g['nw'](g['Xw']), g['yw'], g['nw'](g['Xwt']), g['ywt'], 637, g['MU_W'], g['SD_W']),
                                       ('gesture', g['ng'](g['Xg']), g['yg'], g['ng'](g['Xgt']), g['ygt'], 600, g['MU_G'], g['SD_G'])):
    for method, bits in (('ptq', 8), ('qat', 8), ('qat', 4), ('qat', 2)):
        with contextlib.redirect_stdout(io.StringIO()):
            kind, M = g['make_model'](X, y, Xt, yt, [n, 64, 32, 6], method, bits, g['TEAM'])
            g['save'](f'models/{role}_{method}{bits}.npz', kind, M, bits, f'{method}{bits}', mu, sd)
        print('saved', role, method, bits, flush=True)
