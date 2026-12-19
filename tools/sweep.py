"""Fast twin: the twin's exact detector + door logic, on probabilities cached once per model.
    python tools/sweep.py check          (prove it equals doorbell_twin.run_twin)
    python tools/sweep.py grid           (models x settings on day 1, top rows; then the same on day 2)"""
import json, sys, os, itertools
sys.path.insert(0, os.getcwd())
import numpy as np
from features import features
from doorbell_twin import Model, Detector, Door, DEFAULTS, run_twin, FS, WIN, HOP, NFFT, MELS, MFCC, FRAMES
from team_audio import CLASSES as WORDS
from team_motion import GESTURES
from score_scene import score
from door_scene import scene_name
TEAM = 12
_cache = {}

def scene(day):
    if ('s', day) not in _cache:
        sc = np.load(f'{scene_name(TEAM, day)}.npz'); tr = json.load(open(f'{scene_name(TEAM, day)}_truth.json'))
        mf = features(sc['audio'].astype(np.float32) / 32767, FS, WIN, HOP, NFFT, MELS, MFCC).astype(np.float32)
        _cache[('s', day)] = (mf, sc['imu'], tr)
    return _cache[('s', day)]

def probs(path, day, kind):
    key = (path, day)
    if key not in _cache:
        mf, imu, _ = scene(day); m = Model(path)
        if kind == 'word': P = np.array([m(mf[j - FRAMES + 1:j + 1]) for j in range(FRAMES - 1, len(mf))])
        else: P = np.array([m(imu[j - 99:j + 1]) for j in range(99, len(imu))])
        _cache[key] = P
    return _cache[key]

def fast_twin(wpath, gpath, settings, day):
    S = dict(DEFAULTS, **settings); mf, imu, _ = scene(day)
    PW, PG = probs(wpath, day, 'word'), probs(gpath, day, 'gesture')
    wd = Detector(WORDS, ('_unknown', '_silence'), S['word_thr'], int(S['word_need']), S['word_cool'], int(S['word_win']))
    gd = Detector(GESTURES, ('idle',), S['gest_thr'], int(S['gest_need']), S['gest_cool'], int(S['gest_win']))
    door = Door(S['awake']); tl = []
    for j in range(FRAMES - 1, len(mf), int(S['word_hop'])): tl.append(((j * HOP + WIN) / FS, 'word', j))
    for j in range(99, len(imu), int(S['gest_hop'])): tl.append(((j + 1) / 50.0, 'gesture', j))
    tl.sort(key=lambda x: x[0]); events, actions = [], []
    for t, kind, j in tl:
        hit = wd.step(t, PW[j - FRAMES + 1]) if kind == 'word' else gd.step(t, PG[j - 99])
        if hit:
            events.append(dict(t=round(t, 3), kind=kind, label=hit[0], conf=round(hit[1], 3)))
            a = door.on_event(t, kind, hit[0])
            if a: actions.append(dict(t=round(t, 3), action=a))
    return dict(events=events, actions=actions)

def f1(s):
    a = s['actions']; return 2 * a['recall'] * a['precision'] / max(a['recall'] + a['precision'], 1e-9)

def row(s):
    a = s['actions']
    return dict(f1=round(f1(s), 3), recall=a['recall'], precision=a['precision'], fw_h=s['false_wakes_per_hour'],
                word_r=s['word']['recall'], word_p=s['word']['precision'], gest_r=s['gesture']['recall'], gest_p=s['gesture']['precision'],
                missed=a['missed'], extra=a['false'], delay=a['latency_avg_s'])

if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'check':
        mf, imu, tr = scene(1); sc = np.load('scene_12.npz')
        for st in ({}, dict(word_thr=0.9, gest_need=3, gest_hop=5)):
            a = run_twin(TEAM, 'models/word_qat8.npz', 'models/gesture_qat2.npz', st, sc['audio'], sc['imu'])
            b = fast_twin('models/word_qat8.npz', 'models/gesture_qat2.npz', st, 1)
            print(st, 'identical' if a['events'] == b['events'] and a['actions'] == b['actions'] else 'DIFFERENT')
    elif what == 'models':
        for day in (1, 2):
            for w in ('ptq8', 'qat8', 'qat4', 'qat2'):
                for gm in ('ptq8', 'qat8', 'qat4', 'qat2'):
                    s = score(fast_twin(f'models/word_{w}.npz', f'models/gesture_{gm}.npz', {}, day), scene(day)[2])
                    print(f'day{day} word {w} gesture {gm} defaults', row(s), flush=True)

def grid(day=1, words=('ptq8', 'qat8', 'qat4'), gests=('qat8', 'qat4', 'qat2')):
    tr = scene(day)[2]; rows = []
    for w, gm in itertools.product(words, gests):
        for wt, wn, wh, gt, gn, gh in itertools.product((0.6, 0.7, 0.8, 0.9), (1, 2), (5, 10), (0.5, 0.6, 0.7, 0.8, 0.9), (1, 2, 3), (5, 10)):
            st = dict(word_thr=wt, word_need=wn, word_hop=wh, gest_thr=gt, gest_need=gn, gest_hop=gh)
            s = score(fast_twin(f'models/word_{w}.npz', f'models/gesture_{gm}.npz', st, day), tr)
            rows.append((row(s), w, gm, st))
    return rows

if __name__ == '__main__' and sys.argv[1] == 'grid':
    rows = grid()
    json.dump([dict(r, word=w, gesture=g, settings=st) for r, w, g, st in rows], open('sweep_day1.json', 'w'))
    rows.sort(key=lambda x: (-x[0]['f1'], x[0]['fw_h']))
    for r in rows[:25]: print(r[0]['f1'], r[1], r[2], r[3], r[0])
    print('--- best per model pair')
    seen = set()
    for r in rows:
        if (r[1], r[2]) in seen: continue
        seen.add((r[1], r[2])); print(r[0]['f1'], r[1], r[2], r[3], r[0])
