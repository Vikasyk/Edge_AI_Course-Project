"""The board's door_logic.h (compiled for the laptop) against the twin's Python Detector + Door.

1. Our door_logic.h == doorbell_twin.py on thousands of random streams, for many settings (vote on and off).
2. Our door_logic.h with win=1 == the KIT's original door_logic.h: the 'baseline' runs really are the kit's rule.
"""
import os
import shutil
import subprocess

import numpy as np
import pytest

from doorbell_twin import Detector, Door
from team_audio import CLASSES as WORDS
from team_motion import GESTURES

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
KIT_HEADER = os.path.join(HERE, "fixtures", "door_logic.kit.h")
ACTIONS = ["visitor", "ring", "message", "cancel", "urgent", "dnd"]
GXX = shutil.which("g++")
pytestmark = pytest.mark.skipif(GXX is None, reason="needs g++ to compile door_logic.h for the laptop")


def build(tmp, kit=False):
    exe = os.path.join(tmp, "kit_harness.exe" if kit else "harness.exe")
    cmd = [GXX, "-std=c++11", "-O1", "-o", exe, os.path.join(HERE, "door_logic_harness.cpp")]
    if kit: cmd[3:3] = ["-DKIT", f'-DKIT_HEADER="{KIT_HEADER.replace(os.sep, "/")}"']
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    return exe


def stream(seed, n=3000, thrs=(0.7, 0.8)):
    """Model runs as the board makes them: word and gesture runs interleaved on a 20 ms grid. Each model
    has 'segments' where one class leads (sometimes flickering), so detections, cool-downs and the door's
    awake window are all exercised. Probabilities never sit within 1e-4 of a threshold (float vs double)."""
    r = np.random.default_rng(seed)
    rows, lead = [], {0: (5, 0), 1: (0, 0)}
    for i in range(n):
        kind = int(r.random() < 0.5)
        t = round(1.0 + 0.02 * i, 2)
        cls, left = lead[kind]
        if left <= 0:
            cls = int(r.integers(6)); left = int(r.integers(1, 9)); lead[kind] = (cls, left)
        lead[kind] = (cls, left - 1)
        p = r.random(6).astype(np.float32) * 0.3
        k = cls if r.random() > 0.2 else int(r.integers(6))            # 20% flicker
        p[k] = np.float32(r.uniform(0.35, 1.0)) * 3
        p = (p / p.sum()).astype(np.float32)
        p = np.float32(np.round(p, 6))
        if any(abs(float(p.max()) - th) < 1e-4 for th in thrs): continue
        rows.append((kind, t, p))
    return rows


def run_cpp(exe, settings, rows):
    inp = " ".join(f"{k}={v}" for k, v in settings.items()) + " END\n" + "".join(
        f"{k} {t:.2f} " + " ".join(f"{x:.6f}" for x in p) + "\n" for k, t, p in rows)
    out = subprocess.run([exe], input=inp, capture_output=True, text=True, check=True).stdout
    res = []
    for line in out.split("\n"):
        if not line.strip(): continue
        k, t, c, a = line.split()
        res.append((int(k), round(float(t), 2), (WORDS, GESTURES)[int(k)][int(c)], ACTIONS[int(a)] if int(a) >= 0 else None))
    return res


def run_py(settings, rows):
    S = settings
    wd = Detector(WORDS, ("_unknown", "_silence"), S["word_thr"], int(S["word_need"]), S["word_cool"], int(S["word_win"]))
    gd = Detector(GESTURES, ("idle",), S["gest_thr"], int(S["gest_need"]), S["gest_cool"], int(S["gest_win"]))
    door = Door(S["awake"]); res = []
    for k, t, p in rows:
        hit = (wd if k == 0 else gd).step(t, np.array([float(x) for x in p]))
        if hit:
            res.append((k, round(t, 2), hit[0], door.on_event(t, ("word", "gesture")[k], hit[0])))
    return res


BASE = dict(word_hop=10, word_thr=0.8, word_need=2, word_cool=1.0, gest_hop=10, gest_thr=0.8, gest_need=2,
            gest_cool=2.0, awake=6.0, word_win=1, gest_win=1)
SETTINGS = [BASE,
            dict(BASE, word_hop=5, gest_thr=0.7, gest_need=3),                       # our final settings
            dict(BASE, gest_thr=0.7, gest_need=2, gest_win=4, word_win=3),            # the vote switched on
            dict(BASE, word_need=1, gest_need=1, word_cool=0.0, gest_cool=0.0, awake=3.0),
            dict(BASE, gest_need=3, gest_win=16, word_need=2, word_win=16)]


@pytest.fixture(scope="module")
def exes(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("harness"))
    return build(tmp), (build(tmp, kit=True) if os.path.exists(KIT_HEADER) else None)


@pytest.mark.parametrize("si", range(len(SETTINGS)))
@pytest.mark.parametrize("seed", range(4))
def test_board_logic_equals_twin(exes, si, seed):
    rows = stream(seed, thrs=(SETTINGS[si]["word_thr"], SETTINGS[si]["gest_thr"]))
    cpp, py = run_cpp(exes[0], SETTINGS[si], rows), run_py(SETTINGS[si], rows)
    assert len(cpp) > 10 and any(a for *_, a in cpp), "the stream should cause detections and actions"
    assert cpp == py


@pytest.mark.parametrize("si", [0, 1, 3])
@pytest.mark.parametrize("seed", range(4))
def test_win1_is_exactly_the_kit_rule(exes, si, seed):
    if exes[1] is None: pytest.skip("the original kit header is missing from tests/fixtures/")
    rows = stream(100 + seed, thrs=(SETTINGS[si]["word_thr"], SETTINGS[si]["gest_thr"]))
    assert run_cpp(exes[0], SETTINGS[si], rows) == run_cpp(exes[1], SETTINGS[si], rows)


def test_boot_defaults_are_the_reported_final_settings():
    """The board boots with the settings the report calls final (so a reset board demos correctly)."""
    import re
    src = open(os.path.join(ROOT, "doorbell_system", "door_logic.h"), encoding="utf-8").read()
    body = src[src.index("struct Settings {"):src.index("static Settings S;")]
    got = {m.group(2): float(m.group(3)) for m in re.finditer(r"(int|float)\s+(\w+)\s*=\s*([-0-9.]+)f?;", body)}
    assert got == dict(word_hop=5, word_thr=0.8, word_need=2, word_cool=1.0, gest_hop=10, gest_thr=0.7, gest_need=3,
                       gest_cool=2.0, word_win=1, gest_win=1, awake=6.0)
