"""Our quantiser (the five functions in the notebook), the saved models, and what was put on the board."""
import json
import re

import numpy as np
import pytest

from doorbell_twin import Model


@pytest.fixture(scope="module")
def q():
    """Our five functions, taken from the notebook cell exactly as submitted."""
    nb = json.load(open("project_models.ipynb", encoding="utf-8"))
    g = {}
    exec("import numpy as np, torch", g)
    exec("".join(nb["cells"][3]["source"]), g)
    return g


def test_notebook_ran_cleanly_with_outputs():
    nb = json.load(open("project_models.ipynb", encoding="utf-8"))
    code = [c for c in nb["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    assert all(c.get("execution_count") for c in code), "every code cell must have been run"
    assert not any(o.get("output_type") == "error" for c in code for o in c["outputs"])
    assert "TEAM = 12" in "".join(nb["cells"][1]["source"])
    text = "".join("".join(o.get("text", "")) for c in code for o in c["outputs"])
    assert "all five functions work the way the board expects" in text
    assert "word identical to models/word_qat8.npz True" in text and "gesture identical to models/gesture_qat8.npz True" in text


@pytest.mark.parametrize("bits", [8, 4, 2])
def test_quantise_tensor_grid(q, bits):
    W = np.random.default_rng(bits).normal(0, 0.3, (32, 20)).astype(np.float32)
    Wq, s = q["quantise_tensor"](W, bits)
    qmax = 2 ** (bits - 1) - 1
    assert Wq.dtype == np.int8 and np.abs(Wq).max() == qmax
    assert np.abs(Wq * s - W).max() <= s / 2 + 1e-7          # rounding error at most half a step


@pytest.mark.parametrize("role,path,frames,ch", [("word", "model_word.npz", 49, 13), ("gesture", "model_gesture.npz", 100, 6)])
def test_our_int_forward_equals_the_twin_and_board_maths(q, role, path, frames, ch):
    """int_forward (our A3 function) gives exactly the twin's scores (the twin = the board's c kernel) on the
    saved model, so 'the same answers on the board as in Python' still holds for both models."""
    d = np.load(path)
    L = [dict(Wq=d[f"Wq{i}"], bq=d[f"bq{i}"], w_scale=float(d[f"w_scale{i}"]), in_scale=float(d[f"in_scale{i}"])) for i in range(3)]
    m = Model(path); r = np.random.default_rng(1)
    raw = (m.mu + m.sd * r.normal(0, 1, (200, frames, ch))).astype(np.float32)
    x = ((raw - m.mu) / m.sd).reshape(200, -1).astype(np.float32)
    Xq = np.clip(np.floor(x / np.float32(L[0]["in_scale"]) + np.float32(0.5)), -127, 127).astype(np.int8)
    s = q["int_forward"](L, Xq)
    e = np.exp(s - s.max(1, keepdims=True)); p = e / e.sum(1, keepdims=True)
    tw = np.array([m(raw[i]) for i in range(200)])
    assert np.allclose(p, tw, atol=1e-6)


def _arr(src, name, dtype):
    body = re.search(rf"{name}\[\d+\] = \{{(.*?)\}};", src, re.S).group(1)
    return np.array([float(v.strip().rstrip("f")) for v in body.replace("\n", " ").split(",") if v.strip()], dtype)


@pytest.mark.parametrize("role,path,pre", [("word", "model_word.npz", "WORD"), ("gesture", "model_gesture.npz", "GEST")])
def test_the_sketch_holds_exactly_the_submitted_models(role, path, pre):
    src = open(f"doorbell_system/{role}_model.h", encoding="utf-8").read()
    d = np.load(path)
    assert f'"{d["name"]}", 1, 8, 3' in src                     # name, int8, 8-bit, 3 layers
    for i in range(3):
        assert np.array_equal(_arr(src, f"{pre}_L{i}_W", np.int64), d[f"Wq{i}"].ravel().astype(np.int64))
        assert np.array_equal(_arr(src, f"{pre}_L{i}_B", np.int64), d[f"bq{i}"].ravel().astype(np.int64))
    assert np.allclose(_arr(src, f"{pre}_MU", np.float32), d["mu"].ravel(), rtol=1e-7)
    assert np.allclose(_arr(src, f"{pre}_SD", np.float32), d["sd"].ravel(), rtol=1e-7)
    req = _arr(src, f"{pre}_REQUANT", np.float32)
    want = [np.float32(float(d[f"in_scale{i}"]) * float(d[f"w_scale{i}"]) / float(d[f"in_scale{i + 1}"])) for i in range(2)]
    assert np.allclose(req, want, rtol=1e-6)
