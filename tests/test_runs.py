"""Every run file we report: valid, complete, fairly compared, and scored as the report says."""
import glob
import json

import pytest

from door_scene import scene_name
from score_scene import score

RUNS = sorted(f for f in glob.glob("run_12_*.json") if not f.endswith("_score.json"))
FINAL = dict(word_hop=5, word_thr=0.8, word_need=2, word_cool=1.0, gest_hop=10, gest_thr=0.7, gest_need=3,
             gest_cool=2.0, awake=6.0, word_win=1, gest_win=1)
KIT = dict(FINAL, word_hop=10, gest_thr=0.8, gest_need=2)


def load(f): return json.load(open(f))
def settings(r): return {kv.split("=")[0]: float(kv.split("=")[1]) for kv in r["settings"].split()[1:]}


def test_we_have_the_runs_the_brief_asks_for():
    names = set(RUNS)
    for f in ("run_12_baseline.json", "run_12_final.json", "run_12_day2_baseline.json", "run_12_day2_final.json"):
        assert f in names


@pytest.mark.parametrize("f", RUNS)
def test_run_is_valid_and_nothing_was_lost(f):
    r = load(f); s = r["summary"]
    ticks = round(r["seconds"] / 0.02)
    assert r["valid"] and not r["problems"] and r["source"] == "board" and r["speed"] == 1.0
    assert s["why"] == "end" and s["audio_samples"] == ticks * 320 and s["imu_samples"] == ticks
    assert s["bad_crc"] == s["bad_len"] == s["missing_frames"] == 0
    assert s["events"] == len(r["events"]) and s["actions"] == len(r["actions"])
    assert r["laptop"]["frames_dropped_from_board"] == 0 and r["laptop"]["late_max_s"] < 0.2


@pytest.mark.parametrize("day", [1, 2])
def test_before_and_after_differ_only_in_the_settings(day):
    sfx = "" if day == 1 else "_day2"
    b, f = load(f"run_12{sfx}_baseline.json"), load(f"run_12{sfx}_final.json")
    assert settings(b) == KIT and settings(f) == FINAL
    assert b["scene"] == f["scene"] and b["day"] == f["day"] == day
    keys = ("word_model", "gesture_model", "word_place", "gesture_place", "word_kernel", "gesture_kernel")
    assert {k: b["info"][k] for k in keys} == {k: f["info"][k] for k in keys} == dict(
        word_model="qat8", gesture_model="qat8", word_place="sram", gesture_place="sram", word_kernel="simd", gesture_kernel="simd")


@pytest.mark.parametrize("day,want_b,want_f", [(1, (32, 0.89, 36.0), (36, 1.0, 0.0)), (2, (36, 0.86, 60.0), (37, 0.9, 36.0))])
def test_the_scores_in_the_report(day, want_b, want_f):
    sfx = "" if day == 1 else "_day2"
    truth = json.load(open(f"{scene_name(12, day)}_truth.json"))
    for run, (correct, prec, fw) in ((f"run_12{sfx}_baseline.json", want_b), (f"run_12{sfx}_final.json", want_f)):
        s = score(load(run), truth)
        assert (s["actions"]["correct"], round(s["actions"]["precision"], 2), s["false_wakes_per_hour"]) == (correct, prec, fw)


@pytest.mark.parametrize("f", [f for f in RUNS if load(f)["hub_replies"]])
def test_hub_answered_every_decision_with_our_A1_model_and_kept_dnd(f):
    r = load(f)
    assert len(r["hub_replies"]) == len(r["actions"]) and not r["hub_problems"]
    dnd = False
    for x in sorted(r["hub_replies"], key=lambda x: x["t"]):
        assert "error" not in x and x["days_left"] is not None and x["battery_source"].startswith("A1 server")
        if x["action"] == "dnd": dnd = not dnd
        assert x["dnd"] == dnd
        held = x["action"] in ("ring", "message") and dnd
        assert x["notified"] == (not held and x["action"] != "dnd")
        if x["action"] == "urgent": assert x["notified"]


def test_hub_latency_fix():
    for day in (1, 2):
        sfx = "" if day == 1 else "_day2"
        r = load(f"run_12{sfx}_final_hub127.json")
        assert max(x["from_board_ms"] for x in r["hub_replies"]) < 200
        assert [(e["t"], e["label"]) for e in r["events"]] == [(e["t"], e["label"]) for e in load(f"run_12{sfx}_final.json")["events"]]


def test_board_check_covers_every_placement_and_kernel():
    bc = json.load(open("board_check.json"))
    got = {(r["model"], r["place"], r["kernel"]) for r in bc["bench"] if r["warm"] and r["cold"]}
    assert got == {(m, p, k) for m in ("word", "gesture") for p in ("flash", "sram", "psram") for k in ("c", "ansi", "simd")}
    best = {m: min((r for r in bc["bench"] if r["model"] == m), key=lambda r: r["warm"]["avg_us"]) for m in ("word", "gesture")}
    assert all((b["place"], b["kernel"]) == ("sram", "simd") for b in best.values())
