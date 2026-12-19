"""Rebuild the eight-page Team 12 report from the archived experiment records.
Run from the project root. Pass --html-only to skip Edge PDF printing."""
import json, os, sys, subprocess
sys.path.insert(0, os.getcwd())
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from score_scene import score

OUT = "report"; os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(f))
truth = {1: J("scene_12_truth.json"), 2: J("scene_12_day2_truth.json")}
RUNS = {("baseline", 1): "run_12_baseline.json", ("final", 1): "run_12_final.json",
        ("baseline", 2): "run_12_day2_baseline.json", ("final", 2): "run_12_day2_final.json",
        ("final127", 1): "run_12_final_hub127.json", ("final127", 2): "run_12_day2_final_hub127.json"}
R = {k: J(v) for k, v in RUNS.items()}
S = {k: score(r, truth[k[1]]) for k, r in R.items()}
for k, r in R.items(): assert r["valid"], k
bc = J("board_check.json"); cmp = J("compare_models.json")

# ------------------------------------------------------------------ the energy numbers (datasheet)
V = 3.3; I_IDLE, I_ACT = 47.6e-3, 87.9e-3       # ESP32-S3 datasheet v2.2, Table 5-9, 240 MHz, Typ2
P_IDLE, P_ACT = V * I_IDLE, V * I_ACT; DP = P_ACT - P_IDLE

def stages(r):
    s = r["summary"]; busy = s["busy_total_us"] / 1e6
    st = [("MFCC features (A2)", s["feat_total_us"] / 1e6, s["feat_frames"], s["feat_avg_us"]),
          ("Word model (A3)", s["word_total_us"] / 1e6, s["word_runs"], s["word_avg_us"]),
          ("Gesture model (A4)", s["gest_total_us"] / 1e6, s["gest_runs"], s["gest_avg_us"]),
          ("Detection + door rules", s["detect_total_us"] / 1e6, s["word_runs"] + s["gest_runs"],
           s["detect_total_us"] / (s["word_runs"] + s["gest_runs"])),
          ("Sending results", s["send_total_us"] / 1e6, s["events"] + s["actions"], s["send_total_us"] / max(s["events"] + s["actions"], 1))]
    rest = busy - sum(x[1] for x in st)
    st.append(("Framing, CRC, buffers", rest, s["frames_ok"], rest * 1e6 / s["frames_ok"]))
    return st, busy, r["seconds"]

# ------------------------------------------------------------------ figures
def fig_stages():
    st, busy, T = stages(R[("final", 1)])
    fig, ax = plt.subplots(figsize=(7, 2.6))
    names = [x[0] for x in st][::-1]; vals = [100 * x[1] / T for x in st][::-1]
    ax.barh(names, vals, color="#11766c")
    for i, v in enumerate(vals): ax.text(v + 0.1, i, ("<0.01%" if v < 0.01 else f"{v:.2f}%"), va="center", fontsize=8)
    ax.set_xlabel("Busy time as a share of the 300-second stream")
    ax.set_xlim(0, max(vals) * 1.25); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(f"{OUT}/stages.png", dpi=160); plt.close(fig)

def fig_place():
    fig, axs = plt.subplots(1, 2, figsize=(7.5, 2.6), sharey=True)
    for ax, m in zip(axs, ("word", "gesture")):
        rows = [r for r in bc["bench"] if r["model"] == m]
        labels = [f"{r['place']}\n{r['kernel']}" for r in rows]; v = [r["warm"]["avg_us"] for r in rows]
        cols = ["#11766c" if (r["place"], r["kernel"]) == ("sram", "simd") else "#95a5a6" for r in rows]
        ax.bar(range(len(v)), v, color=cols); ax.set_xticks(range(len(v))); ax.set_xticklabels(labels, fontsize=7)
        ax.set_title(f"{m.capitalize()} model, warm inference (µs)", fontsize=9); ax.spines[["top", "right"]].set_visible(False)
    axs[0].set_ylabel("microseconds"); fig.tight_layout(); fig.savefig(f"{OUT}/placement.png", dpi=160); plt.close(fig)

def fig_before_after():
    fig, axs = plt.subplots(1, 3, figsize=(7.5, 2.4))
    for ax, (lab, f) in zip(axs, (("actions recall", lambda s: s["actions"]["recall"]), ("actions precision", lambda s: s["actions"]["precision"]),
                                  ("false wake-ups / h", lambda s: s["false_wakes_per_hour"]))):
        x = np.arange(2)
        ax.bar(x - 0.18, [f(S[("baseline", d)]) for d in (1, 2)], 0.36, label="baseline (kit settings)", color="#8296a9")
        ax.bar(x + 0.18, [f(S[("final", d)]) for d in (1, 2)], 0.36, label="final (frozen day-1 settings)", color="#11766c")
        ax.set_xticks(x); ax.set_xticklabels(["day 1 (tuned)", "day 2 (unseen)"], fontsize=8); ax.set_title(lab, fontsize=9)
        ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=2, frameon=False); fig.tight_layout(rect=(0, 0.11, 1, 1)); fig.savefig(f"{OUT}/before_after.png", dpi=160); plt.close(fig)

fig_stages(); fig_place(); fig_before_after()

# ------------------------------------------------------------------ tables
def tr(cells, tag="td"): return "<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>"

def share(sec,T):
    return "&lt;0.01%" if 100*sec/T < 0.01 else f"{100*sec/T:.2f}%"

def cost_table():
    st, busy, T = stages(R[("final", 1)])
    mem = {
        "MFCC features (A2)": "52,452 B heap arrays + 1,920 B static sample buffer",
        "Word model (A3)": "43,416 B parameters in SRAM + 2,548 B input + 2,048 B shared int8 workspace",
        "Gesture model (A4)": "41,048 B parameters in SRAM + 2,400 B input, same workspace",
        "Detection + door rules": "216 B static state (32-bit layout)",
        "Sending results": "9 B header + 4 B CRC + 14 or 7 B payload",
        "Framing, CRC, buffers": "2,061 B frame + 16,384 B UART RX + 1,024 B CRC table"}
    rows = []
    for name, sec, n, _ in st:
        rows.append(tr([name, "Board", mem[name], f"{sec*1e6/n:,.1f} µs",
                        f"{n / T:.2f}", share(sec,T)]))
    rows.append(tr(["<b>Total busy</b>", "Board", f"{R[('final',1)]['info']['sram_free']:,} B internal RAM free before stream", "—",
                    "—", f"<b>{100 * busy / T:.2f}%</b>"]))
    s = R[("final", 1)]["summary"]
    rows.append(tr(["Serial output", "USB", f"{s['bytes_out']:,} B events + actions", "—", f"{(s['events'] + s['actions']) / T:.2f}", "—"]))
    reps = R[("final127", 1)]["hub_replies"]
    b = np.mean([x["timings_ms"]["battery"] for x in reps])
    rp = np.mean([x["timings_ms"]["reply"] for x in reps])
    rows.append(tr(["Battery (A1)", "Laptop", "897 parameters, FastAPI", f"{b:.1f} ms", "per action", "—"]))
    rows.append(tr(["Reply", "Laptop", "Local template", f"{rp:.2f} ms", "per action", "—"]))
    return "".join(rows), st, busy, T

def energy():
    st, busy, T = stages(R[("final", 1)])
    e_idle = P_IDLE * T; e_st = [(n, sec * DP) for n, sec, _, _ in st]
    e_ai = sum(e for n, e in e_st if n in ("Word model (A3)", "Gesture model (A4)", "Detection + door rules"))
    bst, bbusy, _ = stages(R[("baseline", 1)])
    return e_idle, e_st, e_ai, busy, bbusy, T

def eval_rows():
    out = []
    for d in (1, 2):
        for k in ("baseline", "final"):
            s = S[(k, d)]; a = s["actions"]
            out.append(tr([f"day {d}", k, f"{s['word']['recall']:.2f} / {s['word']['precision']:.2f}",
                           f"{s['gesture']['recall']:.2f} / {s['gesture']['precision']:.2f}",
                           f"{a['recall']:.2f} ({a['correct']}/{a['true']}) / {a['precision']:.2f}",
                           f"{s['false_wakes_per_hour']:.0f}", f"{a['latency_avg_s']:.3f} s"]))
    return "".join(out)

def place_rows():
    """One row per placement x kernel, word and gesture side by side (warm / cold us)."""
    g = {(r["model"], r["place"], r["kernel"]): r for r in bc["bench"]}
    out = []
    for place in ("flash", "sram", "psram"):
        for k in ("c", "ansi", "simd"):
            w, ge = g[("word", place, k)], g[("gesture", place, k)]
            cells = [place, k] + [f"{x[t]['avg_us']:,.0f}" for x in (w, ge) for t in ("warm", "cold")]
            row = tr(cells)
            out.append(row.replace("<tr>", '<tr class="best">') if (place, k) == ("sram", "simd") else row)
    return "".join(out)

def model_rows():
    """One row per method / bits, word and gesture side by side."""
    out = []
    for m in [k.split("_", 1)[1] for k in cmp if k.startswith("word_")]:
        cells = [m]
        for role in ("word", "gesture"):
            v = cmp[f"{role}_{m}"]
            cells += [f"{v['acc']:.3f}", f"{v['mean_top_prob_correct']:.3f}", f"{v['frac_correct_above_0_8']:.2f}"]
        out.append(tr(cells).replace("<tr>", '<tr class="best">') if m == "qat8" else tr(cells))
    return "".join(out)

cost_html, st, busy, T = cost_table()
e_idle, e_st, e_ai, busy_f, busy_b, T = energy()
e_total = e_idle + sum(e for _, e in e_st)
s1 = R[("final", 1)]["summary"]
lat_hub_local = np.mean([x["from_board_ms"] for x in R[("final", 1)]["hub_replies"]])
lat_hub_127 = np.mean([x["from_board_ms"] for x in R[("final127", 1)]["hub_replies"]])
lat_hub_127_2 = np.mean([x["from_board_ms"] for x in R[("final127", 2)]["hub_replies"]])
reps1 = R[("final127", 1)]["hub_replies"]
same = all(R[("final", d)]["events"] and [(e["t"], e["label"]) for e in R[("final", d)]["events"]] ==
           [(e["t"], e["label"]) for e in R[("final127", d)]["events"]] for d in (1, 2))
twin = J("report_twin_parity.json") if os.path.exists("report_twin_parity.json") else {}
held = sum(not x["notified"] and x["action"] in ("ring", "message") for x in reps1)
example_replies = [x for x in reps1 if x["action"] in ("visitor", "ring", "urgent", "dnd")][:1] + \
                  [x for x in reps1 if not x["notified"] and x["action"] in ("ring", "message")][:1] + \
                  [x for x in reps1 if x["action"] == "urgent"][:1] + [x for x in reps1 if x["action"] == "dnd"][:2]

# the first lesson: demo models vs ours, first 60 s of day 1, same kit settings
def _cut(t, sec):
    return dict(t, seconds=sec, events=[e for e in t["events"] if e["t"] <= sec - 0.5], actions=[e for e in t["actions"] if e["t"] <= sec - 0.5])
demo = J("run_12_demo.json"); assert demo["valid"]
b60 = dict(R[("baseline", 1)]); b60["events"] = [e for e in b60["events"] if e["t"] <= 60]; b60["actions"] = [a for a in b60["actions"] if a["t"] <= 60]
assert demo["settings"] == b60["settings"]
demo_rows = ""
for lab, r in (("kit demo models (another door)", demo), ("our qat8 models", b60)):
    sc = score(r, _cut(truth[1], 60)); a = sc["actions"]
    demo_rows += tr([lab, str(sc["word"]["false"]), f"{sc['gesture']['recall']:.2f} / {sc['gesture']['precision']:.2f}",
                     f"{a['recall']:.2f} ({a['correct']}/{a['true']}) / {a['precision']:.2f}", str(a["false"]), f"{sc['false_wakes_per_hour']:.0f}"])
demo_sc = score(demo, _cut(truth[1], 60))


all_runs = list(RUNS.values()) + ["run_12_demo.json", "run_12_smoke60.json", "run_12_day3_rehearsal_day3.json", "run_12_day3_demo_20261219_071736_645125.json", "run_12_day5_demo_20261219_072523_371330.json"]
for f in all_runs: assert J(f)["valid"], f          # fixed report dataset
# the demo-day rehearsal: unseen day 3, board as it boots; the kit settings on the same day from the twin (board = twin)
from doorbell_twin import run_twin
truth3 = J("scene_12_day3_truth.json"); r3 = J("run_12_day3_rehearsal_day3.json"); assert r3["valid"]
s3 = score(r3, truth3); sc3 = np.load("scene_12_day3.npz")
t3 = run_twin(12, "model_word.npz", "model_gesture.npz", {}, sc3["audio"], sc3["imu"]); s3b = score(t3, truth3)
t3f = run_twin(12, "model_word.npz", "model_gesture.npz", dict(word_hop=5, gest_thr=0.7, gest_need=3), sc3["audio"], sc3["imu"])
assert [(e["t"], e["label"]) for e in t3f["events"]] == [(e["t"], e["label"]) for e in r3["events"]]
html = open("tools/report_template.html", encoding="utf-8").read()
fill = dict(
    COST_TABLE=cost_html, EVAL_ROWS=eval_rows(), PLACE_ROWS=place_rows(), MODEL_ROWS=model_rows(),
    BYTES_IN=f"{s1['bytes_in']:,}", BYTES_OUT=f"{s1['bytes_out']:,}", BYTES_OUT2=f"{R[('final', 2)]['summary']['bytes_out']:,}",
    RAW_AUDIO=f"{4_800_000 * 2:,}", RATIO=f"{s1['bytes_in'] / s1['bytes_out']:,.0f}",
    RAW_24H=f"{16000 * 2 * 86400 / 1e9:.2f}",
    P_IDLE=f"{P_IDLE:.3f}", P_ACT=f"{P_ACT:.3f}", DP=f"{DP:.3f}", E_IDLE=f"{e_idle:.1f}", BUSY=f"{busy_f:.2f}",
    E_STAGES=f"{sum(e for _, e in e_st):.2f}", E_TOTAL=f"{e_total:.1f}", E_AI=f"{e_ai:.2f}",
    E_MFCC=f"{dict(e_st)['MFCC features (A2)']:.2f}", E_FRAME=f"{dict(e_st)['Framing, CRC, buffers']:.2f}",
    E_ROWS="".join(tr([n, share(sec,T), f"{sec:.4f} s", f"{sec * DP:.4f} J"]) for n, sec, _, _ in st),
    P_AVG=f"{e_total / T:.3f}", BUSY_B=f"{busy_b:.2f}", DBUSY=f"{busy_f - busy_b:.2f}", DE=f"{(busy_f - busy_b) * DP:.2f}",
    LAT_DET1=f"{S[('final', 1)]['actions']['latency_avg_s']:.2f}", LAT_DET2=f"{S[('final', 2)]['actions']['latency_avg_s']:.2f}",
    LAT_HUB_LOCAL=f"{lat_hub_local:,.0f}", LAT_HUB_127=f"{lat_hub_127:.0f}", LAT_HUB_127_2=f"{lat_hub_127_2:.0f}",
    SAME="identical" if same else "NOT identical",
    DAYS_START=f"{reps1[0]['days_left']}", DAYS_END=f"{reps1[-1]['days_left']}", VISITORS_END=f"{R[('final127', 1)]['hub_replies'][-1].get('reply', '')}",
    N_REPLIES=str(len(reps1)), HELD=str(held),
    EXAMPLES="".join(f"<li><code>{x['t']:.1f} s {x['action']}</code> &rarr; <i>{x['reply']}</i> (notified: {x['notified']})</li>" for x in example_replies),
    TWIN=twin.get("text", "see notebook").replace("4 of the 6 valid board runs", "4 of the 6 baseline and final board runs"),
    DEMO_ROWS=demo_rows, DEMO_STOP=str(sum(e["label"] == "stop" for e in demo["events"] if e["kind"] == "word")),
    DEMO_CANCEL=str(demo_sc["actions"]["per_action"].get("cancel", {}).get("false", 0)),
    N_RUNS=str(len(all_runs)), VIS_TRUE=str(sum(a["action"] == "visitor" for a in truth[1]["actions"])),
    VIS_FOUND=str(max(x["visitors"] for x in reps1 if "visitors" in x) if any("visitors" in x for x in reps1) else
                  max(int(x["reply"].split("Visitor ")[1].split()[0]) for x in reps1 if "Visitor " in x["reply"])),
    A1_MS=f"{np.mean([x['timings_ms']['battery'] for x in reps1]):.1f}",
    D3_DEC=str(len(r3["actions"])), D3_REP=str(sum(1 for x in r3["hub_replies"] if x.get("days_left") is not None)),
    D3_MS=f"{np.mean([x['from_board_ms'] for x in r3['hub_replies']]):.0f}",
    D3_REC=f"{s3['actions']['recall']:.2f}", D3_COR=str(s3["actions"]["correct"]), D3_TRUE=str(s3["actions"]["true"]),
    D3_PREC=f"{s3['actions']['precision']:.2f}", D3_FW=f"{s3['false_wakes_per_hour']:.0f}",
    D3B_REC=f"{s3b['actions']['recall']:.2f}", D3B_COR=str(s3b["actions"]["correct"]), D3B_PREC=f"{s3b['actions']['precision']:.2f}",
    D3B_FW=f"{s3b['false_wakes_per_hour']:.0f}",
    D3_KNOCK=str(sum(lab == "knock" for _, lab in s3["gesture"]["missed_list"])), D3_MG=str(len(s3["gesture"]["missed_list"])),
)
# Match follow-up runs to their own truth files. Keep the report's experiment set fixed.
followups = [
    ("Day 3 rehearsal", "run_12_day3_rehearsal_day3.json"),
    ("Day 3 repeat", "run_12_day3_demo_20261219_071736_645125.json"),
    ("Day 5", "run_12_day5_demo_20261219_072523_371330.json")]
fill["FOLLOW"] = ""
for label, path in followups:
    r = J(path)
    assert r["valid"] and not r["hub_problems"] and r["settings"] == R["final", 1]["settings"]
    a = score(r, J(f"scene_12_day{r['day']}_truth.json"))
    x, h = a["actions"], r["hub_replies"]
    assert len(h) == len(r["actions"]) and all(u.get("days_left") is not None for u in h)
    fill["FOLLOW"] += tr([label, f"{x['correct']}/{x['true']}", f"{x['recall']:.3f}",
        f"{x['precision']:.3f}", f"{a['false_wakes_per_hour']:.0f}", f"{len(h)}/{x['taken']}",
        f"{np.mean([z['from_board_ms'] for z in h]):.1f} ms"])
for d in (1, 2):
    sm = R["final", d]["summary"]
    assert sm["bytes_out"] == 27*sm["events"] + 20*sm["actions"]
    # Firmware formats the summary as ASCII key=value pairs with one space between fields.
    summary_size = 13 + len(" ".join(f"{k}={v}" for k,v in sm.items()).encode("ascii"))
    fill[f"SUMMARY{d}"] = str(summary_size)
    fill[f"TOTAL{d}"] = f"{sm['bytes_out'] + summary_size:,}"
for k, v in fill.items(): html = html.replace("{{" + k + "}}", str(v))
assert "{{" not in html, html[html.index("{{"):html.index("{{") + 40]
open(f"{OUT}/report.html", "w", encoding="utf-8").write(html)
print("wrote report/report.html")

edge = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
if os.path.exists(edge) and "--html-only" not in sys.argv:
    src = "file:///" + os.path.abspath(f"{OUT}/report.html").replace("\\", "/")
    subprocess.run([edge, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", "--user-data-dir=" + os.path.abspath(".edge_profile"),
                    f"--print-to-pdf={os.path.abspath('report/reviewed.pdf')}", src], check=True, timeout=120, creationflags=subprocess.CREATE_NO_WINDOW)
    from shutil import copyfile
    copyfile("report/reviewed.pdf", "Team12_Parallax_Project_Report.pdf")
    print("wrote Team12_Parallax_Project_Report.pdf")
