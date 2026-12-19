# Team 12 (Parallax): The Complete Smart Doorbell

AI255TBD Edge AI · Course Project · Vikas Y K, Gunasagar D, Nithesh B S, Naga Venkata Akhilesh Chandaluri

The files the brief asks for (section 9):

| File | What it is |
|---|---|
| `project_models.ipynb` | The notebook, with outputs: TEAM 12, our five quantiser functions from Assignments 3 and 4 (copied unchanged), both models, and section 6, which explains how we chose them (day 1 only). |
| `model_word.npz` | Word model: QAT, 8-bit weights, 637 → 64 → 32 → 6 (held-out accuracy 0.889). |
| `model_gesture.npz` | Gesture model: QAT, 8-bit weights, 600 → 64 → 32 → 6 (held-out accuracy 0.917). |
| `doorbell_system/` | The sketch exactly as uploaded (esp32 core 3.3.3, ESP32S3 Dev Module, USB CDC On Boot: Disabled since our board is on the CH343 UART port, PSRAM OPI, 16 MB flash). The board starts up with both models in internal SRAM, the ESP-NN `simd` kernel, and our frozen detection settings (`door_logic.h`). |
| `hub/` | The home hub: `app.py` calls our Assignment 1 battery server and keeps do not disturb; `reply.py` is our improved template reply. |
| `run_12_*.json` | Every board run, all VALID. `baseline` / `final` = day 1, `day2_baseline` / `day2_final` = day 2. The `final_hub127` runs are the same finals with the hub at 127.0.0.1. `demo` is the first lesson with the kit's demo models; `smoke60` is a 60 s link test; `day3_rehearsal_day3` is a demo-day rehearsal on an unseen day 3 (board as it boots, no `--set`, hub at 127.0.0.1): VALID, 31 decisions and 31 replies. |
| `board_check.json` | Both models timed in every placement (flash, SRAM, PSRAM) and kernel (c, ansi, simd). |

| Board run | actions recall / precision | false wake-ups per hour |
|---|---|---|
| day 1: baseline (kit settings) → final | 0.76 / 0.89 → **0.86 / 1.00** | 36 → **0** |
| day 2 (never tuned on): baseline → final | 0.86 / 0.86 → **0.88 / 0.90** | 60 → **36** |

Final settings: `word_hop=5 word_thr=0.8 word_need=2 gest_hop=10 gest_thr=0.7 gest_need=3` (cool-downs and `awake` as in the kit).

Demo-day commands (Windows PowerShell; the rest of the kit files sit next to these):
```
# 1. our Assignment 1 battery server (in our Assignment 1 repo)
python -m uvicorn app.main:app --port 8001
# 2. the hub (in this folder); HUB_LM=none: template replies, no Ollama
$env:A1_URL="http://127.0.0.1:8001"; $env:HUB_LM="none"; python -m uvicorn hub.app:app --port 8000
# 3. the unseen day
python door_scene.py --team 12 --day <N>
python play_scene.py --team 12 --port COM5 --day <N> --hub http://127.0.0.1:8000 --tag demo
```
Use `127.0.0.1` rather than `localhost`: on Windows, `localhost` tries IPv6 first, and every new connection to the hub waited about 2 s (replies 1,178 ms → 28 ms).
