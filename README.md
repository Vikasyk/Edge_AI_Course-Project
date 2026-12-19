# Team 12 · Parallax | The Complete Smart Doorbell

**AI255TBD Edge AI** · Vikas Y K, Gunasagar D, Nithesh B S and Naga Venkata Akhilesh Chandaluri

Our ESP32-S3 recognizes speech and gestures, decides how to respond to a visitor and sends decisions to a local home hub. The hub estimates battery life, manages Do Not Disturb and writes a short reply. The five-minute demo runs offline using simulated sensor data.

**[Read the final eight-page report](Team12_Parallax_Project_Report.pdf)** · [ESP32 sketch](doorbell_system/doorbell_system.ino) · [Board benchmarks](board_check.json) · [Run a day](#run-a-day)

The repository includes the firmware, trained models, demo scripts, hub, tests and all 11 board records used in the report. Live playback also needs the instructor's speech pool and our [Assignment 1 battery service](https://github.com/Vikasyk/edge_ai_Assignment_01). The saved runs can be evaluated without those dependencies or a board.

## How it works

```text
Laptop       Python generates audio (16 kHz) and six-axis motion (50 Hz)
                           |
                       USB / UART
                           v
ESP32-S3     MFCC → word model       Motion window → gesture model
                           |          |
                      Detection and door rules
                           |
                    Detections and decisions
                           v
Laptop       Home hub → battery prediction → notification or held reply
```

| Previous work | Role in this project |
|---|---|
| [Assignment 1](https://github.com/Vikasyk/edge_ai_Assignment_01) | FastAPI predicts days remaining from battery voltage, temperature, visitor count as rings per day, Wi-Fi signal strength and device age. |
| [Assignment 2](https://github.com/Vikasyk/edge_ai_Assignment_02) | The board converts audio into 49 frames of 13 MFCC features. |
| [Assignments 3 and 4](https://github.com/Vikasyk/edge_ai_Assignment_3-and-4) | We reused our quantization functions, deployed the gesture model and compared memory locations and inference kernels. |

## Models and decisions

Both networks use eight-bit quantization-aware training (QAT8), internal SRAM and the ESP-NN SIMD kernel. The motion input spans 100 readings across six channels. Held-out accuracy measures individual examples. The live scores below measure complete decisions.

| Model | Layers | Held-out accuracy | Check interval | Required agreement | Cooldown |
|---|---|---:|---|---|---|
| [Word](model_word.npz) | 637 → 64 → 32 → 6 | 88.9% | 100 ms | 2 consecutive scores ≥ 0.80 | 1 s |
| [Gesture](model_gesture.npz) | 600 → 64 → 32 → 6 | 91.7% | 200 ms | 3 consecutive scores ≥ 0.70 | 2 s |

A wave or knock opens a six-second window for **one command**. After the command or timeout, the board waits for another visitor. A tilt can toggle Do Not Disturb (DND) at any time.

| Input | Board action | Hub behavior |
|---|---|---|
| Wave or knock | Visitor | Count the visitor and update the battery estimate |
| “Go” | Ring | Hold the notification if DND is on |
| “On” or circle | Message | Hold the notification if DND is on |
| “Off” or “stop” | Cancel | Record the cancellation |
| Shake | Urgent | Notify even when DND is on |
| Tilt | DND | Toggle the hub’s DND state |

We tuned on Day 1 and froze the settings before Day 2. We changed `word_hop` from 10 to 5, `gest_thr` from 0.80 to 0.70 and `gest_need` from 2 to 3. This checks speech more often and requires sustained evidence for a gesture. The optional wider voting window did not improve Day 1 results. The final firmware defaults use consecutive matches.

## Prepare the demo laptop

1. Clone this repository. Place the instructor-supplied speech_pool.npz beside team_audio.py in its root directory.
2. From the project root, clone the Assignment 1 repository using the command below. Check that prior\A1 contains app\main.py, model\config.json and model\model.pt.

```powershell
git clone https://github.com/Vikasyk/edge_ai_Assignment_01.git prior\A1
```

3. For a fresh setup, use Python 3.11–3.13. In PowerShell, run the following from the full project folder. Skip installation if the project environment is already prepared.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

4. For a new board, upload the full Team 12 sketch (`doorbell_system.ino`, `door_logic.h`, `features.h`, `mlp.h` and both model headers) with Arduino IDE. Our ESP32-S3-DevKitC-1 N16R8 uses Espressif core 3.3.3, ESP32S3 Dev Module, 16 MB flash, OPI PSRAM and **USB CDC On Boot disabled** for the CH343 UART. The final headers are already in the sketch.
5. Connect the board’s **COM** connector using a USB data cable. Close Serial Monitor and Serial Plotter. COM5 was our port. Windows may assign another number.

## Run a day

### Automated demo on the prepared Team 12 laptop

Double-click `RUN_DEMO.cmd` in the full project folder. Enter the teacher’s day number. The launcher checks the A1 model, starts a hub, finds the board, checks its configuration and plays the scene at normal speed. It saves a timestamped JSON file and checks the battery-backed replies. For a preflight without playback, run `.\RUN_DEMO.cmd --check`.

### Manual demo using the course kit

Open **three PowerShell terminals**, each starting in the full project folder. Leave the two servers running during playback. The commands use IPv4 loopback to avoid the connection delays we observed with `localhost`.

**Terminal 1 · Battery server**

```powershell
Set-Location .\prior\A1
..\..\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```

**Terminal 2 · Home hub**

```powershell
$env:A1_URL = "http://127.0.0.1:8001"
$env:A1_MOCK = "0"
$env:A1_DIR = $null
$env:HUB_LM = "none"
.\.venv\Scripts\python.exe -m uvicorn hub.app:app --host 127.0.0.1 --port 8000
```

Check [battery health](http://127.0.0.1:8001/health) and [hub health](http://127.0.0.1:8000/health). The battery service exposes its API at [/docs](http://127.0.0.1:8001/docs). Its root URL can return 404 even when the model is working.

**Terminal 3 · Verify the board and play the assigned day**

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python board_link.py ports
$port = Read-Host "CH343 port (for example COM5)"
& $python board_link.py --port $port info
& $python board_link.py --port $port send GET
$day = [int](Read-Host "Teacher's day number")
& $python door_scene.py --team 12 --day $day
& $python play_scene.py --team 12 --port $port --day $day --hub http://127.0.0.1:8000 --tag demo
```

Look for `qat8`, `sram` and `simd` on both models. During playback, follow a detection through `heard`, `ACTION` and `hub:`. Check the [live hub log](http://127.0.0.1:8000/log) while the service is running.

**VALID** means the board finished the stream without data loss. Check the action score, `hub_problems` and battery estimates separately. If the run is invalid, check the cable and serial port before retrying the same day. The brief allows up to two retries for invalid runs.

## Board results

| Run | Action recall | Action precision | False wakes per streamed hour |
|---|---:|---:|---:|
| [Day 1 baseline](run_12_baseline.json) | 76% | 89% | 36 |
| [Day 1 final](run_12_final_hub127.json) | 86% | 100% | 0 |
| [Day 2 baseline](run_12_day2_baseline.json) | 86% | 86% | 60 |
| [Day 2 final](run_12_day2_final_hub127.json) | 88% | 90% | 36 |
| [Day 3 rehearsal](run_12_day3_rehearsal_day3.json) | 72% | 90% | 12 |
| [Day 3 repeat](run_12_day3_demo_20261219_071736_645125.json) | 72% | 90% | 12 |
| [Day 5](run_12_day5_demo_20261219_072523_371330.json) | 83% | 100% | 0 |

The Day 3 rehearsal returned 31 battery-backed replies for 31 actions, averaging 32 ms. The repeat used the same scene and averaged 29 ms. Day 5 returned 34 replies for 34 decisions, with 34 of 41 expected actions recognized. One false wake-up in five minutes corresponds to 12 per streamed hour. The two-point Day 2 recall improvement represents one additional correct action.

### Hardware cost

The [board benchmarks](board_check.json) compare flash, SRAM and PSRAM with C, ANSI and SIMD kernels. Word inference took 4,318 µs with flash and C and 821 µs with SRAM and SIMD, about **5.26× faster** for that inference. The comparison changes both memory placement and kernel.

Our [project report](Team12_Parallax_Project_Report.pdf) estimates **52.4 J** per 300-second scene, including approximately 0.48 J for the two models and detection. We used measured busy times and datasheet power estimates at 240 MHz with radios off. Energy equals idle power times total duration plus the active power increment times busy duration. UART polling can raise actual power above the idle assumption. The A1 model does not directly account for compute energy.

### Limitations and responsible AI

A missed knock can also lose the command that follows. Requiring several matches reduces accidental alerts but can miss short gestures. Synthetic inputs limit what we can conclude about unfamiliar accents, movement patterns and noisy environments.

A deployed device could keep raw audio local, making it harder to replay errors. Here the laptop generates the inputs and the board returns compact detections and decisions. The hub uses [template replies](hub/reply.py) and reports unknown battery life if A1 is unavailable.

## Verify the results

The scene answer keys are included for the recorded days. With NumPy installed, run the scorer against a full-length record. It prints the metrics and writes a separate score JSON.

```powershell
.\.venv\Scripts\python.exe score_scene.py run_12_day5_demo_20261219_072523_371330.json
```

For the automated checks, install the demo dependencies above and make g++ available on PATH. The [test fixture](tests/fixtures/door_logic.kit.h) is the original course detector used only for comparison. The [deployed detector](doorbell_system/door_logic.h) is part of the Arduino sketch.

```powershell
.\.venv\Scripts\python.exe -m pip install pytest httpx
.\.venv\Scripts\python.exe -m pytest tests -q
```

The [report builder](tools/make_report.py) uses the saved results and replays Day 3 in the Python twin. To regenerate the HTML and figures, first generate Day 3 with the speech pool, then run the builder in HTML-only mode.

```powershell
.\.venv\Scripts\python.exe door_scene.py --team 12 --day 3
.\.venv\Scripts\python.exe tools/make_report.py --html-only
```

## Submission files and contributions

- [Notebook with outputs](project_models.ipynb), [model comparison](compare_models.json) and exported models document the training choices.
- [Firmware](doorbell_system/) includes the sketch, feature extraction, inference, door logic and both model headers. The [hub](hub/) contains the API and reply logic.
- In addition to the seven records in the results table, the archive includes the [initial demo](run_12_demo.json), [60-second link test](run_12_smoke60.json) and the earlier [Day 1](run_12_final.json) and [Day 2](run_12_day2_final.json) final runs.

| Team member | Contribution |
|---|---|
| Gunasagar D | Audio features, word model selection and speech errors |
| Nithesh B S | Gesture model, detection rules, settings search and voting experiment |
| Vikas Y K | Memory placement, kernels, UART setup, processing costs and energy |
| Naga Venkata Akhilesh Chandaluri | Battery integration, replies, latency, evaluation and responsible AI |
