@echo off
rem = r"""
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Missing project Python. Keep this file in the complete Final Edge AI folder.
    pause
    exit /b 1
)
".venv\Scripts\python.exe" -u -x "%~f0" %*
set "result=%errorlevel%"
popd
if "%~1"=="" pause
exit /b %result%
"""
# The batch header runs this file as Python, skipping the first line.
import os
import sys
import time
import socket
import subprocess
import threading
import json
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
HOST = "127.0.0.1"

if sys.argv[1:2] == ["--serve"]:
    # Exit on pipe closure, even if the demo console is closed early.
    parent_pipe = sys.stdin.buffer
    sys.stdin = open(os.devnull)
    def watch_parent():
        parent_pipe.read(1)
        os._exit(0)
    import importlib
    sys.path.insert(0, os.getcwd())
    import uvicorn
    application = importlib.import_module(sys.argv[2].split(":")[0]).app
    threading.Thread(target=watch_parent, daemon=True).start()
    uvicorn.run(application, host=HOST, port=int(sys.argv[3]), log_level="warning")
    sys.exit(0)

import requests
from serial.tools.list_ports import comports
from board_link import Board
from door_scene import scene_name

os.environ.update(A1_MOCK="0", HUB_LM="none", NO_PROXY="127.0.0.1,localhost")
os.environ.pop("A1_DIR", None)

def health(url):
    try:
        return requests.get(url + "/health", timeout=0.6).json()
    except (requests.RequestException, ValueError):
        return {}

def stop(proc):
    proc.stdin.close()
    try:
        proc.wait(timeout=4)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()

def start(stack, app, folder, port):
    with socket.socket() as sock:
        try:
            sock.bind((HOST, port))
        except OSError:
            sock.bind((HOST, 0))
        port = sock.getsockname()[1]
    url = f"http://{HOST}:{port}"
    print(f"Starting {app} at {url}")
    proc = subprocess.Popen([PY, "-x", str(Path(__file__).resolve()), "--serve", app, str(port)],
                            cwd=folder, stdin=subprocess.PIPE)
    stack.callback(stop, proc)
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline and proc.poll() is None:
        if health(url):
            return url
        time.sleep(0.25)
    raise RuntimeError(f"{app} failed to start. Check the messages above.")

def services(stack):
    a1 = "http://127.0.0.1:8001"
    def team12(url):
        data = health(url)
        return isinstance(data, dict) and data.get("team") == 12 and data.get("status") == "ok" and data.get("params") == 897
    if not team12(a1):
        a1 = start(stack, "app.main:app", ROOT / "prior" / "A1", 8001)
    if not team12(a1):
        raise RuntimeError("Cannot verify the Team 12 battery server.")
    sample = dict(battery_v=3.7, temp_c=28, rings_per_day=12, wifi_rssi_dbm=-60, age_months=8)
    response = requests.post(a1 + "/predict", json=sample, timeout=8)
    response.raise_for_status()
    print(f"Team 12 battery model ready. Test reading: {response.json()['days_left']:.2f} days. {a1}/docs")
    os.environ["A1_URL"] = a1
    hub = start(stack, "hub.app:app", ROOT, 8000)
    if health(hub).get("a1") != a1:
        raise RuntimeError("Hub is not connected to the expected battery server.")
    print(f"Hub ready. Live event log: {hub}/log")
    return hub

def board_port():
    ports = [p for p in comports() if p.vid in (0x1A86, 0x303A, 0x10C4, 0x0403)
             or "CH34" in (p.description or "").upper()]
    ports.sort(key=lambda p: p.device != "COM5")
    for p in ports:
        print(f"Checking {p.device} - {p.description}")
        try:
            board = Board(p.device, timeout=2)
            try:
                info = board.info()
                settings = board.cmd("GET")
            finally:
                board.close()
        except (OSError, RuntimeError) as exc:
            print(exc)
            continue
        expected = dict(word_hop=5, word_thr=.8, word_need=2, word_cool=1, gest_hop=10,
                        gest_thr=.7, gest_need=3, gest_cool=2, awake=6, word_win=1, gest_win=1)
        actual = dict(pair.split("=", 1) for pair in settings.split()[1:] if "=" in pair)
        diff = [k for k,v in expected.items() if float(actual.get(k, "nan")) != v]
        for model in ("word", "gesture"):
            for key, value in dict(model="qat8", type="int8", place="sram", kernel="simd").items():
                field = model + "_" + key
                if info.get(field) != value:
                    diff.append(field)
        print(settings)
        if diff:
            raise RuntimeError("Unexpected board configuration: " + ", ".join(diff) +
                               ". Reset the board and check the final sketch.")
        print(f"ESP32-S3 ready on {p.device}. Both models QAT8 / SRAM / SIMD.")
        return p.device
    raise RuntimeError("No responding ESP32-S3. Connect the CH343 USB data port, close Serial Monitor and retry.")

def main():
    print("TEAM 12  |  PARALLAX SMART DOORBELL")
    check = sys.argv[1:] == ["--check"]
    if not check:
        while True:
            day = input("Teacher's day number: ").strip()
            if day.isascii() and day.isdecimal() and int(day) > 0:
                day = int(day)
                break
            print("Enter a positive whole number.")
    with ExitStack() as stack:
        hub = services(stack)
        port = board_port()
        if check:
            print("Checks passed. No scene played.")
            return
        name = scene_name(12, day)
        args = ["--team", "12", "--day", str(day)]
        print(f"Generating day {day} ...")
        subprocess.run([PY, "door_scene.py", *args], check=True)
        truth = json.loads(Path(name + "_truth.json").read_text())
        response = requests.post(hub + "/start", json=dict(team=12, status=truth["status"], seconds=300), timeout=12)
        response.raise_for_status()
        if not response.json().get("battery_ok"):
            raise RuntimeError("Battery prediction failed for this scene. Playback has not started.")
        tag = datetime.now().strftime("demo_%Y%m%d_%H%M%S_%f")
        print("Starting five-minute live demo. Keep the USB cable connected.")
        result = subprocess.run([PY, "-u", "play_scene.py", *args, "--port", port, "--hub", hub, "--tag", tag])
        if result.returncode == 2:
            raise RuntimeError("If the player reported RUN INVALID, check the connection and relaunch with the same day.")
        result.check_returncode()
        path = ROOT / f"run_{name[6:]}_{tag}.json"
        run = json.loads(path.read_text())
        replies = run["hub_replies"]
        good = sum(bool(r.get("reply")) and r.get("days_left") is not None and
                   r.get("battery_source") == "A1 server " + os.environ["A1_URL"] for r in replies)
        print(f"Saved {path}")
        print(f"Hub replies with battery predictions: {good}/{len(run['actions'])}")
        if not run["valid"] or run["hub_problems"] or good != len(run["actions"]) or not replies:
            raise RuntimeError("Check the run and hub messages above. Full demo could not be verified.")
        print("Demo complete. Board run valid and all decisions received battery-backed replies.")

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Demo cancelled.")
    except Exception as exc:
        sys.exit(f"Demo stopped. {exc}")
