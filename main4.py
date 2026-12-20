"""
CRANE DISTANCE ALARM  -  EVERYTHING IN ONE FILE
================================================
  streamlit run app_final.py        -> web page: settings, tests, live status, alarm log,
                                       and START / STOP buttons for the 24x7 service
  python app_final.py --service     -> 24x7 monitor (no browser needed). Use this at PC start-up.
  python app_final.py --test-relay  -> switch the siren output (PLC / relay) ON for 3 seconds

Both modes read the SAME settings file (crane_settings.json) that the web page saves.
The 24x7 service ONLY uses SAVED settings (press SAVE & APPLY) and ONLY sends to the
PLC / relay when "Send alarm to PLC / relay" is ticked and saved.

Alarm output can go to: Modbus relay, Wi-Fi (HTTP) relay, or Siemens S7-300 PLC (snap7).
This is an ADVISORY warning system, not a certified safety interlock.
"""
import csv
import io
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from collections import deque
from datetime import datetime

os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"   # stable RTSP

import cv2
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.abspath(__file__))


def P(name):
    return os.path.join(BASE, name)


SETTINGS_FILE = P("crane_settings.json")
STATUS_FILE = P("service_status.json")
LATEST_JPG = P("service_latest.jpg")
STOP_FILE = P("service.stop")
SERVICE_LOG = P("service.log")
LOG_FILE = P("alarm_log_distance.csv")
SNAP_DIR = P("alarm_snapshots")
RAW_DIR = P("alarm_raw")
os.makedirs(SNAP_DIR, exist_ok=True)

# ======================================================================
#   DEFAULT SETTINGS  (the web page edits + saves these)
# ======================================================================
DEFAULTS = {
    "model_path": "best (1).pt",
    "camera": "rtsp://USER:PASSWORD@192.168.1.64:554/Streaming/Channels/102",
    "classes": [],                 # empty = all classes of the model
    # detection
    "conf": 0.60, "min_w": 100, "min_ratio": 1.4, "confirm_n": 4, "min_red": 0,
    "zone_x": [0, 100], "zone_y": [0, 100],
    "skip": 2, "imgsz": 640,
    # alarm rule
    "rule": "FARTHER",             # FARTHER or CLOSER
    "limit": 10.0, "alarm_if_none": False,
    "frames_needed": 4, "hold_seconds": 2,
    "camera_loss_alarm_sec": 0,    # >0: siren ON if the camera is dead this long
    # calibration
    "ref_dist": 5.0, "ref_w": 300,
    # output (real siren)
    "relay_enabled": False,
    "relay_type": "plc",           # modbus, http or plc
    "relay_ip": "192.168.1.100", "relay_port": 502, "relay_coil": 0,
    "relay_on_url": "http://192.168.1.101/relay/0?turn=on",
    "relay_off_url": "http://192.168.1.101/relay/0?turn=off",
    # Siemens S7-300 PLC (snap7)
    "plc_ip": "192.168.0.1", "plc_rack": 0, "plc_slot": 2,
    "plc_db": 1, "plc_byte": 0, "plc_bit": 0,
    "plc_hb_bit": 1,               # heartbeat bit in the same byte (-1 = off)
}

RULES = ["FARTHER", "CLOSER"]
RELAY_TYPES = ["modbus", "http", "plc"]
TEST_FILE = P("service.test")      # created by the "Send TEST alarm through the service" button


def rule_text(rule, limit):
    return f"crane {rule} than {limit} m"


def load_settings():
    s = json.loads(json.dumps(DEFAULTS))
    try:
        with open(SETTINGS_FILE, "r", encoding="utf-8") as f:
            s.update(json.load(f))
    except Exception:
        pass
    if s.get("rule") not in RULES:                     # e.g. an old saved "ANY"
        s["rule"] = "FARTHER"
    return s


def save_settings(s):
    tmp = SETTINGS_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(s, f, indent=2)
    os.replace(tmp, SETTINGS_FILE)


def resolve(path):
    return path if os.path.isabs(path) else os.path.join(BASE, path)


# ======================================================================
#   CORE (no Streamlit here: used by both the web page and the service)
# ======================================================================
def load_model(path):
    from ultralytics import YOLO
    return YOLO(resolve(path))


def shrink(frame, max_w=800):
    h, w = frame.shape[:2]
    if w > max_w:
        frame = cv2.resize(frame, (max_w, int(h * max_w / w)))
    return frame


def fmt_time(seconds):
    seconds = int(seconds)
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def new_hist():
    return {"seen": deque(maxlen=8), "d": deque(maxlen=5), "w": deque(maxlen=5)}


def red_fraction(frame, x1, y1, x2, y2):
    """Percent of pixels inside the box that are red / orange (the crane is painted orange)."""
    crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, sat, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = ((h <= 22) | (h >= 165)) & (sat >= 60) & (v >= 40)
    return float(mask.mean()) * 100


def save_training_frame(img, kind="negative"):
    """Save a picture for retraining. negative = 'there is NO crane here' (empty label file),
    missed = 'a crane was here but the model missed it' (to be labeled later)."""
    root = P("hard_negatives") if kind == "negative" else P("missed_cranes")
    os.makedirs(os.path.join(root, "images"), exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    cv2.imwrite(os.path.join(root, "images", name + ".jpg"), img)
    if kind == "negative":
        os.makedirs(os.path.join(root, "labels"), exist_ok=True)
        open(os.path.join(root, "labels", name + ".txt"), "w").close()
    return root


def analyse(frame, model, S, hist=None):
    """Run the model ONCE. Returns (annotated_frame, n_cranes, distance_m, box_width_px, breach).
    hist=None -> single image (no smoothing).  hist=dict -> video / live (smoothing)."""
    H, W = frame.shape[:2]
    zx1, zx2 = int(W * S["zone_x"][0] / 100), int(W * S["zone_x"][1] / 100)
    zy1, zy2 = int(H * S["zone_y"][0] / 100), int(H * S["zone_y"][1] / 100)

    names = getattr(model, "names", {}) or {}
    wanted = S.get("classes") or []
    ids = [i for i, n in names.items() if n in wanted] if wanted else None
    result = model(frame, conf=S["conf"], imgsz=int(S["imgsz"]),
                   classes=ids or None, verbose=False)[0]

    found = []
    for b in result.boxes:
        x1, y1, x2, y2 = map(int, b.xyxy[0].tolist())
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        if not (zx1 <= cx <= zx2 and zy1 <= cy <= zy2):
            continue                                   # outside detection zone
        wpx, hpx = x2 - x1, max(y2 - y1, 1)
        if wpx < S["min_w"] or wpx / hpx < S["min_ratio"]:
            continue                                   # too small / wrong shape
        red = red_fraction(frame, x1, y1, x2, y2)
        if S.get("min_red", 0) > 0 and red < S["min_red"]:
            continue                                   # not red/orange enough to be our crane
        d = S["ref_dist"] * S["ref_w"] / max(wpx, 1)
        found.append((x1, y1, x2, y2, wpx, d, red))

    nearest = min(found, key=lambda f: f[5]) if found else None

    if hist is None:
        present = nearest is not None
        dist = nearest[5] if nearest else None
        wpx_n = nearest[4] if nearest else None
    else:
        hist["seen"].append(nearest is not None)
        present = sum(hist["seen"]) >= S["confirm_n"]
        if nearest:
            hist["d"].append(nearest[5])
            hist["w"].append(nearest[4])
        if not present:
            hist["d"].clear()
            hist["w"].clear()
        dist = float(np.median(hist["d"])) if present and hist["d"] else None
        wpx_n = int(np.median(hist["w"])) if present and hist["w"] else None

    if not present:
        found, dist, wpx_n = [], None, None

    rule = S.get("rule", "FARTHER")
    if dist is None:
        breach = bool(S["alarm_if_none"])              # no crane visible
    elif rule == "FARTHER":
        breach = dist > S["limit"]
    else:
        breach = dist < S["limit"]

    dim = (frame * 0.45).astype(np.uint8)              # dim everything outside the zone
    dim[zy1:zy2, zx1:zx2] = frame[zy1:zy2, zx1:zx2]
    frame = dim
    cv2.rectangle(frame, (zx1, zy1), (zx2, zy2), (255, 200, 0), 2)
    cv2.putText(frame, "Detection zone", (zx1 + 6, zy1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 200, 0), 2)
    for (x1, y1, x2, y2, wpx, d, red) in found:
        color = (0, 0, 255) if breach else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"~{d:.1f} m  red {red:.0f}%", (x1, max(y1 - 8, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    rule_label = f"Limit {S['limit']:.0f} m ({rule})"
    cv2.putText(frame, rule_label, (15, H - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 120, 0), 2)
    if not present:
        cv2.putText(frame, "No crane", (15, H - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (200, 200, 200), 2)
    if breach:
        cv2.putText(frame, "ALARM!", (15, 75), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 4)
    return frame, len(found), dist, wpx_n, breach


class AlarmLogic:
    """Turns 'breach' checks into a steady alarm (needs N in a row, then holds a bit)."""

    def __init__(self):
        self.hits, self.until = 0, 0.0

    def update(self, breach, S, now=None):
        now = now or time.time()
        self.hits = self.hits + 1 if breach else 0
        if self.hits >= S["frames_needed"]:
            self.until = now + S["hold_seconds"]
        return self.current(S, now)

    def current(self, S, now=None):
        now = now or time.time()
        return self.hits >= S["frames_needed"] or now < self.until


# ----------------------------------------------------------------------
#   OUTPUT: Siemens S7-300 PLC (via snap7)
# ----------------------------------------------------------------------
def send_plc(on, S):
    """Write the alarm bit (and a toggling heartbeat bit) into a Siemens S7-300 data block.
    The PLC byte used here must be written ONLY by this program (read-modify-write of 1 byte)."""
    try:
        import snap7
        from snap7.util import set_bool, get_bool
    except ImportError:
        return False, "install snap7:  pip install python-snap7"

    ip = str(S["plc_ip"]).strip()
    # quick network check first: an unreachable PLC must not hang for long
    try:
        socket.create_connection((ip, 102), timeout=2).close()
    except Exception as e:
        return False, f"PLC {ip}:102 not reachable ({e})"

    try:
        client = snap7.client.Client()
    except AttributeError:
        client = snap7.Client()
    try:
        client.connect(ip, int(S["plc_rack"]), int(S["plc_slot"]))
        if not client.get_connected():
            return False, "PLC connect failed (check rack/slot, PUT/GET, protection level)"
        db, byte = int(S["plc_db"]), int(S["plc_byte"])
        data = client.db_read(db, byte, 1)
        set_bool(data, 0, int(S["plc_bit"]), bool(on))
        hb = int(S.get("plc_hb_bit", -1))
        if hb >= 0:                                    # flip heartbeat on every write
            set_bool(data, 0, hb, not get_bool(data, 0, hb))
        client.db_write(db, byte, data)
        return True, "ok"
    except Exception as e:
        return False, str(e)
    finally:
        try:
            client.disconnect()
        except Exception:
            pass
        try:
            client.destroy()
        except Exception:
            pass


def send_relay(on, S):
    """Switch the real siren output (PLC / HTTP relay / Modbus relay). Returns (ok, message)."""
    try:
        if S["relay_type"] == "plc":
            return send_plc(on, S)
        if S["relay_type"] == "http":
            url = S["relay_on_url"] if on else S["relay_off_url"]
            with urllib.request.urlopen(url, timeout=3) as r:
                return (200 <= r.status < 300), f"HTTP {r.status}"
        from pymodbus.client import ModbusTcpClient
        c = ModbusTcpClient(S["relay_ip"], port=int(S["relay_port"]), timeout=2)
        try:
            if not c.connect():
                return False, "cannot connect to relay (check IP / network cable)"
            for kw in ({"device_id": 1}, {"slave": 1}):          # new + old pymodbus
                try:
                    r = c.write_coil(int(S["relay_coil"]), bool(on), **kw)
                    return (not r.isError()), "ok"
                except TypeError:
                    continue
            return False, "pymodbus version problem"
        finally:
            c.close()
    except ImportError:
        return False, "install pymodbus:  pip install pymodbus"
    except Exception as e:
        return False, str(e)


class Relay:
    """Keeps the real output in step with the alarm.
    Sends on every change and refreshes every 5 s (for the PLC the refresh also toggles the
    heartbeat bit). The network send runs in a background thread, so a slow or unplugged PLC
    can never slow down the camera detection loop."""

    def __init__(self):
        self.state, self.last_ok, self.next_try = False, 0.0, 0.0
        self.msg, self.busy = "not sent yet", False
        self._lock = threading.Lock()

    def _worker(self, want, S):
        ok, msg = send_relay(want, S)
        now = time.time()
        with self._lock:
            if ok:
                self.state, self.last_ok, self.next_try, self.msg = want, now, 0.0, "ok"
            else:
                self.next_try, self.msg = now + 2, "ERROR: " + msg
            self.busy = False

    def sync(self, want, S):
        if not S["relay_enabled"]:
            self.state = want
            self.msg = ("disabled (dry run - nothing is sent). Tick 'Send alarm to PLC / relay' "
                        "and press SAVE & APPLY")
            return
        now = time.time()
        with self._lock:
            if self.busy or now < self.next_try:
                return
            if not (want != self.state or now - self.last_ok > 5):
                return
            self.busy = True
        threading.Thread(target=self._worker, args=(want, dict(S)), daemon=True).start()

    def off(self, S):
        """Final OFF when stopping. Waits for a send in progress, then always sends OFF."""
        end = time.time() + 4
        while self.busy and time.time() < end:
            time.sleep(0.05)
        if S["relay_enabled"]:
            send_relay(False, S)


class ThreadedCamera:
    """Reads the camera in a background thread, always keeps the newest frame, auto-reconnects."""

    def __init__(self, src):
        src = str(src).strip()
        self.src = int(src) if src.isdigit() else src
        self.lock = threading.Lock()
        self.frame, self.seq, self.ts, self.ok, self.stopped = None, 0, time.time(), False, False
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        cap = None
        while not self.stopped:
            if cap is None:
                cap = cv2.VideoCapture(self.src)
                if not cap.isOpened():
                    cap.release()
                    cap, self.ok = None, False
                    time.sleep(3)
                    continue
            ok, f = cap.read()
            if not ok:
                cap.release()
                cap, self.ok = None, False
                time.sleep(2)
                continue
            with self.lock:
                self.frame, self.seq, self.ts, self.ok = f, self.seq + 1, time.time(), True
        if cap is not None:
            cap.release()

    def get(self, last_seq, timeout=1.0):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if self.seq != last_seq and self.frame is not None:
                    return self.frame.copy(), self.seq
            time.sleep(0.01)
        return None, last_seq

    def stop(self):
        self.stopped = True


def log_event(frame, dist, raw=None):
    ts = datetime.now()
    snap = os.path.join(SNAP_DIR, ts.strftime("alarm_%Y%m%d_%H%M%S.jpg"))
    cv2.imwrite(snap, frame)
    if raw is not None:                       # un-marked picture, usable for retraining
        os.makedirs(RAW_DIR, exist_ok=True)
        cv2.imwrite(os.path.join(RAW_DIR, os.path.basename(snap)), raw)
    new = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        wr = csv.writer(f)
        if new:
            wr.writerow(["time", "video_time", "distance_m", "snapshot"])
        wr.writerow([ts.strftime("%Y-%m-%d %H:%M:%S"), "",
                     round(dist, 1) if dist is not None else "not visible", snap])


def write_status(d):
    d["time"] = time.time()
    try:
        tmp = STATUS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(d, f)
        os.replace(tmp, STATUS_FILE)
    except Exception:
        pass


def write_latest(img):
    try:
        tmp = P("service_latest_tmp.jpg")
        cv2.imwrite(tmp, img, [cv2.IMWRITE_JPEG_QUALITY, 70])
        os.replace(tmp, LATEST_JPG)
    except Exception:
        pass


# ======================================================================
#   24x7 SERVICE
# ======================================================================
def run_service():
    def say(*a):
        print(time.strftime("%Y-%m-%d %H:%M:%S"), *a, flush=True)

    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    code_mtime = os.path.getmtime(os.path.abspath(__file__))
    S = load_settings()
    mtime = os.path.getmtime(SETTINGS_FILE) if os.path.exists(SETTINGS_FILE) else 0
    say(f"service started (pid {os.getpid()})  rule={rule_text(S['rule'], S['limit'])}  "
        f"output={S['relay_type'] if S['relay_enabled'] else 'DRY RUN (not sending)'}")

    model, model_err, model_path = None, "", None
    cam, cam_src = ThreadedCamera(S["camera"]), S["camera"]
    hist, logic, relay = new_hist(), AlarmLogic(), Relay()
    seq, was_on, frames, fps, last_write, fps_t = 0, False, 0, 0.0, 0.0, time.time()
    last = {"n": 0, "dist": None, "wpx": None}
    last_img = None
    force_until, last_key = 0.0, None

    try:
        while True:
            if os.path.exists(STOP_FILE):
                say("stop requested")
                break

            # ---- pick up settings saved from the web page (no restart needed)
            try:
                m = os.path.getmtime(SETTINGS_FILE)
            except OSError:
                m = 0
            if m != mtime:
                mtime, S = m, load_settings()
                say("settings reloaded:", rule_text(S["rule"], S["limit"]),
                    "| output", S["relay_type"] if S["relay_enabled"] else "DRY RUN")
                if S["camera"] != cam_src:
                    cam.stop()
                    cam, cam_src, seq = ThreadedCamera(S["camera"]), S["camera"], 0
                    say("camera changed")

            # ---- (re)load the model when needed
            if model is None or model_path != S["model_path"]:
                try:
                    model, model_err, model_path = load_model(S["model_path"]), "", S["model_path"]
                    say("model loaded:", model_path)
                except Exception as e:
                    model, model_err = None, f"cannot load model: {e}"
                    say(model_err)
                    write_status({"running": True, "pid": os.getpid(), "code_mtime": code_mtime,
                                  "model_err": model_err, "alarm_on": False,
                                  "relay_msg": relay.msg, "relay_enabled": bool(S["relay_enabled"])})
                    time.sleep(5)
                    continue

            frame, seq = cam.get(seq, 1.0)
            now = time.time()
            lost = S["camera_loss_alarm_sec"] > 0 and (now - cam.ts) > S["camera_loss_alarm_sec"]

            if frame is not None:
                raw = shrink(frame)
                out, n, dist, wpx, breach = analyse(raw, model, S, hist)
                alarm_on = logic.update(breach, S, now)
                frames += 1
                last, last_img = {"n": n, "dist": dist, "wpx": wpx}, out
                if alarm_on and not was_on:
                    log_event(out, dist, raw)
                    say("ALARM ON", f"(distance {dist:.1f} m)" if dist else "(no crane seen)")
                if was_on and not alarm_on:
                    say("alarm off")
                was_on = alarm_on
            else:
                alarm_on = logic.current(S, now)

            if os.path.exists(TEST_FILE):                  # "Send TEST alarm" button on the web page
                try:
                    os.remove(TEST_FILE)
                except OSError:
                    pass
                force_until = now + 15
                say("TEST ALARM requested from the web page (15 s) - using the SAVED settings")
            forced = now < force_until
            want = alarm_on or lost or forced
            relay.sync(want, S)                            # sends in a background thread
            key = (bool(want), bool(relay.state), relay.msg)
            if key != last_key:                            # log every output change / error
                last_key = key
                say(f"output {S['relay_type']}: want={'ON' if want else 'off'} "
                    f"sent_state={'ON' if relay.state else 'off'} -> {relay.msg}")

            if now - last_write >= 1.0:                    # heartbeat + live picture
                fps, frames, fps_t = frames / max(now - fps_t, 1e-6), 0, now
                write_status({
                    "running": True, "pid": os.getpid(), "code_mtime": code_mtime,
                    "alarm_on": bool(want), "camera_lost": bool(lost), "forced": bool(forced),
                    "plc": f"{S['plc_ip']}  DB{S['plc_db']}.DBX{S['plc_byte']}.{S['plc_bit']}",
                    "camera_ok": bool(cam.ok and now - cam.ts < 3),
                    "relay_state": bool(relay.state), "relay_msg": relay.msg,
                    "relay_enabled": bool(S["relay_enabled"]), "relay_type": S["relay_type"],
                    "n": last["n"], "dist": last["dist"], "wpx": last["wpx"],
                    "fps": round(fps, 1), "model_err": model_err,
                    "rule": S["rule"], "limit": S["limit"]})
                if last_img is not None:
                    write_latest(last_img)
                last_write = now
    except KeyboardInterrupt:
        say("stopped with Ctrl+C")
    finally:
        try:
            relay.off(S)                                   # never leave the siren stuck ON
        except Exception:
            pass
        cam.stop()
        write_status({"running": False, "pid": os.getpid(), "alarm_on": False})
        if os.path.exists(STOP_FILE):
            os.remove(STOP_FILE)
        say("service stopped")


if "--test-relay" in sys.argv:
    S0 = load_settings()
    print(f"Output type: {S0['relay_type']}")
    print("ON for 3 seconds...", send_relay(True, S0))
    time.sleep(3)
    print("OFF.", send_relay(False, S0))
    sys.exit(0)

if "--service" in sys.argv:
    run_service()
    sys.exit(0)


# ======================================================================
#   WEB PAGE  (streamlit run app_final.py)
# ======================================================================
import streamlit as st  # noqa: E402

st.set_page_config(page_title="Crane Distance Alarm", page_icon="🚨", layout="wide")


@st.cache_resource
def ui_model(path):
    return load_model(path)


@st.cache_data
def make_siren(variant=0):
    """variant adds a few silent samples so every siren is a 'different' audio element.
    (Streamlit refuses two identical audio elements in one run = StreamlitDuplicateElementId.)"""
    sr = 22050
    t = np.linspace(0, 0.5, int(sr * 0.5), False)
    a, b = np.sin(2 * np.pi * 900 * t), np.sin(2 * np.pi * 600 * t)
    pcm = (np.concatenate([a, b, a, b, np.zeros(variant)]) * 0.6 * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def hide_password(url):
    import re
    return re.sub(r"(://[^:/@]+):[^@]*@", r"\1:***@", str(url))


def read_status():
    try:
        with open(STATUS_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return None


def service_running():
    s = read_status()
    return bool(s and s.get("running") and time.time() - s.get("time", 0) < 8)


def start_service():
    if service_running():
        return
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    logf = open(SERVICE_LOG, "a")
    kw = {}
    if os.name == "nt":
        kw["creationflags"] = 0x00000008 | 0x00000200       # DETACHED_PROCESS | NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    subprocess.Popen([sys.executable, os.path.abspath(__file__), "--service"], cwd=BASE,
                     stdout=logf, stderr=logf, stdin=subprocess.DEVNULL, **kw)


def stop_service():
    with open(STOP_FILE, "w") as f:
        f.write("stop")


def jump(delta):
    total = st.session_state.get("vid_total", 1)
    st.session_state["pos"] = max(0, min(total - 1, st.session_state.get("pos", 0) + delta))


def set_limit_from_frame():
    d = st.session_state.get("last_dist")
    if d:
        st.session_state["limit"] = round(float(d), 1)


def set_calib_from_frame():
    w = st.session_state.get("last_wpx")
    if w:
        st.session_state["ref_w"] = int(w)


# ---------------------------------------------------------------- sidebar (settings)
S = load_settings()
cur = json.loads(json.dumps(S))
st.title("🚨 Crane Distance Alarm")

st.sidebar.header("Model")
cur["model_path"] = st.sidebar.text_input("Model file", S["model_path"])
model = None
if os.path.exists(resolve(cur["model_path"])):
    model = ui_model(cur["model_path"])
    all_names = list((getattr(model, "names", {}) or {}).values())
    cur["classes"] = st.sidebar.multiselect(
        "Detect only these classes", all_names,
        default=[n for n in S["classes"] if n in all_names] or all_names,
        help="Keep only the 'crane' class selected.")
else:
    st.sidebar.error(f"Model file not found: {cur['model_path']}")

st.sidebar.header("Detection")
cur["conf"] = st.sidebar.slider("Confidence", 0.10, 0.95, float(S["conf"]), 0.05,
                                help="Higher = fewer false detections. 0.55 to 0.70 is good.")
cur["min_w"] = st.sidebar.slider("Ignore boxes narrower than (px)", 0, 400, int(S["min_w"]))
cur["min_ratio"] = st.sidebar.slider("Min width / height of box", 1.0, 3.0,
                                     float(S["min_ratio"]), 0.1)
cur["min_red"] = st.sidebar.slider(
    "Min red/orange colour inside box (%, 0 = off)", 0, 80, int(S["min_red"]),
    help="The crane is orange. Boxes on grey pipes/beams have little red. Each box shows its "
         "'red %' on the picture: note the value on a REAL crane, set this a bit below it.")
cur["confirm_n"] = st.sidebar.slider("Crane must be seen in N of last 8 checks", 1, 8,
                                     int(S["confirm_n"]))
st.sidebar.caption("Detection zone: only the bright area is checked.")
cur["zone_x"] = list(st.sidebar.slider("Zone left - right (%)", 0, 100, tuple(S["zone_x"])))
cur["zone_y"] = list(st.sidebar.slider("Zone top - bottom (%)", 0, 100, tuple(S["zone_y"])))
cur["imgsz"] = st.sidebar.select_slider("Detection size (bigger = more accurate, slower)",
                                        [320, 416, 512, 640, 800],
                                        int(S["imgsz"]) if int(S["imgsz"]) in
                                        [320, 416, 512, 640, 800] else 640)
cur["skip"] = st.sidebar.slider("Video test: skip frames", 1, 10, int(S["skip"]),
                                help="Only for the Video test (live monitor always uses the newest frame).")

st.sidebar.header("Alarm rule")
cur["rule"] = st.sidebar.radio(
    "Alarm rings when", RULES,
    index=RULES.index(S["rule"]) if S["rule"] in RULES else 0,
    format_func=lambda x: {"FARTHER": "Crane FARTHER than limit",
                           "CLOSER": "Crane CLOSER than limit"}[x])
cur["limit"] = st.sidebar.number_input("Distance limit (meters)", 1.0, 200.0,
                                       float(S["limit"]), 0.5, key="limit")
cur["alarm_if_none"] = st.sidebar.checkbox("Also ring alarm when no crane is visible",
                                           value=bool(S["alarm_if_none"]))
cur["frames_needed"] = st.sidebar.slider("Detections to confirm alarm", 1, 10,
                                         int(S["frames_needed"]))
cur["hold_seconds"] = st.sidebar.slider("Keep alarm on after it clears (sec)", 0, 30,
                                        int(S["hold_seconds"]))
cur["camera_loss_alarm_sec"] = st.sidebar.number_input(
    "Siren ON if camera is dead for (sec, 0 = off)", 0, 600, int(S["camera_loss_alarm_sec"]))

st.sidebar.header("Calibration")
st.sidebar.caption("Crane at a KNOWN distance -> read 'Box width' -> enter both here. "
                   "Use the SAME camera view you will use live.")
cur["ref_dist"] = st.sidebar.number_input("Known distance (meters)", 1.0, 200.0,
                                          float(S["ref_dist"]), 0.5, key="ref_dist")
cur["ref_w"] = st.sidebar.number_input("Box width at that distance (px)", 10, 5000,
                                       int(S["ref_w"]), 1, key="ref_w")

st.sidebar.header("Real siren output (PLC / relay)")
cur["relay_enabled"] = st.sidebar.checkbox(
    "Send alarm to PLC / relay", value=bool(S["relay_enabled"]),
    help="MUST be ticked (and saved) for the 24x7 service to send the alarm to the PLC. "
         "Unticked = dry run (nothing is sent). The Test button works even when unticked.")
if not cur["relay_enabled"]:
    st.sidebar.warning("Unticked: the real alarm will NOT go to the PLC. "
                       "(The Test button below still works, that is why it can look fine.)")
cur["relay_type"] = st.sidebar.radio(
    "Output type", RELAY_TYPES,
    index=RELAY_TYPES.index(S["relay_type"]) if S["relay_type"] in RELAY_TYPES else 0,
    format_func=lambda x: {"modbus": "Modbus TCP relay (Ethernet)",
                           "http": "Wi-Fi relay (web address)",
                           "plc": "Siemens S7-300 PLC"}[x])
if cur["relay_type"] == "modbus":
    cur["relay_ip"] = st.sidebar.text_input("Relay IP address", S["relay_ip"])
    cur["relay_port"] = st.sidebar.number_input("Port", 1, 65535, int(S["relay_port"]))
    cur["relay_coil"] = st.sidebar.number_input("Relay number (coil)", 0, 64, int(S["relay_coil"]),
                                                help="Often 0 = first relay. See the datasheet.")
elif cur["relay_type"] == "plc":
    st.sidebar.caption("PLC data block bits: alarm bit = DBx.DBXbyte.bit. "
                       "Keep this whole byte only for this program.")
    cur["plc_ip"] = st.sidebar.text_input("PLC IP address", S["plc_ip"])
    cur["plc_rack"] = st.sidebar.number_input("Rack", 0, 7, int(S["plc_rack"]))
    cur["plc_slot"] = st.sidebar.number_input("Slot (S7-300 = 2, try 1 if it fails)", 0, 31,
                                              int(S["plc_slot"]))
    cur["plc_db"] = st.sidebar.number_input("DB number", 1, 65535, int(S["plc_db"]))
    cur["plc_byte"] = st.sidebar.number_input("Byte", 0, 65535, int(S["plc_byte"]))
    cur["plc_bit"] = st.sidebar.number_input("Alarm bit (0-7)", 0, 7, int(S["plc_bit"]))
    cur["plc_hb_bit"] = st.sidebar.number_input("Heartbeat bit (-1 = off)", -1, 7,
                                                int(S["plc_hb_bit"]))
else:
    cur["relay_on_url"] = st.sidebar.text_input("ON web address", S["relay_on_url"])
    cur["relay_off_url"] = st.sidebar.text_input("OFF web address", S["relay_off_url"])

if st.sidebar.button("🔔 Test output (ON for 15 sec)"):
    ok_t, msg_t = send_relay(True, cur)
    if ok_t:
        time.sleep(15)
        ok_t, msg_t = send_relay(False, cur)
    if ok_t:
        st.sidebar.success("Output test OK")
    else:
        st.sidebar.error(f"Output error: {msg_t}")

st.sidebar.divider()
if st.sidebar.button("💾 SAVE & APPLY", type="primary", use_container_width=True,
                     help="The 24x7 service uses the SAVED settings."):
    save_settings(cur)
    S = json.loads(json.dumps(cur))
    st.sidebar.success("Saved. A running service picks this up within a few seconds.")
if json.dumps(cur, sort_keys=True) != json.dumps(S, sort_keys=True):
    st.sidebar.warning("Unsaved changes. The 24x7 service is NOT using them until you press SAVE.")


# ---------------------------------------------------------------- views
view = st.radio("Choose input", ["🖼️ Image test", "🎞️ Video test", "📷 Live camera / RTSP",
                                 "📡 Monitor (24x7)", "📜 Alarm log"], horizontal=True)
_TEST_MAX_FRAMES = int(os.environ.get("CRANE_TEST_MAX_FRAMES", "0"))   # test hook only; 0 = run until stopped


def ui_analyse(frame, hist=None):
    out, n, dist, wpx, breach = analyse(frame, model, cur, hist)
    st.session_state["last_dist"], st.session_state["last_wpx"] = dist, wpx
    return out, n, dist, wpx, breach


def need_model():
    if model is None:
        st.error("Model file not found. Put it next to this file or fix the name in the sidebar.")
        return True
    return False


# ---------------- Monitor
@st.fragment(run_every=2)
def monitor_panel():
    s = read_status()
    alive = bool(s and s.get("running") and time.time() - s.get("time", 0) < 8)
    if not alive:
        st.error("🔴 The 24x7 service is NOT running. Press **▶ Start 24x7 service** above.")
        return
    try:
        code_is_new = (os.path.getmtime(os.path.abspath(__file__))
                       > float(s.get("code_mtime", 0)) + 1)
    except Exception:
        code_is_new = False
    if code_is_new:
        st.warning("⚠ The running service uses an OLD version of this file. "
                   "Press **⏹ Stop service**, wait 5 seconds, then **▶ Start 24x7 service**.")
    if not s.get("relay_enabled"):
        st.warning("⚠ DRY RUN: the SAVED settings have 'Send alarm to PLC / relay' OFF, so nothing "
                   "goes to the PLC. Tick it in the sidebar and press **SAVE & APPLY**.")
    if s.get("model_err"):
        st.error(s["model_err"])
    if s.get("alarm_on"):
        st.error("🚨 ALARM ON" + ("  (camera lost)" if s.get("camera_lost") else ""))
    else:
        st.success("✅ OK - no alarm")
    c = st.columns(5)
    c[0].metric("Distance (m)", f"{s['dist']:.1f}" if s.get("dist") else "-")
    c[1].metric("Box width (px)", s.get("wpx") or "-")
    c[2].metric("Cranes", s.get("n", 0))
    c[3].metric("Camera", "OK" if s.get("camera_ok") else "NO SIGNAL")
    c[4].metric("Speed (fps)", s.get("fps", 0))
    out_name = {"plc": "PLC", "modbus": "Relay", "http": "Relay"}.get(s.get("relay_type"), "Output")
    relay_txt = ("🔔 SIREN ON" if s.get("relay_state") else "off")
    st.caption(f"{out_name}: **{relay_txt}** - {s.get('relay_msg', '')}   |   "
               f"Rule: {rule_text(s.get('rule', 'FARTHER'), s.get('limit', ''))}")
    if s.get("relay_type") == "plc" and s.get("plc"):
        st.caption(f"The service sends to PLC {s['plc']}  (these are the SAVED settings)")
    if s.get("forced"):
        st.info("🧪 Test alarm is being sent for 15 seconds ...")
    try:
        with open(LATEST_JPG, "rb") as f:
            st.image(f.read(), use_container_width=True)
    except Exception:
        st.info("Waiting for the first picture...")


if view == "📡 Monitor (24x7)":
    b1, b2, b3 = st.columns([1, 1, 3])
    if b1.button("▶ Start 24x7 service", type="primary", use_container_width=True):
        if json.dumps(cur, sort_keys=True) != json.dumps(S, sort_keys=True):
            save_settings(cur)                             # the service only uses SAVED settings
            S = json.loads(json.dumps(cur))
            st.info("Your sidebar settings were saved automatically before starting the service.")
        start_service()
    if b2.button("⏹ Stop service", use_container_width=True):
        stop_service()
    b3.caption("The service runs in the background: you can close this page and it keeps "
               "watching the camera. Settings: change in the sidebar, then SAVE & APPLY.")
    st.caption(f"Camera used by the service: {hide_password(S['camera'])}   "
               f"(change it in the 📷 Live camera view, then press the save-link button)")
    if st.button("🧪 Send TEST alarm through the service (15 sec) - uses the SAVED settings"):
        if service_running():
            with open(TEST_FILE, "w") as f:
                f.write("test")
            st.info("Test alarm requested. In a few seconds the PLC line below must show "
                    "SIREN ON for 15 seconds. If it does, the real alarm path works.")
        else:
            st.error("Start the 24x7 service first.")
    monitor_panel()

# ---------------- Video test
elif view == "🎞️ Video test":
    st.caption("Test only: plays a video with the CURRENT sidebar settings. Nothing is sent to the "
               "PLC / relay unless you tick 'Also send alarm to PLC / relay' on the right.")
    col_video, col_status = st.columns([3, 1])
    with col_status:
        alarm_box, m_cranes, m_dist, m_width = st.empty(), st.empty(), st.empty(), st.empty()
        sound_box, plc_box = st.empty(), st.empty()
    sound_on = col_status.checkbox("Siren sound in browser", value=True)
    send_plc_test = col_status.checkbox(
        "Also send alarm to PLC / relay", value=False,
        help="Only for testing with a video. Uses the output settings in the sidebar. "
             "OFF = nothing is sent to the PLC.")

    def show_metrics(n, dist, wpx, breach):
        m_cranes.metric("Cranes in view", n)
        m_dist.metric("Distance (m)", f"{dist:.1f}" if dist else "-")
        m_width.metric("Box width (px)", wpx if wpx else "-")
        if breach:
            alarm_box.error("🚨 ALARM")
        else:
            alarm_box.success("✅ OK")

    with col_video:
        up = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
        if up and not need_model():
            import tempfile
            key = f"{up.name}-{up.size}"
            if st.session_state.get("vid_key") != key:
                tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
                tmp.write(up.getvalue())
                tmp.close()
                c0 = cv2.VideoCapture(tmp.name)
                st.session_state.update(
                    vid_key=key, vid_path=tmp.name,
                    vid_total=max(1, int(c0.get(cv2.CAP_PROP_FRAME_COUNT))),
                    vid_fps=c0.get(cv2.CAP_PROP_FPS) or 25.0, pos=0)
                c0.release()
            path, total, fps = (st.session_state.vid_path, st.session_state.vid_total,
                                st.session_state.vid_fps)

            st.slider("⏪ Drag to move the video forward / backward", 0, total - 1,
                      key="pos", format="frame %d")
            b1, b2, b3, b4 = st.columns(4)
            b1.button("⏪ -5 sec", on_click=jump, args=(-int(5 * fps),), use_container_width=True)
            b2.button("◀ -1 frame", on_click=jump, args=(-1,), use_container_width=True)
            b3.button("▶ +1 frame", on_click=jump, args=(1,), use_container_width=True)
            b4.button("+5 sec ⏩", on_click=jump, args=(int(5 * fps),), use_container_width=True)
            st.caption(f"Position: {fmt_time(st.session_state.pos / fps)} of {fmt_time(total / fps)}")
            c1, c2 = st.columns(2)
            c1.button("📍 Alarm limit = crane distance in THIS frame",
                      on_click=set_limit_from_frame, use_container_width=True)
            c2.button("📏 Use THIS frame's box width for calibration",
                      on_click=set_calib_from_frame, use_container_width=True)

            play = st.checkbox("▶ Play from this position (untick to pause)", key="play")
            time_box, frame_box = st.empty(), st.empty()

            if not play:
                cap = cv2.VideoCapture(path)
                cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.pos)
                ok, frame = cap.read()
                cap.release()
                if ok:
                    out, n, dist, wpx, breach = ui_analyse(shrink(frame))
                    frame_box.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
                    show_metrics(n, dist, wpx, breach)
                    hb1, hb2 = st.columns(2)
                    if hb1.button("🚫 NOT a crane - save for retraining", key="hn_vid",
                                  use_container_width=True):
                        st.success(f"Saved in: {save_training_frame(frame, 'negative')}")
                    if hb2.button("✅ Crane was MISSED - save to label later", key="ms_vid",
                                  use_container_width=True):
                        st.success(f"Saved in: {save_training_frame(frame, 'missed')}")
            else:
                cap = cv2.VideoCapture(path)
                cap.set(cv2.CAP_PROP_POS_FRAMES, st.session_state.pos)
                hist, logic, was_on, idx = new_hist(), AlarmLogic(), False, st.session_state.pos
                siren_n = 0
                vrelay, S_v = Relay(), dict(cur, relay_enabled=True)
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            st.info("Video finished.")
                            break
                        for _ in range(int(cur["skip"]) - 1):
                            cap.grab()
                        idx += int(cur["skip"])
                        out, n, dist, wpx, breach = ui_analyse(shrink(frame), hist)
                        alarm_on = logic.update(breach, cur)
                        if alarm_on and not was_on and sound_on:
                            siren_n += 1
                            sound_box.audio(make_siren(siren_n), format="audio/wav",
                                            loop=True, autoplay=True)
                        if was_on and not alarm_on:
                            sound_box.empty()
                        was_on = alarm_on
                        if send_plc_test:                      # optional: video alarm -> PLC
                            vrelay.sync(alarm_on, S_v)
                            if vrelay.msg.startswith("ERROR"):
                                plc_box.error(f"PLC error: {vrelay.msg}")
                            else:
                                plc_box.info("🔔 PLC: SIREN ON" if vrelay.state else "🔔 PLC: off")
                        show_metrics(n, dist, wpx, alarm_on)
                        time_box.caption(f"Playing... video time {fmt_time(idx / fps)}")
                        frame_box.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
                finally:
                    cap.release()
                    if send_plc_test:
                        vrelay.off(S_v)                        # never leave the PLC bit stuck ON

# ---------------- Image test
elif view == "🖼️ Image test":
    up = st.file_uploader("Upload a crane image", type=["jpg", "jpeg", "png", "webp", "bmp", "jfif"])
    if up and not need_model():
        img = cv2.imdecode(np.frombuffer(up.getvalue(), np.uint8), cv2.IMREAD_COLOR)
        out, n, dist, wpx, breach = ui_analyse(shrink(img))
        st.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
        c = st.columns(4)
        c[0].metric("Cranes found", n)
        c[1].metric("Distance (m)", f"{dist:.1f}" if dist else "-")
        c[2].metric("Box width (px)", wpx if wpx else "-")
        c[3].metric("Alarm", "YES" if breach else "no")
        hb1, hb2 = st.columns(2)
        if hb1.button("🚫 NOT a crane - save for retraining", key="hn_img", use_container_width=True):
            st.success(f"Saved in: {save_training_frame(img, 'negative')}")
        if hb2.button("✅ Crane was MISSED - save to label later", key="ms_img", use_container_width=True):
            st.success(f"Saved in: {save_training_frame(img, 'missed')}")

# ---------------- Live camera / RTSP  (link box + Start tick, like the original)
elif view == "📷 Live camera / RTSP":
    col_video, col_status = st.columns([3, 1])
    with col_status:
        alarm_box, m_cranes, m_dist, m_width = st.empty(), st.empty(), st.empty(), st.empty()
        sound_box, relay_box = st.empty(), st.empty()
    sound_on = col_status.checkbox("Siren sound in browser", value=True)

    def show_metrics(n, dist, wpx, breach):
        m_cranes.metric("Cranes in view", n)
        m_dist.metric("Distance (m)", f"{dist:.1f}" if dist else "-")
        m_width.metric("Box width (px)", wpx if wpx else "-")
        if breach:
            alarm_box.error("🚨 ALARM")
        else:
            alarm_box.success("✅ OK")

    with col_video:
        cam_link = st.text_input(
            "Camera: 0 for webcam, or RTSP link", S["camera"], key="live_cam",
            help="rtsp://USER:PASSWORD@192.168.1.64:554/Streaming/Channels/102   "
                 "(an @ inside the password must be written %40)")
        if st.button("💾 Use this link for the 24x7 service"):
            s2 = load_settings()
            s2["camera"] = cam_link.strip()
            save_settings(s2)
            S["camera"] = s2["camera"]
            st.success("Link saved. The 24x7 service will use it.")
        play = st.checkbox("▶ Start  (untick to stop)", key="live_play")
        time_box, frame_box = st.empty(), st.empty()

        if play and not need_model():
            svc = service_running()
            if svc:
                st.warning("The 24x7 service is already running and controls the relay/PLC. "
                           "This live view is for watching only (it sends nothing).")
            drive_relay = bool(cur["relay_enabled"]) and not svc
            S_ui = dict(cur, relay_enabled=drive_relay)
            cam = ThreadedCamera(cam_link)
            hist, logic, relay = new_hist(), AlarmLogic(), Relay()
            seq, was_on, siren_n, shown, done = 0, False, 0, True, 0
            try:
                while True:
                    frame, seq = cam.get(seq, 2.0)
                    if frame is None:
                        if shown:
                            time_box.warning("No camera picture yet. Check the link, password and network.")
                            shown = False
                        continue
                    if not shown:
                        time_box.empty()
                        shown = True
                    out, n, dist, wpx, breach = ui_analyse(shrink(frame), hist)
                    alarm_on = logic.update(breach, cur)

                    if alarm_on and not was_on and sound_on:
                        siren_n += 1
                        sound_box.audio(make_siren(siren_n), format="audio/wav",
                                        loop=True, autoplay=True)
                    if was_on and not alarm_on:
                        sound_box.empty()
                    was_on = alarm_on

                    relay.sync(alarm_on, S_ui)
                    if drive_relay:
                        if relay.msg.startswith("ERROR"):
                            relay_box.error(f"Output error: {relay.msg}")
                        else:
                            relay_box.info("🔔 Output: SIREN ON" if relay.state else "🔔 Output: off")
                    elif alarm_on:
                        relay_box.warning(
                            "⚠ ALARM is shown here but NOT sent to the PLC: " +
                            ("the 24x7 service is running and controls the PLC (see the Monitor page)."
                             if svc else "'Send alarm to PLC / relay' is not ticked in the sidebar."))

                    show_metrics(n, dist, wpx, alarm_on)
                    frame_box.image(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), use_container_width=True)
                    done += 1
                    if _TEST_MAX_FRAMES and done >= _TEST_MAX_FRAMES:
                        break
            finally:
                cam.stop()
                if drive_relay:
                    relay.off(S_ui)               # never leave the siren stuck ON

# ---------------- Alarm log
else:
    if os.path.exists(LOG_FILE):
        df = pd.read_csv(LOG_FILE)
        st.subheader(f"Alarm log ({len(df)} alarms)")
        st.dataframe(df.iloc[::-1], use_container_width=True, hide_index=True)
        if len(df):
            idx = st.selectbox("View snapshot", list(df.index[::-1]),
                               format_func=lambda i: f"{df.loc[i, 'time']}   ({df.loc[i, 'distance_m']} m)")
            snap = str(df.loc[idx, "snapshot"])
            snap = snap if os.path.exists(snap) else os.path.join(BASE, snap)
            if os.path.exists(snap):
                st.image(snap, use_container_width=True)
            raw = os.path.join(RAW_DIR, os.path.basename(snap))
            if os.path.exists(raw):
                if st.button("🚫 This was a FALSE alarm - save for retraining", key="hn_log"):
                    st.success(f"Saved in: {save_training_frame(cv2.imread(raw), 'negative')}")
            else:
                st.caption("(plain picture not available for this older alarm)")
    else:
        st.info("No alarms logged yet.")