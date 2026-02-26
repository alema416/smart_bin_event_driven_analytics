import os
import socket
import subprocess
import threading
import time
from pathlib import Path

import streamlit as st
from gpiozero import Button, LED

# Optional (recommended) for smooth live refresh
try:
    from streamlit_autorefresh import st_autorefresh
    HAS_AUTOREFRESH = True
except Exception:
    HAS_AUTOREFRESH = False

# ---------------- CONFIG ----------------
HOST = "127.0.0.1"
PORT = 5000

TRIGGER_PIN = 17
LED_PIN = 27

FRAMES_PER_TRIGGER = 10
FRAME_INTERVAL = 0.015

CAM_CMD = [
    "rpicam-vid",
    "--nopreview",
    "--timeout", "0",
    "--codec", "mjpeg",
    "--rotation", "180",
    "--framerate", "60",
    "--width", "1280",
    "--height", "720",
    "--shutter", "3000",
    "--gain", "8",
    "--awbgains", "1.0,1.0",
    "--saturation", "0",
    "--denoise", "cdn_off",
    "--quality", "70",
    "--listen",
    "-o", "tcp://0.0.0.0:5000"
]
# ----------------------------------------


def start_camera_stream():
    return subprocess.Popen(
        CAM_CMD,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )


@st.cache_resource
def init_backend():
    """
    Runs ONCE per Streamlit server process (shared across reruns/sessions).
    Prevents GPIOPinInUse and multiple camera processes.
    """

    session = time.strftime("%Y%m%d_%H%M%S")
    Path(session).mkdir(parents=True, exist_ok=True)

    lock = threading.Lock()
    state = {
        "latest_frame": None,   # bytes (jpeg)
        "counter": 0,
        "busy": False,
        "session": session,
        "cam_proc": None
    }

    print("Starting camera stream...")
    cam_proc = start_camera_stream()
    state["cam_proc"] = cam_proc
    time.sleep(1.5)

    status_led = LED(LED_PIN)

    def reader_loop():
        # Connect to rpicam TCP MJPEG stream
        while True:
            try:
                s = socket.socket()
                s.connect((HOST, PORT))
                s.setblocking(True)
                break
            except Exception:
                time.sleep(1)

        buffer = b""
        while True:
            try:
                chunk = s.recv(65536)
                if not chunk:
                    raise RuntimeError("Socket closed")
            except Exception:
                try:
                    s.close()
                except Exception:
                    pass
                time.sleep(1)
                return reader_loop()  # reconnect

            buffer += chunk

            while True:
                start = buffer.find(b"\xff\xd8")
                end = buffer.find(b"\xff\xd9")
                if start != -1 and end != -1 and end > start:
                    jpg = buffer[start:end + 2]
                    with lock:
                        state["latest_frame"] = jpg
                    buffer = buffer[end + 2:]
                else:
                    break

    threading.Thread(target=reader_loop, daemon=True).start()

    # Wait for first frame (with timeout)
    t0 = time.time()
    while True:
        with lock:
            ok = state["latest_frame"] is not None
        if ok:
            break
        if time.time() - t0 > 10:
            print("WARNING: no frame received within 10s")
            break
        time.sleep(0.05)

    def on_trigger():
        # Hardware + software trigger share the same function
        with lock:
            if state["busy"]:
                return
            state["busy"] = True

        status_led.on()

        try:
            last = None
            for i in range(FRAMES_PER_TRIGGER):
                with lock:
                    frame = state["latest_frame"]
                    counter = state["counter"]
                    session_dir = state["session"]

                if frame is None or frame == last:
                    time.sleep(FRAME_INTERVAL)
                    continue

                last = frame
                timestamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time()*1000)%1000:03d}"
                fname = os.path.join(session_dir, f"{timestamp}_{counter:05d}_{i}.jpg")

                with open(fname, "wb") as f:
                    f.write(frame)

                time.sleep(FRAME_INTERVAL)

            with lock:
                state["counter"] += 1

        finally:
            status_led.off()
            with lock:
                state["busy"] = False

    trigger = Button(TRIGGER_PIN, pull_up=True, bounce_time=0.05)
    trigger.when_pressed = on_trigger

    return {
        "lock": lock,
        "state": state,
        "status_led": status_led,
        "trigger": trigger,
        "on_trigger": on_trigger,
    }


# ---------------- STREAMLIT UI ----------------

backend = init_backend()
lock = backend["lock"]
state = backend["state"]
on_trigger = backend["on_trigger"]

st.set_page_config(layout="wide")
st.title("♻️ Smart Bin Event-Driven Capture")

# Auto refresh live view
if HAS_AUTOREFRESH:
    # ~5 FPS refresh; increase/decrease as you like
    st_autorefresh(interval=200, key="live_refresh")
else:
    st.warning("Install smoother live preview:  pip install streamlit-autorefresh")

col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Live Preview")
    with lock:
        frame = state["latest_frame"]
    if frame:
        st.image(frame, channels="RGB", width="stretch")
        #st.image(frame, channels="RGB")
    else:
        st.info("Waiting for camera frames...")

with col2:
    st.subheader("Controls")

    if st.button("Capture Burst"):
        on_trigger()
        st.success("Burst captured")

    if not HAS_AUTOREFRESH and st.button("Refresh Preview"):
        st.rerun()

    st.markdown("### Session Info")
    with lock:
        session = state["session"]
        triggers = state["counter"]
        busy = state["busy"]

    st.write("Session:", session)
    st.write("Triggers:", triggers)
    st.write("Busy:", busy)

    try:
        st.write("Files:", len(os.listdir(session)))
    except Exception:
        st.write("Files: (session not ready)")

st.markdown("---")
st.subheader("Captured Images (latest 50)")

with lock:
    session = state["session"]

try:
    files = sorted(os.listdir(session))[-50:]
except Exception:
    files = []

cols = st.columns(5)
for i, f in enumerate(files):
    with cols[i % 5]:
        #st.image(os.path.join(session, f), caption=f, use_column_width=True)
        st.image(os.path.join(session, f), caption=f, width="stretch")
