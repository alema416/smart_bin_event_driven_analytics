'''
use with:
rpicam-vid  --nopreview  --timeout 0  --codec mjpeg  --framerate 60  --width 1280 --height 720 --shutter 3000 --gain 8  --awbgains 1.0,1.0  --saturation 0  --denoise cdn_off  --quality 70  --listen  -o tcp://0.0.0.0:5000

If it’s still too dark

Increase gain first:

--gain 10 (keep shutter 3000)

Only if necessary, raise shutter a bit:

--shutter 4000 (but expect more latency)
or try   --framerate 90 --width 640 --height 480 --shutter 2500 --gain 8
'''
import os
import socket
import subprocess

import threading
import time
from gpiozero import Button, LED

def heartbeat():
    while True:
        with open("heartbeat.log","a") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        time.sleep(60)

threading.Thread(target=heartbeat, daemon=True).start()

def start_camera_stream():
    cmd = [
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

    return subprocess.Popen(cmd,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)
print("Starting camera stream...")
cam_proc = start_camera_stream()

time.sleep(1.5)   # give camera time to come up

HOST = "127.0.0.1"
PORT = 5000
TRIGGER_PIN = 17
LED_PIN = 27
status_led = LED(LED_PIN)
SESSION = time.strftime("%Y%m%d_%H%M%S")
os.makedirs(SESSION, exist_ok=True)

latest_frame = None
lock = threading.Lock()

# ===== FRAME READER THREAD =====
def reader():
    global latest_frame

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
        except Exception:
            # reconnect
            try:
                s.close()
            except:
                pass
            time.sleep(1)
            return reader()      # restart thread logic

        buffer += chunk

        # find complete JPEGs
        while True:
            start = buffer.find(b"\xff\xd8")
            end   = buffer.find(b"\xff\xd9")

            if start != -1 and end != -1 and end > start:
                jpg = buffer[start:end+2]

                with lock:
                    latest_frame = jpg     # <-- always newest

                buffer = buffer[end+2:]
            else:
                break


threading.Thread(target=reader, daemon=True).start()
print("Waiting for first frame...")
while latest_frame is None:
    time.sleep(0.01)
print("First frame received")
# ===== GPIO PART =====

counter = 0
busy = False

FRAMES_PER_TRIGGER = 10
FRAME_INTERVAL = 0.015   # ~15 ms → matches ~60 FPS
def on_trigger():
    global counter, busy

    if busy:
        return

    busy = True
    status_led.on()

    print("Trigger received – capturing burst")

    last = None
    try:
        for i in range(FRAMES_PER_TRIGGER):

            with lock:
                frame = latest_frame
            if frame is None:
                time.sleep(FRAME_INTERVAL)
                continue
            # Skip identical frames
            if frame == last:
                time.sleep(FRAME_INTERVAL)
                continue

            last = frame

            timestamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time()*1000)%1000:03d}"

            fname = os.path.join(
                SESSION,
                f"{timestamp}_{counter:05d}_{i}.jpg"
            )
            
            with open(fname, "wb") as f:
                f.write(frame)

            time.sleep(FRAME_INTERVAL)

        print(f"Burst saved: base id {counter}")

        counter += 1
    finally:
        status_led.off()
        busy = False

trigger = Button(TRIGGER_PIN, pull_up=True, bounce_time=0.05)
trigger.when_pressed = on_trigger



print("System ready - hardware triggered capture")

# ===== WEB VIEWER =====
from flask import Flask, Response, send_from_directory, render_template_string

app = Flask(__name__)

@app.route("/stats")
def stats():
    return {
        "triggers": counter,
        "session": SESSION,
        "files": len(os.listdir(SESSION))
    }

HTML = """
<h2>Recycle Bin Viewer</h2>

<button onclick="capture()">📸 Capture Now</button>

<h3>Live Preview</h3>
<img src="/live" width="640">

<h3>Captured Sessions</h3>
<ul id="filelist">
{% for f in files %}
  <li><a href="/img/{{f}}">{{f}}</a></li>
{% endfor %}
</ul>

<script>
function capture() {
    fetch('/test')
      .then(r => r.text())
      .then(_ => setTimeout(refresh, 500));
}

function refresh() {
    fetch('/')
      .then(r => r.text())
      .then(html => {
          document.open();
          document.write(html);
          document.close();
      });
}
</script>
"""


@app.route("/")
def index():
    files = sorted(os.listdir(SESSION))[-200:]
    return render_template_string(HTML, files=files)


@app.route("/img/<path:p>")
def img(p):
    return send_from_directory(SESSION, p)

@app.route("/test")
def test():
    on_trigger()
    return "triggered"

@app.route("/live")
def live():
    def gen():
        while True:
            with lock:
                frame = latest_frame
            if frame:
                yield (b"--frame\r\n"
                       b"Content-Type: image/jpeg\r\n\r\n" +
                       frame + b"\r\n")
            time.sleep(0.03)

    return Response(gen(),
        mimetype="multipart/x-mixed-replace; boundary=frame")


threading.Thread(
    target=lambda: app.run("0.0.0.0", 8080, debug=False),
    daemon=True
).start()


try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("Shutting down...")
    cam_proc.terminate()
    cam_proc.wait()
