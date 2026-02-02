from gpiozero import Button
import time

beam = Button(17, pull_up=True)

def on_beam_broken():
    print("BEAM BROKEN!", time.time())

def on_beam_restored():
    print("beam restored")

# ==== THIS MATCHES YOUR REAL HARDWARE ====
beam.when_pressed  = on_beam_broken
beam.when_released = on_beam_restored
# ========================================

print("Test ready - interrupt the beam")
while True:
    time.sleep(1)
