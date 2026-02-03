# Smart Bin Event Driven Analytics

![alt text](schematic_cad.png)

## Description

The image acquisition mechanism is built around a logical ring buffer implemented in the MJPEG reader thread. The program continuously connects to the TCP stream produced by rpicam-vid and receives raw byte chunks. Within this stream, the code searches for JPEG frame boundaries (0xFFD8 to 0xFFD9). Each time a complete frame is detected, it replaces the content of the shared variable latest_frame under a mutex lock. No history of previous frames is kept. The buffer effectively has a size of one and always holds the most recent image. When a hardware trigger occurs, the capture routine repeatedly reads this latest_frame at short intervals to save a burst of images while the stream continues running. This design prevents memory growth, guarantees that only up-to-date frames are stored, and minimizes latency between the physical event and the recorded images.

## TODO

- move to rpi_5 when new ribbon arrives
- document the building from source process
- find the optimal capture settings for the inside of the bin
- find optimal spacial placement of modules
- decide on the dataset
- train models and test accuracy
- measure power consumption over different event frequencies
- pcb prototype board realistic?
- glue (gum)

## Instructions

copy recycle.service to /etc/systemd/system/recycle.service

```
sudo systemctl daemon-reload
sudo systemctl enable smartbin.service
sudo systemctl start smartbin.service
```

and check/kill via:

```
journalctl -u smartbin.service -f
sudo systemctl stop recycle.service
```

```
python3 -m venv venv
source venv/bin/activate
```