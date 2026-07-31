# Smart Bin Event Driven Analytics

## Description

Smart Bin Event Driven Analytics is an edge-based vision system for automatic identification of waste items at the moment of disposal. The platform combines event-triggered image capture, on-device machine learning, and hierarchical cloud processing to achieve low-latency, privacy-preserving, and high-accuracy classification inside real bin environments.

## Image Acquisition Logic

The acquisition mechanism is built around a logical ring buffer implemented in the MJPEG reader thread. The program continuously connects to the TCP stream produced by **rpicam-vid** and receives raw byte chunks. Within this stream, the code searches for JPEG frame boundaries (0xFFD8 to 0xFFD9). Each time a complete frame is detected, it replaces the shared variable `latest_frame` under a mutex lock.  

No history of previous frames is kept—the buffer effectively has a size of one and always holds the most recent image. When a hardware trigger occurs, the capture routine repeatedly reads this frame at short intervals to save a burst of images while the stream continues running. This design:

- prevents memory growth,  
- guarantees only up-to-date frames are stored,  
- minimizes latency between the physical event and the recorded images.

## System Architecture 

- Event-driven architecture triggered by frame-difference algorithm.
- To eliminate camera wake-up latency, a one-frame circular buffer continuously retains the latest image to ensure millisecond-level response and instant availability. 
- Duplicate frames are skipped so that only temporally distinct images are analyzed. 
- IR illumination is included. 
- Lightweight ML model performs inference directly on the Raspberry Pi. 
- The model will be trained on the “TACO” public dataset, with additional domain-specific augmentations (lighting, blur, viewpoint, etc) to match real bin conditions. 
- Images with low confidence are sent via 5G to a server with a larger model for further processing (“Hierarchical Inference”) enabling collaborative accuracy higher than edge-only performance. 
- Local decision is retained when confidence is high (trustworthy decision) or network is limited 
- Hierarchical Inference balances edge processing speed with cloud-level accuracy  
- Camera parameters (shutter speed, IR illumination) are optimized for the low light conditions inside the bin.  
- The system includes watchdog / heartbeat and auto-reconnect to ensure unattended operation. 
- A built-in web interface provides live preview, manual triggering, and access to captured sessions without physical access to the device. 

## Technology Stack

- Raspberry Pi + rpicam-apps  
- GPIO event handling  
- MJPEG streaming over TCP  
- Edge ML inference  
- Flask web interface  
- 5G connectivity for cloud escalation
