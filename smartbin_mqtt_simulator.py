#!/usr/bin/env python3

import argparse
import json
import random
import signal
import ssl
import time
import uuid
from datetime import datetime, timezone, timedelta
from pathlib import Path

import paho.mqtt.client as mqtt


LABELS = [
    "plastic",
    "paper",
    "metal",
    "organic",
    "unknown",
]

LOCAL_MODELS = [
    ("yolov8n", "1.0.0"),
]

SERVER_MODELS = [
    ("yolov8m", "1.0.0"),
]


running = True


def utc_now():
    return datetime.now(timezone.utc)


def iso_utc(dt):
    return dt.isoformat(timespec="microseconds").replace("+00:00", "Z")


def parse_iso_utc(value: str):
    if value.endswith("Z"):
        value = value.replace("Z", "+00:00")
    return datetime.fromisoformat(value)


def handle_stop_signal(signum, frame):
    global running
    running = False
    print("\nStopping simulator...")


def random_confidence(low=0.30, high=0.99):
    return round(random.uniform(low, high), 3)


def load_offload_allowed(cache_file: str, max_cache_age_seconds: float) -> tuple[bool, dict]:
    path = Path(cache_file)

    if not path.exists():
        return False, {
            "cache_valid": False,
            "reason": "cache_file_missing",
        }

    try:
        with open(path, "r", encoding="utf-8") as f:
            cache = json.load(f)

        cache_timestamp = cache.get("cache_timestamp")

        if not cache_timestamp:
            return False, {
                "cache_valid": False,
                "reason": "missing_cache_timestamp",
            }

        cache_time = parse_iso_utc(cache_timestamp)
        cache_age_seconds = (utc_now() - cache_time).total_seconds()
        cache_valid = cache_age_seconds <= max_cache_age_seconds

        if not cache_valid:
            return False, {
                "cache_valid": False,
                "reason": "cache_too_old",
                "cache_age_seconds": round(cache_age_seconds, 3),
                "cache_timestamp": cache_timestamp,
            }

        http_ok = bool(cache.get("http_ok", False))
        offload_allowed = bool(cache.get("offload_allowed", False))

        return http_ok and offload_allowed, {
            "cache_valid": True,
            "cache_age_seconds": round(cache_age_seconds, 3),
            "cache_timestamp": cache_timestamp,
        }

    except Exception as e:
        return False, {
            "cache_valid": False,
            "reason": "cache_read_error",
            "error": str(e),
        }


def generate_mock_event(device_id: str, offload_allowed: bool, offload_cache_info: dict) -> dict:
    event_time = utc_now()

    local_latency_ms = random.randint(80, 600)
    local_decision_time = event_time + timedelta(milliseconds=local_latency_ms)
    image_id = f"motion_{event_time.strftime('%Y%m%d_%H%M%S')}_{random.randint(100, 999)}"
    confidence_threshold = 0.70

    local_model_name, local_model_version = random.choice(LOCAL_MODELS)
    server_model_name, server_model_version = random.choice(SERVER_MODELS)

    local_label = random.choice(LABELS[:-1])
    local_confidence = random_confidence()

    # Decision logic:
    #
    # 1. If local confidence is high enough:
    #    use local decision.
    #
    # 2. If local confidence is low and offloading is allowed:
    #    use edge/server inference.
    #
    # 3. If local confidence is low and offloading is not allowed:
    #    fallback locally.
    if local_confidence >= confidence_threshold:
        local_decision = True
        cloud_inference = False
        label = local_label
        decision_confidence = local_confidence
        final_decision_time = local_decision_time

    else:
        local_decision = False

        if offload_allowed:
            cloud_inference = True
            cloud_latency_ms = random.randint(800, 5000)
            final_decision_time = local_decision_time + timedelta(milliseconds=cloud_latency_ms)

            label = random.choice(LABELS[:-1])
            decision_confidence = random_confidence(0.65, 0.99)

        else:
            cloud_inference = False
            fallback_latency_ms = random.randint(50, 200)
            final_decision_time = local_decision_time + timedelta(milliseconds=fallback_latency_ms)

            label = "unknown" if local_confidence < 0.50 else local_label
            decision_confidence = local_confidence

    payload = {
        "event_id": str(uuid.uuid4()),
        "device_id": device_id,

        "event_timestamp": iso_utc(event_time),
        "local_decision_timestamp": iso_utc(local_decision_time),
        "final_decision_timestamp": iso_utc(final_decision_time),

        "local_model_name": local_model_name,
        "local_model_version": local_model_version,

        "server_model_name": server_model_name,
        "server_model_version": server_model_version,

        "label": label,
        "decision_confidence": decision_confidence,
        "local_confidence": local_confidence,
        "confidence_threshold": confidence_threshold,

        "offload_allowed": offload_allowed,
        "local_decision": local_decision,
        "cloud_inference": cloud_inference,

        "offload_cache_valid": offload_cache_info.get("cache_valid", False),
        "offload_cache_age_seconds": offload_cache_info.get("cache_age_seconds"),
        "offload_cache_timestamp": offload_cache_info.get("cache_timestamp"),
        #"image_path": "motion_captures/filename.jpg",
        #image_id = f"motion_{event_time.strftime('%Y%m%d_%H%M%S')}_{random.randint(100, 999)}",
        "image_id": image_id,
        "image_path": f"motion_captures/{image_id}.jpg",
        #"image_id": f"img_{event_time.strftime('%Y%m%d_%H%M%S')}_{random.randint(1000, 9999)}",
        #"bin_fill_level_percent": random.randint(0, 100),
        #"battery_percent": random.randint(20, 100),
        "bin_fill_level_percent": None,
        "battery_percent": None,
    }

    return payload


def make_client(args):
    client = mqtt.Client(
        mqtt.CallbackAPIVersion.VERSION2,
        client_id=args.device_id,
        clean_session=True,
    )

    if args.username:
        client.username_pw_set(args.username, args.password)

    if args.tls:
        client.tls_set(cert_reqs=ssl.CERT_REQUIRED)

    status_topic = args.status_topic #status_topic = f"{args.topic_prefix}/{args.device_id}/status"

    client.will_set(
        status_topic,
        payload=json.dumps(
            {
                "device_id": args.device_id,
                "status": "offline",
                "timestamp": iso_utc(utc_now()),
            }
        ),
        qos=1,
        retain=True,
    )

    def on_connect(client, userdata, flags, reason_code, properties):
        print(f"Connected to MQTT broker: {args.broker}:{args.port}")
        print(f"Connection result: {reason_code}")

        client.publish(
            status_topic,
            payload=json.dumps(
                {
                    "device_id": args.device_id,
                    "status": "online",
                    "timestamp": iso_utc(utc_now()),
                }
            ),
            qos=1,
            retain=True,
        )

    def on_disconnect(client, userdata, disconnect_flags, reason_code, properties):
        print(f"Disconnected from MQTT broker. Reason: {reason_code}")

    client.on_connect = on_connect
    client.on_disconnect = on_disconnect

    return client


def main():
    parser = argparse.ArgumentParser(
        description="Simulate smart-bin AI detection events and publish them over MQTT."
    )

    parser.add_argument("--broker", required=True, help="MQTT broker hostname or IP address")
    parser.add_argument("--port", type=int, default=1883, help="MQTT broker port")
    parser.add_argument("--username", default=None, help="MQTT username")
    parser.add_argument("--password", default=None, help="MQTT password")
    parser.add_argument("--device-id", default="smartbin-rpi-01", help="Smart-bin device ID")
    #parser.add_argument("--topic-prefix", default="smartbin", help="MQTT topic prefix")
    parser.add_argument("--detection-topic", default="smartbin/detection", help="MQTT detection topic")
    parser.add_argument("--status-topic", default="smartbin/status", help="MQTT status topic")
    parser.add_argument("--tls", action="store_true", help="Enable TLS, usually for port 8883")
    parser.add_argument("--min-delay", type=float, default=1.0, help="Minimum seconds between events")
    parser.add_argument("--max-delay", type=float, default=10.0, help="Maximum seconds between events")
    parser.add_argument("--qos", type=int, choices=[0, 1, 2], default=1, help="MQTT QoS level")
    parser.add_argument("--retain", action="store_true", help="Publish retained detection messages")
    parser.add_argument("--once", action="store_true", help="Publish one event and exit")

    parser.add_argument(
        "--offload-cache-file",
        default="offload_cache.json",
        help="JSON file written by offload_cache_poller.py",
    )
    parser.add_argument(
        "--max-offload-cache-age",
        type=float,
        default=30.0,
        help="Maximum accepted age of cached offload data in seconds",
    )

    args = parser.parse_args()

    if args.min_delay <= 0:
        raise ValueError("--min-delay must be greater than 0")

    if args.max_delay < args.min_delay:
        raise ValueError("--max-delay must be greater than or equal to --min-delay")

    signal.signal(signal.SIGINT, handle_stop_signal)
    signal.signal(signal.SIGTERM, handle_stop_signal)

    #detection_topic = f"{args.topic_prefix}/{args.device_id}/events/detection"
    detection_topic = args.detection_topic
    client = make_client(args)
    client.connect(args.broker, args.port, keepalive=60)
    client.loop_start()

    print(f"Publishing detection events to topic: {detection_topic}")
    print(f"Reading offload cache from: {Path(args.offload_cache_file).resolve()}\n")

    try:
        while running:
            offload_allowed, offload_cache_info = load_offload_allowed(
                args.offload_cache_file,
                args.max_offload_cache_age,
            )

            payload = generate_mock_event(
                args.device_id,
                offload_allowed,
                offload_cache_info,
            )

            result = client.publish(
                detection_topic,
                payload=json.dumps(payload),
                qos=args.qos,
                retain=args.retain,
            )

            result.wait_for_publish()

            if result.rc == mqtt.MQTT_ERR_SUCCESS:
                print(json.dumps(payload, indent=2))
                print(f"Published to: {detection_topic}\n")
            else:
                print(f"Publish failed. MQTT result code: {result.rc}")

            if args.once:
                break

            delay = random.uniform(args.min_delay, args.max_delay)
            print(f"Next mock event in {delay:.2f} seconds...\n")
            time.sleep(delay)

    finally:
        status_topic = args.status_topic #status_topic = f"{args.topic_prefix}/{args.device_id}/status"

        client.publish(
            status_topic,
            payload=json.dumps(
                {
                    "device_id": args.device_id,
                    "status": "offline",
                    "timestamp": iso_utc(utc_now()),
                }
            ),
            qos=1,
            retain=True,
        )

        client.loop_stop()
        client.disconnect()


if __name__ == "__main__":
    main()
