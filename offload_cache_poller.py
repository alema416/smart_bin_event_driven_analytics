#!/usr/bin/env python3

import argparse
import json
import os
import signal
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


running = True


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def handle_stop_signal(signum, frame):
    global running
    running = False
    print("\nStopping offload cache poller...")


def atomic_write_json(path: Path, data: dict):
    tmp_path = path.with_suffix(path.suffix + ".tmp")

    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    os.replace(tmp_path, path)


def fetch_offload_decision(url: str, timeout: float) -> dict:
    checked_at = utc_now_iso()

    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            status_code = response.status
            raw_body = response.read().decode("utf-8")
            body = json.loads(raw_body)

        return {
            "cache_timestamp": checked_at,
            "source_url": url,
            "http_ok": status_code == 200,
            "http_status_code": status_code,
            "offload_allowed": bool(body.get("offload_allowed", False)),
            "server_timestamp": body.get("timestamp"),
        }

    except Exception as e:
        return {
            "cache_timestamp": checked_at,
            "source_url": url,
            "http_ok": False,
            "http_status_code": None,
            "offload_allowed": False,
            "error": str(e),
        }


def main():
    parser = argparse.ArgumentParser(
        description="Poll local HTTP endpoint every N seconds and cache whether offloading is allowed."
    )

    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8000/can-offload",
        help="HTTP endpoint that returns offload_allowed as JSON",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=10.0,
        help="Polling interval in seconds",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="HTTP request timeout in seconds",
    )
    parser.add_argument(
        "--cache-file",
        default="offload_cache.json",
        help="Local JSON file where the latest offload decision is cached",
    )

    args = parser.parse_args()

    signal.signal(signal.SIGINT, handle_stop_signal)
    signal.signal(signal.SIGTERM, handle_stop_signal)

    cache_path = Path(args.cache_file)

    print(f"Polling offload decision from: {args.url}")
    print(f"Writing latest cached decision to: {cache_path.resolve()}")
    print(f"Polling interval: {args.interval} seconds\n")

    while running:
        decision = fetch_offload_decision(args.url, args.timeout)
        atomic_write_json(cache_path, decision)

        print(
            f"[{decision['cache_timestamp']}] "
            f"offload_allowed={decision['offload_allowed']}"
        )

        sleep_until = time.time() + args.interval
        while running and time.time() < sleep_until:
            time.sleep(0.2)


if __name__ == "__main__":
    main()
