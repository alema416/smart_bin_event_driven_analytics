#!/usr/bin/env python3

import argparse
import json
import random
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer


def utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def generate_offload_decision():
    # Simulate whether the edge/server is currently available for offloading.
    # 80% chance that offloading is allowed.
    offload_allowed = random.random() < 0.80

    return {
        "timestamp": utc_now_iso(),
        "offload_allowed": offload_allowed
    }


class OffloadHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/can-offload":
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not found")
            return

        payload = generate_offload_decision()
        body = json.dumps(payload).encode("utf-8")

        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        return


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = HTTPServer((args.host, args.port), OffloadHandler)

    print(f"Mock offload HTTP server running at http://{args.host}:{args.port}/can-offload")
    server.serve_forever()


if __name__ == "__main__":
    main()
