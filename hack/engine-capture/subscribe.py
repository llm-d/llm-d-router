# Copyright 2026 The llm-d Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Saves the payloads of an engine's ZMQ KV event stream as NNN.msgpack files.

Usage: subscribe.py <endpoint> <out dir> <max batches> <timeout seconds>

capture.sh runs it inside the engine container, where pyzmq is installed. Each
message must be [topic, sequence, payload], as the router's subscriber requires.
The payloads are kept as that subscriber hands them to the engine adapter, and
the topic, which must be the same in every message, goes to <out dir>/topic.
"""

import os
import sys
import time

import zmq


def main() -> None:
    endpoint, out, max_batches, timeout = sys.argv[1], sys.argv[2], int(sys.argv[3]), float(sys.argv[4])
    os.makedirs(out, exist_ok=True)
    sock = zmq.Context().socket(zmq.SUB)
    sock.connect(endpoint)
    sock.setsockopt(zmq.SUBSCRIBE, b"")
    deadline = time.monotonic() + timeout
    saved = 0
    seen_topic = None
    while saved < max_batches and time.monotonic() < deadline:
        if not sock.poll(500):
            continue
        frames = sock.recv_multipart()
        if len(frames) != 3 or len(frames[1]) < 8:
            sizes = [len(frame) for frame in frames]
            raise SystemExit(f"expected [topic, sequence of at least 8 bytes, payload], got frames of {sizes} bytes")
        wire_topic = frames[0].decode("utf-8")
        if seen_topic is None:
            seen_topic = wire_topic
            with open(os.path.join(out, "topic"), "w", encoding="utf-8") as f:
                f.write(wire_topic)
        elif wire_topic != seen_topic:
            raise SystemExit(f"topic changed mid-capture: {seen_topic!r} != {wire_topic!r}")
        with open(os.path.join(out, f"{saved:03d}.msgpack"), "wb") as f:
            f.write(frames[2])
        saved += 1


if __name__ == "__main__":
    main()
