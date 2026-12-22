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
message is [topic, sequence, payload]; only the payload is kept, as the router's
subscriber hands it to the engine adapter. The script writes <out dir>/done when
it stops.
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
    try:
        while saved < max_batches and time.monotonic() < deadline:
            if not sock.poll(500):
                continue
            frames = sock.recv_multipart()
            with open(os.path.join(out, f"{saved:03d}.msgpack"), "wb") as f:
                f.write(frames[-1])
            saved += 1
    finally:
        open(os.path.join(out, "done"), "w").close()


if __name__ == "__main__":
    main()
