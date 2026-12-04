"""Separate inference process for `camtensor serve`: read batches from the
shared-memory data plane and publish the results back.

The service decodes and preprocesses; this process only maps the shared
memory (zero copy), runs the model and sends its detections back over the
same socket. The service converts them to camera coordinates and fans them
out on its metadata WebSocket (/v1/metadata) and MQTT.

    export CAMTENSOR_TOKEN=$(cat token.txt)      # if the service has a token
    camtensor serve -c camtensor.yaml --token-file token.txt
    python examples/python/dataplane_client.py detector
    python examples/python/dataplane_client.py detector --gpu   # GPU memory, torch

With --gpu, batches stay on the GPU: the service shares its CUDA slots with
this process (CUDA VMM IPC, same GPU) and `camtensor.ServiceClient` hands
them to PyTorch zero-copy (DLPack). Without a usable GPU path it falls back
to host memory and prints why.

Protocol (newline-delimited JSON over TCP, see camtensor-client):
  -> {"op": "subscribe", "output": "detector", "slots": 4, "token": "..."}
  <- {"op": "subscribed", "shm_path": "...", "slot_bytes": ..., "tensor": {...}}
  <- {"op": "batch", "slot": 0, "shape": [...], "dtype": "f32", "items": [...]}
  -> {"op": "publish", "meta": <item meta>, "objects": [{"box": [x1, y1, x2, y2], ...}]}
  -> {"op": "release", "slot": 0}
"""

import argparse
import json
import mmap
import os
import socket

import numpy as np

DTYPES = {"u8": np.uint8, "f16": np.float16, "f32": np.float32}


def model(images):
    """Stand-in for your model: one box in the middle of every image, in
    tensor pixels (x1, y1, x2, y2). `images` is [N, C, H, W] or [N, H, W, C]."""
    h, w = images.shape[-2:] if images.shape[1] <= 4 else images.shape[1:3]
    return [[{"box": [w * 0.3, h * 0.3, w * 0.7, h * 0.7], "score": 0.5, "class": "demo"}]
            for _ in range(images.shape[0])]


def run_gpu(args, token):
    """GPU memory: `camtensor.ServiceClient` (needs the camtensor wheel and torch)."""
    import camtensor as ct
    import torch

    client = ct.ServiceClient(args.output, args.data, token=token, gpu=True)
    print(f"subscribed to {args.output}: {client.memory} memory"
          + (f" (fallback: {client.fallback})" if client.fallback else ""))
    n = 0
    for batch in client:
        with batch:  # releases the slot at the end of the block
            images = torch.from_dlpack(batch)  # [N, C, H, W] on cuda:0, no copy
            results = model(images)
            for i, objects in enumerate(results):
                if batch.items[i]["valid"]:
                    batch.publish(i, objects)
            torch.cuda.current_stream().synchronize()  # done reading the slot
        n += 1
        if args.count and n >= args.count:
            break
    print(f"processed {n} batches")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", help="output name configured in the service")
    ap.add_argument("--data", default="127.0.0.1:7071", help="data plane address")
    ap.add_argument("--token-file", help="token file (default: $CAMTENSOR_TOKEN)")
    ap.add_argument("--count", type=int, default=0, help="stop after N batches (0 = forever)")
    ap.add_argument("--gpu", action="store_true", help="receive batches in shared GPU memory (torch)")
    args = ap.parse_args()
    token = open(args.token_file).read().strip() if args.token_file else os.environ.get("CAMTENSOR_TOKEN")
    if args.gpu:
        return run_gpu(args, token)

    host, port = args.data.rsplit(":", 1)
    sock = socket.create_connection((host, int(port)))
    rd = sock.makefile("r", encoding="utf-8")

    def send(msg):
        sock.sendall((json.dumps(msg) + "\n").encode())

    sub = {"op": "subscribe", "output": args.output, "slots": 4}
    if token:
        sub["token"] = token
    send(sub)
    hello = json.loads(rd.readline())
    if hello["op"] != "subscribed":
        raise SystemExit(f"service refused: {hello.get('message')}")
    with open(hello["shm_path"], "rb") as f:
        shm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    print(f"subscribed to {args.output}: {hello['tensor']['width']}x{hello['tensor']['height']}")

    n = 0
    for line in rd:
        msg = json.loads(line)
        if msg["op"] == "error":
            raise SystemExit(msg["message"])
        if msg["op"] != "batch":
            continue
        off = msg["slot"] * hello["slot_bytes"]
        images = np.frombuffer(shm, DTYPES[msg["dtype"]], count=int(np.prod(msg["shape"])), offset=off)
        images = images.reshape(msg["shape"])
        results = model(images)
        for item, objects in zip(msg["items"], results):
            if item["valid"]:
                send({"op": "publish", "meta": item["meta"], "objects": objects})
        del images  # drop the view before handing the slot back
        send({"op": "release", "slot": msg["slot"]})
        n += 1
        if args.count and n >= args.count:
            break
    print(f"processed {n} batches")


if __name__ == "__main__":
    main()
