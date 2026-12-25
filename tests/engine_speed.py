"""Speed of the board's live engine ("tsr stream", port 8001: ./run.sh stream smoother_camera.txt on the board) without a camera: pictures of a video, compressed to JPEG
beforehand, are sent as fast as the board takes them. Close the page first: the engine serves one client at a time.
Needs `pip install websockets`.

    python tests/engine_speed.py VIDEO.mp4 [seconds] [pictures in flight]        default: 20 s, 3 in flight"""
import asyncio
import json
import struct
import sys
import time

import cv2
import websockets

URL, QUALITY, KEPT = "ws://192.168.3.1:8001/", 80, 90


def packet(obj, jpeg=b""):
    j = json.dumps(obj).encode()
    return struct.pack("<II", len(j), len(jpeg)) + j + jpeg


async def main():
    secs, limit = float((sys.argv + [0, 0])[2] or 20), int((sys.argv + [0, 0, 0])[3] or 3)
    cap, frames = cv2.VideoCapture(sys.argv[1]), []
    while len(frames) < KEPT:
        ok, im = cap.read()
        if not ok:
            break
        frames.append(cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, QUALITY])[1].tobytes())
        h, w = im.shape[:2]
    if not frames:
        raise SystemExit(f"cannot read {sys.argv[1]}")
    print(f"{len(frames)} pictures of {w} x {h}, {sum(map(len, frames)) / len(frames) / 1024:.0f} kB each on average")
    async with websockets.connect(URL, max_size=None) as ws:
        await ws.send(packet({"start": 1, "w": w, "h": h}))
        sent, flying, delay, last = {}, 0, [], {}

        async def receive():
            nonlocal flying, last
            async for m in ws:
                j = json.loads(m[8:8 + struct.unpack("<I", m[:4])[0]])
                if "ack" in j:
                    flying -= 1
                elif "id" in j:
                    last = j["m"]
                    delay.append(time.perf_counter() - sent.pop(j["id"], time.perf_counter()))
                elif "end" in j:
                    print("the engine ended:", j)
                    return

        rx = asyncio.create_task(receive())
        t0, n = time.perf_counter(), 0
        while time.perf_counter() - t0 < secs and not rx.done():
            if flying < limit:
                n, flying = n + 1, flying + 1
                sent[n] = time.perf_counter()
                await ws.send(packet({"id": n, "t": sent[n] - t0}, frames[n % len(frames)]))
            await asyncio.sleep(.0005)
        el = time.perf_counter() - t0
        delay.sort()
        print(f"{limit} in flight: sent {n / el:.1f}/s, results {len(delay) / el:.1f}/s, "
              f"sending to result {delay[len(delay) // 2] * 1e3:.0f} ms (median); last measurements: {last}")
        rx.cancel()


if __name__ == "__main__":
    asyncio.run(main())
