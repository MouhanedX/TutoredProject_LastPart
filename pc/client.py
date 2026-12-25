"""Connection to the board server (board/src/main.cpp). The PC preprocesses; the board only runs the models."""
import json
import queue
import socket
import struct
import threading
import time
import zlib
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tsr import preprocess as pp  # noqa: E402

HDR = struct.Struct("<IIQIII")
MAGIC, INFO, DETECT, CLASSIFY, DETECT_JPEG, METER_START, METER_STOP = 0x31525354, 1, 2, 3, 4, 5, 6


class Result:
    """boxes: Nx4 original-image pixels, scores, classes (index), confs, known (False = "Unknown sign")."""

    def __init__(self, frame_id, frame, t=0.0):
        self.id, self.frame, self.t, self.t0 = frame_id, frame, t, time.perf_counter()  # t: time in the video (s)
        self.boxes = np.zeros((0, 4), np.float32)
        self.scores, self.classes, self.confs, self.known = [], [], [], []
        self.ms = {}
        self.damaged = False  # True: transfer error, the frame was skipped


class Board:
    """submit(frame) -> results in order through get(). At most `inflight` frames are on the way at any time."""

    def __init__(self, host, port=9000, link="raw", inflight=3, jpeg_quality=92):
        self.sock = socket.create_connection((host, port), timeout=10)
        self.sock.settimeout(None)
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.link, self.q = link, jpeg_quality
        self.sem, self.lock = threading.Semaphore(inflight), threading.Lock()
        self.pending, self.geom, self.replies, self.done = {}, {}, {}, {}
        self.next_id, self.next_out, self.out = 0, 0, queue.Queue()
        self.alive = True
        threading.Thread(target=self._rx, daemon=True).start()
        self.info = self._ask(INFO)

    # ---- low level
    def _send(self, kind, ident, count, payload):
        with self.lock:
            self.sock.sendall(HDR.pack(MAGIC, kind, ident, count, len(payload), zlib.crc32(payload)))
            self.sock.sendall(payload)

    def _read(self, n):
        b = bytearray(n)
        v, o = memoryview(b), 0
        while o < n:
            k = self.sock.recv_into(v[o:])
            if not k:
                raise ConnectionError("board closed the connection")
            o += k
        return bytes(b)

    def _ask(self, kind):
        ev = self.replies[kind] = [threading.Event(), None]
        self._send(kind, 0, 0, b"")
        if not ev[0].wait(15):
            raise TimeoutError("no answer from the board")
        if ev[1] is None:
            raise ConnectionError("board closed the connection")
        return ev[1]

    def _rx(self):
        try:
            while True:
                magic, kind, ident, count, n, crc = HDR.unpack(self._read(HDR.size))
                if magic != MAGIC:
                    raise ConnectionError("damaged data from the board")
                data = self._read(n)
                if zlib.crc32(data) != crc:
                    raise ConnectionError("damaged data from the board")
                if kind == DETECT:
                    self._on_boxes(ident, count, data)
                elif kind == CLASSIFY:
                    self._on_classes(ident, count, data)
                else:
                    ev = self.replies[kind]
                    ev[1] = json.loads(data) if n else {}
                    ev[0].set()
        except (OSError, ConnectionError):
            self.alive = False
            for ev in self.replies.values():
                ev[0].set()
            self.out.put(None)
            self.sem.release()

    # ---- pipeline
    def submit(self, frame, t=0.0):
        self.sem.acquire()
        if not self.alive:
            raise ConnectionError("board closed the connection")
        r = Result(self.next_id, frame, t)
        self.next_id += 1
        t = time.perf_counter()
        if self.link == "raw":
            tensor, geom = pp.det_tensor(frame, self.info["det_fix_point"])
            payload, kind = tensor.tobytes(), DETECT
        else:
            rgb, geom = pp.letterbox(frame)
            payload = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, self.q])[1].tobytes()
            kind = DETECT_JPEG
        self.geom[r.id], self.pending[r.id] = geom, r
        r.ms["pc_preprocess"] = (time.perf_counter() - t) * 1e3
        r.ms["sent_kB"] = len(payload) / 1024
        self._send(kind, r.id, 1, payload)
        return r.id

    def _on_boxes(self, ident, count, data):
        r = self.pending[ident]
        v = np.frombuffer(data, np.float32)
        if v[0] < 0:  # the board received a damaged frame: no result for it
            r.damaged = True
            self.geom.pop(ident)
            return self._finish(r)
        r.ms.update(board_receive=float(v[0]), board_wait=float(v[1]), board_detector=float(v[2]), board_post=float(v[3]),
                    boxes_at=(time.perf_counter() - r.t0) * 1e3)
        b = v[4:].reshape(count, 5)
        boxes = pp.unletterbox(b[:, :4], self.geom.pop(ident), r.frame.shape)
        crops = [(i, pp.cls_crop(r.frame, x)) for i, x in enumerate(boxes)]
        keep = [i for i, c in crops if c is not None]
        r.boxes, r.scores = boxes[keep], b[keep, 4].tolist()
        if not keep:
            return self._finish(r)
        # small message; sent from the receive thread while submit() may be sending the next frame
        self._send(CLASSIFY, ident, len(keep), np.stack([pp.cls_tensor(c) for _, c in crops if c is not None]).tobytes())

    def _on_classes(self, ident, count, data):
        r = self.pending[ident]
        if struct.unpack_from("<f", data)[0] < 0:
            r.damaged, r.boxes, r.scores = True, r.boxes[:0], []
            return self._finish(r)
        r.ms["board_classifier"] = struct.unpack_from("<f", data)[0]
        for k in range(count):
            c, p, known = struct.unpack_from("<ifi", data, 4 + 12 * k)
            r.classes.append(c)
            r.confs.append(p)
            r.known.append(bool(known))
        self._finish(r)

    def _finish(self, r):
        r.ms["total"] = (time.perf_counter() - r.t0) * 1e3
        self.pending.pop(r.id)
        self.done[r.id] = r
        while self.next_out in self.done:  # give results back in frame order
            self.out.put(self.done.pop(self.next_out))
            self.next_out += 1
        self.sem.release()

    def get(self, timeout=30):
        r = self.out.get(timeout=timeout)
        if r is None:
            raise ConnectionError("board closed the connection")
        return r

    def infer(self, frame):
        self.submit(frame)
        return self.get()

    def meter_start(self):
        self._ask(METER_START)

    def meter_stop(self):
        return self._ask(METER_STOP)

    def close(self):
        self.alive = False
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self.sock.close()
