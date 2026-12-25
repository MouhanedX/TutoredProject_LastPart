"""Test client for the board's camera engine, without a browser (Python standard library only).

Connects to "tsr camera" over the USB data cable, starts the camera and prints every 5 s what the board reports.
It only looks at numbers and sizes: the pictures are not decoded, shown or saved.

    python pc/cam_client.py [seconds] [width height fps] [view=W] [nojpeg]   default: 60 s, 1280 720 30, view=960
    view=W: width of the pictures the board sends (0: the camera's own JPEG); nojpeg: results without pictures
    expose=E,G: after the camera's automatic (1.5 s), a manual exposure E (0.1 ms units) and gain G (0..255)
    jumps=S: after the camera's automatic, a big change of exposure and gain every S seconds (test of the light jumps)
"""
import base64, json, os, socket, struct, sys, time

HOST, PORT = "192.168.3.1", 8101


def connect():
    s = socket.create_connection((HOST, PORT), timeout=15)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall((f"GET / HTTP/1.1\r\nHost: {HOST}:{PORT}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
               f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
    h = b""
    while b"\r\n\r\n" not in h:
        c = s.recv(1)
        if not c: raise SystemExit("the engine closed the connection during the handshake")
        h += c
    if b" 101 " not in h.split(b"\r\n")[0]: raise SystemExit("handshake refused: " + h.decode(errors="replace"))
    return s


def send(s, payload, opcode=2):  # one masked frame (a client must mask)
    n, m = len(payload), os.urandom(4)
    if n < 126: hdr = struct.pack("BB", 0x80 | opcode, 0x80 | n)
    elif n < 65536: hdr = struct.pack(">BBH", 0x80 | opcode, 0xFE, n)
    else: hdr = struct.pack(">BBQ", 0x80 | opcode, 0xFF, n)
    s.sendall(hdr + m + bytes(b ^ m[i & 3] for i, b in enumerate(payload)))


def exact(s, n):
    b = bytearray()
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c: raise ConnectionError("connection closed")
        b += c
    return bytes(b)


def message(s):  # one whole message (fragments joined); None when the engine closes
    data = b""
    while True:
        b0, b1 = exact(s, 2)
        n = b1 & 0x7F
        if n == 126: n = struct.unpack(">H", exact(s, 2))[0]
        elif n == 127: n = struct.unpack(">Q", exact(s, 8))[0]
        p = exact(s, n)
        op = b0 & 0x0F
        if op == 8: return None
        if op == 9: send(s, p, 10); continue
        if op == 10: continue
        data += p
        if b0 & 0x80: return data


def packet(obj, binary=b""):
    j = json.dumps(obj).encode()
    return struct.pack("<II", len(j), len(binary)) + j + binary


def main():
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    w, h, fps = (int(x) for x in sys.argv[2:5]) if len(sys.argv) >= 5 else (1280, 720, 30)
    s = connect()
    view = next((int(x[5:]) for x in sys.argv if x.startswith("view=")), 960)
    ex = next((x[7:] for x in sys.argv if x.startswith("expose=")), "")  # expose=E,G: a manual exposure after the automatic
    expose = dict(zip("eg", map(int, ex.split(",")))) if ex else None
    jumps = next((float(x[6:]) for x in sys.argv if x.startswith("jumps=")), 0)  # jumps=S: big light changes every S s
    levels = [{"e": 312, "g": 0}, {"e": 156, "g": 200}, {"e": 78, "g": 40}, {"e": 312, "g": 120}]  # exposure steps and gain
    next_jump, n_jumps = 0, 0
    send(s, packet({"start": 1, "w": w, "h": h, "fps": fps, "view": view, "jpeg": 0 if "nojpeg" in sys.argv else 1}))
    t0 = time.time(); last = t0; n = n_all = 0; size = 0; signs = 0; m = {}; lat = []
    try:
        while time.time() - t0 < secs:
            d = message(s)
            if d is None: print("the engine closed the connection"); break
            jl, bl = struct.unpack("<II", d[:8]); j = json.loads(d[8:8 + jl])
            if "ready" in j: print("ready", j["ready"], flush=True)
            elif "auto" in j:
                print("the camera's automatic found", j["auto"], flush=True)
                if expose: send(s, packet({"expose": expose})); print("sent", {"expose": expose}, flush=True)
            elif "end" in j: print("end", j, flush=True); break
            elif "id" in j:
                n += 1; n_all += 1; size += bl; m = j["m"]; lat.append(m.get("board", 0)); signs += len(j["o"])
            now = time.time()
            if jumps and next_jump and now >= next_jump:
                send(s, packet({"expose": levels[n_jumps % len(levels)]})); n_jumps += 1; next_jump = now + jumps
            if jumps and not next_jump and "auto" in j: next_jump = now + jumps
            if now - last >= 5 and n:
                print(f"{now - t0:5.0f} s  shown {n / (now - last):4.1f}/s  camera {m.get('camera')}/s  analysed {m.get('rate')}/s  "
                      f"skipped {m.get('skipped')}  damaged {m.get('damaged')}  picture {size / n / 1024:.0f} kB  "
                      f"decode {m.get('decode')} pre {m.get('preprocess')} det {m.get('detector')} cls {m.get('classifier')} ms  "
                      f"view {m.get('view')} ms  usb {m.get('usb')} ms  board delay {sum(lat) / len(lat):.0f} ms  signs {signs}", flush=True)
                last, n, size, lat, signs = now, 0, 0, [], 0
        else:
            print(f"done: {n_all} analysed pictures received in {time.time() - t0:.0f} s" + (f", {n_jumps} light jumps" if jumps else "") + f"; last: {m}")
    finally:
        try: send(s, b"", 8)
        except OSError: pass
        s.close()


if __name__ == "__main__":
    main()
