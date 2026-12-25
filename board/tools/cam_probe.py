"""Camera alone (no DPU): opens the C920e in MJPEG at a given mode for a few seconds and prints the frame rate and the
size of the compressed frames. The pictures are not kept or looked at.
    python3 cam_probe.py WIDTH HEIGHT FPS SECONDS"""
import sys, time, cv2
w, h, fps, sec = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
c = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
c.set(cv2.CAP_PROP_FRAME_WIDTH, w); c.set(cv2.CAP_PROP_FRAME_HEIGHT, h); c.set(cv2.CAP_PROP_FPS, fps)
c.set(cv2.CAP_PROP_CONVERT_RGB, 0)   # raw MJPEG buffers: only their size is used
n, sizes, t0 = 0, [], None
while True:
    ok, f = c.read()
    if not ok: print("read failed"); break
    if t0 is None: t0 = time.time(); continue
    n += 1; sizes.append(f.size)
    if time.time() - t0 >= sec: break
dt = time.time() - t0; c.release()
sizes.sort()
print(f"{w}x{h}@{fps}: {n/dt:.1f} frames/s, MJPEG frame KB median {sizes[len(sizes)//2]/1e3:.0f} max {sizes[-1]/1e3:.0f}, "
      f"data {sum(sizes)/dt/1e6:.2f} MB/s ({sum(sizes)/dt/8000:.0f} bytes per 125 us)")
