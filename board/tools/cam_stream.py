"""Keeps the C920e streaming (MJPEG) for a given time and prints frames/s every 5 s; pictures are dropped unread.
    python3 cam_stream.py WIDTH HEIGHT FPS SECONDS"""
import sys, time, cv2
w, h, fps, sec = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
c = cv2.VideoCapture("/dev/video0", cv2.CAP_V4L2)
c.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
c.set(cv2.CAP_PROP_FRAME_WIDTH, w); c.set(cv2.CAP_PROP_FRAME_HEIGHT, h); c.set(cv2.CAP_PROP_FPS, fps)
c.set(cv2.CAP_PROP_CONVERT_RGB, 0)
t0 = time.time(); last, n, tot = t0, 0, 0
while time.time() - t0 < sec:
    ok, _ = c.read()
    if not ok: print("camera read failed", flush=True); break
    n += 1; tot += 1
    if time.time() - last >= 5: print(f"camera {n / (time.time() - last):.1f} frames/s", flush=True); last, n = time.time(), 0
c.release(); print(f"camera total {tot} frames in {time.time() - t0:.1f} s", flush=True)
