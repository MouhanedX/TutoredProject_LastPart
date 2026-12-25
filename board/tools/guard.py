"""Watches the kernel log (/dev/kmsg, unbuffered) and, at the first USB host / camera message, kills the DPU programs
(tsr video, tsr camera) and the camera capture at once, then writes the message and the time to the file given.
    python3 guard.py OUTFILE"""
import os, re, subprocess, sys
pat = re.compile(r"xhci|reset high-speed|uvcvideo|couldn|usb 1-", re.I)
fd = os.open("/dev/kmsg", os.O_RDONLY); os.lseek(fd, 0, os.SEEK_END)
while True:
    try: rec = os.read(fd, 8192).decode(errors="replace")
    except BrokenPipeError: continue                  # old records overwritten: just go on
    head, _, msg = rec.partition(";")
    if pat.search(msg):
        subprocess.run(["pkill", "-9", "-f", "build/tsr (video|camera)"]); subprocess.run(["pkill", "-9", "-f", "cam_stream.py"])
        t = int(head.split(",")[2]) / 1e6; now = open("/proc/uptime").read().split()[0]
        open(sys.argv[1], "w").write(f"[{t:.3f}] {msg.strip()}\nGUARD STOPPED THE TEST at {now}\n"); break
