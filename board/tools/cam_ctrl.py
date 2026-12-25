"""Reads or sets the camera's controls (V4L2 ioctls; the board has no v4l2-ctl).
    python3 cam_ctrl.py                     print them
    python3 cam_ctrl.py name=value ...      set some, then print
Names: exposure_auto (1 manual, 3 automatic), exposure_absolute (100 us units: 333 = 33.3 ms), exposure_auto_priority
(1: the camera may lower its frame rate in dim light; 0: it keeps it), gain, brightness, contrast, sharpness,
backlight_compensation, power_line_frequency (1 = 50 Hz), focus_auto."""
import fcntl, os, struct, sys
CID = {"brightness": 0x00980900, "contrast": 0x00980901, "saturation": 0x00980902, "gain": 0x00980913,
       "power_line_frequency": 0x00980918, "sharpness": 0x0098091B, "backlight_compensation": 0x0098091C,
       "exposure_auto": 0x009A0901, "exposure_absolute": 0x009A0902, "exposure_auto_priority": 0x009A0903,
       "focus_auto": 0x009A090C}
G_CTRL, S_CTRL = 0xC008561B, 0xC008561C
fd = os.open("/dev/video0", os.O_RDWR)
for a in sys.argv[1:]:
    k, v = a.split("=")
    fcntl.ioctl(fd, S_CTRL, struct.pack("<Ii", CID[k], int(v)))
out = []
for k, c in CID.items():
    try: out.append(f"{k}={struct.unpack('<Ii', fcntl.ioctl(fd, G_CTRL, struct.pack('<Ii', c, 0)))[1]}")
    except OSError: pass
print(" ".join(out)); os.close(fd)
