#!/bin/bash
# DDR settings that let the board's camera stream while the DPU runs (results/stability/hang_investigation.md). Run as root, after the
# DPU overlay is loaded (run.sh does both). A reboot restores the boot values.
#   tools/qos.sh        apply:  DDR QoS throttling thresholds 0 (RD_LPR, WR), the DPU's PL ports HP0/HP1/HP3 at AXI
#                               QoS 0 (no "video" class), DDR port 0 writes urgent (the USB controller's data)
#   tools/qos.sh boot   back to the boot values
#   tools/qos.sh show   print them
T="$(cd "$(dirname "$0")" && pwd)"
case "$1" in
  boot) python3 "$T/regs.py" FD09000C 10 FD090010 10 FD090510 0 FD380008 7 FD38001C F FD390008 3 FD39001C 3 FD3B0008 3 FD3B001C 3 ;;
  show) python3 "$T/regs.py" ;;
  *)    python3 "$T/regs.py" FD09000C 0 FD090010 0 FD090510 1 FD380008 0 FD38001C 0 FD390008 0 FD39001C 0 FD3B0008 0 FD3B001C 0 ;;
esac
