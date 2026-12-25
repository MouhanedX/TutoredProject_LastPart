#!/bin/bash
# Test of the camera engine with the PC's test client (pc/cam_client.py) or the page, run as root on the board:
#   tools/enginetest.sh start [seconds]   engine (run.sh camera: DDR settings applied), guard, stop probe
#   tools/enginetest.sh stop              engine and guard stopped, DDR settings back to boot values, report
# The engine stops the camera and the DPU itself at the first USB warning; tools/guard.py kills it too.
cd /root/tsr_test; O=/dev/shm
if [ "$1" = start ]; then
  pkill -f "tsr camera"; pkill -f "tools/guard.py"; sync
  rm -f $O/guard.txt $O/engine.log $O/fp.txt
  setsid nohup ./run.sh camera smoother_camera.txt 8101 > $O/engine.log 2>&1 < /dev/null &
  for i in $(seq 120); do grep -q "camera engine" $O/engine.log 2>/dev/null && break; sleep 0.5; done
  grep -q "camera engine" $O/engine.log || { echo "the engine did not start:"; cat $O/engine.log; exit 1; }
  setsid nohup chrt -f 50 python3 tools/guard.py $O/guard.txt > /dev/null 2>&1 < /dev/null &
  setsid nohup env PROBE_LIST=1 /root/tsr_test/tools/freeze_probe ${2:-90} > $O/fp.txt 2> $O/fp.list < /dev/null &
  grep -v -i warning $O/engine.log | tail -3
else
  for f in /sys/kernel/debug/usb/uvcvideo/*/stats; do [ -f "$f" ] && { echo "uvcvideo stats ($f):"; cat "$f"; }; done
  pkill -f "tsr camera"; pkill -f "tools/guard.py"; sleep 1
  tools/qos.sh boot | tail -1
  echo "engine log:"; grep -v -i warning $O/engine.log | tail -4
  echo "freeze probe: $(cat $O/fp.txt 2>/dev/null)"
  echo "guard: $(cat $O/guard.txt 2>/dev/null || echo no USB message)"
  dmesg | grep -i -E "xhci|usb 1-|uvc" | tail -3
fi
