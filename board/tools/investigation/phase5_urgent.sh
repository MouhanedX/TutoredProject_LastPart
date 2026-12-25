#!/bin/bash
# Phase 5: DDR port 0 (LPD: USB) writes marked urgent (DDRC_URGENT bit 0), thresholds 0.
#   ./phase5_urgent.sh dpu    the DPU on the 720p30 file alone (no camera): is the DPU/CPU still healthy?
#   ./phase5_urgent.sh cam N  camera 720p MJPEG streaming + N DPU runs back to back, guard stops at the first USB warning
# DDRC_URGENT is set back to 0 at the end. Logs in /dev/shm.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
T=/root/tsr_test/tools; O=/dev/shm; MODE=$1; N=${2:-1}
up() { cut -d' ' -f1 /proc/uptime; }
sync
overlay/dpu_irq.sh off
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
overlay/dpu_irq.sh on || exit 1
python3 $T/regs.py FD09000C 0 FD090010 0 FD090510 1 | tail -1
dmesg -C; rm -f $O/guard.txt
( dmesg -w | grep --line-buffered -m1 -i -E "xhci|reset high-speed|uvcvideo|couldn" > $O/guard.txt
  pkill -9 -f "build/tsr video"; pkill -9 -f cam_stream.py; echo "GUARD STOPPED THE TEST at $(up)" >> $O/guard.txt ) & G=$!
if [ "$MODE" = cam ]; then python3 $T/cam_stream.py 1280 720 30 $((N * 23 + 6)) > $O/cam.txt 2>&1 & C=$!; sleep 3; fi
PROBE_LIST=1 /root/tsr_test/tools/freeze_probe $((N * 23 + 1)) > $O/fp.txt 2> $O/fp.list & P=$!
for r in $(seq 1 $N); do
  [ -s $O/guard.txt ] && break
  echo "DPU run $r start $(up)"
  ./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 $O/p.json $O/p.jsonl > /dev/null 2>&1
  echo "DPU run $r end $(up): $(python3 -c "import json;d=json.load(open('$O/p.json'));m=d['ms']['detector_dpu'];print('FPS',round(d['fps'],1),'det mean',round(m['mean'],1),'max',round(m['max'],1))" 2>&1 | tail -1)"
done
wait $P; [ -n "$C" ] && wait $C
python3 $T/regs.py FD090510 0 | tail -1
[ -n "$C" ] && cat $O/cam.txt
echo "freeze probe: $(cat $O/fp.txt)"
echo "guard: $(cat $O/guard.txt 2>/dev/null)"; kill $G 2>/dev/null; pkill -f "dmesg -w"
dmesg | grep -i -E "xhci|usb 1-|uvc" | tail -5
