#!/bin/bash
# One test: camtest.sh dpu|cam N [ADDR VALUE ...]
#   dpu: N DPU runs on the 720p30 file, no camera;  cam: the same while the camera streams 720p MJPEG.
#   ADDR VALUE pairs (hex) are written with regs.py after the DDR QoS thresholds are set to 0.
# The guard (guard.py, real-time priority) stops the DPU program and the capture at the first USB warning.
# At the end DDRC_URGENT and the PL port registers go back to their boot values. Logs in /dev/shm.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
T=/root/tsr_test/tools; O=/dev/shm; MODE=$1; N=$2; shift 2
up() { cut -d' ' -f1 /proc/uptime; }
sync
# never load the FPGA under a running DPU program: on 23 Dec that left the old program with a dead DPU context
# (a zocl kernel warning when it was stopped). Waits 3 s for one that is just stopping.
for k in 1 2 3 4 0; do pgrep -x tsr > /dev/null || break
  [ $k = 0 ] && { echo "another DPU program is running, stop it first: $(pgrep -ax tsr | head -1 | cut -c1-90)"; exit 1; }; sleep 0.75; done
overlay/dpu_irq.sh off
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
overlay/dpu_irq.sh on || exit 1
python3 $T/regs.py FD09000C 0 FD090010 0 "$@" || exit 1
rm -f $O/guard.txt; chrt -f 50 python3 $T/guard.py $O/guard.txt & G=$!; sleep 0.5
C=""; if [ "$MODE" = cam ]; then python3 $T/cam_stream.py 1280 720 30 $((N * 24 + 6)) > $O/cam.txt 2>&1 & C=$!; sleep 3; fi
PROBE_LIST=1 /root/tsr_test/tools/freeze_probe $((N * 24 + 1)) > $O/fp.txt 2> $O/fp.list & P=$!
for r in $(seq 1 $N); do
  [ -s $O/guard.txt ] && break
  echo "DPU run $r start $(up)"; rm -f $O/p.json
  ./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 $O/p.json $O/p.jsonl > /dev/null 2>&1
  echo "DPU run $r end $(up): $(python3 -c "import json;d=json.load(open('$O/p.json'));m=d['ms']['detector_dpu'];print('FPS',round(d['fps'],1),'det mean',round(m['mean'],1),'max',round(m['max'],1))" 2>&1 | tail -1)"
done
[ -s $O/guard.txt ] && kill $P 2>/dev/null; wait $P 2>/dev/null; [ -n "$C" ] && { pkill -f cam_stream.py; wait $C 2>/dev/null; }
python3 $T/regs.py FD090510 0 FD360004 7 FD360008 0 FD360018 7 FD36001C 0 FD370004 7 FD370008 0 FD370018 7 FD37001C 0 \
  FD380004 7 FD380008 7 FD380018 7 FD38001C F FD390004 7 FD390008 3 FD390018 7 FD39001C 3 \
  FD3A0004 7 FD3A0008 3 FD3A0018 7 FD3A001C 3 FD3B0004 7 FD3B0008 3 FD3B0018 7 FD3B001C 3 | tail -1
[ -n "$C" ] && cat $O/cam.txt
echo "freeze probe: $(cat $O/fp.txt)"
if [ -s $O/guard.txt ]; then echo "guard: $(cat $O/guard.txt)"; else echo "guard: no USB message"; kill $G 2>/dev/null; fi
dmesg | grep -i -E "xhci|usb 1-|uvc" | tail -5
