#!/bin/bash
# Which load makes the camera lose frames? 30 s of camera streaming (OpenCV, 720p30 MJPEG, cam_stream.py) with:
#   losstest.sh cam   nothing else          losstest.sh dpu    the DPU flat out on the 720p30 file (DDR settings on)
#   losstest.sh cpu   2 CPU memory copiers   losstest.sh both   DPU + CPU copiers
# Prints the frames delivered and the uvcvideo counters (frames from USB, packets with the camera's error flag).
# The guard stops everything at the first USB warning. Registers back to boot values at the end.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
T=/root/tsr_test/tools; O=/dev/shm; MODE=$1
stats() { cat /sys/kernel/debug/usb/uvcvideo/*/stats 2>/dev/null | awk '/^frames/{f=$2}/^errors/{e=$2}END{print f" frames from USB, "e" error packets"}'; }
sync
if [ "$MODE" = dpu ] || [ "$MODE" = both ]; then
  # never load the FPGA under a running DPU program: on 23 Dec that left the old program with a dead DPU context
  # (a zocl kernel warning when it was stopped). Waits 3 s for one that is just stopping.
  for k in 1 2 3 4 0; do pgrep -x tsr > /dev/null || break
    [ $k = 0 ] && { echo "another DPU program is running, stop it first: $(pgrep -ax tsr | head -1 | cut -c1-90)"; exit 1; }; sleep 0.75; done
  overlay/dpu_irq.sh off; python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1; overlay/dpu_irq.sh on || exit 1
  $T/qos.sh | tail -1
fi
rm -f $O/guard.txt; chrt -f 50 python3 $T/guard.py $O/guard.txt & G=$!; sleep 0.5
python3 $T/cam_stream.py 1280 720 30 30 > $O/cam.txt 2>&1 & C=$!; sleep 2
if [ "$MODE" = cpu ] || [ "$MODE" = both ]; then
  for k in 1 2; do python3 -c "
import numpy as np, time
a = np.ones(32 << 20, np.uint8); b = np.empty_like(a); t = time.time()
while time.time() - t < 26: np.copyto(b, a)" & done
fi
if [ "$MODE" = dpu ] || [ "$MODE" = both ]; then
  ./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 $O/p.json $O/p.jsonl > /dev/null 2>&1
  python3 -c "import json;d=json.load(open('$O/p.json'));print('DPU video FPS',round(d['fps'],1))" 2>/dev/null
fi
wait $C; sleep 0.5
grep -v -i warning $O/cam.txt | tail -2; stats
[ "$MODE" = dpu ] || [ "$MODE" = both ] && $T/qos.sh boot | tail -1
if [ -s $O/guard.txt ]; then cat $O/guard.txt; else kill $G 2>/dev/null; echo "guard: no USB message"; fi
