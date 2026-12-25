#!/bin/bash
# Phase 4: the camera streaming, with the DDR QoS thresholds at 0. (a) camera alone 8 s; (b) camera + DPU on the
# 720p30 file, ~25 s, with a guard that kills the DPU program and the capture at the first USB warning in the kernel
# log. Everything is written to /dev/shm.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
T=/root/tsr_test/tools; O=/dev/shm
sync
overlay/dpu_irq.sh off
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
overlay/dpu_irq.sh on || exit 1
python3 $T/regs.py FD09000C 0 FD090010 0 | tail -1
dmesg -C
( dmesg -w | grep --line-buffered -m1 -i -E "xhci|reset high-speed|uvcvideo|couldn" > $O/guard.txt
  pkill -9 -f "build/tsr video"; pkill -9 -f cam_stream.py; echo "GUARD STOPPED THE TEST" >> $O/guard.txt ) & G=$!
echo "== (a) camera alone"; python3 $T/cam_stream.py 1280 720 30 8
[ -s $O/guard.txt ] && { cat $O/guard.txt; exit 1; }
echo "== (b) camera + DPU"; sync
python3 $T/cam_stream.py 1280 720 30 30 > $O/cam.txt 2>&1 & C=$!
sleep 3
PROBE_LIST=1 /root/tsr_test/tools/freeze_probe 25 > $O/fp.txt 2> $O/fp.list & P=$!
./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 $O/p.json $O/p.jsonl > /dev/null 2>&1
wait $P $C
cat $O/cam.txt
python3 -c "import json;d=json.load(open('$O/p.json'));m=d['ms']['detector_dpu'];print('DPU video: FPS',round(d['fps'],1),'det mean',round(m['mean'],1),'max',round(m.get('max',0),1))" 2>&1 | tail -1
echo "freeze probe: $(cat $O/fp.txt)"
echo "guard: $(cat $O/guard.txt 2>/dev/null)"; kill $G 2>/dev/null; pkill -f "dmesg -w"
dmesg | grep -i -E "xhci|usb 1-|uvc" | tail -5
