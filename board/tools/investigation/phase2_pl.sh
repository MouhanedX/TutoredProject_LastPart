#!/bin/bash
# Phase 2 (no camera stream): are the whole-board stops PL register reads that hang? DPU on the 720p30 file, the
# freeze probe (lists its stops) and the PL read probe at the same time. Boot memory settings.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
overlay/dpu_irq.sh off
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
overlay/dpu_irq.sh on || exit 1
T=/root/tsr_test/tools
[ -x $T/investigation/pl_probe ] || gcc -O2 -o $T/investigation/pl_probe $T/investigation/pl_probe.c || exit 1
$T/investigation/pl_probe 3 > /dev/shm/pl0.txt; echo "idle: $(cat /dev/shm/pl0.txt)"
PROBE_LIST=1 /root/tsr_test/tools/freeze_probe 32 > /dev/shm/fp.txt 2> /dev/shm/fp.list & P1=$!
$T/investigation/pl_probe 32 > /dev/shm/pl.txt 2> /dev/shm/pl.list & P2=$!
./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 /dev/shm/p.json /dev/shm/p.jsonl > /dev/null 2>&1
wait $P1 $P2
python3 -c "import json;d=json.load(open('/dev/shm/p.json'));print('DPU video: FPS',round(d['fps'],1),'det mean',round(d['ms']['detector_dpu']['mean'],1),'max',round(d['ms']['detector_dpu'].get('max',0),1))"
echo "freeze probe: $(cat /dev/shm/fp.txt)"; echo "PL probe:     $(cat /dev/shm/pl.txt)"
echo "--- stops (end time, length) and slow PL reads (start time, length):"; cat /dev/shm/fp.list | head -12; cat /dev/shm/pl.list | head -12
