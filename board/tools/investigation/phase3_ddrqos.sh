#!/bin/bash
# Phase 3 (no camera stream, camera closed): the DDR QoS controller blocks the non-video ports (USB on port 0, CPUs on
# ports 1-2) when the DDR controller's queues have 16 or fewer free slots, to protect the video port 3 (the DPU's HP0).
# DPU on the 720p30 file with the freeze probe: boot setting, thresholds 0 (block only when full), blocking off.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
overlay/dpu_irq.sh off
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
overlay/dpu_irq.sh on || exit 1
R() { python3 /root/tsr_test/tools/regs.py "$@" > /dev/null; }
run() {
  PROBE_LIST=1 /root/tsr_test/tools/freeze_probe 32 > /dev/shm/fp.txt 2> /dev/shm/fp.list & P=$!
  ./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 /dev/shm/p.json /dev/shm/p.jsonl > /dev/null 2>&1
  wait $P
  python3 -c "import json;d=json.load(open('/dev/shm/p.json'));m=d['ms']['detector_dpu'];print('$1'.ljust(30),'FPS',round(d['fps'],1),'det mean',round(m['mean'],1),'max',round(m.get('max',0),1),'|',open('/dev/shm/fp.txt').read().strip(),flush=True)"
}
run "boot (QOS_CTRL on, thr 16)"
R FD09000C 0 FD090010 0; run "thresholds 0"
R FD090004 0; run "throttling off (QOS_CTRL 0)"
R FD090004 3fffff FD090008 0 FD09000C 10 FD090010 10; python3 /root/tsr_test/tools/regs.py | tail -1
dmesg | grep -i -E "xhci|usb 1-" | tail -2
