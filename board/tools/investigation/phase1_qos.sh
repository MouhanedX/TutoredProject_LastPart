#!/bin/bash
# Phase 1 (no camera stream): DPU on a 720p30 video file, with the freeze probe, under several settings of the
# DPU's memory ports (HPC0, HP0, HP1, HP3 in this overlay). Safe: the DPU alone never hung the board.
# Results in /dev/shm (RAM). The settings are put back to the boot values at the end.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
overlay/dpu_irq.sh off
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
overlay/dpu_irq.sh on || exit 1
R() { python3 /root/tsr_test/tools/regs.py "$@" > /dev/null; }
issue() { R FD360004 $1 FD360018 $1 FD380004 $1 FD380018 $1 FD390004 $1 FD390018 $1 FD3B0004 $1 FD3B0018 $1; }
hp0qos() { R FD380008 $1 FD38001C $2; }
run() {
  /root/tsr_test/tools/freeze_probe 32 > /dev/shm/p.probe & P=$!
  ./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 /dev/shm/p.json /dev/shm/p.jsonl > /dev/null 2>&1
  wait $P
  python3 -c "import json;d=json.load(open('/dev/shm/p.json'));m=d['ms'];print('$1'.ljust(34),'FPS',round(d['fps'],1),'det mean',round(m['detector_dpu']['mean'],1),'|',open('/dev/shm/p.probe').read().strip(),flush=True)"
}
issue 7; hp0qos 7 f; run "default (8 requests, HP0 video)"
issue 3; run "4 requests per port"
issue 1; run "2 requests per port"
issue 7; hp0qos 3 3; run "8 requests, HP0 not video"
issue 3; run "4 requests, HP0 not video"
issue 7; hp0qos 7 f; python3 /root/tsr_test/tools/regs.py
dmesg | grep -i -E "xhci|usb 1-" | tail -3
