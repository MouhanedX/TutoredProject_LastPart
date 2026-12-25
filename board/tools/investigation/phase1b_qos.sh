#!/bin/bash
# Phase 1b (no camera stream): which priority class for the DPU ports HP1, HP3 and for the DPU writes on HP0.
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
q13() { R FD390008 $1 FD39001C $2 FD3B0008 $1 FD3B001C $2; }
issue 7; hp0qos 7 f; q13 3 3; run "boot setting (HP1/HP3 best effort)"
q13 7 f; run "HP1/HP3 video, like HP0"
q13 7 3; run "HP1/HP3 video reads only"
q13 3 3; hp0qos 7 3; run "HP0 writes best effort"
hp0qos 7 f; q13 3 3; python3 /root/tsr_test/tools/regs.py | grep -E "HP[013] "
