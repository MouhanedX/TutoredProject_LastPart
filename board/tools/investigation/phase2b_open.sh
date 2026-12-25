#!/bin/bash
# Phase 2b (no camera stream): the camera device is only OPENED (no streaming): uvcvideo then polls its status endpoint
# every 16 ms. Does the length / grid of the whole-board stops change? DPU on the 720p30 file, boot memory settings.
cd /root/tsr_test; . /etc/profile.d/xrt_setup.sh >/dev/null 2>&1; . /etc/profile.d/pynq_venv.sh
overlay/dpu_irq.sh off
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
overlay/dpu_irq.sh on || exit 1
python3 -c "import os,time; f=os.open('/dev/video0',os.O_RDWR); time.sleep(40)" & H=$!
sleep 2; grep xhci /proc/interrupts
PROBE_LIST=1 /root/tsr_test/tools/freeze_probe 32 > /dev/shm/fp.txt 2> /dev/shm/fp.list & P1=$!
./build/tsr video models/detector.xmodel models/classifier.xmodel config.txt /root/media/b720p30.mp4 /dev/shm/p.json /dev/shm/p.jsonl > /dev/null 2>&1
wait $P1; grep xhci /proc/interrupts; kill $H 2>/dev/null
python3 -c "import json;d=json.load(open('/dev/shm/p.json'));print('DPU video: FPS',round(d['fps'],1),'det mean',round(d['ms']['detector_dpu']['mean'],1),'max',round(d['ms']['detector_dpu'].get('max',0),1))"
echo "freeze probe: $(cat /dev/shm/fp.txt)"
python3 - <<'PY'
L=[l.split() for l in open('/dev/shm/fp.list') if l.startswith('stop')]
for _,t,ms,_ in L[:15]:
    t=float(t); print(f"stop ends {t:.3f}  {ms} ms   phase in 256 ms: {(t%0.256)*1e3:5.1f} ms   in 16 ms: {(t%0.016)*1e3:4.1f} ms")
PY
dmesg | grep -i -E "xhci|usb 1-" | tail -3
