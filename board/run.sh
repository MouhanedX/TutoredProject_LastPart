#!/bin/bash
# Run as root on the board:
#   ./run.sh camera smoother_camera.txt [port]                   the engine of the board-camera page (see web.sh)
#   ./run.sh video file.mp4 summary.json results.jsonl           a whole file as fast as possible
# (the other modes of build/tsr also work: see src/main.cpp)
# MODELS=<folder> and CONFIG=<file> select other xmodels / settings.
# QOS=0 skips the DDR settings (tools/qos.sh): never with the camera streaming.
cd "$(dirname "$0")"
M=${MODELS:-models}
. /etc/profile.d/xrt_setup.sh >/dev/null 2>&1
. /etc/profile.d/pynq_venv.sh
# never load the FPGA under a running DPU program: on 23 Dec that left the old program with a dead DPU context
# (a zocl kernel warning when it was stopped). Waits 3 s for one that is just stopping.
for k in 1 2 3 4 0; do pgrep -x tsr > /dev/null || break
  [ $k = 0 ] && { echo "another DPU program is running, stop it first: $(pgrep -ax tsr | head -1 | cut -c1-90)"; exit 1; }; sleep 0.75; done
overlay/dpu_irq.sh off
# load the unchanged PYNQ-DPU 2.5.1 B1600 overlay into the FPGA (also copies its xclbin to /usr/lib/dpu.xclbin)
python3 -c "from pynq_dpu import DpuOverlay; DpuOverlay('dpu.bit')" || exit 1
# connect the DPU's interrupt to XRT (device-tree overlay at run time; a reboot removes it)
overlay/dpu_irq.sh on || exit 1
# the DDR settings that let the camera's USB data reach memory while the DPU runs
[ "${QOS:-1}" = 1 ] && { tools/qos.sh | tail -1 || exit 1; }
# (uvcvideo drops the pictures the camera marks as damaged: its "nodrop" parameter is read only when the camera is
# plugged in, so the engine's "damaged" count is the pictures the decoder refused; the lost ones show as a lower rate)
mode=$1; shift
exec ./build/tsr "$mode" $M/detector.xmodel $M/classifier.xmodel ${CONFIG:-config.txt} "$@"
