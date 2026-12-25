#!/bin/bash
# Runs inside xilinx/vitis-ai:2.5.0 with the project mounted at /ws:  bash /ws/deploy/build.sh detector|classifier
set -e
K=$1; PY=/opt/vitis_ai/conda/envs/vitis-ai-pytorch/bin
export PATH=$PY:$PATH
cd /ws/work
python /ws/deploy/quantize.py $K calib
python /ws/deploy/quantize.py $K export
vai_c_xir -x $(ls /ws/work/quant_$K/*_int.xmodel) -a /ws/deploy/arch_b1600.json -o /ws/models/$K -n $K
