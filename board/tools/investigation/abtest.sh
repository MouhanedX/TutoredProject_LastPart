#!/bin/bash
# Starts the camera engine in one of the ways compared on 23 Dec (stop the service first: systemctl stop tsr-camera):
#   tools/investigation/abtest.sh base    as the service starts it
#   tools/investigation/abtest.sh cpu13   the engine on cores 1-3 only (core 0 handles the USB interrupts)
#   tools/investigation/abtest.sh nice    the engine at a lower priority (nice 10): the kernel's USB work goes first
# Then run pc/cam_client.py; tools/investigation/abtest.sh stop ends the engine. The engine stops itself at any USB warning.
cd /root/tsr_test; O=/dev/shm
pkill -f "tsr camera"; for i in 1 2 3 4 5 6; do pgrep -x tsr > /dev/null || break; sleep 0.5; done
case "$1" in
  base)  P="" ;;
  cpu13) P="taskset -c 1-3" ;;
  nice)  P="nice -n 10" ;;
  stop)  exit 0 ;;
  *) echo "usage: abtest.sh base|cpu13|nice|stop"; exit 2 ;;
esac
sync
setsid nohup $P ./run.sh camera smoother_camera.txt 8101 > $O/engine.log 2>&1 < /dev/null &
for i in $(seq 120); do grep -q "camera engine" $O/engine.log 2>/dev/null && break; sleep 0.5; done
grep -q "camera engine" $O/engine.log || { echo "the engine did not start:"; cat $O/engine.log; exit 1; }
p=$(pgrep -x tsr); echo "engine $1: pid $p, allowed cores $(taskset -cp $p | sed 's/.*: //'), nice $(ps -o ni= -p $p | tr -d ' ')"
