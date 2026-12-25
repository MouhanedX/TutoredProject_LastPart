#!/bin/bash
# Run as root on the board, from its folder:   ./web.sh [web port]
# Starts the analysis engine ("tsr camera", WebSocket on 192.168.3.1:8101) and the web app (http://192.168.3.1:8100),
# USB data cable only. The camera is plugged into the BOARD: the engine reads it, analyses every picture it can and
# sends the pictures with their results to the page. Both run in the background; logs: engine.log and web.log.
# ./web.sh stop ends both.
cd "$(dirname "$0")"
pkill -f "tsr camera" 2>/dev/null
pkill -f "tsr_test/web/app.py" 2>/dev/null
[ "$1" = stop ] && exit 0
sleep 1
for i in $(seq 120); do ip -4 addr show | grep -q "192.168.3.1/" && break; sleep 1; done
rm -f engine.log    # an old log would look like a started engine
setsid nohup ./run.sh camera smoother_camera.txt 8101 > engine.log 2>&1 < /dev/null &
for i in $(seq 360); do grep -q "camera engine" engine.log 2>/dev/null && break; sleep 0.5; done
grep -q "camera engine" engine.log || { echo "the engine did not start:"; cat engine.log; exit 1; }
. /etc/profile.d/pynq_venv.sh
setsid nohup python3 "$(pwd)/web/app.py" --port "${1:-8100}" > web.log 2>&1 < /dev/null &
sleep 2
echo "open http://192.168.3.1:${1:-8100} on the PC"
