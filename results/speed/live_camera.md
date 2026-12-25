# Speed and delay with the camera on the board

## Live, camera on the board, 30 FPS (24 December 2026, `pc/cam_client.py`)

| | 720p | 896p | 1080p |
|---|---|---|---|
| Pictures analysed per second | 29 to 30 | 29.6 to 30 | 29 to 30 |
| JPEG decoding, per picture (2 threads work in turn) | 19 to 22 ms | 42 to 51 ms | 54 to 61 ms |
| Preparation of the detector's input | 4 ms | 27 to 30 ms | 13 to 14 ms |
| Detector (DPU) | 22 ms | 23 ms | 24 ms |
| Re-encoding for the page | none | none | 13 to 20 ms |
| Capture to result sent | about 240 ms | about 295 ms | about 315 ms |

150 ms of the delay is the smoothing's deliberate wait. With one JPEG decoder thread, 1080p stopped at 20.5 pictures/s.

## The engine without a camera (24 December 2026, `tests/engine_speed.py`)

The mode `tsr stream` receives pictures from the PC, as when the camera was on the PC. Same test before and after (1080p JPEGs, quality 80,
as fast as the board takes them), 12 s per run, 0 damaged pictures.

| In flight | Before (21 December), results/s | Sending to result | Final program, results/s | Sending to result |
|---|---|---|---|---|
| 2 | 31.4 | 314 ms | **36.7** | **272 ms** |
| 3 | 29.3 | 364 ms | **37.0** | **297 ms** |

Two things changed: the memory settings of `board/tools/qos.sh`, and the detector (the first one took 25 ms, the final one
23 ms).

## The DPU alone

| | Power-on memory settings | With `qos.sh` |
|---|---|---|
| Whole 720p video, every picture | 36 to 38 FPS, stops up to 256 ms | **41 FPS**, no stop over 20 ms |
| Detector on the DPU during the accuracy test | 22.8 ms | 21.9 ms |
