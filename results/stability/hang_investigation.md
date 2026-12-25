# Why the board hung with the camera, and the fix: measurements (20 and 23 December 2026)

Video: a 720p 30 FPS H.264 clip analysed as fast as possible by `tsr video`. "Stops": moments when the whole board stops,
seen by `board/tools/freeze_probe.c`. Scripts: `board/tools/investigation/`.

## Before the fix (20 December, first attempt with the camera on the board)

| Test | Result |
|---|---|
| Camera alone (capture and JPEG decoding, 60 s) | no problem |
| DPU alone (video file) | no problem |
| Camera and DPU: 720p and 360p, both USB ports, DPU interrupt on and off, analysis limited to 10 pictures/s | the whole board hung after 1 s to 1 minute, every time |

Last kernel messages before two of the hangs:

- `xhci-hcd: WARN: HC couldn't access mem fast enough for slot 3 ep 2`, three times in 9 s;
- `usb 1-1.1: reset high-speed USB device`, then `xhci-hcd: ERROR unknown event type 37`.

## Step 1: the DPU's memory ports (no camera)

| Setting | FPS | DPU mean ms | Stops > 20 / > 100 / > 250 ms | Longest |
|---|---|---|---|---|
| power-on values (8 requests per port, HP0 in the video class) | 36.1 | 25.7 | 14 / 8 / 0 | 232 ms |
| 4 requests per port | 38.0 | 25.4 | 12 / 8 / 0 | 242 ms |
| 2 requests per port | 37.0 | 26.3 | 10 / 8 / 1 | 256 ms |
| 8 requests, HP0 out of the video class | 4.7 | 210.3 | 124 / 106 / 32 | 767 ms |
| 4 requests, HP0 out of the video class | 4.5 | 218.6 | 128 / 114 / 36 | 511 ms |
| second run, power-on values | 38.2 | 25.3 | 13 / 5 / 2 | 253 ms |
| HP1 and HP3 in the video class too | 37.4 | 25.8 | 17 / 9 / 2 | 256 ms |
| HP1 and HP3 in the video class, reads only | 34.2 | 28.4 | 23 / 19 / 4 | 255 ms |
| HP0 writes out of the video class | 2.7 | 372.8 | 122 / 109 / 46 | 745 ms |

## Step 2: are the stops slow reads of FPGA registers? (no camera)

139,921 reads during a run with stops of up to 240 ms (37.6 FPS): the longest read took 0.2 ms. Answer: no.
With the camera device only opened (not streaming): 40.5 FPS, longest stop 17 ms.

## Step 3: throttling by the memory controller (no camera)

| Setting | FPS | DPU mean / longest ms | Stops > 20 / > 100 / > 250 ms | Longest |
|---|---|---|---|---|
| power-on values (thresholds 16) | 38.2 | 25.3 / 236.0 | 12 / 7 / 0 | 213 ms |
| **thresholds 0** | **41.3** | 23.4 / 33.8 | **0 / 0 / 0** | 2 ms |
| throttling switched off completely | 41.2 | 23.5 / 29.9 | 0 / 0 / 0 | 9 ms |

## Steps 4 and 5: camera and DPU together (720p, MJPEG)

A guard stopped the test at the first USB message.

| Setting | DPU | Stops > 20 ms | USB controller |
|---|---|---|---|
| thresholds 0 | 40.9 FPS | 0 (longest 6 ms) | warning: test stopped |
| thresholds 0, USB writes urgent (value 1) | 40.6 FPS | 0 (longest 9 ms) | warning after about 20 s: test stopped |
| thresholds 0, USB writes and reads urgent (value 3) | - | - | warning within 2 s: test stopped |
| thresholds 0, HP0/HP1/HP3 out of the video class, writes urgent; no camera | 41.4 FPS | 0 (longest 2 ms) | no message |
| **the same, camera at 15 FPS, 3 DPU runs** | 41.2 FPS | 0 (longest 9 ms) | **no message** |
| **the same, camera at 30 FPS, 12 DPU runs (4.8 minutes)** | 41.0 to 41.2 FPS | 0 (longest 9 ms) | **no message**, camera at a steady 30.0 FPS |
| the same without the urgent setting | - | - | no message, but pictures lost: down to 17 FPS |

`board/tools/qos.sh` applies the setting of the 4.8-minute run at every start.
