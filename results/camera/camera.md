# Camera measurements (Logitech C920e on the board, 23 and 24 December 2026)

Damaged packets are counted by the kernel (`/sys/kernel/debug/usb/uvcvideo/*/stats`). Only numbers were read: no camera
picture was looked at or saved.

## Automatic exposure damages pictures (camera alone, no DPU, 15 s each, 720p)

| Mode | Exposure | Pictures | Damaged packets |
|---|---|---|---|
| 24 FPS | automatic | 348 | **65** |
| 20 FPS | automatic | 289 | 9 |
| 10 FPS | automatic | 144 | 3 |
| 24 FPS | manual, 31.2 ms | 348 | **0** |

## Every mode, with the whole analysis (30 s each, manual exposure 31.2 ms, 23 December)

| Mode | Camera and analysed, pictures/s | Skipped | Damaged packets |
|---|---|---|---|
| 1080p, 30 FPS | 29.5 to 30.1 | 0 | 14 |
| 720p, 30 FPS | 30.0 to 30.3 | 0 | 1 |
| 720p, 24 FPS | 24.0 | 0 | 1 |
| 720p, 15 FPS, the camera's own mode | 15.0 | 0 | 0 and 5 (two runs) |
| 1080p, 10 FPS, the camera's own mode | 9.0 to 10.0 | 0 | 9 |
| 720p, 10 FPS, kept 1 in 3 from 30 FPS | 10.0 | 0 | 1 |
| 720p, 5 FPS, kept 1 in 3 from 15 FPS | 4.7 | 0 | 9 |
| 720p, 5 FPS, kept 1 in 6 from 30 FPS | 5.0 | 0 | 1 |

So at 15, 10 and 5 FPS the camera films at 30 and the board keeps 1 picture in 2, 3 or 6.

## Mains frequency (720p, lights on 50 Hz mains)

424 kB per picture with the camera's 60 Hz anti-flicker filter, 70 to 130 kB with the 50 Hz one.

## Large changes of light (720p, 60 s each)

| Test | Damaged packets |
|---|---|
| exposure and gain changed strongly every 2 s | 29 |
| nothing changed | 45 |

## Which picture the page receives (30 FPS, 32 s runs in alternation, exposure 31.2 ms, gain 60)

| Mode | Damaged packets, re-encoded 960 wide | Damaged packets, the camera's own JPEG | Delay on the board |
|---|---|---|---|
| 720p | 30, 24, 25, 23, 23, 23 (148) | 23, 23, 23, 23, 26, 23 (141) | about 264 → 240 ms |
| 896p | 10, 12 (22), 13 and 27 pictures skipped | 6, 6 (12), none skipped | about 390 → 295 ms |
| 1080p | 19, 15, 22, 20, 11, 22 (109), 5,497 pictures received | 25, 25, 22, 27, 27, 29 (155), 5,479 received | about 315 → 287 ms |

Result: the camera's own JPEG up to 896p, a re-encoded copy at 1080p. One 720p run received about 35 pictures fewer
than the others; it did not happen again and the cause is not known.

## Can the engine's place on the CPU reduce the loss? (720p, 30 FPS, 60 s each, two rounds)

| Engine | Damaged packets, round 1 | Round 2 |
|---|---|---|
| as it is | 60 | 57 |
| kept off CPU core 0, which handles USB | 6 | 57 |
| lower priority | 57 | 57 |

Nothing was changed: the 6 did not repeat. Log: `../stability/cpu_core_test.txt`.

## The page itself (headless browser, 24 December)

| Mode chosen | Shown and analysed | Picture received | Script errors | USB controller errors |
|---|---|---|---|---|
| 720p, 30 FPS | 29 to 30 FPS | 1280×720 | 0 | 0 |
| 896p, 30 FPS | 29 to 30 FPS | 1600×896 | 0 | 0 |
| 1080p, 30 FPS | 29 to 30 FPS | 960×540 | 0 | 0 |
| 360p, 10 FPS | 10 FPS | not noted | 0 | 0 |

## Known and not explained

The camera usually delivers about 29.1 pictures per second instead of 30, also when it is alone on the board. The cause is
not known. No run of 10 minutes or more was made with the camera.
