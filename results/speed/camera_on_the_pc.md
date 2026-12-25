# Speed with the camera on the PC (21 December 2026)

Measured before the camera was moved to the board, with the first models and the power-on memory settings.

Test input: `b1080p30.mp4` (1920x1080 traffic-sign video), frames encoded as JPEG. No real camera, no people.

## Engine alone, pictures sent from the PC over the cable (WebSocket straight to the engine)

Pictures sent as fast as the board takes them (`max in flight` = pictures not yet taken by the decoder), quality 80.

| in flight | pictures/s sent | results/s | send -> result |
|---|---|---|---|
| 2 | 31.7 | 31.4 | 314 ms |
| 3 | 29.6 | 29.3 | 364 ms |

Per picture: JPEG decode 28 ms, preprocess 9-10 ms, detector 25 ms, classifier 0-3 ms (0 when no sign).

## Number of JPEG decoder threads (engine fed on the board itself, quality 90 pictures)

| decoders | pictures/s | send -> result |
|---|---|---|
| 1 | 27.9 | 321 ms |
| 2 | 11.3 | 1009 ms |
| 3 | 9.0 | 1490 ms |

JPEG decode alone, no DPU: 27.2 ms per 1080p picture on one thread (96 pictures/s on 3 threads); 21.1 ms after
decoding straight into the result buffer.

## Relay

Through a Python (Tornado) WebSocket relay on the board: 18-19 pictures/s (the relay used 45 % of one core).
Direct WebSocket to the engine: 29.6-31.7 pictures/s.

## Whole page, headless browser with the video as a fake 1080p camera, 5 minutes

Camera 30 FPS, analysed 23-31 pictures/s, JPEG encode on the PC 24-32 ms, capture -> result 285-383 ms,
display delay 368-586 ms, 0 damaged pictures, no error. (A headless browser encodes in software; a normal window
is expected to be at least as fast.)

## Camera modes chosen in the page (headless browser, 5 s samples)

| camera mode | sent/s | JPEG decode | preprocess | detector |
|---|---|---|---|---|
| 1920x1080 @ 30 | 24.2 | 30 ms | 8 ms | 25 ms |
| 1600x896 @ 30 | 26.6 | 21 ms | 30 ms | 25 ms |
| 1280x720 @ 30 | 27.8 | 11 ms | 4 ms | 24 ms |
| 1024x576 @ 30 | 28.0 | 9 ms | 22 ms | 24 ms |
| 640x360 @ 30 | 29.4 | 3 ms | 18 ms | 24 ms |
| 1920x1080 @ 15 | 15.0 | 22 ms | 7 ms | 24 ms |
| 1280x720 @ 5 | 5.0 | 11 ms | 4 ms | 24 ms |

The samples start 2.5 s after the mode change, so they include part of the start-up. 1080p and 720p have exact 1/3 and 1/2
paths in `preprocess.hpp`; the other sizes use `generic_row`, rewritten to combine rows first (alone on the board:
1600x896 65.7 -> 24.7 ms, 1024x576 47.4 -> 19.9 ms, 640x360 39.1 -> 17.1 ms; output equal to the old code within 1 INT8 step).

## First attempt with the camera on the board (solved later: ../stability/hang_investigation.md)

Logitech C920e on the board's USB: the board froze in every test with the DPU running (after 1 to 57 s; 1280x720,
640x360, interrupt on/off, both ports, analysis capped at 10/s). Camera capture + JPEG decode alone: stable.
