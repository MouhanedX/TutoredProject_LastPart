<p align="center"><img src="docs/figures/logo.svg" width="72" alt=""></p>
<h1 align="center">Live traffic sign recognition on an FPGA board</h1>
<p align="center">Ultra96-V2 · Vitis AI DPU · two INT8 neural networks · C++17 · live USB camera at 30 FPS</p>

A USB camera is plugged into an **Ultra96-V2** board. The board reads the camera, finds the traffic signs with a first neural
network, names them with a second one, smooths the results over time and sends each picture with its results to a web page. The
two networks run in INT8 on the **DPU**, an accelerator placed in the board's FPGA. The PC only opens the page.

![The web page: live picture with a box and a name on each sign, and the list of the signs seen](docs/figures/page.jpg)

| Result | Measured on the board |
|---|---|
| Pictures analysed per second, live camera | **29 to 30** at 720p, 896p and 1080p (the camera gives 30 at most) |
| Delay from capture to result | about **240 ms** at 720p, 315 ms at 1080p, of which 150 ms are a deliberate wait for the smoothing |
| Detector, GTSDB test set | mAP50 **94.76 %**, signs found **95.01 %**, 22 ms per picture |
| Classifier, GTSRB test set (12,630 signs) | **99.73 %** right, about 1 ms per sign |
| Full system, right box and right name | precision **99.13 %**, recall **94.18 %**, F1 **96.59 %** |

## Contents

1. [Technologies](#1-technologies)
2. [Workflow: where each treatment runs](#2-workflow-where-each-treatment-runs)
3. [How the work progressed, and why](#3-how-the-work-progressed-and-why)
4. [The detector](#4-the-detector)
5. [The classifier and the "Unknown sign" decision](#5-the-classifier-and-the-unknown-sign-decision)
6. [From the trained networks to the DPU](#6-from-the-trained-networks-to-the-dpu)
7. [Accuracy](#7-accuracy)
8. [Speed and delay](#8-speed-and-delay)
9. [Tests](#9-tests)
10. [Run it](#10-run-it)
11. [Train, convert and measure again](#11-train-convert-and-measure-again)
12. [Structure of the repository](#12-structure-of-the-repository)
13. [Limits](#13-limits)
14. [Links and references](#14-links-and-references)

---

## 1. Technologies

| | Used here | For |
|---|---|---|
| **Board** | Avnet Ultra96-V2: Zynq UltraScale+ ZU3EG, 4 × ARM Cortex-A53 at 1.2 GHz, FPGA, 2 GB LPDDR4 | everything except the display |
| **Accelerator** | DPUCZDX8G, configuration B1600, from the [PYNQ-DPU 2.5.1](https://github.com/Xilinx/DPU-PYNQ/tree/v2.5.1) overlay | running the two networks in INT8 |
| **Board system** | [PYNQ 3.0.1 image for the Ultra96-V2](https://github.com/Avnet/Ultra96-PYNQ/releases/tag/v3.0.1), Linux 5.15 | base system, not modified |
| **DPU access** | Vitis AI Runtime (VART) 2.5, XRT | sending jobs to the DPU from C++ |
| **Board program** | C++17, POSIX threads, NEON, V4L2, libjpeg-turbo, OpenCV, FFmpeg | camera, preparation, decisions, smoothing |
| **Page server** | Python and Tornado; a small WebSocket server in C++ | the page, then the live pictures |
| **Page** | HTML, CSS, JavaScript, canvas, WebSocket, in one file | display, light control, list of signs |
| **Training** | Python, PyTorch, Ultralytics 8.3.40, OpenCV, NVIDIA GPU | the detector and the classifier |
| **Conversion** | [Vitis AI 2.5](https://github.com/Xilinx/Vitis-AI/tree/2.5) in Docker: `pytorch_nndct` quantizer, `vai_c_xir` compiler | from PyTorch weights to `.xmodel` |
| **Camera** | Logitech C920e (UVC, MJPEG) | up to 1920×1080 at 30 FPS |
| **Datasets** | [GTSDB](https://benchmark.ini.rub.de/gtsdb_dataset.html) and [GTSRB](https://benchmark.ini.rub.de/gtsrb_dataset.html) | German road scenes, and signs of 43 classes |

---

## 2. Workflow: where each treatment runs

![Workflow: the camera captures, the CPU receives, decodes, prepares and decides, the FPGA runs the detector and the classifier, the browser displays](docs/figures/workflow.png)

| | Treatment | Place | Why there |
|---|---|---|---|
| 1 | Capture and JPEG compression | camera | the camera compresses by itself, so the USB link can carry 1080p at 30 FPS |
| 2 | Reception | CPU (V4L2) | only the newest picture waits: a camera cannot pause, so nothing may pile up |
| 3 | JPEG decoding | CPU, 2 threads | the board has no JPEG or video decoder in hardware. The output stays in YUV, without a colour conversion |
| 4 | Detector input: 640×384, INT8 | CPU (NEON) | written straight into the DPU's input buffer, so there is no copy |
| 5 | **Detector** | **DPU** | almost only convolutions, which is what a DPU does best: 22 ms per picture |
| 6 | Boxes, overlap removal, 48×48 crops | CPU | not convolutions, and only a few cells pass the threshold: 0.2 ms. The crops come from the full-resolution picture, so small signs keep their detail |
| 7 | **Classifier** | **DPU** | about 1 ms per sign. Its jobs go before the next detector run |
| 8 | "Unknown sign" decision and smoothing | CPU | simple rules over the last pictures |
| 9 | Sending | CPU | picture and results leave in the same message |
| 10 | Display | browser | each picture is drawn with its own boxes, at an even pace |
| 11 | Light control | browser decides, board applies | the page already has the decoded picture, so measuring it costs the board nothing |

### Inside the board program

Each job has its own thread, so a new picture enters while the previous ones are still being analysed.

```mermaid
flowchart LR
    CAM(["camera"]) --> CAP["Capture thread<br/>keeps the newest picture"]
    CAP --> D1["Decoder 1"] & D2["Decoder 2"]
    D1 & D2 --> INP["Input thread<br/>640×384 INT8"]
    INP --> DPU["DPU thread<br/>detector"]
    DPU --> OUT["Output thread<br/>boxes, crops"]
    OUT --> MAIN["Main thread<br/>classifier, decision,<br/>smoothing, sending"]
    MAIN --> PAGE(["web page"])
    PAGE --> RD["Reader thread<br/>exposure and gain"] --> CAM
    LOG(["kernel log"]) --> USB["USB watch<br/>stops the run at the<br/>first USB error"]
```

Two decoders are needed at 1080p, where one picture takes 54 to 61 ms to decode: with a single thread the program stopped at 20.5
pictures per second. The pictures get back their original order after the decoding.

### What happens at power-on

```mermaid
flowchart LR
    A["Power on"] --> B["Linux starts<br/>tsr-camera.service"] --> C["DPU loaded<br/>into the FPGA"] --> D["DPU interrupt<br/>connected"] --> E["Memory controller<br/>corrected"] --> F["C++ engine<br/>port 8101"] --> G["Page server<br/>port 8100"]
```

The page is ready about 90 s after power-on. The two ports are open on the USB data cable only (`192.168.3.1`).

### What crosses the cable

Each WebSocket message is an 8-byte header (JSON length, JPEG length), a JSON text and, for a picture, its JPEG. The full protocol
is written at the top of [`camrun.hpp`](board/src/camrun.hpp).

| Direction | Content |
|---|---|
| page → board | camera mode wanted, then exposure and gain when the light changes |
| board → page, per picture | the JPEG, its capture time, the measured times and, for each sign, its number, class, percentage and box |
| board → page, per sign | a small picture of the sign for the list, sent again when the sign is seen larger |

---

## 3. How the work progressed, and why

![Five steps: Python system, new networks with a C++ engine, everything on the board, live camera through the PC, live camera on the board](docs/figures/progress.png)

Each step removed the main limit left by the one before it.

### Measuring first

The work started from a Python system that already ran on this board: a 640×640 detector, then a classifier, one picture after the
other. It was measured before anything was changed, with the metrics used until the end: 16.2 pictures per second (8.7 with the JPEG
decoding), 45.6 ms per detector run, full system F1 89.41 %. Two losses were visible. Road pictures are wide, so 40 % of a square
input is grey border. And the CPU and the DPU took turns, each waiting for the other.

### Two specialised networks

GTSDB, the dataset of road scenes, has 852 training boxes for 43 kinds of signs, and some kinds have only a handful. A detector with 43
classes would learn those badly. The detector was therefore given **one class, "sign"**, so that every example helps it to find signs. The names are left to
a **classifier** trained on the 39,209 pictures of GTSRB. This split also makes an "Unknown sign" answer possible when the classifier is not sure.

The input became **640×384**: the same horizontal detail with 40 % fewer pixels. The DPU time fell from 45.6 to 25.1 ms with
no loss of signs.

### A C++ engine that never waits

The Python loop was replaced by a C++ program with one thread per job. It writes the pictures directly into the DPU's buffers. With
the PC preparing the pictures and sending them over the USB cable, it reached **37.9 pictures per second**. F1 rose to 94.19 %, mostly
because false boxes were now marked "Unknown" instead of getting a sign's name.

### Everything on the board

At that point the PC still decoded each video and sent 737 KB per picture. Decoding, preparation, smoothing and the web page were
moved to the board, so that no picture data crosses the cable during the analysis. The colour conversion was fitted to the one used on the PC,
to keep the networks' input the same: 98.6 to 100 % of the boxes kept the same label. The board then analysed 720p video files at 34 to 36 pictures
per second.

### Results that do not flicker

Seen picture by picture, the results blink: a sign is missed once, a name changes once, a false box appears once. A **smoother**
follows each sign over time. A sign is shown after 3 sightings, its name is a vote weighted by the classifier's confidence, and its box follows
a smoothed path. All its rules are in seconds and in box sizes, so they hold at any frame rate and resolution.

![Smoothing: changes of name or box, false boxes and F1, without smoothing, with past pictures only, and with past and future pictures](docs/figures/smoothing.png)

*7,020 labelled frames, built from test images that were not used to choose the settings. "Future pictures" means that the result waits
until the next 0.8 s are known, which is possible with a video file.*

### Giving the CPU back its time

The DPU's end-of-job interrupt is wired in the FPGA, but the board's Linux does not describe it, so the runtime kept asking the DPU
whether it had finished. This used 35 % of one CPU core. A small device-tree overlay, applied at each start, connects the
interrupt. With pictures in memory: 34.6 → **37.6** pictures per second, 128.6 → **112.1 mJ** per picture, and identical detections.

### A first live camera

The next aim was a live camera. Plugged into the board, it made the whole board hang within a minute as soon as the DPU was working. To
go on, the camera was connected to the PC, and the browser sent its pictures to the board as JPEGs. This stage brought three lessons that are still used:

| Observation | Measurement | Decision |
|---|---|---|
| A Python relay between the page and the engine was too slow | 18 to 19 pictures/s, against 29.6 to 31.7 without it | the page talks directly to the C++ engine |
| Waiting 0.8 s for future pictures is too long for a live view | | the result is final after **0.15 s** |
| Trees and pylons were shown as "Unknown sign" | 40 such boxes in 876 pictures | "Unknown sign" is shown only if the detector is sure and the box is large enough: 6 boxes left |

### Networks for real use

In real use, a sign can be close to the camera, tilted, badly lit or blurred. The networks had mostly seen small, upright signs, as on GTSDB's road scenes:
they found 61 % of the close-ups. Both were trained again with pictures made for these cases.

![Six road scenes with a large, tilted sign pasted on them and its box](docs/figures/closeups.jpg)

*Made like the training pictures added for the detector: real signs pasted large and tilted on road scenes.*

![Eight signs shown with each defect: tilt, burnt-out light, stripes and glare, blur, and all together](docs/figures/sign_defects.jpg)

*Defects added while training the classifier, at the 48×48 pixels that it receives.*

The close-ups found on the board went from 61.46 to **95.28 %**, and the tilted signs named correctly from 78.84 to **96.06 %**. The new
detector also loses less in the conversion to INT8. On road photos it finds 95.01 % of the signs, against 90.58 % before.

![Accuracy on the board of the first and the final models, for seven tests](docs/figures/accuracy_progress.png)

### Finding out why the board hung

One limit remained: the camera had to be on the PC. A USB camera sends its data in slots of 125 µs and cannot wait. The kernel log said that the USB
controller could not write to memory in time. The cause was searched one hypothesis at a time, with a probe that detects every moment when the
whole board stops:

| Hypothesis | Test | Answer |
|---|---|---|
| The DPU uses too much memory bandwidth | fewer requests, or lower priority, on its memory ports | no gain, or far worse (38 → 5 pictures/s) |
| Slow reads of FPGA registers block the CPU | 139,921 reads during a run with stops of up to 240 ms | no: the longest took 0.2 ms |
| **The memory controller holds back the other traffic** | its two throttling thresholds set to 0 | **every stop over 20 ms disappeared** |
| The camera still comes after the DPU | the DPU's ports taken out of the "video" class, USB writes marked urgent | **camera and DPU run together** |

![Pictures per second, number of board stops and longest stop, for four memory settings](docs/figures/board_stops.png)

*Per run of the same 720p video. The last row is with the camera streaming at 30 FPS.*

![Before: the memory controller serves the DPU first and holds back the USB controller. After: the USB writes go first and nothing is held back](docs/figures/memory.png)

[`qos.sh`](board/tools/qos.sh) writes these settings at each start. They are lost at a reboot, so the board's image stays as delivered.

| Register | At power-on | Applied | Effect |
|---|---|---|---|
| `0xFD09000C`, `0xFD090010` | 16 | 0 | no more throttling |
| `0xFD380008`, `0xFD38001C` | 7, 15 | 0 | DPU port HP0 leaves the video class |
| `0xFD390008/1C`, `0xFD3B0008/1C` | 3 | 0 | same priority on all of the DPU's ports |
| `0xFD090510` | 0 | 1 | the USB controller's writes go first |

They only work together: lowering HP0 alone makes the board almost unusable, as the figure shows.
All the measurements are in [`hang_investigation.md`](results/stability/hang_investigation.md).

### The camera on the board

With the hang solved, the camera moved to the board and the PC kept only the display. The camera itself then had to be understood
([`camera.md`](results/camera/camera.md)):

| Finding | Measurement | Decision |
|---|---|---|
| Its automatic exposure damages pictures, even without the DPU | 65 damaged packets in 15 s, 0 with a manual exposure | automatic for 1.5 s only, then the page controls the light |
| The wrong mains frequency makes the pictures 3 to 5 times larger | 424 kB with the 60 Hz filter, 70 to 130 kB with the 50 Hz one | 50 Hz by default, can be changed |
| Its slow modes lose pictures | 9 to 13 damaged packets in 30 s at 10 FPS, 1 at 30 FPS | at 15, 10 and 5 FPS it still films at 30, and the board keeps 1 picture in 2, 3 or 6 |
| Its own JPEG can go to the page without a new compression | 720p: 264 → 240 ms, 896p: 390 → 295 ms | used up to 896p. At 1080p it slightly increased the damaged data, so the page gets a 960-pixel copy |

The page sets the light once and then keeps it, because a picture whose brightness keeps changing is hard to watch:

```mermaid
flowchart LR
    A["Start<br/>the camera's own automatic,<br/>1.5 s"] --> B["The page computes the light,<br/>the board sets exposure<br/>and gain"]
    B --> C{"brightness<br/>good?"}
    C -->|"no: 3 tries<br/>at most"| B
    C -->|yes| D["Locked<br/>for 3 s or more"]
    D -->|"much too dark or bright for 0.6 s,<br/>a little for 1.5 s,<br/>or a burnt-out sign"| B
```

In a simulation of the page's code, it reacts in 1.7 s when the lights go off and in 2.4 s when they come on
([output](results/camera/light_simulation.txt)).

---

## 4. The detector

It finds the signs, whatever they are. A YOLOv5n body is combined with the anchor-free head of YOLOv8. It has 2,508,643 parameters.

```mermaid
flowchart LR
    I["Picture<br/>640×384×3"] --> B["Backbone<br/>convolutions, C3 blocks, SPPF<br/>16 to 256 channels"]
    B --> N["Neck<br/>mixes three scales"]
    N --> S8["80×48 cells<br/>small signs"] & S16["40×24 cells<br/>medium signs"] & S32["20×12 cells<br/>large signs"]
    S8 & S16 & S32 --> O["6 maps<br/>boxes and scores"]
    O --> P["CPU: boxes above 0.25,<br/>overlaps removed (IoU 0.6)"]
```

| Choice | Reason |
|---|---|
| One class | all 852 training boxes help to find signs |
| C3 blocks and ReLU only | the DPU supports all their operations, so the network is **one single DPU job**. SiLU, the usual YOLO activation, would split it between the DPU and the CPU |
| YOLOv5n body | 391 of its 427 weight tensors start from a network trained on COCO |
| 640×384 input | no pixels wasted on grey borders with wide pictures |
| Boxes computed on the CPU | done only for the cells above the threshold: 0.2 ms |
| Threshold 0.25 | the usual YOLO value; it was not tuned on the test set |

Two architectures that fit the DPU were trained in the same way and compared on the validation set (90 scenes, 130 signs):

| Architecture | Tensors reused | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|---|
| **YOLOv5n body, YOLOv8 head (kept)**, [`c3relu_a`](training/detector/c3relu_a.yaml) | 391 | 0.950 | 0.872 | **0.935** | **0.760** |
| YOLOv8n with C3 blocks, [`c3relu_b`](training/detector/c3relu_b.yaml) | 229 | 0.934 | 0.874 | 0.926 | 0.731 |

### Training

| | First training: roads | Second training: close-ups |
|---|---|---|
| Start | COCO weights | result of the first training |
| Data | 510 GTSDB scenes (722 signs) | the same scenes twice, and 1,200 composed close-ups |
| Length | 250 epochs, batch 16 | 40 epochs, batch 16 |
| Optimiser | AdamW, 1e-3 to 1e-5, cosine | AdamW, 6e-4 to 6e-6, cosine |
| Augmentation | rotation ±3°, scale ±60 %, shift, light, flip, mosaic, mixup | rotation ±8°, scale ±60 %, shift, light, flip, mosaic |
| Validation | 90 scenes, 130 signs | 210 pictures, 389 signs |
| Best result | mAP50 0.935, mAP50-95 0.760 | mAP50 **0.948**, mAP50-95 **0.760**, precision 0.925, recall 0.910 |

![Validation curves of the detector's second training and of the two classifier trainings](results/training/training_curves.png)

<details><summary>Precision-recall curve and confusion matrix of the first training</summary>

<img src="results/training/detector_c3relu_a_PR_curve.png" width="49%" alt="Precision-recall curve"> <img src="results/training/detector_c3relu_a_confusion_matrix.png" width="49%" alt="Confusion matrix">

</details>

Every epoch, setting and curve is in [`results/training/`](results/training/).

---

## 5. The classifier and the "Unknown sign" decision

It gives a name to each sign cut out by the detector. It is a compact network with 593,675 parameters.

```mermaid
flowchart LR
    I["Sign<br/>48×48×3"] --> A["2 convolutions<br/>+ pooling<br/>24×24×32"] --> B["2 convolutions<br/>+ pooling<br/>12×12×64"] --> C["2 convolutions<br/>+ pooling<br/>6×6×128"] --> D["average pooling<br/>3×3×128"] --> E["dense<br/>256"] --> F["43 classes"]
```

| Choice | Reason |
|---|---|
| Small network, 48×48 input | about 1 ms per sign, so several signs in a picture do not slow the camera down |
| Validation on whole tracks | GTSRB has about 30 photos of each physical sign. Splitting single photos would put near-copies on both sides and give a flattering result |
| 25 % more context around each training sign | the box can be moved during training, as the detector's boxes do |
| No 44th "unknown" class | nobody can collect all that is not a sign. Instead, each batch has 96 examples of "nothing known" (background, two half signs, wrong colours) for which the network learns to be unsure |

| | First training | Final training |
|---|---|---|
| Data | 33,359 signs for training, 5,850 for validation | the same, half of each batch with tilt, light, glare and blur defects |
| Length and optimiser | 60 epochs, batch 256, AdamW, one-cycle up to 4e-3 | the same |
| Best validation accuracy | 99.85 % | 99.62 % (the training is harder) |
| GTSRB test set, FP32 on the PC | 99.56 % | **99.78 %** |
| GTSRB test set, INT8 on the board | 99.55 % | **99.73 %** |

![Signs given the right name for each defect, with the classifier trained without and with the defects](docs/figures/classifier_defects.png)

*FP32 on the PC, 12,630 test signs. The largest gain is on tilted signs. Clean signs lose half a point, because the stricter classifier
answers "Unknown" a little more often.*

### How a name is decided

```mermaid
flowchart LR
    A["Sign found<br/>by the detector"] --> B{"classifier sure?<br/>(0.5 or more)"}
    B -->|yes| C["vote for this name"]
    B -->|no| D["unknown"]
    C --> E{"3 sightings, and<br/>60 % of the votes?"}
    E -->|yes| F["name shown"]
    E -->|no| G["nothing shown yet"]
    D --> H{"6 sightings over 0.5 s,<br/>detector sure (0.7),<br/>box large enough?"}
    H -->|yes| I["Unknown sign shown"]
    H -->|no| G
```

A separate network was trained without 6 of the 43 classes, to see what happens with signs never learned. With the threshold that keeps 99 % of the known validation
signs, **88.8 % of the never-seen signs were rejected** (AUROC 0.989,
[file](results/training/classifier_train_holdout.json)).

---

## 6. From the trained networks to the DPU

```mermaid
flowchart LR
    subgraph PC1["PC, PyTorch"]
        D["GTSDB, GTSRB"] --> T["training"] --> E["export<br/>weights as plain arrays,<br/>outputs compared"]
        D --> K["calibration set<br/>200 scenes, 1,000 signs"]
    end
    subgraph DOCK["Docker, Vitis AI 2.5"]
        Q["quantizer<br/>FP32 to INT8"] --> C["compiler vai_c_xir<br/>for the B1600 DPU"]
    end
    subgraph BRD["Board"]
        X["detector.xmodel<br/>classifier.xmodel"]
    end
    E --> Q
    K --> Q
    C --> X
```

| Step | Detail |
|---|---|
| Export | the Vitis AI 2.5 container has Python 3.7 and cannot run Ultralytics 8.3. The detector is rebuilt in plain PyTorch ([`detector_net.py`](deploy/detector_net.py)), and its outputs must match the original within 0.001 |
| Calibration | training data only, prepared as on the board. Half of it has close-ups and defects, like the training |
| Quantization | after training, weights and activations in INT8 |
| Compilation | with the fingerprint of the B1600 DPU ([`arch_b1600.json`](deploy/arch_b1600.json)) |
| Result | one DPU job per network |

| Deployed file | Size | MD5 |
|---|---|---|
| [`models/detector/detector.xmodel`](models/detector/detector.xmodel) | 3.4 MB | `6cc65759747b840d23a6a7febb7f9a3c` |
| [`models/classifier/classifier.xmodel`](models/classifier/classifier.xmodel) | 0.7 MB | `8433adb68b7925be78a47c9857d6fe58` |

| Cost of the conversion | First models, FP32 → INT8 | Final models, FP32 → INT8 |
|---|---|---|
| Detector mAP50 | 96.50 → 95.02 % | 95.66 → 94.76 % |
| Signs found | 95.29 → **90.58 %** | 95.84 → **95.01 %** |
| Classifier | 99.56 → 99.55 % | 99.78 → 99.73 % |
| Full system F1 | 96.73 → 94.19 % | 96.75 → **96.59 %** |

---

## 7. Accuracy

The test sets were never used for training, calibration or settings. A detection is right when its box overlaps a true sign with an IoU of 0.5 or more. "Full system"
also needs the right name. The detection threshold is 0.25.

| Test, INT8 on the board | Previous system | First models | **Final models** |
|---|---|---|---|
| **Detector**, GTSDB test (300 scenes, 361 signs): mAP50 | 88.90 % * | 95.02 % | **94.76 %** |
| mAP50-95 | 70.01 % * | 75.24 % | **74.41 %** |
| precision | 89.07 % | 93.70 % | **89.56 %** |
| recall (signs found) | 90.30 % | 90.58 % | **95.01 %** |
| F1 | 89.68 % | 92.11 % | **92.20 %** |
| **Full system**: precision | 88.80 % | 99.08 % | **99.13 %** |
| recall | 90.03 % | 89.75 % | **94.18 %** |
| F1 | 89.41 % | 94.19 % | **96.59 %** |
| false boxes, and how many are marked Unknown | 40, 0 | 22, 20 | **40, 38** |
| **Classifier**, GTSRB test (12,630 signs) | not measured | 99.55 % | **99.73 %** |
| **Close-ups** (300 pictures, 615 signs): found | not measured | 61.46 % | **95.28 %** |
| mAP50 | not measured | 66.54 % | **95.22 %** |
| **Tilted up to 35°**: right name / Unknown / wrong | not measured | 78.84 / 20.90 / 0.26 % | **96.06 / 3.86 / 0.08 %** |
| **Tilt, light and glare defects**: right / Unknown / wrong | not measured | 77.33 / 21.51 / 1.16 % | **91.74 / 7.57 / 0.69 %** |
| Background crops rejected, AUROC | not measured | 100 %, 0.9998 | **99.97 %, 0.9993** |

\* The previous system only gave its boxes above 0.25, so its mAP is a lower bound.

* The final detector finds more signs and also draws more false boxes, but the classifier marks 38 of these 40 as Unknown.
* GTSDB's test set has 361 signs, so one sign is 0.28 %. Differences under about 1 % are within noise.
* The close-ups and the defects are composed with the same kind of code as in training, on other signs and other scenes. These results are therefore optimistic.

![Four road scenes of the test set with the signs found and named](docs/figures/detections.jpg)

*Scenes of the GTSDB test set, enlarged around the signs, with the final models (FP32 on the PC).*

Files: [`results/accuracy/`](results/accuracy/).

---

## 8. Speed and delay

![Pictures per second at each step of the work, for recorded pictures and for 1080p pictures sent by the PC](docs/figures/speed_progress.png)

*Left: pictures in memory for the first two rows, a whole 720p video for the last two. The last row uses the final detector; with the same program and the
power-on memory settings the video ran at 38.2.*

| Live camera, 30 FPS | 720p | 896p | 1080p |
|---|---|---|---|
| Pictures analysed per second | 29 to 30 | 29.6 to 30 | 29 to 30 |
| JPEG decoding, per picture | 19 to 22 ms | 42 to 51 ms | 54 to 61 ms |
| Preparation | 4 ms | 27 to 30 ms | 13 to 14 ms |
| Detector on the DPU | 22 ms | 23 ms | 24 ms |
| New compression for the page | none | none | 13 to 20 ms |
| **Capture to result sent** | **240 ms** | **295 ms** | **315 ms** |

The camera sets the rate: the DPU alone could follow about 41 pictures per second. 896p takes longer to prepare than 1080p because 720p and
1080p are exact multiples of 640 pixels and have their own fast code.

![Time line of one 720p picture on the board, 240 ms in total](docs/figures/picture_timeline.png)

*Mean times; the fifth bar is the rest of the measured total.* The page then adds 50 to 90 ms to show the pictures at an even pace. From the
scene to the screen this gives an estimated 0.3 to 0.4 s.

| Energy, pictures in memory | Previous system | C++ engine, DPU polled | **C++ engine, DPU interrupt** |
|---|---|---|---|
| Pictures per second | 16.2 | 34.6 | **37.6** |
| Energy per picture | 396 mJ | 128.6 mJ | **112.1 mJ** |

Files: [`results/speed/`](results/speed/).

---

## 9. Tests

Run on the real board over the USB data cable, or on a PC when it says so. During the camera tests only numbers were read: no camera
picture was looked at or saved.

| Test | Result | Script, result file |
|---|---|---|
| Unit tests of the tracker and the smoother (PC) | 16 of 16 pass | `tests/test_tracker.py`, `tests/test_smoother.py` |
| Accuracy on the board, INT8 | mAP50 94.76 %, F1 96.59 %, classifier 99.73 % | `evaluation/eval_board_defects.py`, `results/accuracy/final_models_board_int8.json` |
| Accuracy before conversion, FP32 (PC) | mAP50 95.66 %, classifier 99.78 % | `evaluation/eval_pc.py`, `results/accuracy/final_models_pc_fp32.json` |
| Classifier against seven kinds of pictures (PC) | tilt 35°: 79.5 → 95.8 % | `training/classifier/robust_test.py`, `results/accuracy/classifier_defects_pc.txt` |
| Signs never learned (PC) | 88.8 % rejected | `training/classifier/train.py --holdout`, `results/training/classifier_train_holdout.json` |
| Smoothing on labelled clips (PC) | flicker −92 %, false boxes −64 % | `results/accuracy/smoothing.json` |
| DPU interrupt against polling | +9 % pictures/s, −13 % energy, same detections | `results/speed/dpu_interrupt.txt` |
| USB cable, pictures prepared by the PC | 37.9 pictures/s, 0 damaged | `results/speed/usb_link.json` |
| Whole videos, every frame | 34 to 36 pictures/s at 720p, 22 at 1080p | `results/speed/videos_every_frame.txt` |
| Larger DPU (B2304) | +18 % for the DPU alone, whole videos not faster: not kept | `results/speed/dpu_interrupt.txt` |
| Memory settings, step by step | no stop over 20 ms, 38 → 41 pictures/s | `board/tools/investigation/`, `results/stability/hang_investigation.md` |
| **Camera at 30 FPS and DPU at full load** | no USB error, no stop, steady 30.0 FPS | `board/tools/investigation/camtest.sh`, same file |
| Every resolution and frame rate | no picture skipped by the board | `board/tools/investigation/losstest.sh`, `results/camera/camera.md` |
| Automatic against manual exposure | 65 against 0 damaged packets in 15 s | `results/camera/camera.md` |
| Camera's JPEG against a new compression, 28 runs | sharper and faster up to 896p | `pc/cam_client.py`, `results/camera/camera.md` |
| Engine kept off CPU core 0, or at lower priority | no reliable gain: not kept | `board/tools/investigation/abtest.sh`, `results/stability/cpu_core_test.txt` |
| Engine fed by the PC, 1080p | 36.7 to 37.0 pictures/s | `tests/engine_speed.py`, `results/speed/live_camera.md` |
| Light control (simulation, PC) | reacts in 1.7 to 2.8 s, stays still in a steady room | `tests/light_simulation.js`, `results/camera/light_simulation.txt` |
| Page with the real board | 29 to 30 FPS at 720p, 896p and 1080p, no script error | `results/camera/camera.md` |
| Page in three browser engines (Gecko, WebKit, Blink), with a simulated board (PC) | 30 FPS, no script error | `tests/page_test.py` |

---

## 10. Run it

The trained and compiled models are in the repository: nothing has to be trained to run the application.

### What you need

| | |
|---|---|
| Board | Ultra96-V2 with its power supply, and an SD card |
| SD card image | [PYNQ 3.0.1 for the Ultra96-V2](https://github.com/Avnet/Ultra96-PYNQ/releases/tag/v3.0.1): file `Ultra96v2-3.0.1.7z`, 1.4 GB |
| Flashing software | [balenaEtcher](https://etcher.balena.io/), on the PC |
| DPU package on the board | [PYNQ-DPU 2.5.1](https://github.com/Xilinx/DPU-PYNQ/tree/v2.5.1) |
| Camera | Logitech C920e, on the board's USB port |
| PC | a recent browser, `ssh` and `scp`, and a micro-USB **data** cable to the board |

### Install

1. Unpack the image, then flash it to the SD card with [balenaEtcher](https://etcher.balena.io/): *Flash from file*, *Select target*, *Flash!* Put the card
   in the board, start it and connect the data cable: the board answers at `192.168.3.1`.

2. On the board, as root, install the DPU package if it is not there yet. The board needs Internet access for this step:

   ```bash
   . /etc/profile.d/xrt_setup.sh && . /etc/profile.d/pynq_venv.sh
   pip3 install pynq-dpu==2.5.1 --no-build-isolation
   ```

3. From the PC, in the folder of this repository, copy the program and the models:

   ```bash
   scp -r board xilinx@192.168.3.1:/tmp/tsr_test
   scp models/detector/detector.xmodel models/classifier/classifier.xmodel xilinx@192.168.3.1:/tmp/
   ```

4. On the board, as root (`ssh xilinx@192.168.3.1`, then `sudo -i`), build and install:

   ```bash
   mv /tmp/tsr_test /root/tsr_test && chown -R root:root /root/tsr_test && cd /root/tsr_test
   mkdir -p models build && mv /tmp/detector.xmodel /tmp/classifier.xmodel models/
   chmod +x *.sh tools/*.sh overlay/*.sh
   cd build && cmake .. && make && cd ..

   cp tsr-camera.service /etc/systemd/system/
   systemctl daemon-reload
   systemctl enable --now tsr-camera
   ```

The folder must be `/root/tsr_test`: the service and the test tools use this path.

### Use

1. Plug the camera into the board and the data cable into the PC, then power the board on. The application starts by itself.
2. After about 90 s, open **`http://192.168.3.1:8100`** in a browser.
3. Point the camera at a traffic sign: its box and its name appear on the picture.

| On the page | |
|---|---|
| Boxes | green with a name for a known sign, orange for "Unknown sign". The percentage is the agreement of the last pictures on that name |
| Resolution, frame rate | the mode in which the camera films. 720p at 30 FPS has the shortest delay; 1080p sees small or distant signs best |
| Save (key S), full screen (key F) | saves the current picture with its boxes; hides the controls |
| Signs seen | each sign with its picture, its name, and when it was seen |

One page at a time can use the camera: the newest one takes it.

### Check and repair

| Command on the board, as root | |
|---|---|
| `systemctl status tsr-camera` | state of the application (`restart` and `stop` also work) |
| `cat /root/tsr_test/engine.log` | what the engine says |
| `/root/tsr_test/tools/qos.sh show` | the memory settings in use |
| `grep zocl_cu /proc/interrupts` | the DPU's interrupts: the number goes up while it works |

| Problem | What to check |
|---|---|
| The page does not open | the data cable, 90 s after power-on, then the state of the service |
| "Camera not found" | the camera's plug on the board; `lsusb` must list `046d:08b6` |
| "another DPU program is running" in the log | stop that program, then restart the service |
| Many damaged pictures | the mains frequency. In countries with 60 Hz, add `Environment=TSR_MAINS_HZ=60` under `[Service]` in `tsr-camera.service` |

Three rules keep the board safe: never load the DPU while another DPU program runs, never stream the camera without `tools/qos.sh`, and leave the hardware
watchdog off, because it hung this board. `run.sh` takes care of the first two.

### Settings

| File | Setting | Value | Meaning |
|---|---|---|---|
| [`config.txt`](board/config.txt) | `conf` | 0.25 | detection threshold |
| | `iou` | 0.6 | overlap above which two boxes are the same sign |
| | `unknown_threshold` | 0.5 | under this confidence, the sign is unknown |
| [`smoother_camera.txt`](board/smoother_camera.txt) | `smoother.delay_s` | 0.15 | wait before a result is final |
| | `smoother.min_hits` | 3 | sightings needed to show a sign |
| | `smoother.unknown_score`, `unknown_side` | 0.7, 14 | "Unknown sign" only for a sure detection and a large enough box |

---

## 11. Train, convert and measure again

Only needed to change the models.

### Datasets and starting weights

| | Links | Content |
|---|---|---|
| **GTSDB** | [official page](https://benchmark.ini.rub.de/gtsdb_dataset.html), [archive](https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/published-archive.html) | 900 road scenes of 1360×800 pixels: 600 for training, 300 for the test |
| **GTSRB** | [official page](https://benchmark.ini.rub.de/gtsrb_dataset.html), [archive](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html), [Kaggle copy with the layout used here](https://www.kaggle.com/datasets/meowmeowmeowmeowmeow/gtsrb-german-traffic-sign) | 39,209 training and 12,630 test pictures of signs, 43 classes |
| **YOLOv5nu weights** | [`yolov5nu.pt`](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov5nu.pt) | trained on COCO |

Put them in the folder of this repository. Git ignores these two folders:

```
├── DataSets/GTSDB/   Train/{images,labels}   Test/{images,labels}
├── DataSets/GTSRB/   Train/  Test/  Meta/  Train.csv  Test.csv  Meta.csv
└── work/             yolov5nu.pt, and everything the scripts write
```

If the datasets are somewhere else, `TSR_DATA=<folder>` tells the scripts where `DataSets/` and `work/yolov5nu.pt` are.

The GTSDB copy used here has its scenes in JPEG and its labels in YOLO format (`class x y w h`); the official archive has PPM pictures and one text file. Two
points to know:

* The training labels of that copy keep one box per picture (506 of the 852 signs). The training therefore reads the official annotations, included here:
  [`gtsdb_train_gt.txt`](training/detector/gtsdb_train_gt.txt).
* Its test labels number the classes in alphabetical order (0, 1, 10, 11…). `TEST_CLASS` in [`common.py`](evaluation/common.py) converts them. With labels that use
  the official numbers, this conversion must be removed.

### PC setup

```bash
python -m venv .venv                      # Python 3.11, then activate it
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

The conversion needs [Docker](https://www.docker.com/) and the Vitis AI container: `docker pull xilinx/vitis-ai:2.5.0` ([Docker Hub](https://hub.docker.com/r/xilinx/vitis-ai)).

### Train and convert

```bash
python training/detector/prepare_data.py                             # 1. one-class dataset
python training/detector/train.py --arch c3relu_a                    # 2. detector, first training
python training/detector/make_closeups.py work/closeups              # 3. composed close-ups
python training/detector/finetune_closeups.py work/detect/c3relu_a/weights/best.pt work/closeups/data.yaml work/detect 40
                                                                     # 4. detector, second training
python training/classifier/train.py --robust                         # 5. classifier
python deploy/export_detector.py closeups                            # 6. weights as plain arrays, outputs checked
cp work/classifier/final.npz models/classifier/classifier.npz
python deploy/make_calibration.py work/calib.npz work/closeups       # 7. calibration data
docker run --rm -v "<this folder>:/ws" --entrypoint bash xilinx/vitis-ai:2.5.0 /ws/deploy/build.sh detector    # 8. INT8
docker run --rm -v "<this folder>:/ws" --entrypoint bash xilinx/vitis-ai:2.5.0 /ws/deploy/build.sh classifier
```

Copy the two new `.xmodel` files to `/root/tsr_test/models/` on the board, then run `systemctl restart tsr-camera`.

### Measure

```bash
python -m unittest discover tests                                    # 16 unit tests
python evaluation/eval_pc.py                                         # FP32 accuracy, needs a GPU
python evaluation/plot_training.py                                   # training curves
python docs/make_charts.py                                           # charts of this page, from results/

# INT8 accuracy. First on the board, as root:
#   systemctl stop tsr-camera; cd /root/tsr_test; CONFIG=config_eval.txt ./run.sh serve
python evaluation/eval_board_defects.py work/closeups out.json

# live camera, numbers only (close the page first)
python pc/cam_client.py 60 1280 720 30 view=0
```

---

## 12. Structure of the repository

```
├── board/                      everything that runs on the board (copied to /root/tsr_test)
│   ├── src/                    the C++ program
│   ├── web/                    page server and page
│   ├── overlay/                connects the DPU's interrupt at run time
│   ├── tools/                  memory settings, camera and stability tests
│   │   └── investigation/      the scripts that led to the memory settings
│   ├── run.sh, web.sh          start the engine, start the application
│   ├── tsr-camera.service      start at power-on
│   ├── config*.txt             thresholds: application, accuracy test
│   ├── smoother*.txt           smoothing: video files, live camera
│   └── CMakeLists.txt
├── models/
│   ├── detector/               detector.xmodel (deployed), detector_best.pt, detector.npz, structure, checksum
│   └── classifier/             classifier.xmodel (deployed), classifier.pt, classifier.npz, checksum
├── training/
│   ├── detector/               data preparation, two architectures, training, close-ups, second training
│   └── classifier/             data, network, training, picture defects, test of each defect
├── deploy/                     export, calibration data, INT8 conversion, compilation
├── evaluation/                 metrics, accuracy on the PC and on the board, training curves
├── results/
│   ├── accuracy/               every accuracy file, from the previous system to the final models
│   ├── speed/                  live camera, video files, USB cable, energy, DPU interrupt
│   ├── stability/              the hang investigation, board stops, CPU core test
│   ├── camera/                 camera measurements, light simulation
│   └── training/               every epoch, setting and curve
├── tests/                      unit tests, page test, engine speed, light simulation
├── tsr/                        reference rules in Python: preparation, tracker, smoother, class names
├── pc/                         test clients for the board, source of the smoothing settings
├── docs/                       figures of this page and the scripts that draw them
└── requirements.txt            Python packages for the PC
```

<details><summary>The C++ program, file by file (<code>board/src/</code>)</summary>

| File | Content |
|---|---|
| `main.cpp` | the program `tsr` and its modes: `camera` (the application), `video`, `serve`, `stream`, `live` and `bench` (tests) |
| `camrun.hpp` | one live run: threads, messages, results |
| `camera.hpp` | the camera (V4L2): modes, exposure, capture, and the USB watch |
| `jpeg.hpp` | JPEG decoding and compression |
| `preprocess.hpp` | detector input and sign crops (NEON) |
| `dpu.hpp` | a network on the DPU, with its buffers |
| `postprocess.hpp` | boxes, overlap removal, classifier result |
| `smoother.hpp` | tracking and smoothing over time |
| `ws.hpp` | WebSocket server |
| `gate.hpp`, `queue.hpp`, `pool.hpp` | classifier jobs first, queue between threads, worker threads |
| `live.hpp`, `video.hpp`, `stream.hpp` | video files, and pictures sent by the PC |
| `keeper.hpp`, `power.hpp` | helpers of the earlier modes: memory keeper, power meter |

</details>

<details><summary>The board tools (<code>board/tools/</code>)</summary>

| File | Content |
|---|---|
| `qos.sh` | the memory settings: apply, `show`, `boot` (power-on values) |
| `regs.py`, `peek.py` | write or read the memory controller's registers, limited to known addresses |
| `cam_ctrl.py`, `cam_probe.py`, `cam_stream.py` | the camera alone |
| `enginetest.sh`, `guard.py` | the engine with a guard that stops the test at the first USB error |
| `freeze_probe.c` | detects the moments when the whole board stops |
| `investigation/phase1_qos.sh` to `phase5_urgent.sh` | the memory tests, in order |
| `investigation/camtest.sh`, `losstest.sh`, `abtest.sh`, `pl_probe.c` | camera with the DPU, camera losses, CPU cores, FPGA registers |

The `investigation/` scripts expect to be in `/root/tsr_test/tools/`, and most of them a 720p video at `/root/media/b720p30.mp4`. Several put the power-on memory
settings back when they end: restart the service after a test.

</details>

---

## 13. Limits

* **German signs only**, in daylight. Other countries, night, rain and snow were not measured. A few signs outside the 43 classes can still get a wrong name.
* **One camera model** was tested, the Logitech C920e. Its exposure steps are specific to it.
* **30 FPS is the camera's maximum**, and it usually delivers about 29. This also happens when the camera is alone on the board; the cause is not known.
* **1080p is shown at 960×540** on the page. The analysis uses the full picture.
* **One page at a time.**
* **Not tested:** long runs with the camera and the DPU at full load, and use in a moving car.
* The light control's reaction times come from a simulation, not from the real camera.

---

## 14. Links and references

| | |
|---|---|
| PYNQ image for the Ultra96-V2 | <https://github.com/Avnet/Ultra96-PYNQ/releases/tag/v3.0.1> |
| PYNQ | <https://www.pynq.io/> |
| DPU for PYNQ | <https://github.com/Xilinx/DPU-PYNQ/tree/v2.5.1> |
| Vitis AI 2.5 | <https://github.com/Xilinx/Vitis-AI/tree/2.5>, [user guide UG1414](https://docs.amd.com/r/2.5-English/ug1414-vitis-ai), [container](https://hub.docker.com/r/xilinx/vitis-ai) |
| Ultralytics YOLO | [YOLOv5](https://docs.ultralytics.com/models/yolov5/), [YOLOv8](https://docs.ultralytics.com/models/yolov8/) |
| GTSDB | S. Houben, J. Stallkamp, J. Salmen, M. Schlipsing, C. Igel. *Detection of Traffic Signs in Real-World Images: The German Traffic Sign Detection Benchmark.* IJCNN 2013. [Dataset](https://benchmark.ini.rub.de/gtsdb_dataset.html) |
| GTSRB | J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *Man vs. computer: Benchmarking machine learning algorithms for traffic sign recognition.* Neural Networks 32, 2012. [Dataset](https://benchmark.ini.rub.de/gtsrb_dataset.html) |

The example pictures on this page come from GTSDB and GTSRB. The detector is built with Ultralytics, which has its own license (AGPL-3.0).
