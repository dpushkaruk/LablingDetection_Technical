# Aerial vehicle detector (< 500k parameters)

A tiny detector for vehicles in drone video: frames from Pexels clips -> model-labels by Grounding DINO ->
gold self-labeled frames in Label Studio → YOLO11-based detector with **444,431 parameters** -> trained on 640 px tiles through two stage training algorithm -> evaluation on held-out clips, split by distance (0–200 m / 200–400 m).

**Evaluation Results @IoU 0.5:** the detector finds **43% of vehicles at 0–200 m and 43% at 200–400 m** (precision 0.48 / 0.82). On the validation split (same scenes as training, 2 second buffer from training) it finds 69% / 71% at precision 0.80 / 0.79.
The huge gap is caused by a domain and scale gap.

## Repository

```
├── predict_video.py
├── requirements.txt
├── scripts/          # extract, autolabel, review, train, detect, evaluate
├── notebooks/        # Kaggle GPU runs
├── configs/          # model + Label Studio configs
├── data/             # frames.csv, hand-corrected labels, raw DINO labels, edit counts
├── weights/          # best.pt, best_conf.txt
├── results/          # metrics csv
├── examples/
│   ├── predictions/  # model on the eval clips
│   └── vs_labels/    # model vs my labels (videos + frames/)
└── EXPERIMENTS.md    # YOLO comparisons
```
`vs_labels`: green = my label, blue = model hit, red = false alarm, grey = ignore.

## Quick start (Python 3.12)

```bash
git clone https://github.com/dpushkaruk/LablingDetection_Technical
cd LablingDetection_Technical
python -m venv .venv
```
Activate the environment: `.venv\Scripts\activate` (Windows) or `source .venv/bin/activate` (macOS / Linux), then
```bash
pip install -r requirements.txt
```

**Run the detector on any drone video** (4K on CPU: ~2.7 s per frame; `--step 3` processes every 3rd frame):
```bash
python predict_video.py --input my_clip.mp4 --output my_clip_boxes.mp4 --step 3
```

**Reproduce the evaluation.** Download the clips from the [Data](#data) table in the highest resolution, keep the Pexels file names,
and put the four training clips into `dataset/train/` and the two eval clips into `dataset/eval/`. Then:
```bash
python scripts/extract.py
python scripts/evaluate.py --split val
python scripts/evaluate.py --split eval --video runs/vs_labels
```
Metrics go to `runs/`. A different OpenCV build can shift the numbers by ~1 point.

**Retrain** (GPU; I used Kaggle, see `notebooks/kaggle/train.ipynb`):
```bash
python scripts/train.py --auto dino --tiles mixed --cfg configs/vehicle-p2p4-yolo11.yaml --weights yolo11n.pt --epochs 40 --aug scale=0.9,multi_scale=0.5,hsv_s=0.7,hsv_v=0.6,mixup=0.1,translate=0.2 --name s1
python scripts/train.py --auto --tiles gold --cfg configs/vehicle-p2p4-yolo11.yaml --weights runs/s1/weights/best.pt --epochs 30 --lr0 0.0005 --aug scale=0.9,multi_scale=0.5,hsv_s=0.7,hsv_v=0.6,mixup=0.1,translate=0.2 --name s2
```

## Data

| role | Pexels | scene | resolution |
|---|---|---|---|
| train + val | [8968356](https://www.pexels.com/video/8968356/) | highway interchange | 1080p |
| train + val | [5382494](https://www.pexels.com/video/5382494/) | rural highway | 4K |
| train + val | [8457857](https://www.pexels.com/video/8457857/) | highway, top-down | 4K |
| train + val | [3405804](https://www.pexels.com/video/3405804/) | urban intersection | 4K |
| eval | [32179597](https://www.pexels.com/video/32179597/) (file `13722965_…`) | road, top-down, low altitude | 4K vertical |
| eval | [17845986](https://www.pexels.com/video/17845986/) | dense Asian city street | 4K vertical |

~60 frames sampled uniformly per training clip, as **consecutive frames are highly correlated**.
The last 20% of each clip is val, the 2 s before it dropped (every scene and both bands are in val).

The task's eval clip has only 4 vehicles at 200–400 m, so I added 17845986 video for the evaluation part. Eval frames are hand-labeled at 2 fps and 1 fps.

## Labels

**Policy:** `vehicle` = car, van, truck, bus, motorcycle, tuk-tuk, bicycle.
Parked ones count, truck + trailer = one box. 
**Pipeline:** Grounding DINO Base on 640 px tiles ×2 -> Label Studio pseudo-labels (≥ 0.35 threshold `vehicle`, 0.2–0.35 `suspect`) -> self-corrected gold labels. Edits counted by IoU matching against the pre-labels:

| set | frames | final vehicles | kept | fixed | removed | added |
|---|---|---|---|---|---|---|
| train + val | 59 | 2,220 | 1,799 | 205 | 1,066 | 216 |
| eval 17845986 | 17 | 2,385 | 1,847 | 142 | 463 | 396 |
| eval 13722965 | 62 | 184 | 5 | 26 | 375 | 153 |

**Labeler choice** Grounding DINO 0.78 recall / 0.79 precision (12 hand-corrected val frames; COCO YOLO11x: 0.31 / 0.67)
**Eval GT is fully hand-reviewed**, every box, with a search for misses (549 vehicles added by hand).

## Training

**Architecture** (`configs/vehicle-p2p4-yolo11.yaml`): 
**444,431 parameters**

A YOLO model looks for objects on several grids of different coarseness, called P-levels. P2 grid covers 4X4 pixels of the input, P3 8×8 pixels , on P4 16×16, on P5 32×32. Coarse levels are good for big objects, fine levels for small ones. Vehicles are small: on a 4K frame a car is ~62 px at 200 m and ~31 px at 400 m. Therefore: I removed P5, as a far car fits into a single P5 cell, so that level barely sees it. P5 is also the heaviest part of YOLO11n: 1.81M of its 2.62M parameters (69%). Removing it is how the model gets under 500k without making the small-object layers thinner.

For finding far cars I added P2. It costs only ~18k parameters. YOLO11n up to P4 part was kept, 310k parameters, pretrained weights from yolo11n.pt, and on top of it trained a small new neck and a one-class head.

Without P5 the model never looks at large regions at once, so vehicles that are very close (hundreds of pixels, clip 13722965) are seen in pieces.

**Data:** 640 tiles of the original frame, 20% overlap.
**Two stages training:**
40 epochs on hand-labeled gold + DINO labels, then fine-tuning 30 epochs on the 47 corrected train frames only (lr 0.0005).
**Augmentations:** flips, mosaic, and for robustness to new scenes and closer vehicles: **zoom ±90%**, multi-scale 320–960, brightness / saturation jitter, mixup 0.1. 
**Threshold:** max F1 on val -> 0.35.

YOLO26-cut vs YOLO11-cut and the YOLO11x labeler: [EXPERIMENTS.md](EXPERIMENTS.md).

## Evaluation setup

- **Distance:** `d = 4.5 m · f_px / max(w, h)`, `f_px = (W_long / 2) / tan(35°)` 
(HFOV ≈ 70°)
4K: 200 m ≈ 62 px, 400 m ≈ 31 px.
Errors: unknown FOV, long vehicles read closer, foreshortened ones read farther.
- **Matching:** IoU ≥ 0.5, greedy by score. TP/FN by GT band, FP by prediction band, > 400 m are not counted.
- **FA/min** = FP · 60 / seconds covered by labeled frames (the task's `FP·60/N_frames` equals it only at 1 fps; both in `results/`).
- **TTFD:** GT linked into tracks. First TP time − first appearance, resolution 0.5–1 s. Tracks present at frame 0 are left-censored.

## Results

| eval, threshold 0.35 | GT | detection rate | precision | FA/min | AP50 | never detected (tracks) | median TTFD |
|---|---|---|---|---|---|---|---|
| 0–200 m | 1,008 | **0.43** | 0.48 | 592 | 0.39 | 40% | 0 s |
| 200–400 m | 974 | **0.43** | 0.82 | 113 | 0.52 | 44% | 0 s |

| per clip | 17845986, 0–200 m | 17845986, 200–400 m | 13722965, 0–200 m |
|---|---|---|---|
| detection rate / precision | 0.49 / 0.80 | 0.43 / 0.88 | 0.12 / 0.05 |

1. **Scale gap (13722965):** most vehicles are 150–1,000 px, while training has almost none above 150 px, therefore the model fires on parts, signs and
a speed bump. Architecture tweaks helped far vehicles and hurt very close ones.
2. **Domain gap (17845986):** dense South-Asian street, tuk-tuks, haze. Precision is high, but recall drops due to the unseen vehicles during training and specific colors.
3. **Reference:** Grounding DINO on the same eval set: recall 0.80 / 0.69, precision 0.77 / 0.91 (eval GT started from its boxes). The small model learned well, but needs more varied data for the robustness.

Compute: 32 tiles per 4K frame (~140 GFLOPs); laptop CPU 46 ms per tile, 2.7 s per frame.

## What next

More varied scenes in training (dense cities, two-wheelers, different altitudes), more hand-labeled frames, backbone freeze while fine-tuning,
fine-tuning Grounding DINO for better pseudo-labels, full-fps eval labeling, k-fold validation over clips, tracking-based label QA,
other YOLO versions, active learning.

## What I decided not to do

- **Label with COCO YOLO:** finds only 31% of vehicles from above, too poor as a starting point; DINO was used instead.
- **Train Locally:** laptop doesn't have a GPU, PC has 1660s, decided to use cloud platforms to speed up the work
- **Train on Colab:** the A100 runtime did not work reliably, so all GPU work ran on Kaggle.
- **Label more frames:** no time left within the 8 hours; 138 frames were corrected by hand.

## Time and AI use

~8 hours. Claude Code wrote the code mostly and drafted the README.
System design, model architectures, training pipeline handled by myself. 
