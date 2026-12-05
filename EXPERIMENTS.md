# YOLO experiments

Val = 12 hand-corrected frames (end of each training clip), threshold picked on val per model.

## Detector: YOLO26-cut vs YOLO11-cut (detection rate / precision)

| model | params | 0–200 m | 200–400 m |
|---|---|---|---|
| YOLO26-cut, 1 stage, first 34 corrected frames | 485,886 | 0.70 / 0.74 | 0.62 / 0.77 |
| YOLO26-cut, 2 stages, extra augmentations | 485,886 | 0.69 / 0.75 | 0.68 / 0.77 |
| **YOLO11-cut, 2 stages, extra augmentations (shipped)** | 444,431 | 0.69 / 0.80 | 0.71 / 0.79 |

Both cuts are within noise; YOLO11-cut is smaller and trained ~1.4× faster on Kaggle T4.
On eval, YOLO26-cut with the same augmentations: 0.44 / 0.40 detection rate (`results/eval_metrics_y26cut_aug.csv`).

## Labeler: YOLO11x (recall / precision)

| labeler | recall | precision |
|---|---|---|
| YOLO11x, COCO weights | 0.31 | 0.67 |
| YOLO11x fine-tuned on 30 corrected train frames | 0.65 | 0.70 |
| Grounding DINO Base (used) | 0.78 | 0.79 |

Fine-tuning helped YOLO11x a lot but it still missed more vehicles than DINO, so DINO stayed the labeler.
On eval 13722965 its pre-labels were poor: 153 of 184 vehicles had to be added by hand.
