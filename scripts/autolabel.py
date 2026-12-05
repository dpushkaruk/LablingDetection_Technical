"""Grounding DINO (Base) pseudo-labels on 640 px tiles upscaled x2. Needs a CUDA GPU (I ran it on Kaggle T4 x2, ~17 s per 4K frame per GPU)
and `pip install transformers`. Run scripts/extract.py first. Output: data/labels_auto/dino/<frame>.txt, YOLO format + score."""
import argparse, os, threading, time
import cv2, numpy as np, pandas as pd, torch
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

TILE, OVERLAP, UPSCALE = 640, 0.2, 2
DINO_ID, PROMPT = "IDEA-Research/grounding-dino-base", "car . truck . bus . van ."
SAVE_THR, NMS_IOU, MERGE_IOS, MAX_BOX = 0.15, 0.5, 0.6, 0.8 * TILE

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--split", default="trainval", choices=["trainval", "eval"])
p.add_argument("--eval-steps", nargs="*", default=["13722965_2160_3840_30fps:5", "17845986:10"], help="eval: clip:k = every k-th listed frame")
p.add_argument("--batch", type=int, default=2)
args = p.parse_args()


def tile_origins(length):
    if length <= TILE:
        return [0]
    return list(range(0, length - TILE, int(TILE * (1 - OVERLAP)))) + [length - TILE]


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def merge(boxes):
    """NMS across tiles; a box cut by a tile border is joined with its other half from the neighbouring tile."""
    kept = []
    for b in sorted(boxes, key=lambda b: -b[4]):
        for k in kept:
            i = inter(k, b)
            if i / max(area(k) + area(b) - i, 1e-9) > NMS_IOU:
                break
            if (k[6] or b[6]) and k[5] != b[5] and i / max(min(area(k), area(b)), 1e-9) > MERGE_IOS:
                k[:4] = [min(k[0], b[0]), min(k[1], b[1]), max(k[2], b[2]), max(k[3], b[3])]
                k[6] = k[6] and b[6]
                break
        else:
            kept.append(list(b))
    return [k[:5] for k in kept]


def drop_groups(boxes):
    """Drop boxes that contain two or more smaller boxes (one box around a group of cars)."""
    return [b for b in boxes if sum(inter(b, o) / max(area(o), 1e-9) > 0.8 for o in boxes if o is not b and area(o) < area(b)) < 2]


frames = pd.read_csv(f"{args.data}/frames.csv", dtype={"clip": str})
if args.split == "trainval":
    todo = frames[frames.split.isin(["train", "val"])]
else:
    steps = {c: int(k) for c, k in (s.split(":") for s in args.eval_steps)}
    todo = pd.concat([g.iloc[::steps.get(c, 10)] for c, g in frames[frames.split == "eval"].groupby("clip")])
out_dir = f"{args.data}/labels_auto/dino"
os.makedirs(out_dir, exist_ok=True)
print(todo.groupby(["clip", "split"]).size().unstack(fill_value=0))

gpus = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
proc = AutoProcessor.from_pretrained(DINO_ID)
models = {d: AutoModelForZeroShotObjectDetection.from_pretrained(DINO_ID).to(d).eval() for d in gpus}
tokens = proc.tokenizer([PROMPT], return_tensors="pt")
special = torch.tensor(proc.tokenizer.convert_tokens_to_ids(["[CLS]", "[SEP]", "."]))
mean = torch.tensor(proc.image_processor.image_mean).view(1, 3, 1, 1)
std = torch.tensor(proc.image_processor.image_std).view(1, 3, 1, 1)


@torch.no_grad()
def run_dino(crops, device):
    x = torch.from_numpy(np.stack([c[:, :, ::-1] for c in crops])).to(device).permute(0, 3, 1, 2).float() / 255
    x = (torch.nn.functional.interpolate(x, scale_factor=UPSCALE, mode="bilinear", align_corners=False) - mean.to(device)) / std.to(device)
    t = {k: v.to(device).repeat(len(crops), 1) for k, v in tokens.items()}
    with torch.autocast("cuda", dtype=torch.float16):
        out = models[device](pixel_values=x, pixel_mask=torch.ones_like(x[:, 0], dtype=torch.long), **t)
    words = torch.zeros(out.logits.shape[0], out.logits.shape[-1], dtype=torch.bool, device=device)
    words[:, :t["input_ids"].shape[1]] = ~torch.isin(t["input_ids"], special.to(device))
    scores = out.logits.float().sigmoid().masked_fill(~words[:, None, :], 0).max(-1).values
    result = []
    for crop, sc, bx in zip(crops, scores.tolist(), out.pred_boxes.float().tolist()):
        h, w = crop.shape[:2]
        result.append([[(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, s]
                       for s, (cx, cy, bw, bh) in zip(sc, bx) if s >= SAVE_THR])
    return result


def label_frame(img, device):
    H, W = img.shape[:2]
    ts = [(x, y, img[y:y + TILE, x:x + TILE]) for y in tile_origins(H) for x in tile_origins(W)]
    boxes = []
    for i in range(0, len(ts), args.batch):
        chunk = ts[i:i + args.batch]
        for (x, y, crop), dets in zip(chunk, run_dino([c for _, _, c in chunk], device)):
            th, tw = crop.shape[:2]
            for b in dets:
                if max(b[2] - b[0], b[3] - b[1]) < MAX_BOX:
                    edge = (b[0] < 2 and x > 0) or (b[1] < 2 and y > 0) or (b[2] > tw - 2 and x + tw < W) or (b[3] > th - 2 and y + th < H)
                    boxes.append([b[0] + x, b[1] + y, b[2] + x, b[3] + y, b[4], (x, y), edge])
    return drop_groups(merge(boxes))


def work(k):
    part, t0 = todo.iloc[k::len(gpus)], time.time()
    for i, r in enumerate(part.itertuples()):
        path = f"{out_dir}/{r.name}.txt"
        if not os.path.exists(path):
            boxes = label_frame(cv2.imread(f"{args.data}/frames/{r.clip}/{r.name}.jpg"), gpus[k])
            with open(path, "w") as f:
                f.writelines(f"0 {(x1 + x2) / 2 / r.w:.6f} {(y1 + y2) / 2 / r.h:.6f} {(x2 - x1) / r.w:.6f} {(y2 - y1) / r.h:.6f} {s:.4f}\n" for x1, y1, x2, y2, s in boxes)
        if i % 10 == 0:
            print(f"gpu{k} {i}/{len(part)} {(time.time() - t0) / (i + 1):.1f} s/frame", flush=True)


threads = [threading.Thread(target=work, args=(k,)) for k in range(len(gpus))]
for t in threads:
    t.start()
for t in threads:
    t.join()
