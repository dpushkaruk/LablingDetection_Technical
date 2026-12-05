import argparse, os, random, re, sys
import cv2, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import fuse, read_boxes

TILE, OVERLAP, EMPTY_KEEP = 640, 0.2, 0.15

p = argparse.ArgumentParser()
p.add_argument("--data", default="data")
p.add_argument("--frames", default="data/frames")
p.add_argument("--videos", default=None)
p.add_argument("--auto", nargs="*", default=[])
p.add_argument("--cfg", default="configs/vehicle-p2p4-yolo26.yaml")
p.add_argument("--weights", default="yolo26n.pt")
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--batch", type=int, default=32)
p.add_argument("--name", default="run")
p.add_argument("--out", default="runs")
p.add_argument("--fp32", action="store_true")
p.add_argument("--prep-only", action="store_true")
p.add_argument("--tiles", default=None, help="tile set name (default = run name); reused if already built")
p.add_argument("--device", default=None)
p.add_argument("--aug", default="", help="override train args, e.g. scale=0.9,mixup=0.1,multi_scale=0.5")
p.add_argument("--lr0", type=float, default=None, help="set -> AdamW with this lr (fine-tune stage); default = ultralytics auto")
args = p.parse_args()


def tile_origins(length):
    if length <= TILE:
        return [0]
    return list(range(0, length - TILE, int(TILE * (1 - OVERLAP)))) + [length - TILE]


def frame_boxes(r):
    path = f"{args.data}/labels/{r.name}.txt"
    if os.path.exists(path):
        return [b[:4] + [b[5]] for b in read_boxes(path, r.w, r.h)], "manual"
    per_model = {}
    for m in args.auto:
        path = f"{args.data}/labels_auto/{m}/{r.name}.txt"
        if os.path.exists(path):
            per_model[m] = read_boxes(path, r.w, r.h)
    if per_model:
        return [g["box"] + [0 if g["sure"] else 1] for g in fuse(per_model)], "auto"
    return None, None


def extract(rows):
    for path in [os.path.join(d, f) for d, _, fs in os.walk(args.videos) for f in fs if f.endswith(".mp4")]:
        clip = re.sub(r"\W", "", os.path.basename(path).split("-")[0].split(".")[0])
        wanted = {r.frame for r in rows.itertuples() if r.clip == clip and not os.path.exists(f"{args.frames}/{clip}/{r.name}.jpg")}
        os.makedirs(f"{args.frames}/{clip}", exist_ok=True)
        cap, idx = cv2.VideoCapture(path), 0
        while wanted and idx <= max(wanted):
            ok, img = cap.read()
            if not ok:
                break
            if idx in wanted:
                cv2.imwrite(f"{args.frames}/{clip}/{clip}_{idx:06d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            idx += 1


def write_tiles(r, boxes, split, root, rng):
    img, out = cv2.imread(f"{args.frames}/{r.clip}/{r.name}.jpg"), []
    h, w = img.shape[:2]
    for y in tile_origins(h):
        for x in tile_origins(w):
            crop, keep = img[y:y + TILE, x:x + TILE].copy(), []
            for b in boxes:
                c = [max(b[0] - x, 0), max(b[1] - y, 0), min(b[2] - x, TILE), min(b[3] - y, TILE)]
                if c[2] <= c[0] or c[3] <= c[1]:
                    continue
                if b[4] == 1 or (c[2] - c[0]) * (c[3] - c[1]) < 0.5 * (b[2] - b[0]) * (b[3] - b[1]):
                    crop[int(c[1]):int(c[3]), int(c[0]):int(c[2])] = 114
                else:
                    keep.append(c)
            if not keep and rng.random() > EMPTY_KEEP:
                continue
            stem = f"{root}/images/{split}/{r.name}_{x}_{y}"
            cv2.imwrite(f"{stem}.jpg", crop)
            with open(stem.replace("/images/", "/labels/") + ".txt", "w") as f:
                f.writelines(f"0 {(c[0] + c[2]) / 2 / TILE:.6f} {(c[1] + c[3]) / 2 / TILE:.6f} {(c[2] - c[0]) / TILE:.6f} {(c[3] - c[1]) / TILE:.6f}\n" for c in keep)
            out.append(f"{stem}.jpg")
    return out


frames = pd.read_csv(f"{args.data}/frames.csv", dtype={"clip": str})
frames = frames[frames.split.isin(["train", "val"])].set_index("name", drop=False)
root = os.path.abspath(f"{args.out}/{args.tiles or args.name}_tiles")
if os.path.exists(f"{root}/data.yaml"):
    print("reusing tiles", root)
else:
    labeled = [(r, *frame_boxes(r)) for r in frames.itertuples()]
    labeled = [(r, b, src) for r, b, src in labeled if b is not None]
    if args.videos:
        extract(frames.loc[[r.name for r, _, _ in labeled]])
    for split in ["train", "val"]:
        os.makedirs(f"{root}/images/{split}", exist_ok=True)
        os.makedirs(f"{root}/labels/{split}", exist_ok=True)
    rng, tiles, stats = random.Random(0), {"train": {}, "val": {}}, []
    for r, boxes, src in labeled:
        tiles[r.split].setdefault(r.clip, []).extend(write_tiles(r, boxes, r.split, root, rng))
        stats.append(dict(clip=r.clip, split=r.split, source=src, boxes=sum(b[4] == 0 for b in boxes)))
    print(pd.DataFrame(stats).groupby(["clip", "split", "source"]).agg(frames=("boxes", "size"), boxes=("boxes", "sum")))
    most = max(len(t) for t in tiles["train"].values())
    train_list = [p for t in tiles["train"].values() for p in t * max(1, round(most / len(t)))]
    print({c: (len(t), max(1, round(most / len(t)))) for c, t in tiles["train"].items()}, "train tiles after balancing:", len(train_list))
    with open(f"{root}/train.txt", "w") as f:
        f.write("\n".join(train_list))
    with open(f"{root}/data.yaml", "w") as f:
        f.write(f"path: {root}\ntrain: train.txt\nval: images/val\nnames:\n  0: vehicle\n")

if args.prep_only:
    sys.exit()
from ultralytics import YOLO
model = YOLO(args.cfg).load(args.weights) if args.weights != "none" else YOLO(args.cfg)
print("params:", sum(q.numel() for q in model.model.parameters()))
opt = dict(optimizer="AdamW", lr0=args.lr0, warmup_epochs=0) if args.lr0 else {}
aug = dict(mosaic=1.0, close_mosaic=10, flipud=0.5, fliplr=0.5, degrees=0, scale=0.5, translate=0.1, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4)
aug.update({k: float(v) for k, v in (kv.split("=") for kv in args.aug.split(",") if kv)})
print("augmentations:", aug)
model.train(**opt, **aug, data=f"{root}/data.yaml", imgsz=TILE, epochs=args.epochs, batch=args.batch, amp=not args.fp32, single_cls=True,
            patience=20, plots=True, device=args.device, project=os.path.abspath(args.out), name=args.name, exist_ok=True)
