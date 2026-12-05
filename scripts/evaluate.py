import argparse, math, os, sys
import cv2, numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from review import CAR_M, HFOV, band, iou, read_boxes

BANDS = ["0-200", "200-400"]

p = argparse.ArgumentParser()
p.add_argument("--weights", default="weights/best.pt")
p.add_argument("--split", default="val", choices=["val", "eval"])
p.add_argument("--conf", type=float, default=None, help="default: the threshold saved next to the weights (weights/best_conf.txt)")
p.add_argument("--pick-threshold", action="store_true", help="val only: pick the max-F1 threshold and save it next to the weights")
p.add_argument("--data", default="data")
p.add_argument("--out", default="runs")
p.add_argument("--device", default=None)
p.add_argument("--scales", default="1", help="inference scales, e.g. 1,0.5 (extra pass on a downscaled frame for large vehicles)")
p.add_argument("--vis", type=int, default=0, help="save this many frames with GT (green) and predictions (red = FP, blue = TP)")
p.add_argument("--video", default=None, help="folder: one video per clip of all labeled frames, GT vs predictions")
args = p.parse_args()

scales = tuple(float(v) for v in args.scales.split(","))
out = f"{args.out}/{os.path.splitext(os.path.basename(args.weights))[0]}_{args.split}" + ("" if scales == (1.0,) else "_s" + "-".join(args.scales.split(",")))
conf_file = os.path.splitext(args.weights)[0] + "_conf.txt"
frames = pd.read_csv(f"{args.data}/frames.csv", dtype={"clip": str}).set_index("name", drop=False)
names = sorted(n for n in (f[:-4] for f in os.listdir(f"{args.data}/labels")) if n in frames.index and frames.loc[n, "split"] == args.split)
print(len(names), args.split, "frames with hand-corrected labels")

os.makedirs(f"{out}/preds", exist_ok=True)
model, preds = None, {}
for i, n in enumerate(names):
    path = f"{out}/preds/{n}.txt"
    if not os.path.exists(path):
        if model is None:
            from ultralytics import YOLO
            from detect import detect
            model = YOLO(args.weights)
        r = frames.loc[n]
        boxes = detect(model, cv2.imread(f"{args.data}/frames/{r['clip']}/{n}.jpg"), device=args.device, scales=scales)
        np.savetxt(path, np.array(boxes).reshape(-1, 5), fmt="%.2f %.2f %.2f %.2f %.4f")
        print(f"{i + 1}/{len(names)} {n}: {len(boxes)} boxes", flush=True)
    preds[n] = np.loadtxt(path, ndmin=2).tolist()


def inside(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1])) / max((a[2] - a[0]) * (a[3] - a[1]), 1e-9)


def frame_result(n, thr, iou_thr=0.5):
    r = frames.loc[n]
    gt = read_boxes(f"{args.data}/labels/{n}.txt", r.w, r.h)
    veh, ign = [g for g in gt if g[5] == 0], [g for g in gt if g[5] == 1]
    gt_hit, res = [False] * len(veh), []
    for p in sorted((p for p in preds[n] if p[4] >= thr), key=lambda p: -p[4]):
        cand = [(iou(p, g), j) for j, g in enumerate(veh) if not gt_hit[j]]
        best, j = max(cand, default=(0, -1))
        if best >= iou_thr:
            gt_hit[j] = True
            res.append((p[4], "tp", band(veh[j], r.w, r.h)))
        elif any(inside(p, g) > 0.5 for g in ign) or any(iou(p, g) >= iou_thr for g in veh):
            continue
        else:
            res.append((p[4], "fp", band(p, r.w, r.h)))
    return veh, gt_hit, res


def counts(thr, subset=None):
    c = {b: dict(tp=0, fn=0, fp=0) for b in BANDS}
    for n in subset or names:
        r = frames.loc[n]
        veh, hit, res = frame_result(n, thr)
        for g, h in zip(veh, hit):
            if band(g, r.w, r.h) in c:
                c[band(g, r.w, r.h)]["tp" if h else "fn"] += 1
        for _, kind, b in res:
            if kind == "fp" and b in c:
                c[b]["fp"] += 1
    return c


def f1(c):
    tp, fn, fp = (sum(v[k] for v in c.values()) for k in ("tp", "fn", "fp"))
    return 2 * tp / max(2 * tp + fn + fp, 1)


def ap(b, subset=None):
    scored, npos = [], 0
    for n in subset or names:
        r = frames.loc[n]
        veh, _, res = frame_result(n, 0)
        npos += sum(band(g, r.w, r.h) == b for g in veh)
        scored += [(s, kind == "tp") for s, kind, pb in res if pb == b]
    scored.sort(key=lambda x: -x[0])
    tp = np.cumsum([t for _, t in scored])
    rec, prec = tp / max(npos, 1), tp / np.arange(1, len(scored) + 1)
    rec, prec = np.concatenate([[0], rec, [rec[-1] if len(rec) else 0]]), np.concatenate([[1], prec, [0]])
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(rec) * prec[1:]))


if args.pick_threshold and args.split == "val":
    sweep = {float(t): f1(counts(t)) for t in np.round(np.arange(0.05, 0.91, 0.05), 2)}
    args.conf = max(sweep, key=sweep.get)
    open(conf_file, "w").write(f"{args.conf}\n")
    print("threshold sweep (F1 over both bands):", {k: round(v, 3) for k, v in sweep.items()})
    print("picked", args.conf, "->", conf_file)
elif args.conf is None:
    args.conf = float(open(conf_file).read())

def band_rows(subset):
    c = counts(args.conf, subset)
    sec = sum(gaps[frames.loc[n, "clip"]] / frames.loc[n, "fps"] for n in subset)
    out = []
    for b in BANDS:
        tp, fn, fp = c[b]["tp"], c[b]["fn"], c[b]["fp"]
        out.append(dict(band=b, gt=tp + fn, tp=tp, fn=fn, fp=fp, detection_rate=round(tp / max(tp + fn, 1), 3), precision=round(tp / max(tp + fp, 1), 3),
                        fa_per_min=round(fp * 60 / sec, 1), fa_per_min_pdf_formula=round(fp * 60 / len(subset), 1), ap50=round(ap(b, subset), 3)))
    return out, sec


gaps = {}
for clip in {frames.loc[n, "clip"] for n in names}:
    idx = sorted(frames.loc[[n for n in names if frames.loc[n, "clip"] == clip], "frame"])
    gaps[clip] = float(np.median(np.diff(idx))) if len(idx) > 1 else float(frames[frames["clip"] == clip].step.iloc[0])
rows, seconds = band_rows(names)
by_clip = [dict(clip=clip, frames=len(sub), seconds=round(sec, 1), **row) for clip in sorted({frames.loc[n, "clip"] for n in names})
           for sub in [[n for n in names if frames.loc[n, "clip"] == clip]] for rs, sec in [band_rows(sub)] for row in rs]

if args.split == "eval":
    ttfd = {b: [] for b in BANDS}
    for clip in sorted({frames.loc[n, "clip"] for n in names}):
        seq = [n for n in names if frames.loc[n, "clip"] == clip]
        tracks, live = [], []
        for k, n in enumerate(seq):
            r = frames.loc[n]
            veh, hit, _ = frame_result(n, args.conf)
            f_px = (max(r.w, r.h) / 2) / math.tan(math.radians(HFOV / 2))
            pairs = sorted((math.dist(((g[0] + g[2]) / 2, (g[1] + g[3]) / 2), ((t["box"][0] + t["box"][2]) / 2, (t["box"][1] + t["box"][3]) / 2))
                            / max(g[2] - g[0], g[3] - g[1], 1), j, ti) for j, g in enumerate(veh) for ti, t in enumerate(live))
            used_g, used_t, nxt = set(), set(), []
            for d, j, ti in pairs:
                if d < 1.5 and j not in used_g and ti not in used_t:
                    used_g.add(j), used_t.add(ti)
                    live[ti]["box"] = veh[j]
                    live[ti]["obs"].append((r.t, CAR_M * f_px / max(veh[j][2] - veh[j][0], veh[j][3] - veh[j][1]), hit[j]))
                    nxt.append(live[ti])
            for j, g in enumerate(veh):
                if j not in used_g:
                    t = dict(box=g, start=k, obs=[(r.t, CAR_M * f_px / max(g[2] - g[0], g[3] - g[1]), hit[j])])
                    tracks.append(t), nxt.append(t)
            live = nxt
        for t in tracks:
            d = np.median([o[1] for o in t["obs"]])
            b = "0-200" if d < 200 else "200-400" if d < 400 else None
            if b:
                first = next((o[0] for o in t["obs"] if o[2]), None)
                ttfd[b].append(dict(censored=t["start"] == 0, missed=first is None, ttfd=None if first is None else first - t["obs"][0][0]))
    for row in rows:
        v = pd.DataFrame(ttfd[row["band"]])
        ok = v[~v.censored & ~v.missed] if len(v) else v
        row.update(objects=len(v), ttfd_median_s=round(float(ok.ttfd.median()), 2) if len(ok) else None,
                   left_censored=int(v.censored.sum()) if len(v) else 0, never_detected=round(float(v.missed.mean()), 3) if len(v) else None)

table = pd.DataFrame(rows)
table.to_csv(f"{out}/metrics.csv", index=False)
print(f"\n{args.weights} | {args.split} | {len(names)} frames, {seconds:.1f} s of video | conf {args.conf} | IoU 0.5")
print(table.to_string(index=False))
clip_table = pd.DataFrame(by_clip)
clip_table.to_csv(f"{out}/metrics_by_clip.csv", index=False)
print('\nper clip:')
print(clip_table.to_string(index=False))

def draw(n):
    r = frames.loc[n]
    img = cv2.imread(f"{args.data}/frames/{r['clip']}/{n}.jpg")
    gt = read_boxes(f"{args.data}/labels/{n}.txt", r.w, r.h)
    for g in gt:
        cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), (0, 200, 0) if g[5] == 0 else (160, 160, 160), 2)
    for p in preds[n]:
        if p[4] >= args.conf:
            tp = any(iou(p, g) >= 0.5 for g in gt if g[5] == 0)
            cv2.rectangle(img, (int(p[0]) - 3, int(p[1]) - 3), (int(p[2]) + 3, int(p[3]) + 3), (255, 120, 0) if tp else (0, 0, 255), 3)
    return img


clips = sorted({frames.loc[n, "clip"] for n in names})
if args.vis:
    os.makedirs(f"{out}/vis", exist_ok=True)
    k = max(1, args.vis // len(clips))
    for n in [x for c in clips for sub in [[n for n in names if frames.loc[n, "clip"] == c]] for x in sub[::max(1, len(sub) // k)][:k]]:
        cv2.imwrite(f"{out}/vis/{n}.jpg", draw(n), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("saved", f"{out}/vis")

if args.video:
    os.makedirs(args.video, exist_ok=True)
    legend = "green: my labels   blue: model hit   red: model false alarm   grey: ignore"
    for clip in clips:
        seq = [n for n in names if frames.loc[n, "clip"] == clip]
        r = frames.loc[seq[0]]
        s = min(1, 1920 / max(r.w, r.h))
        size = (int(r.w * s), int(r.h * s))
        vw = cv2.VideoWriter(f"{args.video}/{clip.split('_')[0]}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), r.fps / gaps[clip], size)
        for n in seq:
            img = cv2.resize(draw(n), size)
            for color, width in [((0, 0, 0), 5), ((255, 255, 255), 2)]:
                cv2.putText(img, legend, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, width)
            vw.write(img)
        vw.release()
    print("saved", args.video)
