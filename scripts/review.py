import argparse, glob, json, math, os, random
import numpy as np, pandas as pd

DATA = "data"
HI = {"dino": 0.35, "yolo": 0.5, "yolo_ft": 0.5}
LO = 0.2
HFOV, CAR_M = 70, 4.5
LABELS = ["vehicle", "ignore", "suspect"]


def read_boxes(path, w, h):
    out = []
    for line in open(path):
        v = line.split()
        if v:
            cls, cx, cy, bw, bh = int(v[0]), *map(float, v[1:5])
            out.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, float(v[5]) if len(v) > 5 else 1.0, cls])
    return out


def area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def iou(a, b):
    inter = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter / max((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter, 1e-9)


def match(a, b, thr):
    pairs = sorted(((iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b)), reverse=True)
    used_a, used_b, out = set(), set(), []
    for v, i, j in pairs:
        if v < thr:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i), used_b.add(j), out.append((i, j, v))
    return out


def band(b, w, h):
    d = CAR_M * (max(w, h) / 2) / math.tan(math.radians(HFOV / 2)) / max(b[2] - b[0], b[3] - b[1])
    return "0-200" if d < 200 else "200-400" if d < 400 else ">400"


def fuse(per_model):
    groups = []
    for m, b in sorted(((m, b) for m, bs in per_model.items() for b in bs), key=lambda x: -x[1][4]):
        for g in groups:
            if iou(g["box"], b) > 0.5:
                g["models"].add(m)
                g["sure"] |= b[4] >= HI[m]
                break
        else:
            groups.append(dict(box=b[:4], score=b[4], models={m}, sure=b[4] >= HI[m]))
    return [g for g in groups if g["score"] >= LO]


def to_ls(b, label, w, h, score=1.0):
    return dict(from_name="box", to_name="img", type="rectanglelabels", original_width=w, original_height=h, score=score,
                value=dict(x=100 * b[0] / w, y=100 * b[1] / h, width=100 * (b[2] - b[0]) / w, height=100 * (b[3] - b[1]) / h,
                           rotation=0, rectanglelabels=[label]))


def load_frames():
    frames = pd.read_csv(f"{DATA}/frames.csv", dtype={"clip": str})
    return frames[frames.split != "gap"].set_index("name", drop=False)


def corrected_names():
    return sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{DATA}/labels/*.txt"))


def val_names():
    frames = load_frames()
    return set(frames.name[frames.split == "val"])


def holdout(round_name="round1"):
    first = {t["data"]["name"] for t in json.load(open(f"{DATA}/review/{round_name}.json"))}
    return sorted(n for n in corrected_names() if n in first and n not in val_names())[::5]


def prepare(args):
    frames, done, rows, tasks = load_frames(), set(corrected_names()), [], {}
    for r in frames.itertuples():
        paths = {m: f"{DATA}/labels_auto/{m}/{r.name}.txt" for m in args.models}
        per_model = {m: read_boxes(p, r.w, r.h) for m, p in paths.items() if os.path.exists(p)}
        if r.name in done or not per_model:
            continue
        groups = fuse(per_model)
        suspects = sum(not g["sure"] for g in groups)
        single = sum(len(g["models"]) < len(per_model) for g in groups) if len(per_model) > 1 else 0
        why = f"{r.split} | " + " ".join(f"{m}:{len(b)}" for m, b in per_model.items()) + f" | suspect:{suspects} one-model:{single}"
        result = [to_ls(g["box"], "vehicle" if g["sure"] else "suspect", r.w, r.h, g["score"]) for g in groups]
        tasks[r.name] = dict(data=dict(image=f"/data/local-files/?d=frames/{r.clip}/{r.name}.jpg", name=r.name, why=why),
                             predictions=[dict(model_version="+".join(per_model), result=result)])
        rows.append(dict(name=r.name, clip=r.clip, split=r.split, unc=suspects + single))
    rows = pd.DataFrame(rows)
    if args.mode == "eval":
        steps = dict(x.split(":") for x in args.steps)
        pick = [x for c, g in frames[frames.split == "eval"].groupby("clip") for x in g.name.iloc[::int(steps.get(c, 10))]]
    elif args.mode in ("first", "rest"):
        spread = lambda split, n: [x for _, g in frames[frames.split == split].groupby("clip") for x in g.name.iloc[np.linspace(0, len(g) - 1, min(n, len(g))).round().astype(int)]]
        pick = spread("train", args.per_clip) + spread("val", args.val_per_clip)
        if args.mode == "rest":
            rest = frames[frames.split.isin(["train", "val"]) & ~frames.name.isin(pick)].copy()
            rest["k"] = rest.groupby("clip").cumcount()
            pick = list(rest.sort_values(["k", "clip"]).name)
    else:
        rest = rows[rows.split != "eval"].sort_values("unc", ascending=False)
        top = list(rest.name[:args.top])
        others = list(rest.name[args.top:])
        pick = list(rows.name[rows.split == "eval"]) + top + random.Random(0).sample(others, int(len(others) * args.rand))
    pick = [n for n in pick if n in tasks]
    os.makedirs(f"{DATA}/review", exist_ok=True)
    json.dump([tasks[n] for n in pick], open(f"{DATA}/review/{args.out}.json", "w"))
    print(f"{len(pick)} tasks -> {DATA}/review/{args.out}.json")
    print(rows[rows.name.isin(pick)].groupby(["clip", "split"]).size().unstack(fill_value=0))


def collect(args):
    frames, tasks = load_frames(), {t["data"]["name"]: t for t in json.load(open(f"{DATA}/review/{args.tasks}.json"))}
    os.makedirs(f"{DATA}/labels", exist_ok=True)
    counts = dict(frames=0, kept=0, fixed=0, removed=0, added=0, suspect_to_vehicle=0, suspect_left=0)
    for t in json.load(open(args.export)):
        name, r = t["data"]["name"], frames.loc[t["data"]["name"]]
        if not t.get("annotations"):
            continue
        corr = [[v["x"] * r.w / 100, v["y"] * r.h / 100, (v["x"] + v["width"]) * r.w / 100, (v["y"] + v["height"]) * r.h / 100, 1.0,
                 LABELS.index((v.get("rectanglelabels") or ["ignore"])[0])] for v in (x["value"] for x in t["annotations"][-1]["result"] if x["type"] == "rectanglelabels")]
        counts["suspect_left"] += sum(b[5] == 2 for b in corr) * (name in tasks)
        corr = [list(b) for b in dict.fromkeys(tuple(round(v, 1) for v in b[:5]) + (min(b[5], 1),) for b in corr)]
        corr = [b for i, b in enumerate(corr) if not any(o[5] == b[5] == 0 and iou(o, b) > 0.6 and (area(o), j) < (area(b), i) for j, o in enumerate(corr) if j != i)]
        with open(f"{DATA}/labels/{name}.txt", "w") as f:
            for x1, y1, x2, y2, _, c in corr:
                f.write(f"{c} {(x1 + x2) / 2 / r.w:.6f} {(y1 + y2) / 2 / r.h:.6f} {(x2 - x1) / r.w:.6f} {(y2 - y1) / r.h:.6f}\n")
        if name not in tasks:
            continue
        auto = [[v["x"] * r.w / 100, v["y"] * r.h / 100, (v["x"] + v["width"]) * r.w / 100, (v["y"] + v["height"]) * r.h / 100, p["score"], v["rectanglelabels"][0]]
                for p in tasks[name]["predictions"][0]["result"] for v in [p["value"]]]
        veh, ign = [b for b in corr if b[5] == 0], [b for b in corr if b[5] == 1]
        pairs = match(auto, veh, 0.3)
        hit_ign = {i for i, _, _ in match(auto, ign, 0.3)}
        counts["frames"] += 1
        counts["kept"] += sum(v >= 0.85 for _, _, v in pairs)
        counts["fixed"] += sum(v < 0.85 for _, _, v in pairs)
        counts["suspect_to_vehicle"] += sum(auto[i][5] == "suspect" for i, _, _ in pairs)
        counts["removed"] += len(auto) - len(pairs) - len(hit_ign - {i for i, _, _ in pairs})
        counts["added"] += len(veh) - len(pairs)
    print(counts)
    with open(f"{DATA}/review/{args.tasks}_counts.json", "w") as f:
        json.dump(counts, f, indent=1, default=int)


def teacher(args):
    frames, names = load_frames(), holdout()
    rows = []
    for models in args.models:
        stat = {}
        for name in names:
            r = frames.loc[name]
            gt = read_boxes(f"{DATA}/labels/{name}.txt", r.w, r.h)
            paths = {m: f"{DATA}/labels_auto/{m}/{name}.txt" for m in models.split("+")}
            per_model = {m: read_boxes(p, r.w, r.h) for m, p in paths.items() if os.path.exists(p)}
            pred = [g["box"] for g in fuse(per_model) if g["sure"]]
            veh, ign = [b for b in gt if b[5] == 0], [b for b in gt if b[5] == 1]
            pairs = match(pred, veh, 0.5)
            hit_ign = {i for i, _, _ in match(pred, ign, 0.3)}
            for i, j, _ in pairs:
                stat.setdefault(band(veh[j], r.w, r.h), [0, 0, 0])[0] += 1
            for j in set(range(len(veh))) - {j for _, j, _ in pairs}:
                stat.setdefault(band(veh[j], r.w, r.h), [0, 0, 0])[1] += 1
            for i in set(range(len(pred))) - {i for i, _, _ in pairs} - hit_ign:
                stat.setdefault(band(pred[i], r.w, r.h), [0, 0, 0])[2] += 1
        for b, (tp, fn, fp) in sorted(stat.items()):
            rows.append(dict(teacher=models, band=b, tp=tp, fn=fn, fp=fp, recall=round(tp / max(tp + fn, 1), 3), precision=round(tp / max(tp + fp, 1), 3)))
    table = pd.DataFrame(rows)
    print(f"holdout frames: {len(names)}\n{table.to_string(index=False)}")
    table.to_csv(f"{DATA}/review/teacher_holdout.csv", index=False)


def calib(args):
    frames, rows = load_frames(), []
    for model in args.models:
        for thr in args.thr:
            stat = {}
            for name in corrected_names():
                r = frames.loc[name]
                path = f"{DATA}/labels_auto/{model}/{name}.txt"
                if not os.path.exists(path):
                    continue
                gt = read_boxes(f"{DATA}/labels/{name}.txt", r.w, r.h)
                veh, ign = [b for b in gt if b[5] == 0], [b for b in gt if b[5] == 1]
                pred = [b for b in read_boxes(path, r.w, r.h) if b[4] >= thr]
                pairs = match(pred, veh, 0.5)
                hit_ign = {i for i, _, _ in match(pred, ign, 0.3)}
                for _, j, _ in pairs:
                    stat.setdefault(band(veh[j], r.w, r.h), [0, 0, 0])[0] += 1
                for j in set(range(len(veh))) - {j for _, j, _ in pairs}:
                    stat.setdefault(band(veh[j], r.w, r.h), [0, 0, 0])[1] += 1
                for i in set(range(len(pred))) - {i for i, _, _ in pairs} - hit_ign:
                    stat.setdefault(band(pred[i], r.w, r.h), [0, 0, 0])[2] += 1
            for b, (tp, fn, fp) in sorted(stat.items()) + [("all", [sum(v[k] for v in stat.values()) for k in range(3)])]:
                rec, prec = tp / max(tp + fn, 1), tp / max(tp + fp, 1)
                rows.append(dict(model=model, thr=thr, band=b, tp=tp, fn=fn, fp=fp, recall=round(rec, 3), precision=round(prec, 3), f1=round(2 * rec * prec / max(rec + prec, 1e-9), 3)))
    table = pd.DataFrame(rows)
    table.to_csv(f"{DATA}/review/calib.csv", index=False)
    print(table[table.band == "all"].to_string(index=False))
    best = table[table.band == "all"].sort_values("f1").groupby("model").tail(1)
    print(table.merge(best[["model", "thr"]]).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("prepare")
    a.add_argument("--models", nargs="+", default=["dino"])
    a.add_argument("--mode", choices=["first", "rest", "eval", "uncertain"], default="first")
    a.add_argument("--steps", nargs="*", default=[], help="eval only: clip:k = every k-th labeled frame (default 10 = 1 fps)")
    a.add_argument("--per-clip", type=int, default=12)
    a.add_argument("--val-per-clip", type=int, default=4)
    a.add_argument("--top", type=int, default=40)
    a.add_argument("--rand", type=float, default=0.1)
    a.add_argument("--out", default="round1")
    a = sub.add_parser("collect")
    a.add_argument("--export", required=True)
    a.add_argument("--tasks", default="round1")
    a = sub.add_parser("teacher")
    a.add_argument("--models", nargs="+", default=["dino+yolo", "yolo_ft"])
    a = sub.add_parser("calib")
    a.add_argument("--models", nargs="+", default=["dino", "yolo"])
    a.add_argument("--thr", nargs="+", type=float, default=[0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6])
    args = p.parse_args()
    {"prepare": prepare, "collect": collect, "teacher": teacher, "calib": calib}[args.cmd](args)
