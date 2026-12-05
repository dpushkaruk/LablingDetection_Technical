import glob, os, re
import cv2, numpy as np, pandas as pd

DATA, VIDEOS = "data", "dataset"  # dataset/train/*.mp4 and dataset/eval/*.mp4
TRAIN_FRAMES_PER_CLIP, VAL_SHARE, VAL_GAP_S, EVAL_FPS = 60, 0.2, 2, 10


def new_rows(path, clip, role):
    cap = cv2.VideoCapture(path)
    fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = max(1, round(fps / EVAL_FPS)) if role == "eval" else max(1, n // TRAIN_FRAMES_PER_CLIP)
    rows = pd.DataFrame([dict(name=f"{clip}_{i:06d}", clip=clip, role=role, frame=i, t=i / fps, fps=fps, step=step, w=w, h=h) for i in range(0, n, step)])
    val_start = rows.t.max() * (1 - VAL_SHARE)
    rows["split"] = np.select([rows.role == "eval", rows.t >= val_start, rows.t >= val_start - VAL_GAP_S], ["eval", "val", "gap"], "train")
    return rows


frames = pd.read_csv(f"{DATA}/frames.csv", dtype={"clip": str})
for path in sorted(glob.glob(f"{VIDEOS}/**/*.mp4", recursive=True)):
    clip = re.sub(r"\W", "", os.path.basename(path).split("-")[0].split(".")[0])
    if clip not in set(frames["clip"]):
        frames = pd.concat([frames, new_rows(path, clip, "eval" if "eval" in os.path.normpath(path).split(os.sep) else "train")], ignore_index=True)
        print("added to frames.csv:", clip)
    wanted = set(frames.frame[frames["clip"] == clip])
    os.makedirs(f"{DATA}/frames/{clip}", exist_ok=True)
    cap, idx, saved = cv2.VideoCapture(path), 0, 0
    while wanted and idx <= max(wanted):
        ok, img = cap.read()
        if not ok:
            break
        if idx in wanted and not os.path.exists(f"{DATA}/frames/{clip}/{clip}_{idx:06d}.jpg"):
            cv2.imwrite(f"{DATA}/frames/{clip}/{clip}_{idx:06d}.jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved += 1
        idx += 1
    print(clip, "new frames:", saved, "| listed:", len(wanted))
frames.to_csv(f"{DATA}/frames.csv", index=False)
print(frames.groupby(["clip", "split"]).size().unstack(fill_value=0))
