import argparse, math, os, sys, time
import cv2
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from detect import detect
from review import CAR_M, HFOV

COLORS = {"0-200": (0, 220, 0), "200-400": (0, 165, 255), ">400": (160, 160, 160)}

p = argparse.ArgumentParser()
p.add_argument("--input", required=True)
p.add_argument("--output", required=True)
p.add_argument("--weights", default="weights/best.pt")
p.add_argument("--conf", type=float, default=None, help="default: weights/best_conf.txt (picked on val)")
p.add_argument("--max-side", type=int, default=1920, help="output video size (detection always runs on the original resolution)")
p.add_argument("--seconds", type=float, default=None, help="process only the first N seconds")
p.add_argument("--step", type=int, default=1, help="process every k-th frame (output fps / k); 4K on CPU is ~3.5 s/frame")
p.add_argument("--device", default=None)
args = p.parse_args()

from ultralytics import YOLO
model = YOLO(args.weights)
conf = args.conf if args.conf is not None else float(open(os.path.splitext(args.weights)[0] + "_conf.txt").read())
cap = cv2.VideoCapture(args.input)
fps, n = cap.get(cv2.CAP_PROP_FPS), int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n = min(n, int(args.seconds * fps)) if args.seconds else n
s = min(1, args.max_side / max(w, h))
f_px = (max(w, h) / 2) / math.tan(math.radians(HFOV / 2))
os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
out = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps / args.step, (int(w * s), int(h * s)))
t0 = time.time()
for i in range(n):
    ok, img = cap.read()
    if not ok:
        break
    if i % args.step:
        continue
    boxes = detect(model, img, conf=conf, device=args.device)
    img = cv2.resize(img, (int(w * s), int(h * s)))
    count = dict.fromkeys(COLORS, 0)
    for x1, y1, x2, y2, sc in boxes:
        d = CAR_M * f_px / max(x2 - x1, y2 - y1)
        b = "0-200" if d < 200 else "200-400" if d < 400 else ">400"
        count[b] += 1
        cv2.rectangle(img, (int(x1 * s), int(y1 * s)), (int(x2 * s), int(y2 * s)), COLORS[b], 2)
    text = f"vehicles  0-200 m: {count['0-200']}  200-400 m: {count['200-400']}  >400 m: {count['>400']}"
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 5)
    cv2.putText(img, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    out.write(img)
    if i % (30 * args.step) == 0:
        print(f"{i}/{n} frames, {(time.time() - t0) / (i + 1):.2f} s/frame", flush=True)
out.release()
print("saved", args.output)
