import cv2, torch, torchvision

TILE, OVERLAP = 640, 0.2
MIN_COARSE = 0.4 * TILE  # downscaled passes only add vehicles >= 256 px, which the full-resolution tiles cut into pieces


def tile_origins(length):
    if length <= TILE:
        return [0]
    return list(range(0, length - TILE, int(TILE * (1 - OVERLAP)))) + [length - TILE]


def area(b):
    return max((b[2] - b[0]) * (b[3] - b[1]), 1e-9)


def inter(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def run_tiles(model, img, conf, batch, device):
    h, w = img.shape[:2]
    origins = [(x, y) for y in tile_origins(h) for x in tile_origins(w)]
    out = []
    for i in range(0, len(origins), batch):
        chunk = origins[i:i + batch]
        res = model.predict([img[y:y + TILE, x:x + TILE] for x, y in chunk], imgsz=TILE, conf=conf, device=device, verbose=False)
        for (x, y), r in zip(chunk, res):
            out += [[b[0] + x, b[1] + y, b[2] + x, b[3] + y, s] for b, s in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
    return out


def detect(model, img, conf=0.05, batch=16, device=None, scales=(1.0,)):
    """Tiles of 640 at the original resolution; extra scales < 1 run the same tiling on a downscaled frame,
    so vehicles larger than a tile become the size the model was trained on."""
    boxes = []
    for s in scales:
        small = img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        found = [[v / s for v in b[:4]] + [b[4]] for b in run_tiles(model, small, conf, batch, device)]
        boxes += found if s == 1 else [b for b in found if max(b[2] - b[0], b[3] - b[1]) >= MIN_COARSE]
    if not boxes:
        return []
    t = torch.tensor(boxes, dtype=torch.float32)
    keep = torchvision.ops.nms(t[:, :4], t[:, 4], 0.5)
    boxes = t[keep].tolist()
    out = []
    for b in boxes:
        if not any(inter(b, k) / area(b) > 0.8 for k in out):
            out.append(b)
    if len(scales) > 1:
        out = [b for b in out if not any(inter(b, o) / area(b) > 0.8 and area(o) > 2 * area(b) and o[4] >= 0.5 * b[4] for o in out)]
    return out
