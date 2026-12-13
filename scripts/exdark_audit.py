"""Static data audit for the ExDark low-light competition kit.

Checks labels (format, bounds, degenerate boxes, duplicates, class balance)
and image quality (brightness, contrast, blur) without a GPU.

Usage: python exdark_audit.py <kit_root>
"""
from __future__ import annotations

import json
import math
import os
import sys
from collections import Counter, defaultdict

NAMES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup",
         "Dog", "Motorbike", "People", "Table"]


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax1, ay1, ax2, ay2 = ax - aw / 2, ay - ah / 2, ax + aw / 2, ay + ah / 2
    bx1, by1, bx2, by2 = bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def load_labels(lbdir):
    out = {}
    for fn in sorted(os.listdir(lbdir)):
        if not fn.endswith(".txt"):
            continue
        rows = []
        with open(os.path.join(lbdir, fn), encoding="utf-8") as f:
            for line in f:
                p = line.split()
                if len(p) != 5:
                    continue
                rows.append((int(p[0]), *map(float, p[1:])))
        out[os.path.splitext(fn)[0]] = rows
    return out


def image_stats(path):
    from PIL import Image
    import numpy as np
    im = Image.open(path)
    im.load()
    a = np.asarray(im.convert("L"), dtype=np.float32)
    gx = np.abs(np.diff(a, axis=1)).mean() if a.shape[1] > 1 else 0.0
    gy = np.abs(np.diff(a, axis=0)).mean() if a.shape[0] > 1 else 0.0
    return {
        "w": im.size[0], "h": im.size[1],
        "brightness": float(a.mean()),
        "contrast": float(a.std()),
        "sharpness": float(gx + gy),
    }


def main(root):
    res = {"kit": root, "splits": {}}
    for split in ("train", "val"):
        imgdir = os.path.join(root, "images", split)
        lbdir = os.path.join(root, "labels", split)
        labels = load_labels(lbdir)
        imgs = {os.path.splitext(f)[0] for f in os.listdir(imgdir)}
        missing_lbl = sorted(imgs - set(labels))
        orphan_lbl = sorted(set(labels) - imgs)
        cls = Counter()
        total = 0
        oob, tiny, flat, extreme, dup = [], [], [], [], []
        per_img = []
        for stem, rows in labels.items():
            per_img.append((stem, len(rows)))
            seen = []
            for c, x, y, w, h in rows:
                total += 1
                cls[c] += 1
                if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    oob.append((stem, c, round(x, 3), round(y, 3), round(w, 3), round(h, 3)))
                if w * h < 1e-4 or w < 0.005 or h < 0.005:
                    tiny.append((stem, c, round(w, 4), round(h, 4)))
                if w * h > 0.9:
                    flat.append((stem, c, round(w, 4), round(h, 4)))
                ar = w / h if h else 0
                if ar > 8 or (ar and ar < 1 / 8):
                    extreme.append((stem, c, round(ar, 2)))
                bx = (x, y, w, h)
                for (c2, bx2) in seen:
                    if c2 == c and iou(bx, bx2) > 0.9:
                        dup.append((stem, c, round(iou(bx, bx2), 3)))
                seen.append((c, bx))
        per_img.sort(key=lambda t: -t[1])
        # image quality (sample the worst offenders by brightness, full pass)
        q = []
        for stem in sorted(imgs):
            p = os.path.join(imgdir, stem + ".jpg")
            try:
                s = image_stats(p)
            except Exception as e:  # noqa: BLE001
                q.append({"stem": stem, "error": str(e)})
                continue
            s["stem"] = stem
            q.append(s)
        bright = sorted([s for s in q if "brightness" in s], key=lambda s: s["brightness"])
        sharp = sorted([s for s in q if "sharpness" in s], key=lambda s: s["sharpness"])
        res["splits"][split] = {
            "n_images": len(imgs), "n_label_files": len(labels),
            "missing_label_files": missing_lbl[:20],
            "orphan_label_files": orphan_lbl[:20],
            "n_boxes": total,
            "class_counts": {NAMES[c]: cls[c] for c in sorted(cls)},
            "out_of_bounds": oob[:30], "n_out_of_bounds": len(oob),
            "tiny_boxes": tiny[:30], "n_tiny_boxes": len(tiny),
            "flat_boxes": flat[:20], "n_flat_boxes": len(flat),
            "extreme_aspect": extreme[:30], "n_extreme_aspect": len(extreme),
            "duplicate_boxes": dup[:20], "n_duplicate_boxes": len(dup),
            "boxes_per_image_top": [{"stem": s, "boxes": n} for s, n in per_img[:10]],
            "brightness_mean": round(sum(s["brightness"] for s in q if "brightness" in s) / max(1, len(q)), 2),
            "darkest": [{"stem": s["stem"], "brightness": round(s["brightness"], 1)} for s in bright[:15]],
            "blurriest": [{"stem": s["stem"], "sharpness": round(s["sharpness"], 2)} for s in sharp[:15]],
            "image_sizes": dict(Counter(f"{s.get('w')}x{s.get('h')}" for s in q if "w" in s).most_common(10)),
        }
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
