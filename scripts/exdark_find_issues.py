"""exdark_find_issues.py 鈥?model-vs-GT diff to locate CONTENT-level data problems.

Static auditing found the labels are format-clean, so the only remaining
optimisation levers are content errors. This script runs the trained baseline
over a labelled split and flags four candidate problems:

  MISSING_LABEL  high-confidence prediction with no GT box anywhere near it
                 (the image contains an object nobody boxed)
  WRONG_CLASS    a GT box is matched by a confident prediction of a DIFFERENT class
  LOOSE_BOX      a GT box is only weakly matched (0.3 <= IoU < 0.5): box is
                 too big / too small / shifted
  GHOST_BOX      a GT box with NO prediction at all (IoU < 0.3): either a
                 genuinely hard object, or a box that should not be there

Usage:
  python exdark_find_issues.py --weights best.pt --root <kit> --split val \
      --out D:\\Downloads\\issues_val [--limit N] [--conf 0.25]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

NAMES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup",
         "Dog", "Motorbike", "People", "Table"]


def iou_xyxy(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def load_gt(label_path, w, h):
    boxes = []
    if not label_path.exists():
        return boxes
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) < 5:
            continue
        c = int(p[0])
        cx, cy, bw, bh = map(float, p[1:5])
        boxes.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", required=True, help="kit root (has images/ labels/ dataset.yaml)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--annotate", type=int, default=40,
                    help="save annotated previews for this many top suspects")
    a = ap.parse_args()

    from ultralytics import YOLO

    root = Path(a.root)
    img_dir = root / "images" / a.split
    lbl_dir = root / "labels" / a.split
    out = Path(a.out)
    (out / "annotated").mkdir(parents=True, exist_ok=True)

    imgs = sorted(img_dir.glob("*.jpg"))
    if a.limit:
        imgs = imgs[:a.limit]

    model = YOLO(a.weights)

    findings = defaultdict(list)
    per_class = Counter()
    BATCH = 16
    for start in range(0, len(imgs), BATCH):
        chunk = imgs[start:start + BATCH]
        results = model.predict(
            source=[str(p) for p in chunk], imgsz=640, conf=a.conf,
            device=0, max_det=300, verbose=False,
        )
        for img_path, r in zip(chunk, results):
            stem = img_path.stem
            img = Image.open(img_path)
            w, h = img.size
            gt = load_gt(lbl_dir / f"{stem}.txt", w, h)
            b = r.boxes
            preds = []
            if b is not None and len(b):
                xyxy = b.xyxy.cpu().numpy()
                cls = b.cls.cpu().numpy().astype(int)
                conf = b.conf.cpu().numpy()
                preds = [(int(c), tuple(map(float, box)), float(cf))
                         for c, box, cf in zip(cls, xyxy, conf)]

            # GT -> best prediction match (class-agnostic IoU)
            gt_best = []
            for c, box in gt:
                best = max(((p_iou, p) for p in preds
                            for p_iou in [iou_xyxy(box, p[1])]), default=(0.0, None))
                gt_best.append((c, box, best[0], best[1]))

            # predictions unmatched by any GT (class-agnostic)
            for pc, pbox, pconf in preds:
                best = max(((iou_xyxy(pbox, g), g) for _, g in gt), default=(0.0, None))
                if best[0] < 0.3 and pconf >= 0.5:
                    findings["MISSING_LABEL"].append({
                        "stem": stem, "pred": NAMES[pc], "conf": round(pconf, 3),
                        "box": [round(v, 1) for v in pbox], "img": [w, h],
                    })
                    per_class[NAMES[pc]] += 1

            for c, box, biou, p in gt_best:
                if p is None:
                    if len(gt) > 0:
                        findings["GHOST_BOX"].append({
                            "stem": stem, "gt": NAMES[c],
                            "box": [round(v, 1) for v in box], "img": [w, h],
                        })
                    continue
                pc, pbox, pconf = p
                if pc != c and pconf >= 0.5 and biou >= 0.5:
                    findings["WRONG_CLASS"].append({
                        "stem": stem, "gt": NAMES[c], "pred": NAMES[pc],
                        "conf": round(pconf, 3), "iou": round(biou, 3),
                        "box": [round(v, 1) for v in box], "img": [w, h],
                    })
                elif pc == c and 0.3 <= biou < 0.5:
                    findings["LOOSE_BOX"].append({
                        "stem": stem, "cls": NAMES[c], "iou": round(biou, 3),
                        "conf": round(pconf, 3),
                        "gt": [round(v, 1) for v in box],
                        "pred": [round(v, 1) for v in pbox], "img": [w, h],
                    })

    # annotated previews: one image per suspect (top by confidence/icons)
    os.makedirs(out / "annotated", exist_ok=True)
    seen = set()
    for cat in ("MISSING_LABEL", "WRONG_CLASS", "LOOSE_BOX"):
        saved = 0
        for f in findings[cat]:
            if saved >= a.annotate:
                break
            if f["stem"] in seen:
                continue
            seen.add(f["stem"])
            p = img_dir / f"{f['stem']}.jpg"
            im = Image.open(p).convert("RGB")
            d = ImageDraw.Draw(im)
            lbl = lbl_dir / f"{f['stem']}.txt"
            for c, box in load_gt(lbl, *im.size):
                d.rectangle(box, outline="red", width=3)
                d.text((box[0] + 3, box[1] + 3), NAMES[c], fill="red")
            if cat == "MISSING_LABEL":
                d.rectangle(f["box"], outline="lime", width=3)
                d.text((f["box"][0] + 3, f["box"][1] + 3), "PRED " + f["pred"], fill="lime")
            elif cat == "LOOSE_BOX":
                d.rectangle(f["gt"], outline="red", width=3)
                d.rectangle(f["pred"], outline="cyan", width=3)
            im.save(out / "annotated" / f"{cat}_{f['stem']}.jpg")
            saved += 1

    summary = {
        "split": a.split, "images": len(imgs), "conf": a.conf,
        "counts": {k: len(v) for k, v in findings.items()},
        "missing_label_by_class": dict(per_class),
        "top": {k: v[:60] for k, v in findings.items()},
    }
    (out / "issues.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: len(v) for k, v in findings.items()}, ensure_ascii=False))
    print("annotated:", saved, "->", out / "annotated")


if __name__ == "__main__":
    main()

