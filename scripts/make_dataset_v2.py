"""make_dataset_v2.py — model-assisted data optimisation for the ExDark/3LC kit.

Pipeline
  1. run the baseline (A) over the labelled split,
  2. compare every prediction with the ground truth,
  3. three documented repair rules -> dataset_v2 + a change log,
  4. never touch val/test image files.

Repair rules (conservative, each logged):
  R1 DROP degenerate boxes      w<4px or h<4px or area<100px^2 or aspect>20
  R2 RELABEL class-violation    GT box matched (IoU>=0.60) by a prediction with
                                confidence>=0.75 whose class differs
  R3 ADD missing object         prediction conf>=0.80, no GT with IoU>=0.30
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

from ultralytics import YOLO

NAMES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup",
         "Dog", "Motorbike", "People", "Table"]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def load_yolo(path: Path, w: int, h: int):
    out = []
    if path.exists():
        for line in path.read_text().splitlines():
            p = line.split()
            if len(p) < 5:
                continue
            c = int(p[0])
            cx, cy, bw, bh = map(float, p[1:5])
            out.append((c, ((cx - bw / 2) * w, (cy - bh / 2) * h,
                            (cx + bw / 2) * w, (cy + bh / 2) * h)))
    return out


def to_yolo_line(c, box, w, h):
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
    bw, bh = (x2 - x1) / w, (y2 - y1) / h
    return f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--split", default="train")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--no-add", action="store_true")
    a = ap.parse_args()

    root = Path(a.root)
    out = Path(a.out)
    src_img = root / "images" / a.split
    src_lbl = root / "labels" / a.split
    dst_img = out / "images" / a.split
    dst_lbl = out / "labels" / a.split
    dst_img.mkdir(parents=True, exist_ok=True)
    dst_lbl.mkdir(parents=True, exist_ok=True)

    model = YOLO(a.weights)
    imgs = sorted(src_img.glob("*.jpg"))
    log_path = out / f"changes_{a.split}.jsonl"
    stats = Counter()
    cls_add = Counter()
    cls_relabel = Counter()

    with open(log_path, "w", encoding="utf-8") as log:
        for start in range(0, len(imgs), a.batch):
            chunk = imgs[start:start + a.batch]
            results = model.predict(
                source=[str(p) for p in chunk], imgsz=640, conf=a.conf,
                device=0, max_det=300, verbose=False,
            )
            for p, r in zip(chunk, results):
                stem = p.stem
                dst_file = dst_img / p.name
                try:
                    os.link(p, dst_file)  # hardlink: same bytes, no copy
                except OSError:
                    shutil.copy2(p, dst_file)
                w, h = r.orig_shape[1], r.orig_shape[0]
                gt = load_yolo(src_lbl / f"{stem}.txt", w, h)
                preds = []
                if r.boxes is not None and len(r.boxes):
                    for box, c, cf in zip(r.boxes.xyxy.cpu().numpy(),
                                          r.boxes.cls.cpu().numpy().astype(int),
                                          r.boxes.conf.cpu().numpy()):
                        preds.append((int(c), tuple(map(float, box)), float(cf)))

                changes = []
                kept = []
                for c, box in gt:
                    bw, bh = box[2] - box[0], box[3] - box[1]
                    area = bw * bh
                    aspect = max(bw / max(bh, 1e-6), bh / max(bw, 1e-6))
                    if bw < 4 or bh < 4 or area < 100 or aspect > 20:
                        changes.append({"action": "drop_degenerate", "cls": NAMES[c],
                                        "box": [round(v, 1) for v in box],
                                        "why": f"w={bw:.1f} h={bh:.1f} area={area:.0f} aspect={aspect:.1f}"})
                        stats["drop_degenerate"] += 1
                        continue
                    # R2: class-violation relabel
                    best = max(((iou(box, pb), pc, pcf) for pc, pb, pcf in preds if pc != c),
                               default=(0.0, None, 0.0))
                    if best[0] >= 0.60 and best[2] >= 0.75:
                        newc = best[1]
                        changes.append({"action": "relabel", "from": NAMES[c], "to": NAMES[newc],
                                        "box": [round(v, 1) for v in box], "pred_conf": round(best[2], 3)})
                        stats["relabel"] += 1
                        cls_relabel[f"{NAMES[c]}->{NAMES[newc]}"] += 1
                        kept.append((newc, box))
                        continue
                    kept.append((c, box))

                if not a.no_add:
                    for pc, pbox, pconf in preds:
                        if pconf < 0.80:
                            continue
                        if any(iou(pbox, g) >= 0.30 for _, g in kept):
                            continue
                        bw, bh = pbox[2] - pbox[0], pbox[3] - pbox[1]
                        if bw * bh < 200:
                            continue
                        kept.append((pc, pbox))
                        changes.append({"action": "add_missing", "cls": NAMES[pc],
                                        "box": [round(v, 1) for v in pbox],
                                        "pred_conf": round(pconf, 3)})
                        stats["add_missing"] += 1
                        cls_add[NAMES[pc]] += 1

                lines = [to_yolo_line(c, box, w, h) for c, box in kept]
                (dst_lbl / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""),
                                                     encoding="utf-8", newline="\n")
                if changes:
                    log.write(json.dumps({"image": stem, "changes": changes},
                                         ensure_ascii=False) + "\n")

    yaml_text = (
        f"path: {out.as_posix()}\n"
        f"train: images/{a.split}\n"
        f"val: {(root / 'images' / 'val').as_posix()}\n"
        f"test: {(root / 'images' / 'test').as_posix()}\n"
        "names:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
    )
    (out / "dataset_v2.yaml").write_text(yaml_text, encoding="utf-8", newline="\n")
    summary = {
        "split": a.split, "images": len(imgs),
        "stats": dict(stats),
        "relabel_pairs": dict(cls_relabel),
        "add_by_class": dict(cls_add),
        "log": str(log_path),
    }
    (out / "changes_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False),
                                              encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
