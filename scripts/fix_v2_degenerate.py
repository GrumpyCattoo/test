"""fix_v2_degenerate.py — apply the audit's degenerate-box rule to dataset_v2 labels.

R1' DROP boxes covering >90% of the image area (w*h>0.9) or with aspect>8.
     These are the 15 "flat" and 21 "extreme aspect" boxes reported by
     exdark_audit.py; they were not caught by make_dataset_v2's px-radius rule,
     so they are removed here and logged into changes_train.jsonl.
"""
from __future__ import annotations

import json
from pathlib import Path

NAMES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup",
         "Dog", "Motorbike", "People", "Table"]

out = Path(r"D:\Downloads\exdark_v2")
lbl = out / "labels" / "train"
log = out / "changes_train.jsonl"
summary_p = out / "changes_summary.json"

summary = json.loads(summary_p.read_text(encoding="utf-8"))
dropped = 0
per_image = {}

for f in sorted(lbl.glob("*.txt")):
    lines = f.read_text(encoding="utf-8").splitlines()
    keep, changes = [], []
    for ln in lines:
        p = ln.split()
        if len(p) < 5:
            keep.append(ln)
            continue
        c = int(p[0])
        cx, cy, w, h = map(float, p[1:5])
        ar = w / h if h else 0
        if w * h > 0.9 or ar > 8 or (ar and ar < 1 / 8):
            changes.append({"action": "drop_degenerate", "cls": NAMES[c],
                            "why": f"norm_w={w:.3f} norm_h={h:.3f} area={w*h:.3f} aspect={ar:.2f}"})
            dropped += 1
            continue
        keep.append(ln)
    if changes:
        f.write_text("\n".join(keep) + ("\n" if keep else ""), encoding="utf-8", newline="\n")
        per_image[f.stem] = changes

with open(log, "a", encoding="utf-8") as fh:
    for stem, changes in per_image.items():
        fh.write(json.dumps({"image": stem, "changes": changes}, ensure_ascii=False) + "\n")

summary["stats"]["drop_degenerate"] = summary["stats"].get("drop_degenerate", 0) + dropped
summary["degenerate_fix"] = {"images": len(per_image), "boxes": dropped,
                             "rule": "norm_area>0.9 or aspect>8"}
summary_p.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"dropped {dropped} boxes in {len(per_image)} images")
