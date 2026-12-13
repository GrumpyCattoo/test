# exdark_predict.py — mirror of the official plugin's Predictor, runnable standalone.
# Format contract: columns id,image_id,prediction_string
#   prediction_string = 6 values per box "class conf xc yc w h" (normalized, class 0-11)
#   empty images -> literally "no box"
import csv
import time
import argparse
from pathlib import Path

from ultralytics import YOLO

IMGSZ = 640
MAX_DET = 300
NUM_CLASSES = 12


def predict_map(weights, items, conf, device="cpu", batch=16):
    model = YOLO(weights)
    pred = {}
    total = len(items)
    for s in range(0, total, batch):
        chunk = items[s:s + batch]
        results = model.predict(
            source=[str(p) for _, p in chunk], imgsz=IMGSZ, conf=conf,
            device=device, max_det=MAX_DET, verbose=False,
        )
        for (image_id, _), r in zip(chunk, results):
            parts = []
            b = r.boxes
            if b is not None and len(b):
                for c, cf, (xc, yc, w, h) in zip(b.cls.tolist(), b.conf.tolist(), b.xywhn.tolist()):
                    c = int(c)
                    if not 0 <= c < NUM_CLASSES:
                        continue
                    cl = lambda v: min(1.0, max(0.0, float(v)))
                    parts.append(f"{c} {cl(cf):.6f} {cl(xc):.6f} {cl(yc):.6f} {cl(w):.6f} {cl(h):.6f}")
            pred[image_id] = " ".join(parts) if parts else "no box"
        print(f"  [{min(s + batch, total)}/{total}]", flush=True)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="test images dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    imgs = sorted(Path(a.images).glob("*.jpg"))
    if a.limit:
        imgs = imgs[:a.limit]
    items = [(p.stem, p) for p in imgs]
    t = time.time()
    pred = predict_map(a.weights, items, a.conf, a.device, a.batch)
    ids = sorted(pred)
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "image_id", "prediction_string"])
        for i, iid in enumerate(ids):
            w.writerow([i, iid, pred[iid]])
    nb = sum(1 for v in pred.values() if v != "no box")
    print(f"done: {len(ids)} rows, {nb} with boxes, {time.time() - t:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
