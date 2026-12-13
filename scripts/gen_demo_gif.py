"""gen_demo_gif.py — real inference on test images -> annotated GIF for the README.

Runs the trained weights over N test images at the official settings
(imgsz=640, conf=0.25) and stitches the annotated frames into a looping GIF.
Nothing is drawn by hand: every box comes from the model at run time.
"""
import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

NAMES = ["Bicycle", "Boat", "Bottle", "Bus", "Car", "Cat", "Chair", "Cup",
         "Dog", "Motorbike", "People", "Table"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--size", type=int, default=640)
    a = ap.parse_args()

    paths = sorted(Path(a.images).glob("*.jpg"))[:: a.step][: a.n]
    model = YOLO(a.weights)
    frames = []
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except OSError:
        font = ImageFont.load_default()
    for p in paths:
        r = model.predict(source=str(p), imgsz=640, conf=0.25, device=0,
                          max_det=300, verbose=False)[0]
        im = Image.open(p).convert("RGB")
        im.thumbnail((a.size, a.size))
        sx = im.width / r.orig_shape[1]
        sy = im.height / r.orig_shape[0]
        d = ImageDraw.Draw(im)
        if r.boxes is not None and len(r.boxes):
            for box, c, cf in zip(r.boxes.xyxy.cpu().numpy(),
                                  r.boxes.cls.cpu().numpy().astype(int),
                                  r.boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)
                d.rectangle([x1, y1, x2, y2], outline="lime", width=3)
                d.text((x1 + 4, max(0, y1 - 26)),
                       f"{NAMES[int(c)]} {cf:.2f}", fill="lime", font=font)
        d.text((10, 8), f"YOLOv11n @640 | {p.stem} | conf>=0.25", fill="yellow", font=font)
        frames.append(im)
        print(p.stem, len(r.boxes) if r.boxes is not None else 0, flush=True)

    # pad to common size (centre-crop-free: paste on black)
    w = max(f.width for f in frames)
    h = max(f.height for f in frames)
    canvas = []
    for f in frames:
        c = Image.new("RGB", (w, h), (0, 0, 0))
        c.paste(f, ((w - f.width) // 2, (h - f.height) // 2))
        canvas.append(c)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    canvas[0].save(out, save_all=True, append_images=canvas[1:], duration=900, loop=0)
    print("gif:", out, out.stat().st_size)


if __name__ == "__main__":
    main()
