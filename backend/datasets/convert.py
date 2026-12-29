"""Anotasi COCO (poligon/RLE) menjadi mask biner.
Lihat kelas dulu:  python -m datasets.convert --json ann.json --list
Konversi:          python -m datasets.convert --json ann.json --images dir --out datasets/processed/marine --classes a b
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np

def decode(segmentation, h, w):
    mask = np.zeros((h, w), np.uint8)
    if isinstance(segmentation, list):
        polys = [np.array(p, np.float32).reshape(-1, 2).round().astype(np.int32) for p in segmentation if len(p) >= 6]
        if polys:
            cv2.fillPoly(mask, polys, 255)
    else:
        counts = segmentation["counts"]
        if not isinstance(counts, list):
            from pycocotools import mask as coco  # hanya untuk RLE terkompresi
            return coco.decode(segmentation) * 255
        values = np.repeat(np.arange(len(counts)) % 2, counts).astype(np.uint8)
        mask = values.reshape((h, w), order="F") * 255
    return mask

def index_images(root: Path):
    by_name = {}
    for p in root.rglob("*"):
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}:
            by_name.setdefault(p.name, p)
    return by_name

def convert(data, images, out, classes, size=None):
    ids = {c["id"] for c in data["categories"] if c["name"] in classes}
    missing = set(classes) - {c["name"] for c in data["categories"]}
    if missing:
        raise SystemExit(f"Kelas tidak ada: {missing}")
    for sub in ("images", "masks"):
        Path(out, sub).mkdir(parents=True, exist_ok=True)
    anns_by_img = defaultdict(list)
    for a in data["annotations"]:
        if a["category_id"] in ids and a.get("segmentation"):
            anns_by_img[a["image_id"]].append(a["segmentation"])
    root = Path(images)
    by_name = None
    done = 0
    for info in data["images"]:
        img_path = root / info["file_name"]
        if not img_path.exists():
            if by_name is None:
                by_name = index_images(root)
            img_path = by_name.get(Path(info["file_name"]).name)
        if not img_path:
            continue
        image = cv2.imread(str(img_path))
        if image is None:
            continue
        h, w = image.shape[:2]
        mask = np.zeros((h, w), np.uint8)
        for seg in anns_by_img.get(info["id"], ()):
            mask |= decode(seg, h, w)
        if size:
            image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
            mask = cv2.resize(mask, (size, size), interpolation=cv2.INTER_NEAREST)
        name = f"{info['id']}.png"
        cv2.imwrite(str(Path(out, "images", name)), image)
        cv2.imwrite(str(Path(out, "masks", name)), mask)
        done += 1
    return done

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True)
    p.add_argument("--images"); p.add_argument("--out"); p.add_argument("--classes", nargs="+")
    p.add_argument("--size", type=int, help="Opsional: resize citra & mask ke size x size")
    p.add_argument("--list", action="store_true")
    a = p.parse_args()
    data = json.loads(Path(a.json).read_text(encoding="utf-8"))
    if a.list:
        print("\n".join(c["name"] for c in data["categories"]))
    elif not (a.images and a.out and a.classes):
        p.error("butuh --images, --out, dan --classes")
    else:
        print(convert(data, a.images, a.out, a.classes, a.size), "gambar dikonversi")
