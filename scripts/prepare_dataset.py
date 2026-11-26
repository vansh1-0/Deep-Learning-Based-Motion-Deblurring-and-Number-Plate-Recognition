from __future__ import annotations

import argparse
import json
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def parse_annotation(xml_path: Path, image_path: Path) -> list[tuple[int, float, float, float, float]]:
    root = ET.parse(xml_path).getroot()
    size = root.find("size")
    if size is None:
        raise ValueError(f"No <size> in {xml_path}")
    w = float(size.findtext("width", "0"))
    h = float(size.findtext("height", "0"))
    if w <= 0 or h <= 0:
        raise ValueError(f"Invalid dimensions in {xml_path}")
    labels = []
    for obj in root.findall("object"):
        b = obj.find("bndbox")
        if b is None:
            continue
        x1, y1, x2, y2 = [float(b.findtext(k, "0")) for k in ("xmin", "ymin", "xmax", "ymax")]
        x1, x2 = sorted((max(0.0, x1), min(w, x2)))
        y1, y2 = sorted((max(0.0, y1), min(h, y2)))
        bw, bh = x2 - x1, y2 - y1
        if bw <= 1 or bh <= 1:
            continue
        xc, yc = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
        labels.append((0, xc, yc, bw / w, bh / h))
    return labels


def locate_pairs(root: Path) -> list[tuple[Path, Path]]:
    images = {p.stem.lower(): p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS}
    pairs = []
    for x in root.rglob("*.xml"):
        filename = x.stem.lower()
        if filename in images:
            pairs.append((images[filename], x))
    if not pairs:
        raise RuntimeError(f"No image/XML pairs found under {root}")
    return sorted(pairs)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", default="data/processed/license_plate_yolo")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if args.val + args.test >= 1:
        raise ValueError("val + test must be < 1")

    pairs = locate_pairs(Path(args.input))
    rng = random.Random(args.seed)
    rng.shuffle(pairs)
    n = len(pairs)
    n_test = round(n * args.test)
    n_val = round(n * args.val)
    splits = {
        "test": pairs[:n_test],
        "val": pairs[n_test:n_test + n_val],
        "train": pairs[n_test + n_val:],
    }
    out = Path(args.output)
    for split in splits:
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)

    manifest = {"seed": args.seed, "counts": {}}
    for split, items in splits.items():
        manifest["counts"][split] = len(items)
        for image, xml in items:
            dst_img = out / "images" / split / image.name
            shutil.copy2(image, dst_img)
            labels = parse_annotation(xml, image)
            label_path = out / "labels" / split / f"{image.stem}.txt"
            label_path.write_text("\n".join("%d %.8f %.8f %.8f %.8f" % row for row in labels) + ("\n" if labels else ""), encoding="utf-8")

    yaml_text = f"""path: {out.resolve().as_posix()}
train: images/train
val: images/val
test: images/test
names:
  0: license_plate
nc: 1
"""
    (out / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Dataset YAML: {out / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
