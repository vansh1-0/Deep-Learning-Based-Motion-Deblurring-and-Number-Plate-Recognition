from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET

import cv2
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while data := f.read(chunk):
            h.update(data)
    return h.hexdigest()


def find_images(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


def find_xml(root: Path) -> list[Path]:
    return sorted(root.rglob("*.xml"))


def parse_xml(path: Path) -> dict:
    tree = ET.parse(path)
    root = tree.getroot()
    size = root.find("size")
    objects = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "unknown").strip()
        b = obj.find("bndbox")
        box = None
        if b is not None:
            try:
                box = [int(float(b.findtext(k, "0"))) for k in ("xmin", "ymin", "xmax", "ymax")]
            except ValueError:
                box = None
        objects.append({"class": name, "bbox": box})
    return {
        "filename": root.findtext("filename"),
        "width": int(size.findtext("width", "0")) if size is not None else None,
        "height": int(size.findtext("height", "0")) if size is not None else None,
        "depth": int(size.findtext("depth", "0")) if size is not None else None,
        "objects": objects,
    }


def _save_visualizations(root: Path, report: dict, output_dir: Path, sample_count: int = 12) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    images = find_images(root)
    xml_by_stem = {p.stem.lower(): p for p in find_xml(root)}

    # Class distribution.
    counts = report.get("class_counts", {})
    if counts:
        plt.figure(figsize=(7, 4))
        plt.bar(list(counts.keys()), list(counts.values()))
        plt.title("Annotation class distribution")
        plt.ylabel("Count")
        plt.tight_layout()
        plt.savefig(output_dir / "class_distribution.png", dpi=150)
        plt.close()

    # Bounding-box dimensions.
    bw, bh = [], []
    for x in xml_by_stem.values():
        try:
            a = parse_xml(x)
            for obj in a["objects"]:
                if obj["bbox"]:
                    x1, y1, x2, y2 = obj["bbox"]
                    bw.append(max(0, x2-x1)); bh.append(max(0, y2-y1))
        except Exception:
            pass
    if bw:
        plt.figure(figsize=(7, 4))
        plt.scatter(bw, bh, s=10, alpha=0.55)
        plt.xlabel("Box width (px)")
        plt.ylabel("Box height (px)")
        plt.title("Bounding-box size distribution")
        plt.tight_layout()
        plt.savefig(output_dir / "bbox_size_distribution.png", dpi=150)
        plt.close()

    dims = []
    for img in images:
        im = cv2.imread(str(img))
        if im is not None:
            dims.append(im.shape[1:0:-1])
    if dims:
        widths = [d[0] for d in dims]; heights = [d[1] for d in dims]
        plt.figure(figsize=(7, 4))
        plt.scatter(widths, heights, s=10, alpha=0.45)
        plt.xlabel("Image width (px)")
        plt.ylabel("Image height (px)")
        plt.title("Image-resolution distribution")
        plt.tight_layout()
        plt.savefig(output_dir / "resolution_distribution.png", dpi=150)
        plt.close()

    # Annotated sample grid.
    selected = images[:sample_count]
    if selected:
        cols = 3; rows = int(np.ceil(len(selected) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(14, 4 * rows))
        axes = np.array(axes).reshape(-1)
        for ax, img_path in zip(axes, selected):
            img = cv2.imread(str(img_path))
            if img is None:
                ax.axis("off"); continue
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_title(img_path.name)
            x = xml_by_stem.get(img_path.stem.lower())
            if x:
                try:
                    ann = parse_xml(x)
                    for obj in ann["objects"]:
                        if obj["bbox"]:
                            x1, y1, x2, y2 = obj["bbox"]
                            ax.add_patch(Rectangle((x1, y1), x2-x1, y2-y1, fill=False, linewidth=2))
                except Exception:
                    pass
            ax.axis("off")
        for ax in axes[len(selected):]: ax.axis("off")
        plt.tight_layout()
        plt.savefig(output_dir / "sample_annotations.png", dpi=150)
        plt.close()


def inspect(root: Path) -> dict:
    images = find_images(root)
    xmls = find_xml(root)
    by_name = {p.name.lower(): p for p in images}
    dims = []
    formats = Counter()
    corrupt = []
    image_hashes: dict[str, list[str]] = {}
    for p in images:
        formats[p.suffix.lower()] += 1
        img = cv2.imread(str(p))
        if img is None:
            corrupt.append(str(p))
            continue
        h, w = img.shape[:2]
        dims.append([w, h])
        try:
            image_hashes.setdefault(sha256_file(p), []).append(str(p))
        except OSError:
            pass

    annotations = []
    bad_xml = []
    missing_images = []
    class_counts = Counter()
    bbox_wh = []
    has_text_fields = False
    for x in xmls:
        try:
            a = parse_xml(x)
        except Exception as exc:
            bad_xml.append({"file": str(x), "error": str(exc)})
            continue
        annotations.append(a)
        fn = (a.get("filename") or x.stem).lower()
        if fn not in by_name:
            missing_images.append({"xml": str(x), "filename": a.get("filename")})
        for obj in a["objects"]:
            class_counts[obj["class"]] += 1
            if obj["bbox"]:
                x1, y1, x2, y2 = obj["bbox"]
                bbox_wh.append([max(0, x2 - x1), max(0, y2 - y1)])
        # Detect likely OCR text annotations without assuming a particular field.
        for key in ("plate", "text", "number", "license", "licence", "transcription"):
            if any(key in k.lower() for k in a.keys()):
                has_text_fields = True

    dupes = [paths for paths in image_hashes.values() if len(paths) > 1]
    report = {
        "root": str(root.resolve()),
        "image_count": len(images),
        "xml_count": len(xmls),
        "formats": dict(formats),
        "dimensions": {
            "count_valid": len(dims),
            "min_width": int(min((d[0] for d in dims), default=0)),
            "max_width": int(max((d[0] for d in dims), default=0)),
            "min_height": int(min((d[1] for d in dims), default=0)),
            "max_height": int(max((d[1] for d in dims), default=0)),
        },
        "annotation_count": len(annotations),
        "class_counts": dict(class_counts),
        "bbox_count": len(bbox_wh),
        "bbox_width_range": [min((b[0] for b in bbox_wh), default=0), max((b[0] for b in bbox_wh), default=0)],
        "bbox_height_range": [min((b[1] for b in bbox_wh), default=0), max((b[1] for b in bbox_wh), default=0)],
        "missing_images_for_xml": missing_images,
        "corrupt_images": corrupt,
        "bad_xml": bad_xml,
        "duplicate_groups": dupes,
        "plate_number_text_labels_detected": has_text_fields,
        "split_organization_detected": sorted({p.parent.name for p in images}),
        "notes": "The known Kaggle distribution is Pascal VOC-style XML localization; OCR ground truth is not assumed unless discovered by this inspection.",
    }
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--output", default="outputs/results/dataset_report.json")
    args = ap.parse_args()
    report = inspect(Path(args.root))
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_visualizations(Path(args.root), report, out.parent / "dataset_visualizations")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
