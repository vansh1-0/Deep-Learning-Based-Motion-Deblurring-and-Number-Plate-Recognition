from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


def _import_realesrgan():
    import torchvision.transforms.functional as functional

    sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
    from basicsr.archs.rrdbnet_arch import RRDBNet
    from basicsr.utils.download_util import load_file_from_url

    return RRDBNet, load_file_from_url


class PlateCropDataset(Dataset):
    def __init__(self, root: Path, patch_size: int, seed: int = 42):
        self.patch_size = patch_size
        self.hr_size = patch_size * 4
        self.items: list[tuple[Path, Path]] = []
        image_root = root / "images" / "train"
        label_root = root / "labels" / "train"
        for image_path in sorted(image_root.glob("*")):
            label_path = label_root / f"{image_path.stem}.txt"
            if image_path.suffix.lower() in {".jpg", ".jpeg", ".png"} and label_path.exists():
                self.items.append((image_path, label_path))
        if not self.items:
            raise FileNotFoundError(f"No training image/label pairs found under {root}")
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, label_path = self.items[index]
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        height, width = image.shape[:2]
        labels = label_path.read_text(encoding="utf-8").splitlines()
        values = [float(value) for value in labels[0].split()] if labels else []
        if len(values) != 5:
            raise ValueError(f"Invalid YOLO label: {label_path}")
        _, x_center, y_center, box_width, box_height = values
        left = max(0, int((x_center - box_width / 2) * width))
        top = max(0, int((y_center - box_height / 2) * height))
        right = min(width, int((x_center + box_width / 2) * width))
        bottom = min(height, int((y_center + box_height / 2) * height))
        crop = image[top:bottom, left:right]
        if crop.size == 0:
            raise ValueError(f"Empty plate crop from {image_path}")

        # The detector dataset has no clean targets. Treat the observed crop as
        # the HR target and synthesize realistic blur, compression, noise and
        # downsampling for the restoration input.
        hr = cv2.resize(crop, (self.hr_size * 2, self.hr_size), interpolation=cv2.INTER_CUBIC)
        if self.rng.random() < 0.7:
            sigma = self.rng.uniform(0.2, 1.2)
            hr = cv2.GaussianBlur(hr, (0, 0), sigma)
        lr = cv2.resize(hr, (self.patch_size * 2, self.patch_size), interpolation=cv2.INTER_AREA)
        if self.rng.random() < 0.8:
            noise = np.random.default_rng(index).normal(0, self.rng.uniform(1.0, 8.0), lr.shape)
            lr = np.clip(lr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if self.rng.random() < 0.6:
            quality = self.rng.randint(45, 90)
            encoded = cv2.imencode(".jpg", lr, [cv2.IMWRITE_JPEG_QUALITY, quality])[1]
            lr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        hr_tensor = torch.from_numpy(cv2.cvtColor(hr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        lr_tensor = torch.from_numpy(cv2.cvtColor(lr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255
        return lr_tensor, hr_tensor


def _load_pretrained(model: nn.Module, weights_path: Path, load_file_from_url) -> None:
    if not weights_path.exists():
        weights_path.parent.mkdir(parents=True, exist_ok=True)
        load_file_from_url(
            url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
            model_dir=str(weights_path.parent),
            progress=True,
            file_name=weights_path.name,
        )
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("params_ema", checkpoint.get("params", checkpoint))
    model.load_state_dict(state, strict=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune Real-ESRGAN on synthetic plate degradations.")
    parser.add_argument("--data", default="data/processed/license_plate_yolo")
    parser.add_argument("--output", default="models/restoration/RealESRGAN_x4plus.pth")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--patch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    RRDBNet, load_file_from_url = _import_realesrgan()
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4).to(device)
    output_path = Path(args.output)
    _load_pretrained(model, output_path, load_file_from_url)
    dataset = PlateCropDataset(Path(args.data), args.patch_size, args.seed)
    loader = DataLoader(dataset, batch_size=args.batch, shuffle=True, num_workers=0, pin_memory=device.type == "cuda")
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for low_res, target in loader:
            low_res, target = low_res.to(device, non_blocking=True), target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = criterion(model(low_res).clamp(0, 1), target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += float(loss.detach())
        print(f"epoch={epoch + 1}/{args.epochs} mean_l1={total / len(loader):.6f}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"params": model.state_dict(), "training": {"epochs": args.epochs, "synthetic": True}}, output_path)
    print(f"saved={output_path.resolve()} device={device} samples={len(dataset)}")


if __name__ == "__main__":
    main()
