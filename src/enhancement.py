from __future__ import annotations

from pathlib import Path
import sys
import cv2
import numpy as np


class PlateEnhancer:
    """Optional Real-ESRGAN enhancer with a deterministic OpenCV fallback.

    Real-ESRGAN is a learned super-resolution/restoration model, not a guarantee of
    character recovery. The caller must compare OCR from original and enhanced crops.
    """

    def __init__(self, cfg: dict, device: str = "cpu"):
        self.cfg = cfg
        self.backend = str(cfg.get("backend", "realesrgan")).lower()
        self.device = device
        self._upsampler = None
        self.available = False
        if not cfg.get("enabled", True):
            return
        if self.backend == "realesrgan":
            try:
                # BasicSR 1.4.x still imports this module name removed by newer
                # torchvision releases. Alias the compatible functional module
                # locally instead of modifying the installed environment.
                import torchvision.transforms.functional as functional
                sys.modules.setdefault("torchvision.transforms.functional_tensor", functional)
                from basicsr.archs.rrdbnet_arch import RRDBNet
                from basicsr.utils.download_util import load_file_from_url
                from realesrgan import RealESRGANer
                model_name = cfg.get("model_name", "RealESRGAN_x4plus")
                if model_name != "RealESRGAN_x4plus":
                    raise ValueError("This implementation currently wires RealESRGAN_x4plus only.")
                model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
                weights_dir = Path(cfg.get("weights_dir", "models/restoration"))
                weights_dir.mkdir(parents=True, exist_ok=True)
                weight_path = weights_dir / "RealESRGAN_x4plus.pth"
                if not weight_path.exists():
                    weight_path = Path(load_file_from_url(
                        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
                        model_dir=str(weights_dir), progress=True, file_name="RealESRGAN_x4plus.pth"
                    ))
                gpu_id = None if device == "cpu" else int(device) if str(device).isdigit() else 0
                self._upsampler = RealESRGANer(
                    scale=4, model_path=str(weight_path), model=model,
                    tile=int(cfg.get("tile", 256)), tile_pad=10, pre_pad=0,
                    half=(device != "cpu"), gpu_id=gpu_id,
                )
                self.available = True
            except Exception as exc:
                self.error = str(exc)
        else:
            self.error = f"Unknown enhancement backend: {self.backend}"

    def conventional(self, crop: np.ndarray) -> np.ndarray:
        up = cv2.resize(crop, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
        lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
        out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
        blur = cv2.GaussianBlur(out, (0, 0), 1.0)
        return cv2.addWeighted(out, 1.35, blur, -0.35, 0)

    def enhance(self, crop: np.ndarray) -> tuple[np.ndarray, str]:
        if crop is None or crop.size == 0:
            return crop, "none"
        if self.available and self._upsampler is not None:
            try:
                out, _ = self._upsampler.enhance(crop, outscale=float(self.cfg.get("outscale", 4)))
                return out, "realesrgan"
            except RuntimeError:
                pass
        if self.cfg.get("allow_conventional_fallback", True):
            return self.conventional(crop), "conventional_fallback"
        return crop.copy(), "disabled"
