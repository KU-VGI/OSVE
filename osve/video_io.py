"""Video decode / encode helpers (frames as [-1, 1] tensors, NCHW)."""

from __future__ import annotations

import os
from typing import Optional, Tuple

import cv2
import imageio
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image


def video_to_tensor(
    video_path: str,
    max_frames: int = 40,
    crop_size: int = 512,
    stride: int = 1,
    crop_center_y: Optional[int] = None,
    crop_center_x: Optional[int] = None,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, float]:
    """Decode a video to (N, 3, crop_size, crop_size) in [-1, 1], plus its fps.

    Short side is resized to `crop_size`, then cropped. Pass crop_center_y/x to
    crop off-centre; otherwise a centre crop is used.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 20.0

    frames, read_idx = [], 0
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if read_idx % stride != 0:
            read_idx += 1
            continue
        read_idx += 1

        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        image = TF.resize(image, crop_size)
        if crop_center_y is not None and crop_center_x is not None:
            img_w, img_h = image.size
            top = max(0, min(int(crop_center_y - crop_size / 2), img_h - crop_size))
            left = max(0, min(int(crop_center_x - crop_size / 2), img_w - crop_size))
            image = TF.crop(image, top, left, crop_size, crop_size)
        else:
            image = TF.center_crop(image, (crop_size, crop_size))

        t = TF.normalize(TF.to_tensor(image), [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        frames.append(t.unsqueeze(0))
    cap.release()

    if not frames:
        raise RuntimeError(f"no frames decoded from {video_path}")
    return torch.cat(frames, dim=0).to(device), float(fps)


IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


def frames_dir_to_tensor(
    frames_dir: str,
    max_frames: int = 40,
    crop_size: int = 512,
    stride: int = 1,
    device: str | torch.device = "cpu",
) -> Tuple[torch.Tensor, float]:
    """Same as `video_to_tensor` but for a directory of image frames.

    The evaluation task JSONs in the original tree point at preprocessed frame
    directories rather than mp4 files. fps is unknown here, so 20.0 is returned.
    """
    names = sorted(n for n in os.listdir(frames_dir) if n.lower().endswith(IMAGE_EXTS))
    if not names:
        raise FileNotFoundError(f"no image frames in {frames_dir}")

    frames = []
    for name in names[::stride][:max_frames]:
        image = Image.open(os.path.join(frames_dir, name)).convert("RGB")
        image = TF.resize(image, crop_size)
        image = TF.center_crop(image, (crop_size, crop_size))
        t = TF.normalize(TF.to_tensor(image), [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        frames.append(t.unsqueeze(0))
    return torch.cat(frames, dim=0).to(device), 20.0


def load_source(path: str, max_frames: int = 40, crop_size: int = 512,
                stride: int = 1, device: str | torch.device = "cpu") -> Tuple[torch.Tensor, float]:
    """Dispatch to the video or frame-directory loader based on `path`."""
    if os.path.isdir(path):
        return frames_dir_to_tensor(path, max_frames, crop_size, stride, device)
    return video_to_tensor(path, max_frames, crop_size, stride, device=device)


def tensor_to_video(tensor: torch.Tensor, path: str, fps: float = 20.0,
                    quality: int = 8, macro_block_size: int = 1) -> str:
    """Write (N, 3, H, W) in [-1, 1] to an mp4."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    frames = [
        ((f.to(torch.float32) + 1) / 2 * 255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        for f in tensor
    ]
    imageio.mimwrite(path, frames, fps=fps, quality=quality, macro_block_size=macro_block_size)
    return path


def read_video_tensor(path: str, max_frames: Optional[int] = None) -> torch.Tensor:
    """Read an mp4 we produced back to (N, 3, H, W) in [-1, 1] — no resize or crop.

    For evaluation: `video_to_tensor` would re-crop and misalign frames against
    the source they were generated from.
    """
    reader = imageio.get_reader(path)
    frames = []
    for i, frame in enumerate(reader):
        if max_frames is not None and i >= max_frames:
            break
        t = torch.from_numpy(np.asarray(frame)).permute(2, 0, 1).float() / 255.0
        frames.append(t.unsqueeze(0) * 2 - 1)
    reader.close()
    if not frames:
        raise RuntimeError(f"no frames read from {path}")
    return torch.cat(frames, dim=0)


def save_frames(tensor: torch.Tensor, out_dir: str, prefix: str = "frame") -> str:
    """Dump individual PNGs (metric scripts want frames, not a container)."""
    os.makedirs(out_dir, exist_ok=True)
    for i, f in enumerate(tensor):
        arr = ((f.to(torch.float32) + 1) / 2 * 255).clamp(0, 255).byte().permute(1, 2, 0).cpu().numpy()
        Image.fromarray(arr).save(os.path.join(out_dir, f"{prefix}_{i:05d}.png"))
    return out_dir
