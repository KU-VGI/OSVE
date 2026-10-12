"""Gentle, causal stabilization using motion estimated from the source video.

Motion is prepared once per source and can be saved with ``torch.save``. The
filter is instantiated separately for every edit; it never mixes two prompts or
warps across the end of a looping clip. Confidence is estimated from the source,
so this is a conservative flicker filter, not a guarantee of object consistency.
"""

from __future__ import annotations

import math
import time
from numbers import Integral

import numpy as np
import torch
import torch.nn.functional as F


ALGORITHM_VERSION = "source-dis-backward-causal-v1"


def _check_frames(frames: torch.Tensor, *, allow_empty: bool = False) -> None:
    if (not isinstance(frames, torch.Tensor) or frames.device.type != "cpu"
            or not frames.is_floating_point() or frames.ndim != 4
            or frames.shape[1] != 3 or min(frames.shape[2:]) < 1
            or (not allow_empty and len(frames) == 0)):
        raise ValueError("Expected CPU floating-point frames with shape [N,3,H,W]")


def prepare_motion(source: torch.Tensor) -> dict:
    """Prepare CPU float32 grids and confidence from RGB frames in [-1, 1].

    Grid ``i`` samples source frame ``i`` at coordinates belonging to frame
    ``i+1`` (backward flow). Source photometric agreement, forward/backward
    consistency and image bounds jointly gate the blend. All dictionary values
    are compatible with ``torch.load(..., weights_only=True)``.
    """
    import cv2

    started = time.perf_counter()
    _check_frames(source)
    if not torch.isfinite(source).all() or source.min() < -1 or source.max() > 1:
        raise ValueError("Source frames must be finite and within [-1,1]")
    source_rgb = ((source.detach().float().permute(0, 2, 3, 1).numpy() + 1.) * .5)
    n, h, w, _ = source_rgb.shape
    maps = np.empty((n - 1, h, w, 2), dtype=np.float32)
    confidence = np.empty((n - 1, h, w), dtype=np.float32)
    if n > 1:
        # DIS requires both dimensions to have at least 12 pixels. Normal demo
        # sources are 512px; the minimum also permits small diagnostic inputs.
        scale = min(1., 256. / max(h, w))
        sw, sh = max(12, round(w * scale)), max(12, round(h * scale))
        gray = [cv2.cvtColor(cv2.resize(np.round(frame * 255).astype(np.uint8),
                    (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
                for frame in source_rgb]
        estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        yy, xx = np.mgrid[:h, :w].astype(np.float32)
        coordinates_grid = np.stack((xx, yy), axis=-1)
        resize_scale = np.array([w / sw, h / sh], dtype=np.float32)

        def warp(frame, coordinates):
            return cv2.remap(frame, coordinates[..., 0], coordinates[..., 1],
                             cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        for i in range(n - 1):
            backward = estimator.calc(gray[i + 1], gray[i], None)
            forward = estimator.calc(gray[i], gray[i + 1], None)
            backward = cv2.resize(backward, (w, h)) * resize_scale
            forward = cv2.resize(forward, (w, h)) * resize_scale
            coordinates = coordinates_grid + backward
            sampled_forward = warp(forward, coordinates)
            cycle_error = np.linalg.norm(backward + sampled_forward, axis=-1)
            magnitude = (np.linalg.norm(backward, axis=-1)
                         + np.linalg.norm(sampled_forward, axis=-1))
            photo_error = np.abs(source_rgb[i + 1] - warp(source_rgb[i], coordinates)).mean(axis=-1)
            inside = ((coordinates[..., 0] >= 0) & (coordinates[..., 0] <= w - 1)
                      & (coordinates[..., 1] >= 0) & (coordinates[..., 1] <= h - 1))
            valid = inside & (cycle_error <= 1.5 + .05 * magnitude) & (photo_error < .12)
            confidence[i] = valid * np.exp(-photo_error / .06) * np.exp(-cycle_error / 1.5)
            maps[i] = coordinates

    # Float32 preserves subpixel sampling; half precision normalized coordinates
    # can shift samples by roughly 0.1px at the demo's output resolution.
    maps[..., 0] = maps[..., 0] * (2. / max(w - 1, 1)) - 1.
    maps[..., 1] = maps[..., 1] * (2. / max(h - 1, 1)) - 1.
    return {"version": ALGORITHM_VERSION, "shape": tuple(source.shape),
            "grid": torch.from_numpy(maps), "confidence": torch.from_numpy(confidence),
            "prepare_seconds": time.perf_counter() - started}


class TemporalStabilizer:
    """Blend each frame with its motion-warped previous output at most 30%.

    ``process`` accepts successive output chunks, identified by original source
    frame indices. Chunk boundaries do not change the result. Index jumps or
    clip wrap reset the previous-frame dependency, avoiding unrelated blends.
    Only the final filtered frame is retained between calls. Inputs and outputs
    use CPU NCHW tensors in [-1,1]; arithmetic and warping run on ``device``.
    """

    def __init__(self, motion: dict, device="cuda", alpha: float = .3):
        if not math.isfinite(alpha) or not 0 <= alpha <= 1:
            raise ValueError("alpha must be finite and within [0,1]")
        if motion.get("version") != ALGORITHM_VERSION:
            raise ValueError("Unsupported motion cache version")
        self.shape = tuple(motion["shape"])
        if len(self.shape) != 4 or self.shape[0] < 1 or self.shape[1] != 3 or min(self.shape[2:]) < 1:
            raise ValueError("Invalid motion source shape")
        n, _, h, w = self.shape
        if (tuple(motion["grid"].shape) != (n - 1, h, w, 2)
                or tuple(motion["confidence"].shape) != (n - 1, h, w)):
            raise ValueError("Motion tensor shapes do not match source")
        self.device = torch.device(device)
        self.alpha = float(alpha)
        self.grid = motion["grid"].to(device=self.device, dtype=torch.float32).contiguous()
        self.confidence = motion["confidence"].to(device=self.device, dtype=torch.float32).contiguous()
        self._previous = None
        self._previous_index = None

    @torch.inference_mode()
    def process(self, frames: torch.Tensor, frame_indices: list[int]) -> torch.Tensor:
        _check_frames(frames, allow_empty=True)
        if tuple(frames.shape[1:]) != self.shape[1:] or len(frame_indices) != len(frames):
            raise ValueError("Chunk shape/indices do not match source")
        if any(not isinstance(index, Integral) or isinstance(index, bool)
               or not 0 <= index < self.shape[0] for index in frame_indices):
            raise ValueError("Frame indices must refer to original source frames")
        if len(frames) == 0:
            return frames.clone()
        current = frames.to(device=self.device, dtype=torch.float32)
        output = torch.empty_like(current)
        previous, previous_index = self._previous, self._previous_index
        for i, index in enumerate(frame_indices):
            if self.alpha and previous is not None and index == previous_index + 1:
                warped = F.grid_sample(previous, self.grid[index - 1:index],
                    mode="bilinear", padding_mode="border", align_corners=True)[0]
                # The probe thresholds are in [0,1], while serving tensors use
                # [-1,1]; convert the difference scale, not the full tensors.
                difference = (current[i] - warped).abs().mean(dim=0) * .5
                agreement = (difference < .18) * torch.exp(-difference / .10)
                weight = self.alpha * self.confidence[index - 1] * agreement
                output[i] = (current[i] * (1 - weight) + warped * weight).clamp(-1, 1)
            else:
                output[i] = current[i]
            previous, previous_index = output[i:i + 1], int(index)
        # Clone to avoid retaining storage for an entire previously emitted chunk.
        self._previous = previous.clone()
        self._previous_index = previous_index
        return output.to(device="cpu", dtype=frames.dtype)
