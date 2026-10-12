"""Exploratory motion metrics and causal smoothing; not demo serving code."""
import time

import cv2
import numpy as np

cv2.setNumThreads(1)


def _frames(frames):
    frames = np.asarray(frames, dtype=np.float32)
    if frames.ndim != 4 or frames.shape[-1] != 3 or len(frames) < 1:
        raise ValueError("Expected N,H,W,3 RGB frames")
    if not np.isfinite(frames).all() or frames.min() < 0 or frames.max() > 1:
        raise ValueError("Frames must be finite and within [0,1]")
    return frames


def _warp(frame, coordinates):
    return cv2.remap(frame, coordinates[..., 0], coordinates[..., 1],
                     cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def prepare_motion(source):
    """Estimate source flow at <=256 px; return full-size backward maps and masks.

    maps[i] samples previous frame i at coordinates for current frame i+1.
    Validity uses image bounds, forward/backward flow consistency, and source
    photometric agreement. This excludes many occlusions but is not ground truth.
    """
    started = time.perf_counter()
    source = _frames(source)
    n, h, w, _ = source.shape
    scale = min(1., 256. / max(h, w))
    sw, sh = max(8, round(w * scale)), max(8, round(h * scale))
    gray = [cv2.cvtColor(cv2.resize(np.round(f * 255).astype(np.uint8),
             (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY) for f in source]
    estimator = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    grid = np.stack((xx, yy), axis=-1)
    maps = np.empty((n - 1, h, w, 2), np.float32)
    valid = np.empty((n - 1, h, w), bool)
    confidence = np.empty((n - 1, h, w), np.float32)
    for i in range(n - 1):
        backward = estimator.calc(gray[i + 1], gray[i], None)
        forward = estimator.calc(gray[i], gray[i + 1], None)
        backward = cv2.resize(backward, (w, h)) * np.array([w / sw, h / sh], np.float32)
        forward = cv2.resize(forward, (w, h)) * np.array([w / sw, h / sh], np.float32)
        coordinates = grid + backward
        sampled_forward = _warp(forward, coordinates)
        cycle_error = np.linalg.norm(backward + sampled_forward, axis=-1)
        magnitude = np.linalg.norm(backward, axis=-1) + np.linalg.norm(sampled_forward, axis=-1)
        photo_error = np.abs(source[i + 1] - _warp(source[i], coordinates)).mean(axis=-1)
        inside = ((coordinates[..., 0] >= 0) & (coordinates[..., 0] <= w - 1)
                  & (coordinates[..., 1] >= 0) & (coordinates[..., 1] <= h - 1))
        mask = inside & (cycle_error <= 1.5 + .05 * magnitude) & (photo_error < .12)
        maps[i], valid[i] = coordinates, mask
        confidence[i] = mask * np.exp(-photo_error / .06) * np.exp(-cycle_error / 1.5)
    return {"shape": source.shape, "maps": maps, "valid": valid,
            "confidence": confidence, "prepare_seconds": time.perf_counter() - started}


def _check_motion(frames, motion):
    if frames.shape != tuple(motion["shape"]):
        raise ValueError("Edited frames and motion source must have the same shape")


def metrics(frames, motion, stride):
    """Motion L1 is measured only on source-valid pixels, not edited-flow pixels.

    Boundary classification assumes output starts at source frame zero. Lower
    error can also indicate blur/frozen content; always inspect alongside videos.
    """
    frames = _frames(frames)
    _check_motion(frames, motion)
    if not isinstance(stride, (int, np.integer)) or stride < 1:
        raise ValueError("stride must be a positive integer")
    totals = {name: [0., 0] for name in ("all", "boundary", "within")}
    per_transition, raw = [], []
    for i in range(1, len(frames)):
        error = np.abs(frames[i] - _warp(frames[i - 1], motion["maps"][i - 1])).mean(axis=-1)
        mask = motion["valid"][i - 1]
        total, count = float(error[mask].sum(dtype=np.float64)), int(mask.sum())
        group = "boundary" if i % stride == 0 else "within"
        for key in ("all", group):
            totals[key][0] += total
            totals[key][1] += count
        adjacent = float(np.abs(frames[i] - frames[i - 1]).mean())
        raw.append(adjacent)
        per_transition.append({"frame": i, "boundary": group == "boundary",
            "motion_l1": total / count if count else None,
            "valid_fraction": float(mask.mean()), "raw_l1": adjacent})
    sharpness = [float(np.abs(cv2.Laplacian(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), cv2.CV_32F)).mean())
                 for f in frames]
    return {"motion_l1": {k: value / count if count else None for k, (value, count) in totals.items()},
            "raw_adjacent_l1": float(np.mean(raw)) if raw else None,
            "sharpness_laplacian": float(np.mean(sharpness)),
            "valid_fraction": float(motion["valid"].mean()) if len(frames) > 1 else None,
            "per_transition": per_transition,
            "caveat": "Source-flow estimate; lower temporal error may reflect blur or frozen detail. "
                      "Laplacian is a sharpness/noise proxy, not perceptual quality."}


def smooth(frames, motion, alpha=.3):
    """Causal blend with motion-warped previous OUTPUT; no future-frame access."""
    frames = _frames(frames)
    _check_motion(frames, motion)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and within [0,1]")
    output = frames.copy()
    for i in range(1, len(frames)):
        previous = _warp(output[i - 1], motion["maps"][i - 1])
        difference = np.abs(frames[i] - previous).mean(axis=-1)
        # Large edited-color disagreements are likely disocclusions or mismatches.
        agreement = (difference < .18) * np.exp(-difference / .10)
        weight = (alpha * motion["confidence"][i - 1] * agreement)[..., None]
        output[i] = np.clip(frames[i] * (1 - weight) + previous * weight, 0, 1)
    return output


def smooth_gpu(frames, motion, alpha=.3, device="cuda"):
    """Same causal filter on GPU; accepts/returns NumPy including all transfers.

    Full-precision bilinear grid_sample differs slightly from OpenCV remap's
    quantized interpolation table. Source-derived confidence/masks are unchanged.
    """
    import torch
    import torch.nn.functional as F

    frames = _frames(frames)
    _check_motion(frames, motion)
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and within [0,1]")
    n, h, w, _ = frames.shape
    with torch.inference_mode():
        current = torch.from_numpy(frames).to(device).permute(0, 3, 1, 2).contiguous()
        grids = torch.from_numpy(motion["maps"]).to(device).clone()
        grids[..., 0] = grids[..., 0] * (2. / max(w - 1, 1)) - 1.
        grids[..., 1] = grids[..., 1] * (2. / max(h - 1, 1)) - 1.
        confidence = torch.from_numpy(motion["confidence"]).to(device)
        output = torch.empty_like(current)
        output[0] = current[0]
        for i in range(1, n):
            previous = F.grid_sample(output[i - 1:i], grids[i - 1:i],
                mode="bilinear", padding_mode="border", align_corners=True)[0]
            difference = (current[i] - previous).abs().mean(dim=0)
            agreement = (difference < .18) * torch.exp(-difference / .10)
            weight = alpha * confidence[i - 1] * agreement
            output[i] = (current[i] * (1 - weight) + previous * weight).clamp(0, 1)
        return output.permute(0, 2, 3, 1).contiguous().cpu().numpy()


def _self_test():
    rng = np.random.default_rng(42)
    base = cv2.GaussianBlur(rng.random((160, 320, 3), dtype=np.float32), (0, 0), 1.)
    shifted = cv2.warpAffine(base, np.float32([[1, 0, 7], [0, 1, 3]]), (320, 160))
    frames = np.stack((base, shifted))
    yy, xx = np.mgrid[:160, :320].astype(np.float32)
    known_backward = np.stack((xx - 7, yy - 3), axis=-1)
    np.testing.assert_allclose(_warp(base, known_backward)[5:-5, 10:-10], shifted[5:-5, 10:-10], atol=1e-6)
    motion = prepare_motion(frames)
    estimated = motion["maps"][0] - np.stack((xx, yy), axis=-1)
    median = np.median(estimated[20:-20, 20:-20].reshape(-1, 2), axis=0)
    np.testing.assert_allclose(median, [-7, -3], atol=1.)
    result = smooth(frames, motion)
    assert result.shape == frames.shape and np.isfinite(result).all()
    np.testing.assert_array_equal(smooth(frames, motion, 0), frames)
    report = metrics(frames, motion, 1)
    assert report["motion_l1"]["all"] < .01
    assert report["motion_l1"]["within"] is None
    print({"self_test": "passed", "backward_translation": median.tolist(),
           "motion_l1": report["motion_l1"]["all"], "valid_fraction": report["valid_fraction"]})


if __name__ == "__main__":
    _self_test()
