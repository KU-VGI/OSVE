"""Executable checks for source-flow direction and streaming stabilization."""

import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from osve.temporal import ALGORITHM_VERSION, TemporalStabilizer, prepare_motion


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    rng = np.random.default_rng(42)
    base = cv2.GaussianBlur(rng.random((160, 256, 3), dtype=np.float32), (0, 0), 1.)
    sources = np.stack([cv2.warpAffine(base, np.float32([[1, 0, 4 * i], [0, 1, 2 * i]]),
                                     (256, 160), borderMode=cv2.BORDER_REPLICATE) for i in range(6)])
    source = torch.from_numpy(sources).permute(0, 3, 1, 2).contiguous() * 2 - 1
    motion = prepare_motion(source)
    serialized = io.BytesIO()
    torch.save(motion, serialized)
    serialized.seek(0)
    motion = torch.load(serialized, weights_only=True)
    assert motion["version"] == ALGORITHM_VERSION

    yy, xx = np.mgrid[:160, :256].astype(np.float32)
    recovered_map = motion["grid"][0].numpy().copy()
    recovered_map[..., 0] = (recovered_map[..., 0] + 1) * (255 / 2.)
    recovered_map[..., 1] = (recovered_map[..., 1] + 1) * (159 / 2.)
    backward = recovered_map - np.stack((xx, yy), axis=-1)
    median = np.median(backward[20:-20, 20:-20].reshape(-1, 2), axis=0)
    np.testing.assert_allclose(median, [-4, -2], atol=.65)
    warped = F.grid_sample(source[:1], motion["grid"][:1], mode="bilinear",
                           padding_mode="border", align_corners=True)
    warp_error = float((warped - source[1:2]).abs()[..., 20:-20, 20:-20].mean())
    assert warp_error < .012, warp_error
    edited = (source + torch.tensor([0, .07, -.06, .05, -.04, .03])[:, None, None, None]).clamp(-1, 1)
    assert torch.equal(TemporalStabilizer(motion, device="cpu", alpha=0).process(edited, list(range(6))), edited)

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    results = []
    for device in devices:
        complete = TemporalStabilizer(motion, device=device).process(edited, list(range(6)))
        stream = TemporalStabilizer(motion, device=device)
        partitioned = torch.cat([stream.process(edited[:2], [0, 1]),
                                 stream.process(edited[2:3], [2]),
                                 stream.process(edited[3:], [3, 4, 5])])
        assert torch.equal(complete, partitioned), f"Chunk partition changed output on {device}"
        assert torch.equal(complete[0], edited[0])
        assert not torch.equal(complete[1:], edited[1:]), "Filter had no effect"
        assert torch.isfinite(complete).all() and complete.min() >= -1 and complete.max() <= 1

        rotated = [4, 5, 0, 1, 2, 3]
        stream = TemporalStabilizer(motion, device=device)
        chunks = [stream.process(edited[rotated[:3]], rotated[:3]),
                  stream.process(edited[rotated[3:]], rotated[3:])]
        rotate_output = torch.cat(chunks)
        canonical_prefix = TemporalStabilizer(motion, device=device).process(edited[:4], [0, 1, 2, 3])
        assert torch.equal(rotate_output[2:], canonical_prefix), "Filter blended across clip wrap"
        assert torch.equal(rotate_output[0], edited[4])
        stream.process(edited[3:4], [3])
        after_jump = stream.process(edited[5:6], [5])
        assert torch.equal(after_jump, edited[5:6]), "Filter blended across an index jump"

        # Compare actual filter against the independently written offline probe.
        from temporal_probe_metrics import smooth_gpu
        pixel_maps = motion["grid"].numpy().copy()
        pixel_maps[..., 0] = (pixel_maps[..., 0] + 1.) * (255 / 2.)
        pixel_maps[..., 1] = (pixel_maps[..., 1] + 1.) * (159 / 2.)
        old_motion = {"shape": sources.shape, "maps": pixel_maps,
                      "confidence": motion["confidence"].numpy()}
        offline = smooth_gpu((edited.permute(0, 2, 3, 1).numpy() + 1.) * .5,
                              old_motion, alpha=.3, device=device)
        error = float(np.max(np.abs(complete.permute(0, 2, 3, 1).numpy() - (offline * 2 - 1))))
        assert error < 2e-5, error
        results.append({"device": device, "chunk_partition_exact": True,
                        "loop_reset_exact": True, "offline_probe_max_error": error})
    print(json.dumps({"passed": True, "backward_translation": median.tolist(),
                      "source_warp_l1": warp_error, "weights_only_cache": True,
                      "results": results}, indent=2))


if __name__ == "__main__":
    main()
