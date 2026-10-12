"""Unified-Frame Editing (UFE) tiling primitives.

UFE concatenates N frame latents into a single (rows x cols) canvas so that one
forward pass of the one-step generator sees every frame at once; the generator's
self-attention then acts as cross-frame attention. Consistency therefore comes
from the layout, not from extra sampling steps.

Layout is row-major: index i lands at (i // cols, i % cols).
"""

from __future__ import annotations

import torch


def tile_latents_from_group(latent_group: torch.Tensor, grid_rows: int, grid_cols: int) -> torch.Tensor:
    """(N, C, h, w) -> (1, C, rows*h, cols*w), N == rows*cols."""
    n, c, h, w = latent_group.shape
    assert n == grid_rows * grid_cols, (
        f"group has {n} latents but grid is {grid_rows}x{grid_cols}")
    grid = latent_group.view(grid_rows, grid_cols, c, h, w).permute(2, 0, 3, 1, 4)
    return grid.reshape(1, c, grid_rows * h, grid_cols * w)


def untile_image_to_group(tiled: torch.Tensor, grid_rows: int, grid_cols: int) -> torch.Tensor:
    """(1, C, rows*h, cols*w) -> (rows*cols, C, h, w). Inverse of the above."""
    b, c, big_h, big_w = tiled.shape
    assert b == 1, "untile expects batch size 1"
    assert big_h % grid_rows == 0 and big_w % grid_cols == 0, (
        "tiled dimensions must divide evenly by the grid")
    h, w = big_h // grid_rows, big_w // grid_cols
    view = tiled.view(b, c, grid_rows, h, grid_cols, w).permute(0, 2, 4, 1, 3, 5)
    return view.reshape(grid_rows * grid_cols, c, h, w)


def pad_sequence_1d(seq: torch.Tensor, pad_size: int, mode: str = "reflect") -> torch.Tensor:
    """Pad a frame sequence along dim 0 by `pad_size` on both sides.

    Implemented by hand because F.pad has no 'reflect' mode for this layout.
    'reflect' mirrors around the first/last frame (excluding it); 'replicate'
    repeats the edge frame.
    """
    if pad_size == 0:
        return seq
    n = seq.shape[0]
    if mode == "reflect" and n <= pad_size:
        mode = "replicate"     # not enough frames to mirror

    if mode == "reflect":
        front = seq[1:pad_size + 1].flip(dims=[0])
        back = seq[-pad_size - 1:-1].flip(dims=[0])
    elif mode == "replicate":
        front = seq[:1].repeat(pad_size, 1, 1, 1)
        back = seq[-1:].repeat(pad_size, 1, 1, 1)
    else:
        raise ValueError(f"unknown padding mode {mode!r}; use reflect or replicate")
    return torch.cat([front, seq, back], dim=0)


def tile_with_growing_grid(group: torch.Tensor, rows: int, cols: int):
    """Tile a group whose length may exceed rows*cols (e.g. window + anchor).

    Grows `cols` until the grid fits, then repeats the last latent to fill.
    Returns (tiled, used_rows, used_cols, pad_count).
    """
    length = group.shape[0]
    used_rows, used_cols = rows, cols
    while used_rows * used_cols < length:
        used_cols += 1
    pad_count = used_rows * used_cols - length
    if pad_count > 0:
        group = torch.cat([group, group[-1:].repeat(pad_count, 1, 1, 1)], dim=0)
    return tile_latents_from_group(group, used_rows, used_cols), used_rows, used_cols, pad_count
