"""Prompt datasets for inversion-encoder training.

Training needs no images: pairs (z_T, z_0) are synthesised by the frozen one-step
teacher, so a plain list of prompts is the entire dataset. The paper uses
JourneyDB prompts (`journey_DB.txt`); LAION captions (`laion.csv`) also work.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator, List, Optional

from torch.utils.data import DataLoader, Dataset


def _strip_quoted(line: str) -> str:
    line = line.strip()
    if line.startswith('"') and line.endswith('"'):
        try:
            row = next(csv.reader([line]))
            if len(row) == 1:
                return row[0].strip()
        except csv.Error:
            pass
        return line[1:-1].strip()
    return line


class PromptTextDataset(Dataset):
    """One prompt per line (.txt) or a caption column (.csv)."""

    def __init__(self, path: str | Path, length: Optional[int] = None,
                 csv_column: Optional[str] = None, quiet: bool = False):
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"prompt file not found: {path}")

        if path.suffix == ".csv":
            prompts: List[str] = []
            with path.open("r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f) if csv_column else csv.reader(f)
                for row in reader:
                    prompts.append(row[csv_column] if csv_column else _strip_quoted(row[0]))
                    if length is not None and len(prompts) >= length:
                        break
        else:
            with path.open("r", encoding="utf-8", errors="replace") as f:
                prompts = [_strip_quoted(l) for l in f if l.strip()]
            if length is not None:
                prompts = prompts[:length]

        if not prompts:
            raise ValueError(f"no prompts parsed from {path}")
        self.prompts = prompts
        if not quiet:
            print(f"[osve] loaded {len(self.prompts)} prompts from {path}")

    def __len__(self) -> int:
        return len(self.prompts)

    def __getitem__(self, idx: int) -> str:
        return self.prompts[idx]


def infinite(loader: DataLoader, sampler=None) -> Iterator:
    """Cycle a DataLoader forever (training is step-based, not epoch-based).

    With a DistributedSampler, `set_epoch` must advance every pass or all ranks
    replay the same shard order forever.
    """
    epoch = 0
    while True:
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def build_prompt_loader(path: str | Path, batch_size: int, length: Optional[int] = None,
                        num_workers: int = 4, csv_column: Optional[str] = None,
                        world_size: int = 1, rank: int = 0, seed: int = 0) -> Iterator:
    """Infinite prompt stream. With world_size > 1 each rank sees a disjoint shard."""
    dataset = PromptTextDataset(path, length=length, csv_column=csv_column,
                               quiet=(rank != 0))
    sampler = None
    if world_size > 1:
        from torch.utils.data.distributed import DistributedSampler
        sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                     shuffle=True, seed=seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=(sampler is None),
                        sampler=sampler, num_workers=num_workers, drop_last=True)
    return infinite(loader, sampler)
