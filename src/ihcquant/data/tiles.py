"""Tiles as tensors, and splits that keep a slide whole."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from ..stains import normalise_stains


class TileDataset(Dataset):
    """RGB tiles with per-pixel class labels.

    Args:
        tiles: dicts as produced by :func:`ihcquant.data.simulate.simulate_tile`.
        augment: flips and quarter turns. Nuclei have no canonical orientation, so
            these are label-preserving; nothing that changes colour is applied, because
            colour is the signal.
        normalise: run stain normalisation on every tile before it reaches the model.
    """

    def __init__(
        self, tiles: Sequence[dict], augment: bool = False, normalise: bool = False
    ) -> None:
        self.tiles = list(tiles)
        self.augment = augment
        self.normalise = normalise
        self._cache: dict[int, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.tiles)

    def image(self, idx: int) -> np.ndarray:
        """The tile as the model sees it, normalised once and cached."""
        if not self.normalise:
            return self.tiles[idx]["rgb"]
        if idx not in self._cache:
            self._cache[idx] = normalise_stains(self.tiles[idx]["rgb"]).astype(np.float32)
        return self._cache[idx]

    def __getitem__(self, idx: int) -> dict:
        tile = self.tiles[idx]
        rgb = self.image(idx)
        labels = tile["labels"]

        if self.augment:
            rng = np.random.default_rng()
            turns = int(rng.integers(4))
            rgb, labels = np.rot90(rgb, turns, (0, 1)), np.rot90(labels, turns, (0, 1))
            if rng.random() < 0.5:
                rgb, labels = rgb[:, ::-1], labels[:, ::-1]

        return {
            "image": torch.as_tensor(np.ascontiguousarray(rgb.transpose(2, 0, 1)).copy()),
            "labels": torch.as_tensor(np.ascontiguousarray(labels).copy(), dtype=torch.long),
            "index": idx,
        }


def make_loader(dataset: TileDataset, batch_size: int, shuffle: bool, seed: int = 0) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
    )


def split_by_slide(
    tiles: Sequence[dict], fractions: tuple[float, float, float] = (0.6, 0.2, 0.2), seed: int = 0
) -> tuple[list[dict], list[dict], list[dict]]:
    """Split tiles into train/validation/test so that no slide spans two splits.

    Tiles from one slide share a staining batch, a scanner setting and often the same
    piece of tissue. Splitting tiles at random lets a model memorise a slide's colour
    cast and score far better than it will on the next case that comes through the lab.
    """
    if not np.isclose(sum(fractions), 1.0):
        raise ValueError(f"fractions must sum to 1, got {fractions}")

    slides = sorted({tile["slide_id"] for tile in tiles})
    rng = np.random.default_rng(seed)
    rng.shuffle(slides)

    n = len(slides)
    cut_train = max(1, int(round(fractions[0] * n)))
    cut_val = min(n - 1, cut_train + max(1, int(round(fractions[1] * n))))
    groups = (set(slides[:cut_train]), set(slides[cut_train:cut_val]), set(slides[cut_val:]))
    return tuple([t for t in tiles if t["slide_id"] in group] for group in groups)  # type: ignore[return-value]
