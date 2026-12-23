"""The simulator's contract, and slide-level splitting."""

from __future__ import annotations

import numpy as np
import pytest

from ihcquant.data.simulate import (
    NEGATIVE,
    POSITIVE,
    SimulationConfig,
    SlideStyle,
    random_styles,
    simulate_slides,
    simulate_tile,
)
from ihcquant.data.tiles import TileDataset, split_by_slide


def test_labelling_index_matches_the_nuclei() -> None:
    tile = simulate_tile(SlideStyle(), SimulationConfig(), np.random.default_rng(0))
    assert tile["n_nuclei"] > 0
    assert tile["labelling_index"] == pytest.approx(tile["n_positive"] / tile["n_nuclei"])


def test_every_nucleus_pixel_has_a_class() -> None:
    tile = simulate_tile(SlideStyle(), SimulationConfig(), np.random.default_rng(1))
    nucleus = tile["instances"] > 0
    assert set(np.unique(tile["labels"][nucleus])) <= {NEGATIVE, POSITIVE}
    assert (tile["labels"][~nucleus] == 0).all()


def test_positive_fraction_is_respected_on_average() -> None:
    style = SlideStyle(positive_fraction=0.3)
    rng = np.random.default_rng(2)
    tiles = [simulate_tile(style, SimulationConfig(), rng) for _ in range(30)]
    observed = sum(t["n_positive"] for t in tiles) / sum(t["n_nuclei"] for t in tiles)
    assert 0.2 < observed < 0.4


def test_simulation_is_reproducible() -> None:
    a = simulate_tile(SlideStyle(), SimulationConfig(), np.random.default_rng(9))
    b = simulate_tile(SlideStyle(), SimulationConfig(), np.random.default_rng(9))
    assert np.allclose(a["rgb"], b["rgb"])


def test_shifted_styles_differ_from_the_home_laboratory() -> None:
    home = random_styles(6, seed=0)
    away = random_styles(6, seed=0, shifted=True)
    assert np.mean([s.background_dab for s in away]) > np.mean([s.background_dab for s in home])
    assert np.mean([s.haematoxylin_gain for s in away]) < np.mean(
        [s.haematoxylin_gain for s in home]
    )


def test_a_slide_never_spans_two_splits() -> None:
    tiles = simulate_slides(SimulationConfig(n_slides=6, tiles_per_slide=3, tile_size=32), seed=0)
    train, val, test = split_by_slide(tiles, seed=0)
    slides = [{t["slide_id"] for t in part} for part in (train, val, test)]
    assert not slides[0] & slides[1]
    assert not slides[0] & slides[2]
    assert not slides[1] & slides[2]
    assert len(train) + len(val) + len(test) == len(tiles)


def test_dataset_returns_tensors_of_the_right_shape() -> None:
    tiles = simulate_slides(SimulationConfig(n_slides=1, tiles_per_slide=2, tile_size=32), seed=0)
    item = TileDataset(tiles)[0]
    assert tuple(item["image"].shape) == (3, 32, 32)
    assert tuple(item["labels"].shape) == (32, 32)
