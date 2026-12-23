"""The unmixing maths, which everything else depends on."""

from __future__ import annotations

import numpy as np

from ihcquant.data.simulate import POSITIVE, SimulationConfig, SlideStyle, simulate_tile
from ihcquant.stains import (
    HDAB_VECTORS,
    combine_stains,
    estimate_stain_vectors,
    normalise_stains,
    od_to_rgb,
    rgb_to_od,
    separate_stains,
)


def test_optical_density_round_trip() -> None:
    rgb = np.random.default_rng(0).uniform(0.05, 1.0, (16, 16, 3))
    assert np.allclose(od_to_rgb(rgb_to_od(rgb)), rgb, atol=1e-6)


def test_unmixing_inverts_mixing() -> None:
    """separate_stains must undo combine_stains, or the baseline is measuring noise."""
    rng = np.random.default_rng(1)
    concentrations = np.zeros((12, 12, 3))
    concentrations[..., :2] = rng.uniform(0, 1.5, (12, 12, 2))
    rgb = combine_stains(concentrations)
    recovered = separate_stains(rgb)
    assert np.allclose(recovered[..., :2], concentrations[..., :2], atol=1e-4)


def test_dab_channel_is_highest_in_positive_nuclei() -> None:
    tile = simulate_tile(SlideStyle(), SimulationConfig(), np.random.default_rng(3))
    dab = separate_stains(tile["rgb"])[..., 1]
    positive = tile["labels"] == POSITIVE
    background = tile["labels"] == 0
    if positive.any():
        assert dab[positive].mean() > dab[background].mean() + 0.2


def test_estimated_vectors_resemble_the_reference() -> None:
    tile = simulate_tile(SlideStyle(), SimulationConfig(), np.random.default_rng(5))
    estimated = estimate_stain_vectors(tile["rgb"])
    # Cosine similarity with the textbook H-DAB directions; the estimate is data-driven
    # so it will not match exactly, but it must not point somewhere else entirely.
    for row in range(2):
        similarity = float(np.dot(estimated[row], HDAB_VECTORS[row]))
        assert similarity > 0.8, (row, similarity)


def test_normalisation_keeps_an_image_an_image() -> None:
    tile = simulate_tile(SlideStyle(hue_jitter=0.2), SimulationConfig(), np.random.default_rng(7))
    out = normalise_stains(tile["rgb"])
    assert out.shape == tile["rgb"].shape
    assert np.isfinite(out).all()
    assert 0.0 <= out.min() and out.max() <= 1.0
