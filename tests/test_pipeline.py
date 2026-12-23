"""Segmentation, counting and the metrics that score them."""

from __future__ import annotations

import numpy as np
import torch

from ihcquant.baseline import classical_pipeline, segment_nuclei
from ihcquant.data.simulate import NEGATIVE, POSITIVE, SimulationConfig, SlideStyle, simulate_tile
from ihcquant.metrics import (
    agreement,
    concordance_correlation,
    detection_scores,
    dice_per_class,
    match_instances,
)
from ihcquant.models.unet import UNet, UNetConfig
from ihcquant.train import labelling_index, labels_to_instances


def test_unet_keeps_the_input_resolution() -> None:
    model = UNet(UNetConfig(base_channels=8, depth=2))
    out = model(torch.randn(2, 3, 64, 64))
    assert tuple(out.shape) == (2, 3, 64, 64)


def test_unet_handles_a_size_that_does_not_halve_cleanly() -> None:
    model = UNet(UNetConfig(base_channels=8, depth=2))
    assert tuple(model(torch.randn(1, 3, 50, 70)).shape) == (1, 3, 50, 70)


def test_watershed_splits_two_touching_nuclei() -> None:
    """Connected components would call this one object; the readout is a count."""
    labels = np.zeros((40, 60), dtype=np.uint8)
    ys, xs = np.ogrid[:40, :60]
    for centre in (22, 38):
        labels[((xs - centre) ** 2 + (ys - 20) ** 2) <= 81] = NEGATIVE
    instances = labels_to_instances(labels, min_distance=3)
    assert len({i for i in np.unique(instances) if i}) == 2


def test_labelling_index_counts_nuclei_not_pixels() -> None:
    """One large positive nucleus and three small negative ones is an index of 25%."""
    instances = np.zeros((20, 40), dtype=np.int32)
    labels = np.zeros((20, 40), dtype=np.uint8)
    instances[2:18, 2:18] = 1
    labels[2:18, 2:18] = POSITIVE
    for index, col in enumerate((22, 28, 34), start=2):
        instances[9:12, col : col + 3] = index
        labels[9:12, col : col + 3] = NEGATIVE
    index_value, n_nuclei, n_positive = labelling_index(instances, labels)
    assert (n_nuclei, n_positive) == (4, 1)
    assert index_value == 0.25


def test_classical_pipeline_finds_most_nuclei() -> None:
    tile = simulate_tile(SlideStyle(), SimulationConfig(), np.random.default_rng(4))
    out = classical_pipeline(tile["rgb"])
    assert out["n_nuclei"] > 0
    assert 0.0 <= out["labelling_index"] <= 1.0
    assert detection_scores(tile["instances"], out["instances"])["f1"] > 0.3


def test_segmentation_returns_nothing_on_a_blank_tile() -> None:
    blank = np.ones((32, 32, 3), dtype=np.float32)
    assert segment_nuclei(blank).max() == 0


def test_dice_is_one_for_a_perfect_prediction() -> None:
    truth = np.array([[0, 1], [2, 2]])
    dice = dice_per_class(truth, truth.copy())
    assert all(value == 1.0 for value in dice.values())


def test_matching_rejects_a_poor_overlap() -> None:
    truth = np.zeros((20, 20), dtype=np.int32)
    truth[2:12, 2:12] = 1
    prediction = np.zeros((20, 20), dtype=np.int32)
    prediction[10:18, 10:18] = 1  # touches a corner only
    matches, false_positives, false_negatives = match_instances(truth, prediction)
    assert matches == [] and false_positives == 1 and false_negatives == 1


def test_concordance_is_one_for_identical_measurements() -> None:
    values = np.array([0.1, 0.4, 0.6, 0.9])
    assert concordance_correlation(values, values) == 1.0


def test_concordance_punishes_a_constant_offset() -> None:
    """Pearson correlation would be 1.0 here; agreement must not be."""
    values = np.array([0.1, 0.4, 0.6, 0.9])
    assert concordance_correlation(values, values + 0.2) < 0.9


def test_agreement_reports_bias_in_percentage_points() -> None:
    truth = np.array([0.2, 0.4, 0.6])
    out = agreement(truth, truth + 0.05)
    assert abs(out["bias_pp"] - 5.0) < 1e-6
    assert abs(out["mae_pp"] - 5.0) < 1e-6
