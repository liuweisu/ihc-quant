"""The classical pipeline, and the honest baseline for everything else here.

This is how quantitative IHC was done before deep learning, and still is in a great
deal of routine image analysis: unmix the stains, threshold the nuclear signal, split
touching nuclei with a watershed, then call each nucleus positive or negative on its
mean DAB. It needs no training data, runs in milliseconds and every step can be
inspected.

It is included because a learned model that cannot beat it is not worth deploying, and
because it fails in an instructive way: its thresholds are absolute, so a slide stained
a little more strongly moves every number at once.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu
from skimage.morphology import remove_small_holes, remove_small_objects
from skimage.segmentation import watershed

from .data.simulate import NEGATIVE, POSITIVE
from .stains import separate_stains


def _remove_small_objects(mask: np.ndarray, size: int) -> np.ndarray:
    """scikit-image renamed this parameter in 0.26; accept both spellings."""
    try:
        return remove_small_objects(mask, max_size=size)
    except TypeError:
        return remove_small_objects(mask, min_size=size)


def _remove_small_holes(mask: np.ndarray, size: int) -> np.ndarray:
    """As above, for hole filling."""
    try:
        return remove_small_holes(mask, max_size=size)
    except TypeError:
        return remove_small_holes(mask, area_threshold=size)


def segment_nuclei(rgb: np.ndarray, min_size: int = 25, min_distance: int = 4) -> np.ndarray:
    """Find nuclei and split the ones that touch.

    Both stains mark nuclei — haematoxylin the negative ones, DAB the positive ones —
    so the nuclear signal is their sum, and a single Otsu threshold on it finds both
    kinds at once. The distance-transform watershed then cuts touching nuclei at their
    neck, which plain connected components cannot do.

    Returns an integer label image, zero for background.
    """
    concentrations = separate_stains(rgb)
    nuclear = concentrations[..., 0] + concentrations[..., 1]
    nuclear = ndimage.gaussian_filter(nuclear, 1.0)

    if np.ptp(nuclear) < 1e-6:
        return np.zeros(nuclear.shape, dtype=np.int32)

    mask = nuclear > threshold_otsu(nuclear)
    mask = _remove_small_holes(mask, min_size)
    mask = _remove_small_objects(mask, min_size)
    if not mask.any():
        return np.zeros(mask.shape, dtype=np.int32)

    distance = ndimage.distance_transform_edt(mask)
    peaks = peak_local_max(distance, min_distance=min_distance, labels=mask)
    markers = np.zeros(mask.shape, dtype=np.int32)
    for i, (row, col) in enumerate(peaks, start=1):
        markers[row, col] = i
    if markers.max() == 0:
        markers, _ = ndimage.label(mask)

    return watershed(-distance, markers, mask=mask).astype(np.int32)


def classify_positivity(
    rgb: np.ndarray, instances: np.ndarray, threshold: float | None = None
) -> tuple[np.ndarray, dict[int, float]]:
    """Call each nucleus positive or negative on its mean DAB concentration.

    Args:
        rgb: the tile.
        instances: label image from :func:`segment_nuclei`.
        threshold: fixed cut-off on mean DAB. When None, Otsu is run over the
            per-nucleus means, which adapts to the slide but needs both kinds present
            — on a slide where every nucleus is negative it will split the negatives in
            two. That failure is the reason a fixed threshold is also offered.

    Returns the per-pixel class map and the per-nucleus mean DAB.
    """
    dab = separate_stains(rgb)[..., 1]
    ids = [i for i in np.unique(instances) if i != 0]
    means = {int(i): float(dab[instances == i].mean()) for i in ids}

    if threshold is None:
        values = np.array(list(means.values()))
        threshold = float(threshold_otsu(values)) if values.size >= 3 else 0.35

    labels = np.zeros(instances.shape, dtype=np.uint8)
    for i, value in means.items():
        labels[instances == i] = POSITIVE if value > threshold else NEGATIVE
    return labels, means


def classical_pipeline(rgb: np.ndarray, threshold: float | None = None) -> dict:
    """Segment, classify and score one tile.

    Returns ``instances``, ``labels`` and ``labelling_index`` — the same three things
    the learned pipeline produces, so the two can be compared directly.
    """
    instances = segment_nuclei(rgb)
    labels, means = classify_positivity(rgb, instances, threshold)

    ids = [i for i in np.unique(instances) if i != 0]
    n_positive = sum(1 for i in ids if labels[instances == i].max() == POSITIVE)
    return {
        "instances": instances,
        "labels": labels,
        "n_nuclei": len(ids),
        "n_positive": n_positive,
        "labelling_index": float(n_positive / len(ids)) if ids else float("nan"),
        "dab_means": means,
    }
