"""Stain unmixing: the physics IHC quantification rests on.

Transmitted light through a stained section follows the Beer-Lambert law, so the
*optical density* OD = -log10(I / I0) is linear in dye concentration while the RGB
intensity is not. Ruifrok and Johnston (2001) used that to separate a colour image
into one channel per stain, given each stain's OD direction in RGB. Everything in this
module is that transform and its inverse.

One caveat decides how the rest of this repository is designed: **DAB does not obey
Beer-Lambert**. Its reaction product has a broad, featureless absorbance spectrum and
scatters light, so the DAB channel is not proportional to how much antigen is present.
It is a reliable indicator of *where* the stain is, not of *how much*. That is why this
package classifies nuclei as positive or negative and reports a proportion, rather than
reporting DAB optical density as if it were a concentration.
"""

from __future__ import annotations

import numpy as np

#: Stain vectors from Ruifrok and Johnston, as used by ImageJ's Colour Deconvolution
#: and scikit-image: rows are haematoxylin, DAB (eosin's row is kept for H&E work).
#: Each row is a unit vector of optical density in (R, G, B).
HDAB_VECTORS = np.array(
    [
        [0.650, 0.704, 0.286],  # haematoxylin, blue-purple nuclear counterstain
        [0.268, 0.570, 0.776],  # DAB, brown reaction product
        [0.000, 0.000, 0.000],  # filled below with the cross product
    ]
)

EPS = 1e-6


def _complete_basis(vectors: np.ndarray) -> np.ndarray:
    """Fill a zero third row with a vector orthogonal to the first two.

    Two stains leave the 3x3 system underdetermined; the conventional fix is a third
    direction orthogonal to both, so the matrix can be inverted and any residual colour
    lands in a channel of its own instead of leaking into the stains.
    """
    basis = vectors.copy().astype(float)
    for i in range(3):
        norm = np.linalg.norm(basis[i])
        if norm > EPS:
            basis[i] /= norm
    if np.linalg.norm(basis[2]) < EPS:
        third = np.cross(basis[0], basis[1])
        basis[2] = third / (np.linalg.norm(third) + EPS)
    return basis


def rgb_to_od(rgb: np.ndarray, background: float = 255.0) -> np.ndarray:
    """Convert RGB in [0, 1] or [0, 255] to optical density.

    Zeros are clipped away first: a perfectly black pixel has infinite OD, which is a
    sensor artefact rather than an infinitely thick dye layer.
    """
    arr = np.asarray(rgb, dtype=float)
    if arr.max() <= 1.0 + EPS:
        arr = arr * 255.0
    arr = np.clip(arr, 1.0, background)
    return -np.log10(arr / background)


def od_to_rgb(od: np.ndarray, background: float = 255.0) -> np.ndarray:
    """Inverse of :func:`rgb_to_od`, returning floats in [0, 1]."""
    rgb = background * np.power(10.0, -np.asarray(od, dtype=float))
    return np.clip(rgb / 255.0, 0.0, 1.0)


def separate_stains(rgb: np.ndarray, vectors: np.ndarray = HDAB_VECTORS) -> np.ndarray:
    """Unmix an RGB image into per-stain concentration maps.

    Args:
        rgb: ``(H, W, 3)`` image.
        vectors: ``(3, 3)`` matrix of stain OD directions; the default is H-DAB.

    Returns:
        ``(H, W, 3)`` array whose channels are haematoxylin, DAB and the residual.
    """
    basis = _complete_basis(vectors)
    od = rgb_to_od(rgb).reshape(-1, 3)
    concentrations = od @ np.linalg.inv(basis)
    return concentrations.reshape(*np.asarray(rgb).shape[:2], 3)


def combine_stains(concentrations: np.ndarray, vectors: np.ndarray = HDAB_VECTORS) -> np.ndarray:
    """Render stain concentration maps back to RGB — the forward model.

    This is what makes the simulator in :mod:`ihcquant.data.simulate` principled rather
    than decorative: tiles are built by choosing concentrations and pushing them
    through exactly the model that colour deconvolution inverts.
    """
    basis = _complete_basis(vectors)
    shape = np.asarray(concentrations).shape
    od = np.asarray(concentrations).reshape(-1, 3) @ basis
    return od_to_rgb(od).reshape(*shape[:2], 3)


def optical_density_sum(rgb: np.ndarray) -> np.ndarray:
    """Total OD per pixel — a simple, stain-agnostic measure of "how much tissue"."""
    return rgb_to_od(rgb).sum(axis=-1)


def estimate_stain_vectors(rgb: np.ndarray, beta: float = 0.15, alpha: float = 1.0) -> np.ndarray:
    """Estimate two stain vectors from an image itself (Macenko et al., 2009).

    Pixels with almost no stain are dropped, the rest are projected onto the plane of
    greatest variation in OD space, and the extreme angles in that plane are taken as
    the two stain directions. Used for stain normalisation, where the point is to make
    a slide from one laboratory look like a slide from another.

    Args:
        rgb: ``(H, W, 3)`` image.
        beta: OD below which a pixel counts as background and is ignored.
        alpha: percentile for the robust min/max angle, in percent.
    """
    od = rgb_to_od(rgb).reshape(-1, 3)
    tissue = od[od.sum(axis=1) > beta]
    if tissue.shape[0] < 32:  # too little tissue to estimate anything from
        return HDAB_VECTORS.copy()

    _, _, vt = np.linalg.svd(tissue - tissue.mean(axis=0, keepdims=True), full_matrices=False)
    plane = vt[:2].T
    projected = tissue @ plane
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    lo, hi = np.percentile(angles, [alpha, 100 - alpha])

    first = plane @ np.array([np.cos(lo), np.sin(lo)])
    second = plane @ np.array([np.cos(hi), np.sin(hi)])
    vectors = np.stack([np.abs(first), np.abs(second), np.zeros(3)])
    vectors[:2] /= np.linalg.norm(vectors[:2], axis=1, keepdims=True) + EPS

    # Order them so the channel that looks most like DAB is second, as in HDAB_VECTORS.
    if np.dot(vectors[0], HDAB_VECTORS[1]) > np.dot(vectors[1], HDAB_VECTORS[1]):
        vectors[[0, 1]] = vectors[[1, 0]]
    return vectors


def normalise_stains(
    rgb: np.ndarray, target: np.ndarray = HDAB_VECTORS, percentile: float = 99.0
) -> np.ndarray:
    """Re-render an image as if it had been stained with the target stain vectors.

    Staining strength and hue drift between laboratories, protocols and scanners, and a
    model trained on one laboratory's slides often fails on another's for no other
    reason. Normalisation removes that difference before the model sees the image; the
    experiment in :mod:`ihcquant.experiments` measures how much it helps.
    """
    source = estimate_stain_vectors(rgb)
    concentrations = separate_stains(rgb, source)

    flat = concentrations.reshape(-1, 3)
    scale = np.percentile(flat[:, :2], percentile, axis=0)
    target_scale = np.array([1.0, 1.0])
    with np.errstate(divide="ignore", invalid="ignore"):
        factor = np.where(scale > EPS, target_scale / scale, 1.0)
    flat = flat.copy()
    flat[:, :2] *= factor
    return combine_stains(flat.reshape(concentrations.shape), target)
