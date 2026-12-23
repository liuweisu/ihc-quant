"""A simulated IHC slide, built with the forward model that unmixing inverts.

Tiles are not painted brown and blue by hand. Two concentration maps are drawn — one
for haematoxylin, one for the DAB reaction product — and pushed through
:func:`ihcquant.stains.combine_stains`, which is exactly the Beer-Lambert mixing model
that colour deconvolution inverts. The classical baseline therefore has a fair chance
of being right, and the learned model is not rewarded for exploiting an artefact of the
simulation.

What varies between simulated *slides* is what varies between real ones: how strongly
the section took the counterstain, the hue of the chromogen, how much non-specific
background the protocol left, focus, and the proportion of positive cells. Tiles are
grouped by slide, and the splits keep a slide whole, because the honest question is
whether a model trained on some slides works on slides it has never seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from ..stains import HDAB_VECTORS, combine_stains

BACKGROUND = 0
NEGATIVE = 1
POSITIVE = 2
CLASS_NAMES = {BACKGROUND: "background", NEGATIVE: "negative nucleus", POSITIVE: "positive nucleus"}


@dataclass
class SlideStyle:
    """How one simulated slide was stained, scanned and focused.

    Attributes:
        haematoxylin_gain: strength of the nuclear counterstain.
        dab_gain: strength of the chromogen in positive nuclei.
        background_dab: non-specific brown over the whole tile, the most common reason
            a naive threshold over-calls positivity.
        hue_jitter: rotation applied to the stain vectors, standing in for a different
            chromogen lot or scanner white balance.
        blur: out-of-focus sigma in pixels.
        noise: sensor noise.
        positive_fraction: this slide's true labelling index.
        density: nuclei per 10,000 pixels.
    """

    haematoxylin_gain: float = 0.9
    dab_gain: float = 1.1
    background_dab: float = 0.04
    hue_jitter: float = 0.0
    blur: float = 0.7
    noise: float = 0.012
    positive_fraction: float = 0.3
    density: float = 11.0


@dataclass
class SimulationConfig:
    """How many slides and tiles to make, and how much they differ."""

    tile_size: int = 128
    tiles_per_slide: int = 24
    n_slides: int = 8
    nucleus_radius: tuple[float, float] = (4.0, 8.0)
    touching_fraction: float = 0.35
    styles: list[SlideStyle] = field(default_factory=list)


def _rotate_vectors(vectors: np.ndarray, angle: float) -> np.ndarray:
    """Rotate the two stain directions slightly within their own plane."""
    out = vectors.copy()
    first, second = out[0], out[1]
    out[0] = np.cos(angle) * first + np.sin(angle) * second
    out[1] = -np.sin(angle) * first + np.cos(angle) * second
    out[:2] /= np.linalg.norm(out[:2], axis=1, keepdims=True)
    return out


def random_styles(n_slides: int, seed: int = 0, shifted: bool = False) -> list[SlideStyle]:
    """Draw per-slide staining styles.

    Args:
        n_slides: how many slides to describe.
        seed: RNG seed.
        shifted: draw from a different laboratory's range — weaker counterstain, a
            browner, stronger chromogen, more non-specific background and softer focus.
            Used for the out-of-distribution test that stain normalisation targets.
    """
    rng = np.random.default_rng(seed)
    styles = []
    for _ in range(n_slides):
        if shifted:
            styles.append(
                SlideStyle(
                    haematoxylin_gain=rng.uniform(0.45, 0.65),
                    dab_gain=rng.uniform(1.4, 1.9),
                    background_dab=rng.uniform(0.10, 0.18),
                    hue_jitter=rng.uniform(0.12, 0.24),
                    blur=rng.uniform(1.0, 1.6),
                    noise=rng.uniform(0.015, 0.030),
                    positive_fraction=rng.uniform(0.10, 0.60),
                    density=rng.uniform(9.0, 13.0),
                )
            )
        else:
            styles.append(
                SlideStyle(
                    haematoxylin_gain=rng.uniform(0.75, 1.05),
                    dab_gain=rng.uniform(0.9, 1.3),
                    background_dab=rng.uniform(0.02, 0.07),
                    hue_jitter=rng.uniform(-0.05, 0.05),
                    blur=rng.uniform(0.5, 0.9),
                    noise=rng.uniform(0.008, 0.018),
                    positive_fraction=rng.uniform(0.10, 0.60),
                    density=rng.uniform(9.0, 13.0),
                )
            )
    return styles


def _draw_nucleus(shape: tuple[int, int], centre, radius, elongation, angle) -> np.ndarray:
    ys, xs = np.ogrid[: shape[0], : shape[1]]
    dy, dx = ys - centre[0], xs - centre[1]
    cos, sin = np.cos(angle), np.sin(angle)
    u = dx * cos + dy * sin
    v = -dx * sin + dy * cos
    return (u / (radius * elongation)) ** 2 + (v / radius) ** 2 <= 1.0


def simulate_tile(style: SlideStyle, config: SimulationConfig, rng: np.random.Generator) -> dict:
    """Make one tile and everything needed to score a prediction on it.

    Returns a dict with ``rgb`` (H, W, 3) in [0, 1], ``labels`` (H, W) holding
    background/negative/positive, ``instances`` (H, W) with one integer per nucleus,
    and ``labelling_index``, the true fraction of nuclei that are positive.
    """
    size = config.tile_size
    n_nuclei = max(1, int(rng.poisson(style.density * (size * size) / 10_000)))

    instances = np.zeros((size, size), dtype=np.int32)
    labels = np.zeros((size, size), dtype=np.uint8)
    haem = np.zeros((size, size), dtype=float)
    dab = np.full((size, size), style.background_dab, dtype=float)

    centres: list[np.ndarray] = []
    n_positive = 0
    for index in range(1, n_nuclei + 1):
        radius = rng.uniform(*config.nucleus_radius)
        # Some nuclei are placed against an existing one, so the segmentation has to
        # separate touching objects rather than counting blobs.
        if centres and rng.random() < config.touching_fraction:
            anchor = centres[rng.integers(len(centres))]
            offset = rng.normal(size=2)
            offset /= np.linalg.norm(offset) + 1e-9
            centre = anchor + offset * radius * rng.uniform(1.1, 1.7)
        else:
            centre = rng.uniform(radius, size - radius, size=2)
        centre = np.clip(centre, radius, size - radius)

        disc = _draw_nucleus(
            (size, size), centre, radius, rng.uniform(0.75, 1.35), rng.uniform(0, np.pi)
        )
        if disc.sum() == 0:
            continue
        centres.append(centre)
        instances[disc] = index

        positive = rng.random() < style.positive_fraction
        n_positive += int(positive)
        labels[disc] = POSITIVE if positive else NEGATIVE

        # A positive nucleus still takes some counterstain, just less of it.
        haem[disc] = style.haematoxylin_gain * rng.uniform(0.75, 1.1) * (0.45 if positive else 1.0)
        if positive:
            dab[disc] += style.dab_gain * rng.uniform(0.6, 1.2)

    # Faint cytoplasm and stroma, so the background is tissue rather than blank glass.
    texture = ndimage.gaussian_filter(rng.normal(size=(size, size)), 8.0)
    texture = (texture - texture.min()) / (np.ptp(texture) + 1e-9)
    haem += 0.10 * texture

    haem = ndimage.gaussian_filter(haem, style.blur)
    dab = ndimage.gaussian_filter(dab, style.blur)

    concentrations = np.stack([haem, dab, np.zeros_like(haem)], axis=-1)
    rgb = combine_stains(concentrations, _rotate_vectors(HDAB_VECTORS, style.hue_jitter))
    rgb = np.clip(rgb + rng.normal(0, style.noise, rgb.shape), 0.0, 1.0)

    return {
        "rgb": rgb.astype(np.float32),
        "labels": labels,
        "instances": instances,
        "labelling_index": float(n_positive / max(len(centres), 1)),
        "n_nuclei": len(centres),
        "n_positive": n_positive,
    }


def simulate_slides(config: SimulationConfig, seed: int = 0, shifted: bool = False) -> list[dict]:
    """Make every tile of every slide, each tile tagged with its ``slide_id``."""
    styles = config.styles or random_styles(config.n_slides, seed=seed, shifted=shifted)
    prefix = "shift" if shifted else "slide"
    tiles: list[dict] = []
    for slide_index, style in enumerate(styles):
        rng = np.random.default_rng(seed * 1000 + slide_index)
        for tile_index in range(config.tiles_per_slide):
            tile = simulate_tile(style, config, rng)
            tile["slide_id"] = f"{prefix}{slide_index:02d}"
            tile["tile_id"] = f"{prefix}{slide_index:02d}_{tile_index:03d}"
            tile["style"] = style
            tiles.append(tile)
    return tiles
