"""Figures for the README, drawn from saved results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .data.simulate import NEGATIVE, POSITIVE  # noqa: E402
from .stains import separate_stains  # noqa: E402

ACCENT = "#C00A35"
INK = "#111111"
GREY = "#777777"
CLASS_COLOURS = np.array([[1.0, 1.0, 1.0], [0.25, 0.35, 0.75], [0.72, 0.42, 0.13]])


def _style(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e8e8e8", linewidth=0.8)
    ax.set_axisbelow(True)


def colourise(labels: np.ndarray) -> np.ndarray:
    """Class map to RGB: white background, blue negative, brown positive."""
    return CLASS_COLOURS[np.clip(labels, 0, 2)]


def tile_panel(tile: dict, prediction: dict, classical: dict, path: str | Path) -> None:
    """One tile: the image, its unmixed channels, the truth and both predictions."""
    concentrations = separate_stains(tile["rgb"])
    panels = [
        (tile["rgb"], "simulated IHC tile", None),
        (concentrations[..., 0], "haematoxylin channel", "Blues"),
        (concentrations[..., 1], "DAB channel", "copper_r"),
        (colourise(tile["labels"]), f"truth: LI {tile['labelling_index']:.0%}", None),
        (colourise(classical["labels"]), f"classical: LI {classical['labelling_index']:.0%}", None),
        (colourise(prediction["labels"]), f"U-Net: LI {prediction['labelling_index']:.0%}", None),
    ]
    fig, axes = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3.4))
    for ax, (image, title, cmap) in zip(axes, panels, strict=True):
        if image.ndim == 2:
            ax.imshow(image, cmap=cmap)
        else:
            ax.imshow(np.clip(image, 0, 1))
        ax.set_title(title, fontsize=10)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)


def method_bars(results: dict, path: str | Path) -> None:
    """Classical against U-Net on the metrics that matter, side by side."""
    keys = ["dice_positive", "detection_f1", "positivity_accuracy", "ccc"]
    titles = ["Dice, positive nuclei", "Detection F1", "Positivity accuracy", "Agreement (CCC)"]
    names = list(results)

    fig, axes = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 3.6))
    for ax, key, title in zip(axes, keys, titles, strict=True):
        means = [results[n][key]["mean"] for n in names]
        errs = [results[n][key]["std"] for n in names]
        colours = [ACCENT if n == "unet" else GREY for n in names]
        bars = ax.bar(range(len(names)), means, yerr=errs, capsize=4, color=colours)
        ax.set_xticks(range(len(names)), [n.replace("_", " ") for n in names], fontsize=9)
        ax.set_ylim(0, 1.05)
        ax.set_title(title, fontsize=10, loc="left")
        _style(ax)
        for bar, mean in zip(bars, means, strict=True):
            if not np.isnan(mean):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    mean + 0.02,
                    f"{mean:.2f}",
                    ha="center",
                    fontsize=9,
                )
    fig.suptitle(
        "Classical pipeline vs U-Net, held-out slides (mean ± SD over 3 seeds)",
        fontsize=12,
        x=0.02,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def bland_altman(results: dict, path: str | Path) -> None:
    """Agreement on the labelling index: scatter against truth, and the differences."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    ax = axes[0]
    for name, res in results.items():
        true = np.array(res["scatter"]["true"], dtype=float) * 100
        predicted = np.array(res["scatter"]["predicted"], dtype=float) * 100
        ax.scatter(
            true,
            predicted,
            s=26,
            alpha=0.75,
            linewidths=0,
            color=ACCENT if name == "unet" else GREY,
            label=name.replace("_", " "),
        )
    limits = [0, 100]
    ax.plot(limits, limits, color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel("True labelling index (%)")
    ax.set_ylabel("Predicted labelling index (%)")
    ax.set_title("Predicted against true, per tile", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)

    ax = axes[1]
    for name, res in results.items():
        true = np.array(res["scatter"]["true"], dtype=float) * 100
        predicted = np.array(res["scatter"]["predicted"], dtype=float) * 100
        keep = ~(np.isnan(true) | np.isnan(predicted))
        true, predicted = true[keep], predicted[keep]
        mean = (true + predicted) / 2
        difference = predicted - true
        colour = ACCENT if name == "unet" else GREY
        ax.scatter(
            mean,
            difference,
            s=26,
            alpha=0.75,
            linewidths=0,
            color=colour,
            label=f"{name.replace('_', ' ')} (bias {difference.mean():+.1f} pp)",
        )
        ax.axhline(difference.mean(), color=colour, linewidth=1.2)
        for sign in (-1.96, 1.96):
            ax.axhline(
                difference.mean() + sign * difference.std(ddof=1),
                color=colour,
                linewidth=0.9,
                linestyle=":",
            )
    ax.axhline(0, color=INK, linestyle="--", linewidth=1)
    ax.set_xlabel("Mean of true and predicted (%)")
    ax.set_ylabel("Predicted − true (percentage points)")
    ax.set_title("Bland–Altman, with 95% limits of agreement", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)

    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def shift_bars(results: dict, path: str | Path) -> None:
    """Error on the labelling index when the staining changes."""
    order = ["same_lab", "shifted", "shifted_normalised", "classical_shifted"]
    labels = [
        "U-Net\nsame lab",
        "U-Net\nshifted lab",
        "U-Net + stain\nnormalisation",
        "classical\nshifted lab",
    ]
    present = [(name, label) for name, label in zip(order, labels, strict=True) if name in results]

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    means = [results[name]["mae_pp"]["mean"] for name, _ in present]
    errs = [results[name]["mae_pp"]["std"] for name, _ in present]
    colours = [
        ACCENT if "normal" in name else GREY if "classical" in name else INK for name, _ in present
    ]
    bars = ax.bar(range(len(present)), means, yerr=errs, capsize=4, color=colours)
    ax.set_xticks(range(len(present)), [label for _, label in present], fontsize=9)
    ax.set_ylabel("Labelling-index error (percentage points)")
    ax.set_title("What a change of laboratory costs", fontsize=11, loc="left")
    _style(ax)
    for bar, mean, err in zip(bars, means, errs, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            mean + err + 1.2,
            f"{mean:.1f}",
            ha="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def positivity_histogram(tile: dict, means: dict, path: str | Path) -> None:
    """Per-nucleus mean DAB, split by what the nucleus really is."""
    positive, negative = [], []
    for index, value in means.items():
        region = tile["labels"][tile["instances"] == index]
        if region.size == 0:
            continue
        (positive if (region == POSITIVE).sum() > (region == NEGATIVE).sum() else negative).append(
            value
        )

    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    bins = np.linspace(0, max(list(means.values()) + [1.0]), 24)
    ax.hist(negative, bins=bins, color="#3a56bf", alpha=0.85, label="negative nuclei")
    ax.hist(positive, bins=bins, color="#b86c22", alpha=0.85, label="positive nuclei")
    ax.set_xlabel("Mean DAB concentration in the nucleus")
    ax.set_ylabel("Nuclei")
    ax.set_title("What the classical threshold has to separate", fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=9)
    _style(ax)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
