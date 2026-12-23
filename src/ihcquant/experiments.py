"""The two experiments the README reports."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .data.simulate import SimulationConfig, simulate_slides
from .data.tiles import split_by_slide
from .metrics import summarise
from .train import TrainConfig, evaluate_classical, evaluate_model, train_model

HEADLINE = (
    "dice_negative",
    "dice_positive",
    "detection_f1",
    "positivity_accuracy",
    "mae_pp",
    "bias_pp",
    "ccc",
)


def _summarise_runs(runs: list[dict]) -> dict:
    out = {key: summarise([run[key] for run in runs]) for key in HEADLINE}
    out["loa_pp"] = summarise([run["loa_high_pp"] - run["loa_low_pp"] for run in runs])
    out["scatter"] = {
        "true": runs[0]["true_index"],
        "predicted": runs[0]["predicted_index"],
    }
    return out


def compare_methods(
    data_config: SimulationConfig,
    train_config: TrainConfig,
    seeds: tuple[int, ...] = (0, 1, 2),
    verbose: bool = True,
) -> dict:
    """Classical pipeline against a trained U-Net, on slides neither has seen.

    Both are scored on the same held-out slides and both use the same watershed to
    turn a class map into countable nuclei, so the difference measured is the
    segmentation and classification, not the post-processing.
    """
    classical_runs, learned_runs = [], []

    for seed in seeds:
        tiles = simulate_slides(data_config, seed=seed)
        train_tiles, val_tiles, test_tiles = split_by_slide(tiles, seed=seed)

        classical_runs.append(evaluate_classical(test_tiles))
        run = train_model(train_tiles, val_tiles, replace(train_config, seed=seed))
        learned_runs.append(evaluate_model(run["model"], test_tiles, run["device"]))

        if verbose:
            print(
                f"seed {seed}: classical MAE {classical_runs[-1]['mae_pp']:5.2f} pp | "
                f"U-Net MAE {learned_runs[-1]['mae_pp']:5.2f} pp  "
                f"(F1 {learned_runs[-1]['detection_f1']:.3f}, {run['seconds']:.0f}s)"
            )

    return {
        "classical": _summarise_runs(classical_runs),
        "unet": _summarise_runs(learned_runs),
    }


def stain_shift(
    data_config: SimulationConfig,
    train_config: TrainConfig,
    seeds: tuple[int, ...] = (0, 1),
    verbose: bool = True,
) -> dict:
    """What happens on slides from a laboratory that stains differently.

    A model is trained on one set of slides and tested on three groups: held-out
    slides from the same staining distribution, slides stained differently, and those
    same shifted slides after stain normalisation. The classical pipeline is run on the
    shifted slides too, because its absolute thresholds are exactly what a change in
    staining strength breaks.
    """
    rows: dict[str, list[dict]] = {
        "same_lab": [],
        "shifted": [],
        "shifted_normalised": [],
        "classical_shifted": [],
    }

    for seed in seeds:
        tiles = simulate_slides(data_config, seed=seed)
        train_tiles, val_tiles, test_tiles = split_by_slide(tiles, seed=seed)
        shifted = simulate_slides(
            replace(data_config, n_slides=3, styles=[]), seed=seed + 50, shifted=True
        )

        run = train_model(train_tiles, val_tiles, replace(train_config, seed=seed))
        model, device = run["model"], run["device"]

        rows["same_lab"].append(evaluate_model(model, test_tiles, device))
        rows["shifted"].append(evaluate_model(model, shifted, device))
        rows["shifted_normalised"].append(evaluate_model(model, shifted, device, normalise=True))
        rows["classical_shifted"].append(evaluate_classical(shifted))

        if verbose:
            print(
                f"seed {seed}: same lab {rows['same_lab'][-1]['mae_pp']:5.2f} pp | "
                f"shifted {rows['shifted'][-1]['mae_pp']:5.2f} pp | "
                f"shifted + normalisation {rows['shifted_normalised'][-1]['mae_pp']:5.2f} pp | "
                f"classical on shifted {rows['classical_shifted'][-1]['mae_pp']:5.2f} pp"
            )

    return {name: _summarise_runs(runs) for name, runs in rows.items()}


def train_reference_model(
    data_config: SimulationConfig, train_config: TrainConfig, seed: int = 0
) -> dict:
    """Train one model and hand back the tiles, for figures and demos."""
    tiles = simulate_slides(data_config, seed=seed)
    train_tiles, val_tiles, test_tiles = split_by_slide(tiles, seed=seed)
    run = train_model(train_tiles, val_tiles, replace(train_config, seed=seed), verbose=True)
    run["test_tiles"] = test_tiles
    run["scores"] = evaluate_model(run["model"], test_tiles, run["device"])
    return run


def nan_free(value: float) -> float:
    return float(value) if not np.isnan(value) else 0.0
