"""Command line: ``ihcquant compare|shift|demo|classical``."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml

from .data.simulate import SimulationConfig, simulate_slides
from .data.tiles import split_by_slide
from .experiments import compare_methods, stain_shift, train_reference_model
from .train import TrainConfig, evaluate_classical
from .utils import write_json


def _configs(args) -> tuple[SimulationConfig, TrainConfig]:
    raw = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    data = SimulationConfig(**(raw.get("data") or {}))
    train = TrainConfig(**(raw.get("train") or {}))
    if args.fast:
        data = replace(data, n_slides=4, tiles_per_slide=4, tile_size=64)
        train = replace(train, epochs=2, patience=1, batch_size=4)
    return data, train


def cmd_compare(args) -> None:
    data_config, train_config = _configs(args)
    results = compare_methods(data_config, train_config, seeds=tuple(range(args.seeds)))
    out = Path(args.out)
    write_json(out / "method_comparison.json", results)

    if not args.no_figures:
        from . import plots

        figures = Path(args.figures)
        figures.mkdir(parents=True, exist_ok=True)
        plots.method_bars(results, figures / "methods.png")
        plots.bland_altman(results, figures / "agreement.png")
    print(f"\nwritten to {out / 'method_comparison.json'}")


def cmd_shift(args) -> None:
    data_config, train_config = _configs(args)
    results = stain_shift(data_config, train_config, seeds=tuple(range(args.seeds)))
    out = Path(args.out)
    write_json(out / "stain_shift.json", results)

    if not args.no_figures:
        from . import plots

        figures = Path(args.figures)
        figures.mkdir(parents=True, exist_ok=True)
        plots.shift_bars(results, figures / "stain_shift.png")
    print(f"\nwritten to {out / 'stain_shift.json'}")


def cmd_demo(args) -> None:
    """Train one model and draw the example tile for the README."""
    from .baseline import classical_pipeline
    from .train import TileDataset, predict_tiles

    data_config, train_config = _configs(args)
    run = train_reference_model(data_config, train_config, seed=args.seed)
    tiles = run["test_tiles"]

    predictions = predict_tiles(run["model"], TileDataset(tiles), run["device"])
    # The tile with the most nuclei makes the clearest picture.
    best = max(predictions, key=lambda p: tiles[p["index"]]["n_nuclei"])
    tile = tiles[best["index"]]
    classical = classical_pipeline(tile["rgb"])

    figures = Path(args.figures)
    figures.mkdir(parents=True, exist_ok=True)
    from . import plots

    plots.tile_panel(tile, best, classical, figures / "example_tile.png")
    plots.positivity_histogram(tile, classical["dab_means"], figures / "dab_histogram.png")

    scores = {k: v for k, v in run["scores"].items() if isinstance(v, float)}
    write_json(
        Path(args.out) / "reference_model.json",
        {"scores": scores, "history": run["history"], "best_epoch": run["best_epoch"]},
    )
    print("\n" + ", ".join(f"{k} {v:.3f}" for k, v in scores.items()))
    print(f"figures in {figures}")


def cmd_classical(args) -> None:
    """Run only the classical pipeline — no training, no torch needed in anger."""
    data_config, _ = _configs(args)
    tiles = simulate_slides(data_config, seed=args.seed)
    _, _, test_tiles = split_by_slide(tiles, seed=args.seed)
    scores = evaluate_classical(test_tiles)
    print(", ".join(f"{k} {v:.3f}" for k, v in scores.items() if isinstance(v, float)))
    write_json(
        Path(args.out) / "classical.json", {k: v for k, v in scores.items() if isinstance(v, float)}
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ihcquant", description=__doc__)
    parser.add_argument("--config", help="YAML with data: and train: sections")
    parser.add_argument("--out", default="results")
    parser.add_argument("--figures", default="docs/figures")
    parser.add_argument("--fast", action="store_true", help="tiny run, for CI")
    parser.add_argument("--no-figures", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    compare = sub.add_parser("compare", help="classical pipeline against the U-Net")
    compare.add_argument("--seeds", type=int, default=3)
    compare.set_defaults(func=cmd_compare)

    shift = sub.add_parser("shift", help="test on slides stained differently")
    shift.add_argument("--seeds", type=int, default=2)
    shift.set_defaults(func=cmd_shift)

    demo = sub.add_parser("demo", help="train one model and draw example tiles")
    demo.add_argument("--seed", type=int, default=0)
    demo.set_defaults(func=cmd_demo)

    classical = sub.add_parser("classical", help="classical pipeline only")
    classical.add_argument("--seed", type=int, default=0)
    classical.set_defaults(func=cmd_classical)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    np.seterr(all="ignore")
    args.func(args)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
