"""Simulated tiles, real-dataset loaders, and the torch plumbing around them."""

from .simulate import (
    BACKGROUND,
    CLASS_NAMES,
    NEGATIVE,
    POSITIVE,
    SimulationConfig,
    SlideStyle,
    random_styles,
    simulate_slides,
    simulate_tile,
)
from .tiles import TileDataset, make_loader, split_by_slide

__all__ = [
    "BACKGROUND",
    "CLASS_NAMES",
    "NEGATIVE",
    "POSITIVE",
    "SimulationConfig",
    "SlideStyle",
    "TileDataset",
    "make_loader",
    "random_styles",
    "simulate_slides",
    "simulate_tile",
    "split_by_slide",
]
