"""The command line runs end to end on a tiny configuration."""

from __future__ import annotations

from ihcquant.cli import main


def test_classical_command_writes_results(tmp_path) -> None:
    assert main(["--fast", "--no-figures", "--out", str(tmp_path), "classical"]) == 0
    assert (tmp_path / "classical.json").exists()


def test_compare_command_runs_a_tiny_training(tmp_path) -> None:
    assert main(["--fast", "--no-figures", "--out", str(tmp_path), "compare", "--seeds", "1"]) == 0
    assert (tmp_path / "method_comparison.json").exists()
