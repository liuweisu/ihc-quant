"""Quantitative immunohistochemistry: from a stained tile to a defensible number.

An IHC slide answers a yes/no question per cell — did this cell bind the antibody —
and the clinically used readout is a proportion: the fraction of cells that are
positive (a Ki-67 labelling index), or a density (CD3+ T cells per area). This package
goes from RGB tiles to that number, and measures how well the number agrees with the
truth rather than stopping at pixel accuracy.
"""

__version__ = "0.1.0"
