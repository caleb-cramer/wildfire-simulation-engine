"""Command-sector flat-index utilities for economic aggregation."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from core.structures import SimulationGrid


def flat_index(row: int, col: int, cols: int) -> int:
    """Map (row, col) to a C-contiguous flat index without intermediate objects."""
    return row * cols + col


def flat_indices_for_mask(
    mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.intp]:
    """Return flat indices where mask is True (vectorized, no Python cell loops)."""
    return np.flatnonzero(mask)


def lookup_sectors_for_mask(
    grid: SimulationGrid,
    mask: npt.NDArray[np.bool_],
) -> npt.NDArray[np.int32]:
    """Extract command_sector_id values at masked cells via boolean indexing."""
    return grid.command_sector_id[mask]


def aggregate_economic_exposure_usd(
    grid: SimulationGrid,
    mask: npt.NDArray[np.bool_],
    cell_area_m2: float,
) -> float:
    """
    Sum economic value (USD) for masked cells.

    exposure = sum(economic_value_usd_per_m2[mask]) * cell_area_m2
    """
    if not np.any(mask):
        return 0.0
    values = grid.economic_value_usd_per_m2[mask]
    if not np.all(np.isfinite(values)):
        raise ValueError("economic_value_usd_per_m2 contains non-finite values")
    return float(np.sum(values) * cell_area_m2)
