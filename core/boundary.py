"""Fixed-border utilities for open-domain grid simulations."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from core.structures import BurnState, GridShape, SimulationGrid

DEFAULT_BOUNDARY_WIDTH = 1


def boundary_mask(shape: GridShape, width: int = DEFAULT_BOUNDARY_WIDTH) -> npt.NDArray[np.bool_]:
    """Return True for cells in the static outer ring."""
    rows, cols = shape.as_tuple
    mask = np.zeros((rows, cols), dtype=bool)
    if width <= 0:
        return mask
    mask[:width, :] = True
    mask[-width:, :] = True
    mask[:, :width] = True
    mask[:, -width:] = True
    return mask


def inner_slice(
    shape: GridShape, width: int = DEFAULT_BOUNDARY_WIDTH
) -> tuple[slice, slice]:
    """Return row/column slices for the inner computable domain."""
    if shape.rows <= 2 * width or shape.cols <= 2 * width:
        raise ValueError(
            f"Grid {shape.as_tuple} too small for boundary width {width}"
        )
    return (slice(width, shape.rows - width), slice(width, shape.cols - width))


def enforce_fixed_border(
    grid: SimulationGrid, width: int = DEFAULT_BOUNDARY_WIDTH
) -> None:
    """Clamp outer ring to static unburnable boundary buffers."""
    mask = boundary_mask(grid.shape, width)
    grid.state[mask] = BurnState.UNBURNABLE
    grid.fuel_load_kg_per_m2[mask] = 0.0
    grid.combustion_intensity_kw_per_m[mask] = 0.0


def assert_boundary_unchanged(
    before: SimulationGrid,
    after: SimulationGrid,
    width: int = DEFAULT_BOUNDARY_WIDTH,
) -> None:
    """Raise if any boundary-layer channel changed between snapshots."""
    mask = boundary_mask(before.shape, width)
    for name in ("state", "fuel_load_kg_per_m2", "combustion_intensity_kw_per_m"):
        b = getattr(before, name)[mask]
        a = getattr(after, name)[mask]
        if not np.array_equal(b, a):
            raise AssertionError(f"Boundary violation: {name} changed on fixed border")


def is_inner_index(
    row: int, col: int, shape: GridShape, width: int = DEFAULT_BOUNDARY_WIDTH
) -> bool:
    """Return True if (row, col) lies in the inner domain."""
    return (
        width <= row < shape.rows - width
        and width <= col < shape.cols - width
    )
