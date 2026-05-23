"""Solver base classes with fixed-border validation contracts."""

from __future__ import annotations

from abc import abstractmethod

from core.boundary import (
    DEFAULT_BOUNDARY_WIDTH,
    assert_boundary_unchanged,
    enforce_fixed_border,
    inner_slice,
)
from core.interfaces import BaseWildfireSolver
from core.structures import SimulationGrid


class FixedBorderSolver(BaseWildfireSolver):
    """
    Template-method solver enforcing static unburnable outer ring cells.

    Subclasses implement vectorized inner-grid physics in ``_step_inner``.
    """

    def __init__(self, boundary_width: int = DEFAULT_BOUNDARY_WIDTH) -> None:
        if boundary_width < 1:
            raise ValueError("boundary_width must be >= 1")
        self.boundary_width = boundary_width

    def step(self, grid_state: SimulationGrid, dt: float) -> SimulationGrid:
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        enforce_fixed_border(grid_state, self.boundary_width)
        before = grid_state.clone()

        self._step_inner(grid_state, dt)

        enforce_fixed_border(grid_state, self.boundary_width)
        assert_boundary_unchanged(before, grid_state, self.boundary_width)
        return grid_state

    @abstractmethod
    def _step_inner(self, grid_state: SimulationGrid, dt: float) -> None:
        """Apply vectorized propagation on the inner domain ``[1:-1, 1:-1]``."""
        ...

    def inner_slices(self, grid_state: SimulationGrid) -> tuple[slice, slice]:
        return inner_slice(grid_state.shape, self.boundary_width)
