"""Base intervention protocols with sector routing and vectorized grid mutation."""

from __future__ import annotations

import logging
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from core.boundary import (
    DEFAULT_BOUNDARY_WIDTH,
    enforce_fixed_border,
    inner_slice,
)
from core.interfaces import InterventionPolicy
from core.structures import BurnState, SimulationGrid, SimulationState
from interventions.actions import DeploymentLog, InterventionResult

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)


class BaseIntervention(InterventionPolicy):
    """
    Base class for spatial-temporal grid mutators with command-sector routing.

    Subclasses implement asset-specific vectorized mutations in ``_apply_action``.
    """

    asset_type: str = "base"

    def __init__(self, boundary_width: int = DEFAULT_BOUNDARY_WIDTH) -> None:
        self.boundary_width = boundary_width
        self.last_result: InterventionResult | None = None

    def apply(self, state: SimulationState, actions: Any) -> SimulationState:
        self.last_result = self._apply_action(state, actions)
        enforce_fixed_border(state.grid, self.boundary_width)
        for entry in self.last_result.logs:
            if entry.success:
                logger.info(
                    "%s sector=%s success: %s",
                    entry.asset_type,
                    entry.sector_id,
                    entry.message,
                )
            else:
                logger.warning(
                    "%s sector=%s deployment failure: %s",
                    entry.asset_type,
                    entry.sector_id,
                    entry.message,
                )
        return state

    @abstractmethod
    def _apply_action(
        self, state: SimulationState, actions: Any
    ) -> InterventionResult:
        ...

    @abstractmethod
    def compute_cost(self, actions: Any) -> float:
        ...

    # --- Sector routing ---

    @staticmethod
    def sector_mask(grid: SimulationGrid, sector_id: int) -> npt.NDArray[np.bool_]:
        return grid.command_sector_id == sector_id

    @staticmethod
    def active_perimeter_mask(grid: SimulationGrid) -> npt.NDArray[np.bool_]:
        """ACTIVE cells with at least one UNBURNED 4-neighbor."""
        active = grid.state == BurnState.ACTIVE
        unburned = grid.state == BurnState.UNBURNED
        has_unburned_neighbor = np.zeros_like(active, dtype=bool)
        has_unburned_neighbor[1:, :] |= unburned[:-1, :]
        has_unburned_neighbor[:-1, :] |= unburned[1:, :]
        has_unburned_neighbor[:, 1:] |= unburned[:, :-1]
        has_unburned_neighbor[:, :-1] |= unburned[:, 1:]
        return active & has_unburned_neighbor

    def active_perimeter_in_sector(
        self, grid: SimulationGrid, sector_id: int
    ) -> npt.NDArray[np.bool_]:
        return self.active_perimeter_mask(grid) & self.sector_mask(grid, sector_id)

    def defensive_high_value_mask(
        self, grid: SimulationGrid, sector_id: int
    ) -> npt.NDArray[np.bool_]:
        """
        Highest-value asset boundary within a sector (defensive fallback targets).

        Selects sector cells at or above the 90th percentile of economic value.
        """
        sl_r, sl_c = inner_slice(grid.shape, self.boundary_width)
        inner_sector = self.sector_mask(grid, sector_id)[sl_r, sl_c]
        if not np.any(inner_sector):
            return np.zeros(grid.shape.as_tuple, dtype=bool)
        values = grid.economic_value_usd_per_m2[sl_r, sl_c][inner_sector]
        threshold = float(np.percentile(values, 90.0))
        mask = np.zeros(grid.shape.as_tuple, dtype=bool)
        inner_values = grid.economic_value_usd_per_m2[sl_r, sl_c]
        selected = inner_sector & (inner_values >= threshold)
        mask[sl_r, sl_c] = selected
        return mask

    def resolve_sector_targets(
        self, grid: SimulationGrid, sector_id: int
    ) -> tuple[npt.NDArray[np.bool_], bool, DeploymentLog | None]:
        """
        Resolve fire-line targets for a sector.

        Returns:
            target_mask, defensive_mode, optional failure log
        """
        fire_targets = self.active_perimeter_in_sector(grid, sector_id)
        if np.any(fire_targets):
            return fire_targets, False, None

        defensive = self.defensive_high_value_mask(grid, sector_id)
        if np.any(defensive):
            log = DeploymentLog(
                sector_id=sector_id,
                asset_type=self.asset_type,
                success=True,
                message="No active fire in sector; acting defensively at high-value boundary",
            )
            return defensive, True, log

        log = DeploymentLog(
            sector_id=sector_id,
            asset_type=self.asset_type,
            success=False,
            message="Deployment failure: sector empty or no valid targets",
        )
        return np.zeros(grid.shape.as_tuple, dtype=bool), False, log

    # --- Vectorized path / index helpers ---

    @staticmethod
    def path_to_indices(
        path: tuple[tuple[int, int], ...],
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        if not path:
            return np.array([], dtype=np.intp), np.array([], dtype=np.intp)
        arr = np.asarray(path, dtype=np.intp)
        return arr[:, 0], arr[:, 1]

    def filter_inner_path(
        self, grid: SimulationGrid, rows: npt.NDArray[np.intp], cols: npt.NDArray[np.intp]
    ) -> tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]:
        if rows.size == 0:
            return rows, cols
        bw = self.boundary_width
        valid = (
            (rows >= bw)
            & (rows < grid.shape.rows - bw)
            & (cols >= bw)
            & (cols < grid.shape.cols - bw)
        )
        return rows[valid], cols[valid]

    @staticmethod
    def elevation_gradient_magnitude(
        grid: SimulationGrid, cell_size_m: float
    ) -> npt.NDArray[np.float64]:
        """Vectorized |∇z| on the full grid (boundary rows/cols remain zero)."""
        elev = grid.elevation_m
        inv_2dx = 1.0 / (2.0 * cell_size_m)
        grad = np.zeros_like(elev, dtype=np.float64)
        grad[1:-1, 1:-1] = np.hypot(
            (elev[1:-1, 2:] - elev[1:-1, :-2]) * inv_2dx,
            (elev[2:, 1:-1] - elev[:-2, 1:-1]) * inv_2dx,
        )
        return grad

    @staticmethod
    def intersect_masks(
        *masks: npt.NDArray[np.bool_],
    ) -> npt.NDArray[np.bool_]:
        result = masks[0].copy()
        for mask in masks[1:]:
            result &= mask
        return result
