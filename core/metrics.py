"""Simulation metrics tracking for backtesting and MCTS evaluation."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import numpy.typing as npt

from core.sectors import aggregate_economic_exposure_usd, lookup_sectors_for_mask
from core.structures import BurnState, SimulationGrid, SimulationState


@dataclass(frozen=True)
class StepMetrics:
    """Metrics captured at a single simulation time step."""

    step: int
    burned_area_m2: float
    active_perimeter_m: float
    cumulative_asset_cost: float
    delta_burned_area_m2: float
    active_cell_count: int
    burned_cell_count: int
    delta_var_usd: float
    """Value-at-Risk increment from newly burned cells this step."""
    cumulative_var_usd: float
    """Running total economic exposure from burned cells."""
    newly_burned_cell_count: int


@dataclass
class MetricsTracker:
    """
    Tracks cumulative burned area, active perimeter growth, asset costs, and VaR.

    Designed for per-step recording during engine rollouts and MCTS evaluation.
    """

    cell_area_m2: float
    history: list[StepMetrics] = field(default_factory=list)
    cumulative_asset_cost: float = 0.0
    cumulative_var_usd: float = 0.0
    _prev_burned_area_m2: float = field(default=0.0, repr=False)
    _prev_burned_mask: npt.NDArray[np.bool_] | None = field(default=None, repr=False)

    @classmethod
    def from_cell_size(cls, cell_size_m: float) -> MetricsTracker:
        return cls(cell_area_m2=float(cell_size_m) ** 2)

    @property
    def cell_size_m(self) -> float:
        return self.cell_area_m2 ** 0.5

    @staticmethod
    def burned_mask(grid: SimulationGrid) -> npt.NDArray[np.bool_]:
        return grid.state == BurnState.BURNED

    @staticmethod
    def count_burned_cells(grid: SimulationGrid) -> int:
        return int(np.sum(grid.state == BurnState.BURNED))

    @staticmethod
    def count_active_cells(grid: SimulationGrid) -> int:
        return int(np.sum(grid.state == BurnState.ACTIVE))

    @staticmethod
    def compute_burned_area_m2(grid: SimulationGrid, cell_area_m2: float) -> float:
        return MetricsTracker.count_burned_cells(grid) * cell_area_m2

    @staticmethod
    def compute_active_perimeter_m(
        grid: SimulationGrid, cell_size_m: float
    ) -> float:
        """
        Estimate active fire perimeter as active cells adjacent to unburned fuel.

        Uses vectorized neighbor shifts (no per-cell Python loops).
        """
        active = grid.state == BurnState.ACTIVE
        unburned = grid.state == BurnState.UNBURNED
        perimeter_cells = int(
            np.sum(active[1:, :] & unburned[:-1, :])
            + np.sum(active[:-1, :] & unburned[1:, :])
            + np.sum(active[:, 1:] & unburned[:, :-1])
            + np.sum(active[:, :-1] & unburned[:, 1:])
        )
        return perimeter_cells * cell_size_m

    def _newly_burned_mask(self, grid: SimulationGrid) -> npt.NDArray[np.bool_]:
        current = self.burned_mask(grid)
        if self._prev_burned_mask is None:
            return current.copy()
        return current & ~self._prev_burned_mask

    def compute_delta_var_usd(
        self, grid: SimulationGrid, newly_burned: npt.NDArray[np.bool_]
    ) -> float:
        """Aggregate economic exposure for cells that newly transitioned to BURNED."""
        return aggregate_economic_exposure_usd(
            grid, newly_burned, self.cell_area_m2
        )

    def sector_exposure_for_new_burns(
        self, grid: SimulationGrid, newly_burned: npt.NDArray[np.bool_]
    ) -> dict[int, float]:
        """Per-sector VaR increment keyed by command_sector_id (vectorized lookup)."""
        if not np.any(newly_burned):
            return {}
        sectors = lookup_sectors_for_mask(grid, newly_burned)
        values = grid.economic_value_usd_per_m2[newly_burned]
        exposure_per_cell = values * self.cell_area_m2
        result: dict[int, float] = {}
        for sector_id in np.unique(sectors):
            mask = sectors == sector_id
            result[int(sector_id)] = float(np.sum(exposure_per_cell[mask]))
        return result

    def record(
        self,
        state: SimulationState,
        *,
        asset_cost_delta: float = 0.0,
    ) -> StepMetrics:
        """Record metrics for the current state and append to history."""
        self.cumulative_asset_cost += asset_cost_delta
        grid = state.grid
        burned_area = self.compute_burned_area_m2(grid, self.cell_area_m2)
        delta_burned = burned_area - self._prev_burned_area_m2
        self._prev_burned_area_m2 = burned_area

        newly_burned = self._newly_burned_mask(grid)
        delta_var = self.compute_delta_var_usd(grid, newly_burned)
        self.cumulative_var_usd += delta_var
        self._prev_burned_mask = self.burned_mask(grid)

        metrics = StepMetrics(
            step=state.current_step,
            burned_area_m2=burned_area,
            active_perimeter_m=self.compute_active_perimeter_m(
                grid, self.cell_size_m
            ),
            cumulative_asset_cost=self.cumulative_asset_cost,
            delta_burned_area_m2=delta_burned,
            active_cell_count=self.count_active_cells(grid),
            burned_cell_count=self.count_burned_cells(grid),
            delta_var_usd=delta_var,
            cumulative_var_usd=self.cumulative_var_usd,
            newly_burned_cell_count=int(np.sum(newly_burned)),
        )
        self.history.append(metrics)
        return metrics

    def clone(self) -> MetricsTracker:
        """Copy tracker state for branched MCTS rollouts."""
        cloned = MetricsTracker(
            cell_area_m2=self.cell_area_m2,
            cumulative_asset_cost=self.cumulative_asset_cost,
            cumulative_var_usd=self.cumulative_var_usd,
            _prev_burned_area_m2=self._prev_burned_area_m2,
        )
        cloned.history = list(self.history)
        if self._prev_burned_mask is not None:
            cloned._prev_burned_mask = self._prev_burned_mask.copy()
        return cloned
