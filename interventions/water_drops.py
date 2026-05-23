"""Aerial suppression via localized fuel moisture saturation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.boundary import inner_slice
from core.structures import BurnState, FUEL_MOISTURE_MAX_PCT, SimulationState
from interventions.actions import DeploymentLog, InterventionResult, WaterDropAction
from interventions.base_intervention import BaseIntervention


@dataclass(frozen=True)
class WaterDropConfig:
    """Operational parameters for aerial water drops."""

    cost_per_drop_usd: float = 5000.0
    suppression_factor: float = 0.65
    """Fraction by which active combustion intensity is reduced."""
    extinguish_intensity_threshold_kw_per_m: float = 100.0


class WaterDropIntervention(BaseIntervention):
    """
    Applies instant moisture saturation and intensity quenching over a bbox.

    Sets fuel moisture to 300% and scales combustion intensity down on impacted cells.
    """

    asset_type = "water_drop"

    def __init__(
        self,
        config: WaterDropConfig | None = None,
        boundary_width: int = 1,
    ) -> None:
        super().__init__(boundary_width=boundary_width)
        self.config = config or WaterDropConfig()

    def compute_cost(self, actions: WaterDropAction) -> float:
        return self.config.cost_per_drop_usd

    def _clip_bbox_to_inner(
        self, grid, row: int, col: int, half_h: int, half_w: int
    ) -> tuple[slice, slice] | None:
        sl_r, sl_c = inner_slice(grid.shape, self.boundary_width)
        r0 = max(sl_r.start, row - half_h)
        r1 = min(sl_r.stop, row + half_h + 1)
        c0 = max(sl_c.start, col - half_w)
        c1 = min(sl_c.stop, col + half_w + 1)
        if r0 >= r1 or c0 >= c1:
            return None
        return (slice(r0, r1), slice(c0, c1))

    def _apply_action(
        self, state: SimulationState, actions: WaterDropAction
    ) -> InterventionResult:
        grid = state.grid
        logs: list[DeploymentLog] = []
        sector_targets, defensive, sector_log = self.resolve_sector_targets(
            grid, actions.sector_id
        )
        if sector_log is not None:
            logs.append(sector_log)

        row, col = actions.center_row, actions.center_col
        if not np.any(sector_targets):
            if defensive:
                flat = np.flatnonzero(
                    self.defensive_high_value_mask(grid, actions.sector_id)
                )
                if flat.size > 0:
                    row = int(flat[0] // grid.shape.cols)
                    col = int(flat[0] % grid.shape.cols)
            else:
                logs.append(
                    DeploymentLog(
                        sector_id=actions.sector_id,
                        asset_type=self.asset_type,
                        success=False,
                        message="Deployment failure: no sector targets for water drop",
                    )
                )
                return InterventionResult(cost=0.0, cells_affected=0, logs=logs)
        elif not defensive:
            flat = np.flatnonzero(sector_targets)
            row = int(flat[0] // grid.shape.cols)
            col = int(flat[0] % grid.shape.cols)

        bbox = self._clip_bbox_to_inner(
            grid, row, col, actions.half_height, actions.half_width
        )
        if bbox is None:
            logs.append(
                DeploymentLog(
                    sector_id=actions.sector_id,
                    asset_type=self.asset_type,
                    success=False,
                    message="Deployment failure: drop bbox outside inner domain",
                )
            )
            return InterventionResult(cost=0.0, cells_affected=0, logs=logs)

        sl_r, sl_c = bbox
        impact = np.zeros(grid.shape.as_tuple, dtype=bool)
        impact[sl_r, sl_c] = True

        # Vectorized moisture saturation and intensity quenching
        grid.fuel_moisture_pct[sl_r, sl_c] = FUEL_MOISTURE_MAX_PCT
        intensity = grid.combustion_intensity_kw_per_m[sl_r, sl_c]
        active = grid.state[sl_r, sl_c] == BurnState.ACTIVE
        intensity[active] *= 1.0 - self.config.suppression_factor
        grid.combustion_intensity_kw_per_m[sl_r, sl_c] = intensity

        extinguish = active & (
            intensity < self.config.extinguish_intensity_threshold_kw_per_m
        )
        inner_state = grid.state[sl_r, sl_c]
        inner_state[extinguish] = BurnState.UNBURNED
        grid.state[sl_r, sl_c] = inner_state

        cells = int(np.sum(impact))
        logs.append(
            DeploymentLog(
                sector_id=actions.sector_id,
                asset_type=self.asset_type,
                success=True,
                message=f"Water drop dampened {cells} cells to {FUEL_MOISTURE_MAX_PCT}% moisture",
            )
        )
        return InterventionResult(
            cost=self.compute_cost(actions),
            cells_affected=cells,
            logs=logs,
            defensive_mode=defensive,
        )
