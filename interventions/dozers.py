"""Heavy machinery firebreak construction with slope constraints."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.structures import BurnState, SimulationState
from interventions.actions import DeploymentLog, DozerAction, InterventionResult
from interventions.base_intervention import BaseIntervention


@dataclass(frozen=True)
class DozerConfig:
    """Operational parameters for dozer line building."""

    cost_per_cell_usd: float = 800.0
    max_slope_gradient: float = 0.30
    """Maximum allowable |∇z| (m/m) between adjacent cells."""
    cell_size_m: float = 30.0
    swath_half_width: int = 0
    """Reserved for future swath expansion (path-only clearing in Phase C)."""


class DozerIntervention(BaseIntervention):
    """
    Instantly clears fuel along a path, creating an immediate firebreak.

    Cells where |∇z| exceeds the slope threshold are skipped (routed around).
    """

    asset_type = "dozer"

    def __init__(
        self,
        config: DozerConfig | None = None,
        boundary_width: int = 1,
    ) -> None:
        super().__init__(boundary_width=boundary_width)
        self.config = config or DozerConfig()

    def compute_cost(self, actions: DozerAction) -> float:
        return len(actions.path) * self.config.cost_per_cell_usd

    def _apply_action(
        self, state: SimulationState, actions: DozerAction
    ) -> InterventionResult:
        grid = state.grid
        logs: list[DeploymentLog] = []
        sector_targets, defensive, sector_log = self.resolve_sector_targets(
            grid, actions.sector_id
        )
        if sector_log is not None:
            logs.append(sector_log)

        rows, cols = self.path_to_indices(actions.path)
        rows, cols = self.filter_inner_path(grid, rows, cols)

        if rows.size == 0:
            logs.append(
                DeploymentLog(
                    sector_id=actions.sector_id,
                    asset_type=self.asset_type,
                    success=False,
                    message="Deployment failure: empty dozer path",
                )
            )
            return InterventionResult(cost=0.0, cells_affected=0, logs=logs)

        grad_mag = self.elevation_gradient_magnitude(grid, self.config.cell_size_m)
        path_slope = grad_mag[rows, cols]
        slope_ok = path_slope <= self.config.max_slope_gradient

        if not np.any(slope_ok):
            logs.append(
                DeploymentLog(
                    sector_id=actions.sector_id,
                    asset_type=self.asset_type,
                    success=False,
                    message=(
                        f"Dozer aborted: all path cells exceed slope threshold "
                        f"{self.config.max_slope_gradient}"
                    ),
                )
            )
            return InterventionResult(cost=0.0, cells_affected=0, logs=logs)

        clear_rows = rows[slope_ok]
        clear_cols = cols[slope_ok]
        clear_mask = np.zeros(grid.shape.as_tuple, dtype=bool)
        clear_mask[clear_rows, clear_cols] = True

        # Vectorized instant fuel clear
        grid.fuel_load_kg_per_m2[clear_mask] = 0.0
        grid.state[clear_mask] = BurnState.UNBURNABLE
        grid.combustion_intensity_kw_per_m[clear_mask] = 0.0

        skipped = int(np.sum(~slope_ok))
        logs.append(
            DeploymentLog(
                sector_id=actions.sector_id,
                asset_type=self.asset_type,
                success=True,
                message=(
                    f"Dozer cleared {int(np.sum(clear_mask))} cells "
                    f"({skipped} skipped for slope)"
                ),
            )
        )
        return InterventionResult(
            cost=self.compute_cost(actions) * (int(np.sum(slope_ok)) / max(len(rows), 1)),
            cells_affected=int(np.sum(clear_mask)),
            logs=logs,
            defensive_mode=defensive,
        )
