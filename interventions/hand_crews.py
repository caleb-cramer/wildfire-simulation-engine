"""Manual fireline cutting via gradual fuel depletion."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.structures import BurnState, SimulationState
from interventions.actions import DeploymentLog, HandCrewAction, InterventionResult
from interventions.base_intervention import BaseIntervention


@dataclass(frozen=True)
class HandCrewConfig:
    """Operational parameters for hand crew deployments."""

    cost_per_cell_usd: float = 250.0
    depletion_rate_kg_per_m2_per_step: float = 0.15
    min_fuel_kg_per_m2: float = 0.0


class HandCrewIntervention(BaseIntervention):
    """
    Deploys hand crews along a path, gradually depleting fuel load toward zero.

    Targets active fire perimeter cells in the assigned sector; falls back to
    defensive high-value boundary placement when no fire is present.
    """

    asset_type = "hand_crew"

    def __init__(
        self,
        config: HandCrewConfig | None = None,
        boundary_width: int = 1,
    ) -> None:
        super().__init__(boundary_width=boundary_width)
        self.config = config or HandCrewConfig()

    def compute_cost(self, actions: HandCrewAction) -> float:
        return len(actions.path) * self.config.cost_per_cell_usd * actions.work_fraction

    def _apply_action(
        self, state: SimulationState, actions: HandCrewAction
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
            if not np.any(sector_targets):
                logs.append(
                    DeploymentLog(
                        sector_id=actions.sector_id,
                        asset_type=self.asset_type,
                        success=False,
                        message="Deployment failure: empty path and no sector targets",
                    )
                )
                return InterventionResult(cost=0.0, cells_affected=0, logs=logs)

            flat = np.flatnonzero(sector_targets)
            rows = flat // grid.shape.cols
            cols = flat % grid.shape.cols
            rows, cols = self.filter_inner_path(grid, rows, cols)

        # Prefer path cells that intersect sector fire perimeter
        path_mask = np.zeros(grid.shape.as_tuple, dtype=bool)
        path_mask[rows, cols] = True

        if rows.size > 0:
            # Path cells always receive depletion; intersect sector fire when present
            targeted = path_mask.copy()
            if np.any(sector_targets):
                targeted |= path_mask & sector_targets
        elif np.any(sector_targets):
            targeted = sector_targets
        elif defensive:
            targeted = self.defensive_high_value_mask(grid, actions.sector_id)
        else:
            targeted = path_mask

        if not np.any(targeted):
            logs.append(
                DeploymentLog(
                    sector_id=actions.sector_id,
                    asset_type=self.asset_type,
                    success=False,
                    message="Deployment failure: no valid crew target cells",
                )
            )
            return InterventionResult(cost=0.0, cells_affected=0, logs=logs)

        depletion = (
            self.config.depletion_rate_kg_per_m2_per_step * actions.work_fraction
        )
        fuel = grid.fuel_load_kg_per_m2
        fuel[targeted] = np.maximum(
            self.config.min_fuel_kg_per_m2,
            fuel[targeted] - depletion,
        )
        depleted = targeted & (fuel <= self.config.min_fuel_kg_per_m2)
        grid.state[depleted] = BurnState.UNBURNABLE

        logs.append(
            DeploymentLog(
                sector_id=actions.sector_id,
                asset_type=self.asset_type,
                success=True,
                message=f"Hand crew depletion applied to {int(np.sum(targeted))} cells",
            )
        )
        return InterventionResult(
            cost=self.compute_cost(actions),
            cells_affected=int(np.sum(targeted)),
            logs=logs,
            defensive_mode=defensive,
        )
