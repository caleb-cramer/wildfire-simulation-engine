"""Vectorized empirical Rothermel cellular automata fire spread solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.boundary import DEFAULT_BOUNDARY_WIDTH
from core.structures import BurnState, SimulationGrid
from data.fuel_models import FUEL_MODEL_TABLE
from solvers.base_solver import FixedBorderSolver


@dataclass(frozen=True)
class RothermelConfig:
    """Tunable parameters for the empirical spread model."""

    base_spread_rate_m_per_s: float = 0.05
    wind_coupling: float = 0.04
    slope_coupling: float = 0.08
    moisture_damping: float = 0.015
    ignition_threshold: float = 0.35
    intensity_setpoint_kw_per_m: float = 1500.0
    burn_decay_rate_per_s: float = 0.02
    min_intensity_kw_per_m: float = 50.0
    cell_size_m: float = 30.0


class RothermelSolver(FixedBorderSolver):
    """
    Deterministic cellular automata solver using a Rothermel-inspired spread rate.

    All transitions are computed with vectorized NumPy on the inner grid slice.
    """

    def __init__(
        self,
        config: RothermelConfig | None = None,
        boundary_width: int = DEFAULT_BOUNDARY_WIDTH,
    ) -> None:
        super().__init__(boundary_width=boundary_width)
        self.config = config or RothermelConfig()
        self._spread_lookup = self._build_spread_lookup()

    @staticmethod
    def _build_spread_lookup() -> np.ndarray:
        """Map fuel model id -> base load multiplier for spread (length 256)."""
        lookup = np.ones(256, dtype=np.float64)
        for model_id, params in FUEL_MODEL_TABLE.items():
            if 0 <= model_id < 256:
                lookup[model_id] = max(params.load_kg_per_m2, 0.01)
        return lookup

    def _step_inner(self, grid_state: SimulationGrid, dt: float) -> None:
        sl_r, sl_c = self.inner_slices(grid_state)
        cfg = self.config
        r0, r1, c0, c1 = sl_r.start, sl_r.stop, sl_c.start, sl_c.stop

        state = grid_state.state
        inner_state = state[sl_r, sl_c]
        active = state == BurnState.ACTIVE

        # --- Spread rate field on inner cells (m/s) ---
        fuel_factor = self._spread_lookup[
            np.clip(grid_state.fuel_model_id[sl_r, sl_c], 0, 255)
        ]
        moisture = grid_state.fuel_moisture_pct[sl_r, sl_c]
        moisture_factor = np.exp(-cfg.moisture_damping * moisture)

        elev = grid_state.elevation_m
        inv_2dx = 1.0 / (2.0 * cfg.cell_size_m)
        dz_dx = (elev[r0:r1, c0 + 1 : c1 + 1] - elev[r0:r1, c0 - 1 : c1 - 1]) * inv_2dx
        dz_dy = (elev[r0 + 1 : r1 + 1, c0:c1] - elev[r0 - 1 : r1 - 1, c0:c1]) * inv_2dx
        slope_factor = 1.0 + cfg.slope_coupling * np.hypot(dz_dx, dz_dy)

        wind_u = grid_state.wind_u_ms[sl_r, sl_c]
        wind_v = grid_state.wind_v_ms[sl_r, sl_c]
        wind_speed = np.hypot(wind_u, wind_v)
        wind_factor = 1.0 + cfg.wind_coupling * wind_speed

        spread_rate = (
            cfg.base_spread_rate_m_per_s
            * fuel_factor
            * moisture_factor
            * slope_factor
            * wind_factor
        )

        # --- 8-connected neighbor ignition pressure (pure slicing, no cell loops) ---
        nbr_active = (
            active[r0 - 1 : r1 - 1, c0:c1]
            + active[r0 + 1 : r1 + 1, c0:c1]
            + active[r0:r1, c0 - 1 : c1 - 1]
            + active[r0:r1, c0 + 1 : c1 + 1]
            + active[r0 - 1 : r1 - 1, c0 + 1 : c1 + 1]
            + active[r0 - 1 : r1 - 1, c0 - 1 : c1 - 1]
            + active[r0 + 1 : r1 + 1, c0 + 1 : c1 + 1]
            + active[r0 + 1 : r1 + 1, c0 - 1 : c1 - 1]
        )
        ignition_pressure = nbr_active.astype(np.float64) * spread_rate

        ignite_mask = (inner_state == BurnState.UNBURNED) & (
            ignition_pressure * dt >= cfg.ignition_threshold
        )

        # --- ACTIVE -> BURNED decay ---
        intensity = grid_state.combustion_intensity_kw_per_m[sl_r, sl_c].copy()
        active_mask = inner_state == BurnState.ACTIVE
        intensity[active_mask] *= np.maximum(
            0.0, 1.0 - cfg.burn_decay_rate_per_s * dt
        )
        burn_out_mask = active_mask & (intensity < cfg.min_intensity_kw_per_m)

        # --- Write inner updates ---
        new_inner_state = inner_state.copy()
        new_inner_state[ignite_mask] = BurnState.ACTIVE
        new_inner_state[burn_out_mask] = BurnState.BURNED
        state[sl_r, sl_c] = new_inner_state

        intensity[ignite_mask] = cfg.intensity_setpoint_kw_per_m
        grid_state.combustion_intensity_kw_per_m[sl_r, sl_c] = intensity

    @staticmethod
    def ignite_cell(grid: SimulationGrid, row: int, col: int, intensity: float) -> None:
        """Utility to seed an active fire cell (for tests and scenarios)."""
        grid.state[row, col] = BurnState.ACTIVE
        grid.combustion_intensity_kw_per_m[row, col] = intensity
