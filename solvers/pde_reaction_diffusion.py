"""Vectorized reaction-diffusion PDE fire spread solver."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from core.boundary import DEFAULT_BOUNDARY_WIDTH
from core.structures import BurnState, SimulationGrid
from solvers.base_solver import FixedBorderSolver


@dataclass(frozen=True)
class ReactionDiffusionConfig:
    """Physical parameters for coupled temperature / fuel PDE integration."""

    ambient_temperature_k: float = 293.15
    ignition_temperature_k: float = 500.0
    burnout_temperature_k: float = 800.0
    thermal_diffusivity_m2_per_s: float = 1.0e-5
    heat_transfer_coeff: float = 0.01
    arrhenius_prefactor: float = 1.0e-3
    arrhenius_activation: float = 8000.0
    wind_advection_coupling: float = 0.05
    intensity_scale_kw_per_m: float = 2.0


class ReactionDiffusionSolver(FixedBorderSolver):
    """
    Coupled temperature / fuel reaction-diffusion solver (finite differences).

    Maintains ``temperature_k`` and ``fuel_fraction`` on the grid for MCTS cloning.
    Inner slice ``[1:-1, 1:-1]`` is updated with vectorized Laplacian stencils.
    """

    def __init__(
        self,
        cell_size_m: float = 30.0,
        config: ReactionDiffusionConfig | None = None,
        boundary_width: int = DEFAULT_BOUNDARY_WIDTH,
    ) -> None:
        super().__init__(boundary_width=boundary_width)
        self.cell_size_m = cell_size_m
        self.config = config or ReactionDiffusionConfig()
        self._inv_dx2 = 1.0 / (cell_size_m ** 2)

    def _ensure_pde_fields(self, grid: SimulationGrid) -> None:
        rows, cols = grid.shape.as_tuple
        if grid.temperature_k is None:
            grid.temperature_k = np.full(
                (rows, cols),
                self.config.ambient_temperature_k,
                dtype=np.float64,
            )
        if grid.fuel_fraction is None:
            has_fuel = grid.fuel_load_kg_per_m2 > 0.0
            grid.fuel_fraction = np.where(
                has_fuel, 1.0, 0.0
            ).astype(np.float64)

    def _step_inner(self, grid_state: SimulationGrid, dt: float) -> None:
        self._ensure_pde_fields(grid_state)
        cfg = self.config
        sl_r, sl_c = self.inner_slices(grid_state)

        T = grid_state.temperature_k
        Y = grid_state.fuel_fraction
        assert T is not None and Y is not None

        # Fixed border: ambient temperature, full fuel fraction frozen by enforce_fixed_border
        bw = self.boundary_width
        T[:bw, :] = cfg.ambient_temperature_k
        T[-bw:, :] = cfg.ambient_temperature_k
        T[:, :bw] = cfg.ambient_temperature_k
        T[:, -bw:] = cfg.ambient_temperature_k

        Ti = T[sl_r, sl_c]
        Yi = Y[sl_r, sl_c]

        # 5-point Laplacian via shifted views aligned to inner shape
        r0, r1 = sl_r.start, sl_r.stop
        c0, c1 = sl_c.start, sl_c.stop
        lap_T = (
            T[r0 - 1 : r1 - 1, c0:c1]
            + T[r0 + 1 : r1 + 1, c0:c1]
            + T[r0:r1, c0 - 1 : c1 - 1]
            + T[r0:r1, c0 + 1 : c1 + 1]
            - 4.0 * Ti
        ) * self._inv_dx2

        # Wind advection: -v . grad(T)
        wind_u = grid_state.wind_u_ms[sl_r, sl_c]
        wind_v = grid_state.wind_v_ms[sl_r, sl_c]
        dT_dx = (T[r0:r1, c0 + 1 : c1 + 1] - T[r0:r1, c0 - 1 : c1 - 1]) / (
            2.0 * self.cell_size_m
        )
        dT_dy = (T[r0 + 1 : r1 + 1, c0:c1] - T[r0 - 1 : r1 - 1, c0:c1]) / (
            2.0 * self.cell_size_m
        )
        advection = wind_u * dT_dx + wind_v * dT_dy

        # Arrhenius reaction R(T, Y)
        reaction = (
            cfg.arrhenius_prefactor
            * Yi
            * np.exp(-cfg.arrhenius_activation / np.maximum(Ti, 1.0))
        )

        dT_dt = (
            cfg.thermal_diffusivity_m2_per_s * lap_T
            + reaction
            - cfg.heat_transfer_coeff * (Ti - cfg.ambient_temperature_k)
            - cfg.wind_advection_coupling * advection
        )
        dY_dt = -reaction

        T[sl_r, sl_c] = Ti + dT_dt * dt
        Y[sl_r, sl_c] = np.clip(Yi + dY_dt * dt, 0.0, 1.0)

        # Map PDE fields -> discrete burn states on inner cells
        inner_state = grid_state.state[sl_r, sl_c]
        intensity = grid_state.combustion_intensity_kw_per_m[sl_r, sl_c]

        ignited = (Ti >= cfg.ignition_temperature_k) & (Yi > 0.05)
        burning = Ti >= cfg.ignition_temperature_k
        burned = (Ti >= cfg.burnout_temperature_k) | (Yi <= 0.05)

        inner_state[ignited & (inner_state == BurnState.UNBURNED)] = BurnState.ACTIVE
        inner_state[burned & burning] = BurnState.BURNED

        intensity[burning] = np.maximum(
            intensity[burning],
            cfg.intensity_scale_kw_per_m * (Ti[burning] - cfg.ambient_temperature_k),
        )
        intensity[burned] = 0.0

        grid_state.state[sl_r, sl_c] = inner_state
        grid_state.combustion_intensity_kw_per_m[sl_r, sl_c] = intensity

    @staticmethod
    def heat_cell(
        grid: SimulationGrid,
        row: int,
        col: int,
        temperature_k: float,
    ) -> None:
        """Utility to seed elevated temperature (for tests and scenarios)."""
        if grid.temperature_k is None:
            grid.temperature_k = np.full(
                grid.shape.as_tuple,
                ReactionDiffusionConfig.ambient_temperature_k,
                dtype=np.float64,
            )
        grid.temperature_k[row, col] = temperature_k
        grid.state[row, col] = BurnState.ACTIVE
        grid.combustion_intensity_kw_per_m[row, col] = max(
            grid.combustion_intensity_kw_per_m[row, col],
            100.0,
        )
