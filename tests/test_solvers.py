"""Mathematical verification tests for spatial solvers and MCTS preparation."""

from __future__ import annotations

import numpy as np
import pytest

from core.boundary import boundary_mask, enforce_fixed_border
from core.metrics import MetricsTracker
from core.sectors import flat_index, lookup_sectors_for_mask
from core.structures import BurnState, GridShape, SimulationGrid, SimulationState
from data.fuel_models import FuelModelId
from solvers.empirical_rothermel import RothermelConfig, RothermelSolver
from solvers.pde_reaction_diffusion import (
    ReactionDiffusionConfig,
    ReactionDiffusionSolver,
)


def _make_grid(rows: int = 15, cols: int = 15) -> SimulationGrid:
    shape = GridShape(rows=rows, cols=cols)
    grid = SimulationGrid.empty(shape)
    grid.fuel_load_kg_per_m2[:, :] = 0.62
    grid.fuel_moisture_pct[:, :] = 8.0
    grid.fuel_model_id[:, :] = FuelModelId.GR4.value
    grid.elevation_m[:, :] = 100.0
    enforce_fixed_border(grid)
    return grid


def _snapshot_border(grid: SimulationGrid) -> dict[str, np.ndarray]:
    mask = boundary_mask(grid.shape)
    return {
        "state": grid.state[mask].copy(),
        "fuel": grid.fuel_load_kg_per_m2[mask].copy(),
        "intensity": grid.combustion_intensity_kw_per_m[mask].copy(),
    }


class TestCloning:
    def test_grid_clone_is_independent(self) -> None:
        grid = _make_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 1200.0)
        cloned = grid.clone()
        cloned.state[7, 7] = BurnState.BURNED
        assert grid.state[7, 7] == BurnState.ACTIVE
        assert cloned.temperature_k is None

    def test_state_clone_is_independent(self) -> None:
        grid = _make_grid()
        state = SimulationState(grid=grid, current_step=3)
        cloned = state.clone()
        cloned.grid.state[5, 5] = BurnState.ACTIVE
        cloned.current_step = 99
        assert state.grid.state[5, 5] != BurnState.ACTIVE
        assert state.current_step == 3

    def test_pde_fields_cloned(self) -> None:
        grid = _make_grid()
        solver = ReactionDiffusionSolver(cell_size_m=30.0)
        ReactionDiffusionSolver.heat_cell(grid, 7, 7, 900.0)
        solver.step(grid, dt=1.0)
        cloned = grid.clone()
        assert cloned.temperature_k is not None
        assert cloned.fuel_fraction is not None
        cloned.temperature_k[7, 7] = 0.0
        assert grid.temperature_k is not None
        assert grid.temperature_k[7, 7] != 0.0


class TestFixedBorder:
    def test_enforce_border_idempotent(self) -> None:
        grid = _make_grid()
        before = _snapshot_border(grid)
        enforce_fixed_border(grid)
        after = _snapshot_border(grid)
        assert np.array_equal(before["state"], after["state"])

    def test_inner_cells_can_be_active(self) -> None:
        grid = _make_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
        assert grid.state[7, 7] == BurnState.ACTIVE
        mask = boundary_mask(grid.shape)
        assert np.all(grid.state[mask] == BurnState.UNBURNABLE)


class TestRothermelSolver:
    def test_border_unchanged_after_steps(self) -> None:
        grid = _make_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
        before = _snapshot_border(grid)
        solver = RothermelSolver(
            config=RothermelConfig(ignition_threshold=0.1),
        )
        for _ in range(20):
            solver.step(grid, dt=60.0)
        after = _snapshot_border(grid)
        assert np.array_equal(before["state"], after["state"])
        assert np.array_equal(before["fuel"], after["fuel"])
        assert np.array_equal(before["intensity"], after["intensity"])

    def test_inner_propagation_occurs(self) -> None:
        grid = _make_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
        solver = RothermelSolver(
            config=RothermelConfig(ignition_threshold=0.05, base_spread_rate_m_per_s=0.2),
        )
        for _ in range(30):
            solver.step(grid, dt=120.0)
        inner = grid.state[1:-1, 1:-1]
        assert np.any(inner == BurnState.ACTIVE) or np.any(inner == BurnState.BURNED)
        assert np.sum(inner == BurnState.UNBURNED) < inner.size

    def test_deterministic_repeatable(self) -> None:
        def run() -> np.ndarray:
            grid = _make_grid()
            RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
            solver = RothermelSolver()
            for _ in range(10):
                solver.step(grid, dt=60.0)
            return grid.state.copy()

        assert np.array_equal(run(), run())

    def test_zero_wind_spreads_from_center(self) -> None:
        grid = _make_grid()
        grid.wind_u_ms[:] = 0.0
        grid.wind_v_ms[:] = 0.0
        RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
        solver = RothermelSolver(
            config=RothermelConfig(ignition_threshold=0.05, wind_coupling=0.0),
        )
        for _ in range(40):
            solver.step(grid, dt=120.0)
        assert grid.state[6, 7] != BurnState.UNBURNED or grid.state[8, 7] != BurnState.UNBURNED
        assert grid.state[7, 6] != BurnState.UNBURNED or grid.state[7, 8] != BurnState.UNBURNED


class TestReactionDiffusionSolver:
    def test_border_temperature_fixed(self) -> None:
        grid = _make_grid()
        ReactionDiffusionSolver.heat_cell(grid, 7, 7, 900.0)
        solver = ReactionDiffusionSolver(cell_size_m=30.0)
        ambient = solver.config.ambient_temperature_k
        for _ in range(15):
            solver.step(grid, dt=5.0)
        mask = boundary_mask(grid.shape)
        assert grid.temperature_k is not None
        assert np.allclose(grid.temperature_k[mask], ambient)

    def test_border_state_unchanged(self) -> None:
        grid = _make_grid()
        ReactionDiffusionSolver.heat_cell(grid, 7, 7, 1200.0)
        before = _snapshot_border(grid)
        solver = ReactionDiffusionSolver(cell_size_m=30.0)
        for _ in range(10):
            solver.step(grid, dt=10.0)
        after = _snapshot_border(grid)
        assert np.array_equal(before["state"], after["state"])

    def test_inner_temperature_rises(self) -> None:
        grid = _make_grid()
        ReactionDiffusionSolver.heat_cell(grid, 7, 7, 1200.0)
        solver = ReactionDiffusionSolver(
            cell_size_m=30.0,
            config=ReactionDiffusionConfig(
                arrhenius_prefactor=5e-3,
                thermal_diffusivity_m2_per_s=1e-4,
            ),
        )
        solver.step(grid, dt=20.0)
        assert grid.temperature_k is not None
        assert grid.temperature_k[7, 7] > grid.temperature_k[3, 3]

    def test_deterministic_repeatable(self) -> None:
        def run() -> np.ndarray:
            grid = _make_grid()
            ReactionDiffusionSolver.heat_cell(grid, 7, 7, 1100.0)
            solver = ReactionDiffusionSolver(cell_size_m=30.0)
            for _ in range(5):
                solver.step(grid, dt=10.0)
            assert grid.temperature_k is not None
            return grid.temperature_k.copy()

        assert np.allclose(run(), run())

    def test_fuel_fraction_decreases_when_burning(self) -> None:
        grid = _make_grid()
        ReactionDiffusionSolver.heat_cell(grid, 7, 7, 1500.0)
        solver = ReactionDiffusionSolver(
            cell_size_m=30.0,
            config=ReactionDiffusionConfig(arrhenius_prefactor=1e-2),
        )
        for _ in range(30):
            solver.step(grid, dt=20.0)
        assert grid.fuel_fraction is not None
        assert grid.fuel_fraction[7, 7] < 1.0


class TestMetricsTracker:
    def test_records_burn_growth(self) -> None:
        grid = _make_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
        state = SimulationState(grid=grid, current_step=0)
        tracker = MetricsTracker.from_cell_size(30.0)
        m0 = tracker.record(state)
        assert m0.burned_cell_count == 0
        assert m0.active_cell_count == 1

        solver = RothermelSolver(
            config=RothermelConfig(ignition_threshold=0.05),
        )
        for step in range(1, 11):
            solver.step(grid, dt=120.0)
            state.current_step = step
            metrics = tracker.record(state)
            if step > 1:
                assert metrics.burned_area_m2 >= 0.0
                assert metrics.active_perimeter_m >= 0.0

        assert len(tracker.history) == 11
        assert max(m.burned_cell_count for m in tracker.history) >= 1
        assert tracker.history[0].active_cell_count == 1

    def test_asset_cost_accumulates(self) -> None:
        tracker = MetricsTracker.from_cell_size(30.0)
        grid = _make_grid()
        state = SimulationState(grid=grid)
        tracker.record(state, asset_cost_delta=100.0)
        tracker.record(state, asset_cost_delta=50.0)
        assert tracker.cumulative_asset_cost == 150.0
        assert tracker.history[-1].cumulative_asset_cost == 150.0


class TestAllocatorPlaceholder:
    def test_base_allocator_is_abstract(self) -> None:
        from allocators.base_allocator import BaseAllocator

        with pytest.raises(TypeError):
            BaseAllocator()  # type: ignore[abstract]


class TestArchitecturalAudit:
    """Senior staff verification: invariants, finiteness, VaR, and flat-index sectors."""

    def _assert_finite_layers(self, grid: SimulationGrid) -> None:
        for name in (
            "combustion_intensity_kw_per_m",
            "fuel_load_kg_per_m2",
            "fuel_moisture_pct",
            "elevation_m",
            "wind_u_ms",
            "wind_v_ms",
            "economic_value_usd_per_m2",
        ):
            arr = getattr(grid, name)
            assert np.all(np.isfinite(arr)), f"{name} has NaN/Inf"

    def test_no_nan_inf_after_rothermel_steps(self) -> None:
        grid = _make_grid()
        grid.economic_value_usd_per_m2[5:10, 5:10] = 5000.0
        RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
        solver = RothermelSolver(config=RothermelConfig(ignition_threshold=0.05))
        for _ in range(25):
            solver.step(grid, dt=60.0)
        self._assert_finite_layers(grid)

    def test_no_nan_inf_after_pde_steps(self) -> None:
        grid = _make_grid()
        ReactionDiffusionSolver.heat_cell(grid, 7, 7, 1200.0)
        solver = ReactionDiffusionSolver(cell_size_m=30.0)
        for _ in range(20):
            solver.step(grid, dt=10.0)
        self._assert_finite_layers(grid)
        assert grid.temperature_k is not None
        assert grid.fuel_fraction is not None
        assert np.all(np.isfinite(grid.temperature_k))
        assert np.all(np.isfinite(grid.fuel_fraction))

    def test_boundary_ring_index_zero_and_neg_one_static(self) -> None:
        grid = _make_grid(rows=11, cols=11)
        RothermelSolver.ignite_cell(grid, 5, 5, 1500.0)
        solver = RothermelSolver(config=RothermelConfig(ignition_threshold=0.05))
        border_before = grid.state[0, :].copy()
        border_before_neg = grid.state[-1, :].copy()
        for _ in range(15):
            solver.step(grid, dt=90.0)
        assert np.all(grid.state[0, :] == BurnState.UNBURNABLE)
        assert np.all(grid.state[-1, :] == BurnState.UNBURNABLE)
        assert np.all(grid.state[:, 0] == BurnState.UNBURNABLE)
        assert np.all(grid.state[:, -1] == BurnState.UNBURNABLE)
        assert np.array_equal(grid.state[0, :], border_before)
        assert np.array_equal(grid.state[-1, :], border_before_neg)

    def test_var_maps_economic_value_for_new_burns(self) -> None:
        grid = _make_grid()
        cell_area = 30.0 ** 2
        grid.economic_value_usd_per_m2[7, 7] = 100.0
        grid.command_sector_id[7, 7] = 42
        grid.state[7, 7] = BurnState.BURNED

        tracker = MetricsTracker.from_cell_size(30.0)
        state = SimulationState(grid=grid, current_step=1)
        m = tracker.record(state)
        assert m.delta_var_usd == pytest.approx(100.0 * cell_area)
        assert m.cumulative_var_usd == pytest.approx(100.0 * cell_area)

    def test_flat_index_sector_lookup(self) -> None:
        grid = _make_grid(rows=5, cols=5)
        grid.command_sector_id[2, 3] = 7
        idx = flat_index(2, 3, grid.shape.cols)
        assert idx == 13
        assert grid.command_sector_id.ravel()[idx] == 7
        mask = np.zeros(grid.shape.as_tuple, dtype=bool)
        mask[2, 3] = True
        assert lookup_sectors_for_mask(grid, mask)[0] == 7
