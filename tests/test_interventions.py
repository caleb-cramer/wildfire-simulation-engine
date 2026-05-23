"""Comprehensive tests for intervention assets and ingestion hooks."""

from __future__ import annotations

import numpy as np
import pytest

from config.engine_config import Season
from core.boundary import boundary_mask, enforce_fixed_border
from core.metrics import MetricsTracker
from core.structures import BurnState, GridShape, SimulationGrid, SimulationState
from data.fuel_models import FuelModelId
from data.ingestion import (
    SEASONAL_FUEL_MOISTURE_PCT,
    BoundingBoxQuery,
    load_domain_from_bbox,
)
from interventions.actions import DozerAction, HandCrewAction, WaterDropAction
from interventions.dozers import DozerConfig, DozerIntervention
from interventions.hand_crews import HandCrewConfig, HandCrewIntervention
from interventions.water_drops import WaterDropConfig, WaterDropIntervention
from solvers.empirical_rothermel import RothermelSolver


def _make_grid(rows: int = 15, cols: int = 15) -> SimulationGrid:
    shape = GridShape(rows=rows, cols=cols)
    grid = SimulationGrid.empty(shape)
    grid.fuel_load_kg_per_m2[:, :] = 0.62
    grid.fuel_moisture_pct[:, :] = 8.0
    grid.fuel_model_id[:] = FuelModelId.GR4.value
    grid.elevation_m[:, :] = 100.0
    grid.economic_value_usd_per_m2[:, :] = 500.0
    # Quadrant sectors 1-4
    grid.command_sector_id[: rows // 2, : cols // 2] = 1
    grid.command_sector_id[: rows // 2, cols // 2 :] = 2
    grid.command_sector_id[rows // 2 :, : cols // 2] = 3
    grid.command_sector_id[rows // 2 :, cols // 2 :] = 4
    enforce_fixed_border(grid)
    return grid


def _ignite_sector(grid: SimulationGrid, sector_id: int, intensity: float = 1500.0) -> None:
    mask = grid.command_sector_id == sector_id
    inner = mask.copy()
    inner[0, :] = False
    inner[-1, :] = False
    inner[:, 0] = False
    inner[:, -1] = False
    cells = np.argwhere(inner & mask)
    if cells.size == 0:
        return
    r, c = cells[len(cells) // 2]
    RothermelSolver.ignite_cell(grid, int(r), int(c), intensity)
    # Add perimeter neighbor
    if r + 1 < grid.shape.rows - 1:
        RothermelSolver.ignite_cell(grid, int(r + 1), int(c), intensity)


class TestIngestionHooks:
    def test_summer_vs_autumn_moisture(self) -> None:
        base = dict(
            min_lat=34.0, max_lat=34.05, min_lon=-118.3, max_lon=-118.25,
            rows=11, cols=11,
        )
        summer = load_domain_from_bbox(
            BoundingBoxQuery(**base, season=Season.SUMMER)
        )
        autumn = load_domain_from_bbox(
            BoundingBoxQuery(**base, season=Season.AUTUMN)
        )
        sl = slice(1, -1)
        assert np.all(
            summer.grid.fuel_moisture_pct[sl, sl]
            == SEASONAL_FUEL_MOISTURE_PCT[Season.SUMMER]
        )
        assert np.all(
            autumn.grid.fuel_moisture_pct[sl, sl]
            == SEASONAL_FUEL_MOISTURE_PCT[Season.AUTUMN]
        )
        assert (
            autumn.grid.fuel_moisture_pct[5, 5]
            > summer.grid.fuel_moisture_pct[5, 5]
        )

    def test_elevation_and_geo_mesh(self) -> None:
        result = load_domain_from_bbox(
            BoundingBoxQuery(
                min_lat=34.0, max_lat=34.1, min_lon=-118.2, max_lon=-118.1,
                rows=15, cols=15, season=Season.SUMMER,
            )
        )
        grid = result.grid
        assert grid.geo is not None
        assert grid.geo.latitude.shape == (15, 15)
        assert grid.elevation_m[7, 7] > grid.elevation_m[0, 0]
        result.validate_invariants()


class TestHandCrews:
    def test_gradual_fuel_depletion(self) -> None:
        grid = _make_grid()
        _ignite_sector(grid, sector_id=1)
        state = SimulationState(grid=grid)
        crew = HandCrewIntervention(config=HandCrewConfig(depletion_rate_kg_per_m2_per_step=0.3))
        path = ((5, 5), (5, 6), (5, 7))
        fuel_before = grid.fuel_load_kg_per_m2[5, 5]
        crew.apply(state, HandCrewAction(sector_id=1, path=path))
        assert grid.fuel_load_kg_per_m2[5, 5] < fuel_before

    def test_sector_without_fire_uses_defensive_mode(self) -> None:
        grid = _make_grid()
        grid.economic_value_usd_per_m2[4, 4] = 9000.0
        state = SimulationState(grid=grid)
        crew = HandCrewIntervention()
        crew.apply(state, HandCrewAction(sector_id=1, path=((4, 4),)))
        assert crew.last_result is not None
        assert crew.last_result.defensive_mode
        assert crew.last_result.succeeded

    def test_cost_tracked_in_metrics(self) -> None:
        grid = _make_grid()
        _ignite_sector(grid, sector_id=2)
        state = SimulationState(grid=grid)
        tracker = MetricsTracker.from_cell_size(30.0)
        crew = HandCrewIntervention()
        action = HandCrewAction(sector_id=2, path=((3, 8), (3, 9)))
        cost = crew.compute_cost(action)
        crew.apply(state, action)
        metrics = tracker.record(state, asset_cost_delta=cost)
        assert metrics.cumulative_asset_cost == cost
        assert cost > 0


class TestDozers:
    def test_instant_fuel_clear(self) -> None:
        grid = _make_grid()
        path = ((6, 6), (6, 7), (6, 8))
        state = SimulationState(grid=grid)
        dozer = DozerIntervention()
        dozer.apply(state, DozerAction(sector_id=3, path=path))
        for r, c in path:
            assert grid.fuel_load_kg_per_m2[r, c] == 0.0
            assert grid.state[r, c] == BurnState.UNBURNABLE

    def test_slope_blocks_steep_cells(self) -> None:
        grid = _make_grid()
        # Create steep cliff between col 6 and 7
        grid.elevation_m[:, :7] = 100.0
        grid.elevation_m[:, 7:] = 200.0
        state = SimulationState(grid=grid)
        dozer = DozerIntervention(config=DozerConfig(max_slope_gradient=0.30))
        dozer.apply(state, DozerAction(sector_id=3, path=((7, 6), (7, 7))))
        assert dozer.last_result is not None
        assert not dozer.last_result.succeeded or dozer.last_result.cells_affected < 2

    def test_dozer_line_blocks_fire(self) -> None:
        grid = _make_grid()
        RothermelSolver.ignite_cell(grid, 7, 5, 1500.0)
        # Full-height vertical firebreak — a single-row line cannot block diagonal spread
        break_col = 9
        path = tuple((r, break_col) for r in range(1, grid.shape.rows - 1))
        DozerIntervention().apply(
            SimulationState(grid=grid),
            DozerAction(sector_id=3, path=path),
        )
        from solvers.empirical_rothermel import RothermelConfig

        solver = RothermelSolver(
            config=RothermelConfig(ignition_threshold=0.2, wind_coupling=0.0)
        )
        for _ in range(15):
            solver.step(grid, dt=60.0)
        assert grid.state[7, break_col] == BurnState.UNBURNABLE
        assert grid.state[7, break_col + 1] == BurnState.UNBURNED


class TestWaterDrops:
    def test_moisture_saturation_and_intensity_quench(self) -> None:
        grid = _make_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 2000.0)
        state = SimulationState(grid=grid)
        drop = WaterDropIntervention(
            config=WaterDropConfig(suppression_factor=0.8)
        )
        drop.apply(
            state,
            WaterDropAction(sector_id=4, center_row=7, center_col=7, half_height=1, half_width=1),
        )
        assert grid.fuel_moisture_pct[7, 7] == 300.0
        assert grid.combustion_intensity_kw_per_m[7, 7] < 2000.0

    def test_bbox_clipped_to_inner_domain(self) -> None:
        grid = _make_grid(rows=7, cols=7)
        state = SimulationState(grid=grid)
        drop = WaterDropIntervention()
        drop.apply(
            state,
            WaterDropAction(sector_id=99, center_row=3, center_col=3),
        )
        assert drop.last_result is not None
        assert not drop.last_result.succeeded
        assert drop.last_result.cells_affected == 0

    def test_budget_hit_via_metrics(self) -> None:
        grid = _make_grid()
        _ignite_sector(grid, sector_id=4)
        state = SimulationState(grid=grid)
        tracker = MetricsTracker.from_cell_size(30.0)
        drop = WaterDropIntervention()
        action = WaterDropAction(sector_id=4, center_row=10, center_col=10)
        cost = drop.compute_cost(action)
        drop.apply(state, action)
        m = tracker.record(state, asset_cost_delta=cost)
        assert m.cumulative_asset_cost == pytest.approx(5000.0)


class TestInterventionBoundaries:
    def test_border_unchanged_after_interventions(self) -> None:
        grid = _make_grid()
        _ignite_sector(grid, sector_id=1)
        before = grid.state[boundary_mask(grid.shape)].copy()
        state = SimulationState(grid=grid)
        HandCrewIntervention().apply(
            state, HandCrewAction(sector_id=1, path=((1, 1),))
        )
        DozerIntervention().apply(
            state, DozerAction(sector_id=2, path=((2, 10),))
        )
        WaterDropIntervention().apply(
            state,
            WaterDropAction(sector_id=4, center_row=12, center_col=12),
        )
        after = grid.state[boundary_mask(grid.shape)]
        assert np.array_equal(before, after)
        assert np.all(after == BurnState.UNBURNABLE)
