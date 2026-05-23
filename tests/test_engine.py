"""Unit tests verifying simulation invariant laws."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from config.engine_config import EngineConfig, GridConfig, Season, TimeConfig
from core.engine import WildfireEngine
from core.structures import (
    BurnState,
    GeoGrid,
    GridShape,
    SimulationGrid,
    SimulationState,
    WeatherMatrix,
)
from data.fuel_models import FuelModelId
from data.ingestion import build_empty_ingestion_result


def _make_config(rows: int = 4, cols: int = 4, num_steps: int = 10) -> EngineConfig:
    return EngineConfig(
        grid=GridConfig(
            rows=rows,
            cols=cols,
            cell_size_m=30.0,
            origin_lat=34.0,
            origin_lon=-118.0,
            domain_radius_m=500.0,
        ),
        time=TimeConfig(
            start_time=datetime(2020, 8, 1, 12, 0, tzinfo=timezone.utc),
            dt_seconds=60.0,
            num_steps=num_steps,
            season=Season.SUMMER,
        ),
    )


def _make_valid_grid(rows: int = 4, cols: int = 4) -> SimulationGrid:
    shape = GridShape(rows=rows, cols=cols)
    grid = SimulationGrid.empty(shape)
    grid.fuel_load_kg_per_m2[:] = 0.5
    grid.fuel_moisture_pct[:] = 10.0
    grid.fuel_model_id[:] = FuelModelId.GR4.value
    grid.elevation_m[:] = 100.0
    return grid


def _make_weather(num_steps: int, rows: int, cols: int) -> WeatherMatrix:
    shape = GridShape(rows=rows, cols=cols)
    spatial = (num_steps, rows, cols)
    return WeatherMatrix(
        wind_u=np.zeros(spatial, dtype=np.float64),
        wind_v=np.zeros(spatial, dtype=np.float64),
        temperature_c=np.full(spatial, 25.0, dtype=np.float64),
        relative_humidity_pct=np.full(spatial, 30.0, dtype=np.float64),
        num_timesteps=num_steps,
        shape=shape,
    )


class TestGridShape:
    def test_rejects_non_positive_dimensions(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            GridShape(rows=0, cols=4)


class TestSimulationGridInvariants:
    def test_valid_grid_passes(self) -> None:
        grid = _make_valid_grid()
        grid.validate_invariants()

    def test_mismatched_layer_shape_raises(self) -> None:
        grid = _make_valid_grid()
        grid.combustion_intensity_kw_per_m = np.zeros((3, 4), dtype=np.float64)
        with pytest.raises(ValueError, match="combustion_intensity"):
            grid.validate_invariants()

    def test_invalid_burn_state_raises(self) -> None:
        grid = _make_valid_grid()
        grid.state[0, 0] = 99
        with pytest.raises(ValueError, match="invalid burn codes"):
            grid.validate_invariants()

    def test_negative_combustion_intensity_raises(self) -> None:
        grid = _make_valid_grid()
        grid.combustion_intensity_kw_per_m[0, 0] = -1.0
        with pytest.raises(ValueError, match="combustion_intensity"):
            grid.validate_invariants()

    def test_negative_fuel_load_raises(self) -> None:
        grid = _make_valid_grid()
        grid.fuel_load_kg_per_m2[0, 0] = -0.1
        with pytest.raises(ValueError, match="fuel_load"):
            grid.validate_invariants()

    def test_invalid_fuel_model_id_raises(self) -> None:
        grid = _make_valid_grid()
        grid.fuel_model_id[0, 0] = 9999
        with pytest.raises(ValueError, match="invalid fuel_model_id"):
            grid.validate_invariants()

    def test_active_without_intensity_raises(self) -> None:
        grid = _make_valid_grid()
        grid.state[0, 0] = BurnState.ACTIVE
        grid.combustion_intensity_kw_per_m[0, 0] = 0.0
        with pytest.raises(ValueError, match="ACTIVE state"):
            grid.validate_invariants()

    def test_unburnable_with_fuel_raises(self) -> None:
        grid = _make_valid_grid()
        grid.state[0, 0] = BurnState.UNBURNABLE
        grid.fuel_load_kg_per_m2[0, 0] = 0.5
        with pytest.raises(ValueError, match="UNBURNABLE"):
            grid.validate_invariants()

    def test_wind_vector_shape(self) -> None:
        grid = _make_valid_grid()
        wind = grid.wind_vector
        assert wind.shape == (4, 4, 2)
        assert wind.flags["C_CONTIGUOUS"]


class TestGeoGridInvariants:
    def test_valid_geo_grid_passes(self) -> None:
        shape = GridShape(rows=2, cols=2)
        geo = GeoGrid(
            latitude=np.array([[34.0, 34.0], [34.1, 34.1]], dtype=np.float64),
            longitude=np.array([[-118.0, -117.9], [-118.0, -117.9]], dtype=np.float64),
            shape=shape,
        )
        geo.validate_invariants()

    def test_out_of_range_latitude_raises(self) -> None:
        shape = GridShape(rows=2, cols=2)
        geo = GeoGrid(
            latitude=np.array([[91.0, 34.0], [34.1, 34.1]], dtype=np.float64),
            longitude=np.zeros((2, 2), dtype=np.float64),
            shape=shape,
        )
        with pytest.raises(ValueError, match="latitude"):
            geo.validate_invariants()


class TestWeatherMatrixInvariants:
    def test_valid_weather_passes(self) -> None:
        weather = _make_weather(num_steps=5, rows=4, cols=4)
        weather.validate_invariants()

    def test_humidity_out_of_range_raises(self) -> None:
        weather = _make_weather(num_steps=5, rows=4, cols=4)
        weather.relative_humidity_pct[0, 0, 0] = 150.0
        with pytest.raises(ValueError, match="relative_humidity"):
            weather.validate_invariants()


class TestSimulationStateInvariants:
    def test_weather_step_alignment(self) -> None:
        grid = _make_valid_grid()
        weather = _make_weather(num_steps=10, rows=4, cols=4)
        state = SimulationState(grid=grid, weather=weather, current_step=10)
        with pytest.raises(ValueError, match="current_step"):
            state.validate_invariants()

    def test_spatial_shape_mismatch_raises(self) -> None:
        grid = _make_valid_grid(rows=4, cols=4)
        weather = _make_weather(num_steps=10, rows=3, cols=4)
        state = SimulationState(grid=grid, weather=weather, current_step=0)
        with pytest.raises(ValueError, match="weather spatial shape"):
            state.validate_invariants()


class TestWildfireEngine:
    def test_validate_invariants_passes_on_well_formed_state(self) -> None:
        config = _make_config()
        grid = _make_valid_grid()
        weather = _make_weather(num_steps=config.time.num_steps, rows=4, cols=4)
        state = SimulationState(grid=grid, weather=weather, current_step=0)
        engine = WildfireEngine(config=config, state=state)
        engine.validate_invariants()

    def test_weather_num_steps_mismatch_raises(self) -> None:
        config = _make_config(num_steps=10)
        grid = _make_valid_grid()
        weather = _make_weather(num_steps=5, rows=4, cols=4)
        state = SimulationState(grid=grid, weather=weather, current_step=0)
        engine = WildfireEngine(config=config, state=state)
        with pytest.raises(ValueError, match="num_timesteps"):
            engine.validate_invariants()

    def test_step_advances_state_and_records_metrics(self) -> None:
        from solvers.empirical_rothermel import RothermelSolver

        config = _make_config(num_steps=5)
        grid = _make_valid_grid(rows=8, cols=8)
        grid.fuel_load_kg_per_m2[:, :] = 0.62
        state = SimulationState(grid=grid, current_step=0)
        RothermelSolver.ignite_cell(grid, 3, 3, 1500.0)
        engine = WildfireEngine(
            config=config,
            state=state,
            solver=RothermelSolver(),
        )
        engine.step()
        assert engine.state.current_step == 1
        assert len(engine.metrics.history) == 1

    def test_run_executes_configured_steps(self) -> None:
        from solvers.empirical_rothermel import RothermelSolver

        config = _make_config(num_steps=3)
        grid = _make_valid_grid(rows=8, cols=8)
        grid.fuel_load_kg_per_m2[:, :] = 0.62
        state = SimulationState(grid=grid, current_step=0)
        engine = WildfireEngine(
            config=config,
            state=state,
            solver=RothermelSolver(),
        )
        engine.run()
        assert engine.state.current_step == 3
        assert len(engine.metrics.history) == 3


class TestIngestionSchema:
    def test_build_empty_ingestion_result(self) -> None:
        result = build_empty_ingestion_result(rows=4, cols=4)
        result.validate_invariants()
        assert result.grid.shape.as_tuple == (4, 4)
