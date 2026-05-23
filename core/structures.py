"""Contiguous memory layout definitions and state data schemas."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum

import numpy as np
import numpy.typing as npt

from data.fuel_models import is_valid_fuel_model_id


class BurnState(IntEnum):
    """
    Discrete cell burn phase encoded in the state layer.

    Values:
        UNBURNABLE: Non-combustible or fuel-depleted cell.
        UNBURNED: Available fuel, not yet ignited.
        ACTIVE: Currently combusting.
        BURNED: Fully consumed / ash state.
    """

    UNBURNABLE = 0
    UNBURNED = 1
    ACTIVE = 2
    BURNED = 3


VALID_BURN_STATES: frozenset[int] = frozenset(s.value for s in BurnState)

# Physical bounds used by invariant validators.
FUEL_MOISTURE_MIN_PCT = 0.0
FUEL_MOISTURE_MAX_PCT = 300.0  # allows post-intervention saturation spikes


@dataclass(frozen=True)
class GridShape:
    """Shared row/column dimensions for all spatial layers."""

    rows: int
    cols: int

    def __post_init__(self) -> None:
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError(f"Grid dimensions must be positive, got {self.rows}x{self.cols}")

    @property
    def as_tuple(self) -> tuple[int, int]:
        return (self.rows, self.cols)


@dataclass
class GeoGrid:
    """
    Latitude/longitude coordinate mesh aligned to the simulation grid.

    Arrays are contiguous 2D float64 fields with shape (rows, cols).
    Units: degrees.
    """

    latitude: npt.NDArray[np.float64]
    longitude: npt.NDArray[np.float64]
    shape: GridShape

    def validate_invariants(self) -> None:
        expected = self.shape.as_tuple
        if self.latitude.shape != expected:
            raise ValueError(
                f"latitude shape {self.latitude.shape} != expected {expected}"
            )
        if self.longitude.shape != expected:
            raise ValueError(
                f"longitude shape {self.longitude.shape} != expected {expected}"
            )
        if not np.all(np.isfinite(self.latitude)):
            raise ValueError("latitude contains non-finite values")
        if not np.all(np.isfinite(self.longitude)):
            raise ValueError("longitude contains non-finite values")
        if np.any(self.latitude < -90.0) or np.any(self.latitude > 90.0):
            raise ValueError("latitude values must lie in [-90, 90] degrees")
        if np.any(self.longitude < -180.0) or np.any(self.longitude > 180.0):
            raise ValueError("longitude values must lie in [-180, 180] degrees")


@dataclass
class WeatherMatrix:
    """
    Time-indexed weather fields aligned to the simulation clock.

    Each field has shape (num_timesteps, rows, cols).
    Units:
        wind_u, wind_v: m/s (east/north components)
        temperature: degrees Celsius
        relative_humidity: percent [0, 100]
    """

    wind_u: npt.NDArray[np.float64]
    wind_v: npt.NDArray[np.float64]
    temperature_c: npt.NDArray[np.float64]
    relative_humidity_pct: npt.NDArray[np.float64]
    num_timesteps: int
    shape: GridShape

    def validate_invariants(self) -> None:
        expected_spatial = self.shape.as_tuple
        expected_full = (self.num_timesteps, *expected_spatial)

        for name, arr in (
            ("wind_u", self.wind_u),
            ("wind_v", self.wind_v),
            ("temperature_c", self.temperature_c),
            ("relative_humidity_pct", self.relative_humidity_pct),
        ):
            if arr.shape != expected_full:
                raise ValueError(f"{name} shape {arr.shape} != expected {expected_full}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"{name} contains non-finite values")

        if np.any(self.relative_humidity_pct < 0.0) or np.any(
            self.relative_humidity_pct > 100.0
        ):
            raise ValueError("relative_humidity_pct must lie in [0, 100]")


@dataclass
class SimulationGrid:
    """
    Centralized environmental canvas with contiguous memory channel layers.

    All spatial arrays share shape (rows, cols) and use C-contiguous layout
    for future HPC / vectorized solver compatibility.
    """

    shape: GridShape

    # --- State layers (mutable during simulation) ---
    state: npt.NDArray[np.int32]
    """Burn phase per cell; values in BurnState enum."""

    combustion_intensity_kw_per_m: npt.NDArray[np.float64]
    """Active heat release rate / flame length proxy in kW/m."""

    fuel_load_kg_per_m2: npt.NDArray[np.float64]
    """Fuel density mass in kg/m²."""

    fuel_moisture_pct: npt.NDArray[np.float64]
    """Fuel moisture content as percentage, modulated by season and weather."""

    # --- Static / environmental layers ---
    elevation_m: npt.NDArray[np.float64]
    """Terrain elevation (z-axis) in meters."""

    fuel_model_id: npt.NDArray[np.int32]
    """Scott & Burgan fuel model identifier per cell."""

    # --- Dynamic vector field ---
    wind_u_ms: npt.NDArray[np.float64]
    """East-west wind component in m/s."""

    wind_v_ms: npt.NDArray[np.float64]
    """North-south wind component in m/s."""

    economic_value_usd_per_m2: npt.NDArray[np.float64]
    """Economic value density per m² (structures, timber, infrastructure)."""

    command_sector_id: npt.NDArray[np.int32]
    """Operational command sector identifier per cell for VaR aggregation."""

    # --- Optional coordinate mesh (read-only reference) ---
    geo: GeoGrid | None = field(default=None)

    # --- Optional PDE auxiliary channels (ReactionDiffusionSolver) ---
    temperature_k: npt.NDArray[np.float64] | None = field(default=None)
    """Kelvin temperature field for PDE solver; shape (rows, cols)."""

    fuel_fraction: npt.NDArray[np.float64] | None = field(default=None)
    """Normalized fuel mass fraction [0, 1] for PDE solver; shape (rows, cols)."""

    def clone(self) -> SimulationGrid:
        """Deep-copy all matrix channels via fast np.copy for MCTS rollouts."""
        geo_copy = None
        if self.geo is not None:
            geo_copy = GeoGrid(
                latitude=np.copy(self.geo.latitude),
                longitude=np.copy(self.geo.longitude),
                shape=self.geo.shape,
            )
        return SimulationGrid(
            shape=GridShape(rows=self.shape.rows, cols=self.shape.cols),
            state=np.copy(self.state),
            combustion_intensity_kw_per_m=np.copy(self.combustion_intensity_kw_per_m),
            fuel_load_kg_per_m2=np.copy(self.fuel_load_kg_per_m2),
            fuel_moisture_pct=np.copy(self.fuel_moisture_pct),
            elevation_m=np.copy(self.elevation_m),
            fuel_model_id=np.copy(self.fuel_model_id),
            wind_u_ms=np.copy(self.wind_u_ms),
            wind_v_ms=np.copy(self.wind_v_ms),
            economic_value_usd_per_m2=np.copy(self.economic_value_usd_per_m2),
            command_sector_id=np.copy(self.command_sector_id),
            geo=geo_copy,
            temperature_k=(
                np.copy(self.temperature_k)
                if self.temperature_k is not None
                else None
            ),
            fuel_fraction=(
                np.copy(self.fuel_fraction)
                if self.fuel_fraction is not None
                else None
            ),
        )

    @classmethod
    def empty(cls, shape: GridShape) -> "SimulationGrid":
        """Allocate zero-initialized contiguous arrays for all layers."""
        rows, cols = shape.as_tuple
        return cls(
            shape=shape,
            state=np.full((rows, cols), BurnState.UNBURNED, dtype=np.int32),
            combustion_intensity_kw_per_m=np.zeros((rows, cols), dtype=np.float64),
            fuel_load_kg_per_m2=np.zeros((rows, cols), dtype=np.float64),
            fuel_moisture_pct=np.zeros((rows, cols), dtype=np.float64),
            elevation_m=np.zeros((rows, cols), dtype=np.float64),
            fuel_model_id=np.zeros((rows, cols), dtype=np.int32),
            wind_u_ms=np.zeros((rows, cols), dtype=np.float64),
            wind_v_ms=np.zeros((rows, cols), dtype=np.float64),
            economic_value_usd_per_m2=np.zeros((rows, cols), dtype=np.float64),
            command_sector_id=np.zeros((rows, cols), dtype=np.int32),
        )

    def validate_invariants(self) -> None:
        """Enforce cross-layer shape alignment and physical bounds."""
        expected = self.shape.as_tuple
        spatial_layers: dict[str, npt.NDArray] = {
            "state": self.state,
            "combustion_intensity_kw_per_m": self.combustion_intensity_kw_per_m,
            "fuel_load_kg_per_m2": self.fuel_load_kg_per_m2,
            "fuel_moisture_pct": self.fuel_moisture_pct,
            "elevation_m": self.elevation_m,
            "fuel_model_id": self.fuel_model_id,
            "wind_u_ms": self.wind_u_ms,
            "wind_v_ms": self.wind_v_ms,
            "economic_value_usd_per_m2": self.economic_value_usd_per_m2,
            "command_sector_id": self.command_sector_id,
        }

        for name, arr in spatial_layers.items():
            if arr.shape != expected:
                raise ValueError(f"{name} shape {arr.shape} != expected {expected}")
            if not arr.flags["C_CONTIGUOUS"]:
                raise ValueError(f"{name} must be C-contiguous for HPC compatibility")

        # Burn state enum range
        unique_states = np.unique(self.state)
        invalid = set(unique_states.tolist()) - VALID_BURN_STATES
        if invalid:
            raise ValueError(f"state layer contains invalid burn codes: {invalid}")

        # Non-negativity constraints
        if np.any(self.combustion_intensity_kw_per_m < 0.0):
            raise ValueError("combustion_intensity_kw_per_m must be >= 0")
        if np.any(self.fuel_load_kg_per_m2 < 0.0):
            raise ValueError("fuel_load_kg_per_m2 must be >= 0")
        if np.any(self.economic_value_usd_per_m2 < 0.0):
            raise ValueError("economic_value_usd_per_m2 must be >= 0")
        if not np.all(np.isfinite(self.economic_value_usd_per_m2)):
            raise ValueError("economic_value_usd_per_m2 contains non-finite values")

        # Moisture bounds (upper bound allows intervention saturation)
        if np.any(self.fuel_moisture_pct < FUEL_MOISTURE_MIN_PCT):
            raise ValueError("fuel_moisture_pct must be >= 0")
        if np.any(self.fuel_moisture_pct > FUEL_MOISTURE_MAX_PCT):
            raise ValueError(
                f"fuel_moisture_pct must be <= {FUEL_MOISTURE_MAX_PCT}"
            )

        # Fuel model IDs
        unique_models = np.unique(self.fuel_model_id)
        for model_id in unique_models:
            if not is_valid_fuel_model_id(int(model_id)):
                raise ValueError(f"invalid fuel_model_id: {model_id}")

        # Consistency: active combustion requires non-zero intensity
        active_mask = self.state == BurnState.ACTIVE
        if np.any(active_mask & (self.combustion_intensity_kw_per_m <= 0.0)):
            raise ValueError(
                "cells in ACTIVE state must have combustion_intensity_kw_per_m > 0"
            )

        # Consistency: unburnable cells must have zero fuel load
        unburnable_mask = self.state == BurnState.UNBURNABLE
        if np.any(unburnable_mask & (self.fuel_load_kg_per_m2 > 0.0)):
            raise ValueError("UNBURNABLE cells must have fuel_load_kg_per_m2 == 0")

        if self.geo is not None:
            self.geo.validate_invariants()

        for name, arr in (
            ("temperature_k", self.temperature_k),
            ("fuel_fraction", self.fuel_fraction),
        ):
            if arr is not None:
                if arr.shape != expected:
                    raise ValueError(f"{name} shape {arr.shape} != expected {expected}")
                if not arr.flags["C_CONTIGUOUS"]:
                    raise ValueError(f"{name} must be C-contiguous")

    @property
    def wind_vector(self) -> npt.NDArray[np.float64]:
        """Stacked wind field with shape (rows, cols, 2) for solver consumption."""
        return np.stack([self.wind_u_ms, self.wind_v_ms], axis=-1)


@dataclass
class SimulationState:
    """
    Top-level container isolating mutable simulation state from environment.

    Solvers and interventions receive this object; they never own the arrays.
    """

    grid: SimulationGrid
    weather: WeatherMatrix | None = None
    current_step: int = 0

    def clone(self) -> SimulationState:
        """Deep-copy grid and weather for MCTS lookahead rollouts."""
        weather_copy = None
        if self.weather is not None:
            weather_copy = WeatherMatrix(
                wind_u=np.copy(self.weather.wind_u),
                wind_v=np.copy(self.weather.wind_v),
                temperature_c=np.copy(self.weather.temperature_c),
                relative_humidity_pct=np.copy(self.weather.relative_humidity_pct),
                num_timesteps=self.weather.num_timesteps,
                shape=GridShape(
                    rows=self.weather.shape.rows,
                    cols=self.weather.shape.cols,
                ),
            )
        return SimulationState(
            grid=self.grid.clone(),
            weather=weather_copy,
            current_step=self.current_step,
        )

    def validate_invariants(self) -> None:
        self.grid.validate_invariants()
        if self.current_step < 0:
            raise ValueError("current_step must be >= 0")
        if self.weather is not None:
            self.weather.validate_invariants()
            if self.current_step >= self.weather.num_timesteps:
                raise ValueError(
                    f"current_step {self.current_step} >= "
                    f"weather num_timesteps {self.weather.num_timesteps}"
                )
            if self.weather.shape.as_tuple != self.grid.shape.as_tuple:
                raise ValueError("weather spatial shape must match grid shape")
