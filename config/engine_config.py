"""Global hyperparameters, grid scales, and cluster profiles."""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator


class Season(str, Enum):
    """Seasonal label used to modulate live/dead fuel moisture indexes."""

    SPRING = "spring"
    SUMMER = "summer"
    AUTUMN = "autumn"
    WINTER = "winter"


class GridConfig(BaseModel):
    """Spatial discretization and coordinate reference for the simulation domain."""

    rows: int = Field(gt=0, description="Number of grid rows (north-south axis).")
    cols: int = Field(gt=0, description="Number of grid columns (east-west axis).")
    cell_size_m: float = Field(
        gt=0, description="Uniform cell edge length in meters."
    )
    crs: str = Field(
        default="EPSG:4326",
        description="Coordinate reference system identifier (e.g. WGS84).",
    )
    origin_lat: float = Field(
        description="Latitude (degrees) of the south-west corner of the grid."
    )
    origin_lon: float = Field(
        description="Longitude (degrees) of the south-west corner of the grid."
    )
    domain_radius_m: float = Field(
        gt=0,
        description="Target domain radius in meters from the coordinate midpoint.",
    )
    boundary_width: int = Field(
        default=1,
        ge=1,
        description="Width in cells of the static unburnable outer ring.",
    )

    @property
    def shape(self) -> tuple[int, int]:
        return (self.rows, self.cols)

    @property
    def inner_shape(self) -> tuple[int, int]:
        inner_rows = self.rows - 2 * self.boundary_width
        inner_cols = self.cols - 2 * self.boundary_width
        return (inner_rows, inner_cols)

    @model_validator(mode="after")
    def validate_boundary_fits(self) -> GridConfig:
        if self.rows < 2 * self.boundary_width + 1:
            raise ValueError(
                f"rows ({self.rows}) must be >= 2*boundary_width+1 "
                f"({2 * self.boundary_width + 1})"
            )
        if self.cols < 2 * self.boundary_width + 1:
            raise ValueError(
                f"cols ({self.cols}) must be >= 2*boundary_width+1 "
                f"({2 * self.boundary_width + 1})"
            )
        return self


class TimeConfig(BaseModel):
    """Temporal discretization and seasonal context for a backtest run."""

    start_time: datetime = Field(description="Simulation start timestamp (UTC).")
    dt_seconds: float = Field(
        gt=0, description="Integration time step in seconds."
    )
    num_steps: int = Field(gt=0, description="Total number of simulation steps.")
    season: Season = Field(description="Seasonal adjustment factor label.")

    @property
    def duration_seconds(self) -> float:
        return self.dt_seconds * self.num_steps


class ClusterProfile(BaseModel):
    """Placeholder profile for future parallel partition hints."""

    num_workers: int = Field(default=1, ge=1, description="Number of compute workers.")
    partition_strategy: str = Field(
        default="none",
        description="Grid partition strategy (e.g. 'row_blocks', 'none').",
    )


class EngineConfig(BaseModel):
    """Top-level configuration bundle validated on load."""

    grid: GridConfig
    time: TimeConfig
    cluster: ClusterProfile = Field(default_factory=ClusterProfile)

    @field_validator("grid")
    @classmethod
    def validate_grid_dimensions(cls, grid: GridConfig) -> GridConfig:
        if grid.rows * grid.cols > 100_000_000:
            raise ValueError("Grid cell count exceeds safe upper bound (100M).")
        return grid

    @model_validator(mode="after")
    def validate_time_step_sanity(self) -> EngineConfig:
        if self.time.dt_seconds > self.time.duration_seconds:
            raise ValueError("dt_seconds must not exceed total simulation duration.")
        return self
