"""Environmental data ingestion hooks for historical backtest domains."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from config.engine_config import EngineConfig, Season
from core.boundary import enforce_fixed_border
from core.structures import GeoGrid, GridShape, SimulationGrid
from data.fuel_models import FuelModelId

# Seasonal live/dead fuel moisture index defaults (percent).
SEASONAL_FUEL_MOISTURE_PCT: dict[Season, float] = {
    Season.SPRING: 12.0,
    Season.SUMMER: 8.0,
    Season.AUTUMN: 15.0,
    Season.WINTER: 20.0,
}


@dataclass(frozen=True)
class IngestionMetadata:
    """Metadata describing a loaded historical backtest domain."""

    crs: str
    origin_lat: float
    origin_lon: float
    domain_radius_m: float
    season: Season
    bbox_min_lat: float
    bbox_max_lat: float
    bbox_min_lon: float
    bbox_max_lon: float
    source_files: tuple[str, ...] = field(default_factory=tuple)


@dataclass
class IngestionResult:
    """Normalized output of the environmental data ingestion layer."""

    grid: SimulationGrid
    metadata: IngestionMetadata
    layer_provenance: dict[str, str] = field(default_factory=dict)

    def validate_invariants(self) -> None:
        self.grid.validate_invariants()


@dataclass(frozen=True)
class BoundingBoxQuery:
    """Lat/lon bounding box and discretization for domain initialization."""

    min_lat: float
    max_lat: float
    min_lon: float
    max_lon: float
    rows: int
    cols: int
    cell_size_m: float = 30.0
    crs: str = "EPSG:4326"
    season: Season = Season.SUMMER
    boundary_width: int = 1


def _meters_per_degree_lat() -> float:
    return 111_320.0


def _meters_per_degree_lon(latitude: float) -> float:
    return _meters_per_degree_lat() * math.cos(math.radians(latitude))


def build_lat_lon_mesh(query: BoundingBoxQuery) -> GeoGrid:
    """Construct a latitude/longitude mesh covering the bounding box."""
    shape = GridShape(rows=query.rows, cols=query.cols)
    lat = np.linspace(query.min_lat, query.max_lat, query.rows, dtype=np.float64)
    lon = np.linspace(query.min_lon, query.max_lon, query.cols, dtype=np.float64)
    latitude, longitude = np.meshgrid(lat, lon, indexing="ij")
    return GeoGrid(latitude=latitude, longitude=longitude, shape=shape)


def build_elevation_grid(query: BoundingBoxQuery) -> np.ndarray:
    """
    Synthetic elevation field (meters) over the domain.

    Uses a smooth radial hill centered in the grid for slope testing.
    Replace with GeoTIFF sampling in production ingestion.
    """
    rows, cols = query.rows, query.cols
    rr = np.arange(rows, dtype=np.float64)[:, None]
    cc = np.arange(cols, dtype=np.float64)[None, :]
    center_r = (rows - 1) / 2.0
    center_c = (cols - 1) / 2.0
    dist2 = (rr - center_r) ** 2 + (cc - center_c) ** 2
    return (100.0 + 40.0 * np.exp(-dist2 / (0.08 * rows * cols))).astype(np.float64)


def assign_command_sectors(grid: SimulationGrid) -> None:
    """Assign quadrant-based command sector IDs (vectorized)."""
    rows, cols = grid.shape.as_tuple
    sector_row = np.minimum(2 * np.arange(rows, dtype=np.int32) // rows, 1)
    sector_col = np.minimum(2 * np.arange(cols, dtype=np.int32) // cols, 1)
    grid.command_sector_id[:, :] = (
        sector_row[:, None] * 2 + sector_col[None, :] + 1
    )


def load_domain_from_bbox(query: BoundingBoxQuery) -> IngestionResult:
    """
    Initialize a SimulationGrid from a lat/lon bounding box and season.

    Populates fuel moisture from seasonal constants, synthetic elevation,
    default fuel model, geo mesh, and command sectors.
    """
    if query.min_lat >= query.max_lat or query.min_lon >= query.max_lon:
        raise ValueError("Invalid bounding box: min must be less than max")
    if query.rows < 2 * query.boundary_width + 1 or query.cols < 2 * query.boundary_width + 1:
        raise ValueError("Grid too small for boundary width")

    shape = GridShape(rows=query.rows, cols=query.cols)
    grid = SimulationGrid.empty(shape)
    geo = build_lat_lon_mesh(query)

    moisture = SEASONAL_FUEL_MOISTURE_PCT[query.season]
    grid.fuel_moisture_pct[:, :] = moisture
    grid.fuel_load_kg_per_m2[:, :] = 0.62
    grid.fuel_model_id[:, :] = FuelModelId.GR4.value
    grid.elevation_m[:, :] = build_elevation_grid(query)
    grid.geo = geo

    assign_command_sectors(grid)
    grid.economic_value_usd_per_m2[:, :] = (
        1000.0 + 500.0 * (grid.command_sector_id - 1)
    )

    enforce_fixed_border(grid, query.boundary_width)

    mid_lat = (query.min_lat + query.max_lat) / 2.0
    mid_lon = (query.min_lon + query.max_lon) / 2.0
    lat_extent_m = abs(query.max_lat - query.min_lat) * _meters_per_degree_lat()
    lon_extent_m = (
        abs(query.max_lon - query.min_lon) * _meters_per_degree_lon(mid_lat)
    )
    domain_radius_m = max(lat_extent_m, lon_extent_m) / 2.0

    metadata = IngestionMetadata(
        crs=query.crs,
        origin_lat=query.min_lat,
        origin_lon=query.min_lon,
        domain_radius_m=domain_radius_m,
        season=query.season,
        bbox_min_lat=query.min_lat,
        bbox_max_lat=query.max_lat,
        bbox_min_lon=query.min_lon,
        bbox_max_lon=query.max_lon,
        source_files=("synthetic:load_domain_from_bbox",),
    )
    provenance = {
        "fuel_moisture_pct": f"seasonal_constant:{query.season.value}={moisture}",
        "elevation_m": "synthetic:radial_hill",
        "geo": "generated:linspace_bbox",
        "command_sector_id": "generated:quadrant_ids",
    }
    return IngestionResult(grid=grid, metadata=metadata, layer_provenance=provenance)


class MockHistoricalDataSource:
    """Mock environmental data source backed by ``load_domain_from_bbox``."""

    def load(self, config: EngineConfig) -> IngestionResult:
        grid_cfg = config.grid
        mid_lat = grid_cfg.origin_lat + (
            grid_cfg.domain_radius_m / _meters_per_degree_lat()
        )
        mid_lon = grid_cfg.origin_lon + (
            grid_cfg.domain_radius_m / _meters_per_degree_lon(mid_lat)
        )
        lat_delta = grid_cfg.domain_radius_m / _meters_per_degree_lat()
        lon_delta = grid_cfg.domain_radius_m / _meters_per_degree_lon(mid_lat)

        query = BoundingBoxQuery(
            min_lat=mid_lat - lat_delta,
            max_lat=mid_lat + lat_delta,
            min_lon=mid_lon - lon_delta,
            max_lon=mid_lon + lon_delta,
            rows=grid_cfg.rows,
            cols=grid_cfg.cols,
            cell_size_m=grid_cfg.cell_size_m,
            crs=grid_cfg.crs,
            season=config.time.season,
            boundary_width=grid_cfg.boundary_width,
        )
        return load_domain_from_bbox(query)


def build_empty_ingestion_result(
    rows: int,
    cols: int,
    *,
    crs: str = "EPSG:4326",
    origin_lat: float = 0.0,
    origin_lon: float = 0.0,
    domain_radius_m: float = 1000.0,
    season: Season = Season.SUMMER,
) -> IngestionResult:
    """Construct a minimal ingestion result for testing and smoke runs."""
    query = BoundingBoxQuery(
        min_lat=origin_lat,
        max_lat=origin_lat + 0.01,
        min_lon=origin_lon,
        max_lon=origin_lon + 0.01,
        rows=rows,
        cols=cols,
        season=season,
        crs=crs,
    )
    result = load_domain_from_bbox(query)
    result.metadata = IngestionMetadata(
        crs=crs,
        origin_lat=origin_lat,
        origin_lon=origin_lon,
        domain_radius_m=domain_radius_m,
        season=season,
        bbox_min_lat=query.min_lat,
        bbox_max_lat=query.max_lat,
        bbox_min_lon=query.min_lon,
        bbox_max_lon=query.max_lon,
    )
    return result
