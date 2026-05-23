"""Scott & Burgan fuel model ID definitions and parameter table schema."""

from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple


class FuelModelId(IntEnum):
    """Standard Scott & Burgan (2005) 40 fuel model identifiers."""

    GR1 = 101  # Short grass
    GR2 = 102  # Low load, dry climate grass
    GR3 = 103  # Low load, wet climate grass
    GR4 = 104  # Moderate load, dry climate grass
    GR5 = 105  # Low load, humid climate grass
    GR6 = 106  # Moderate load, humid climate grass
    GR7 = 107  # High load, dry climate grass
    GR8 = 108  # High load, very coarse humid climate grass
    GR9 = 109  # Very high load, humid climate grass
    GS1 = 121  # Low load, dry climate grass-shrub
    GS2 = 122  # Moderate load, dry climate grass-shrub
    GS3 = 123  # Moderate load, humid climate grass-shrub
    GS4 = 124  # High load, humid climate grass-shrub
    SH1 = 141  # Low load, dry climate shrub
    SH2 = 142  # Moderate load, dry climate shrub
    SH3 = 143  # Moderate load, humid climate shrub
    SH4 = 144  # High load, humid climate shrub
    SH5 = 145  # High load, humid climate shrub
    SH6 = 146  # High load, humid climate shrub
    SH7 = 147  # Very high load, humid climate shrub
    SH8 = 148  # Very high load, humid climate shrub
    SH9 = 149  # Very high load, humid climate shrub
    TU1 = 161  # Light load, dry climate timber-understory
    TU2 = 162  # Moderate load, humid climate timber-understory
    TU3 = 163  # Moderate load, humid climate timber-understory
    TU4 = 164  # High load, humid climate timber-understory
    TU5 = 165  # High load, dry climate timber-understory
    TL1 = 181  # Low load, compact conifer litter
    TL2 = 182  # Low load, broadleaf litter
    TL3 = 183  # Moderate load, conifer litter
    TL4 = 184  # Moderate load, broadleaf litter
    TL5 = 185  # High load, conifer litter
    TL6 = 186  # High load, broadleaf litter
    TL7 = 187  # Very high load, conifer litter
    TL8 = 188  # Very high load, broadleaf litter
    TL9 = 189  # Very high load, conifer litter
    SB1 = 201  # Low load, active crown
    SB2 = 202  # Moderate load, active crown
    SB3 = 203  # High load, active crown
    SB4 = 204  # High load, active crown
    NB1 = 221  # Low load, wet climate needle-leaf litter
    NB2 = 222  # High load, wet climate needle-leaf litter
    NB3 = 223  # High load, dry climate needle-leaf litter
    NB4 = 224  # High load, dry climate needle-leaf litter
    NB5 = 225  # High load, dry climate needle-leaf litter
    NB6 = 226  # High load, dry climate needle-leaf litter
    NB7 = 227  # High load, dry climate needle-leaf litter
    NB8 = 228  # High load, dry climate needle-leaf litter
    NB9 = 229  # High load, dry climate needle-leaf litter
    UNBURNABLE = 0  # Non-fuel / water / rock


VALID_FUEL_MODEL_IDS: frozenset[int] = frozenset(m.value for m in FuelModelId)


class FuelModelParameters(NamedTuple):
    """Static fuel model parameters (schema only; no spread math in Phase A)."""

    fuel_model_id: int
    name: str
    load_kg_per_m2: float
    """Total fuel load in kg/m²."""
    surface_area_to_volume_ratio: float
    """Surface-area-to-volume ratio (1/m)."""
    fuel_bed_depth_m: float
    """Characteristic fuel bed depth in meters."""


# Representative subset of Scott & Burgan models for schema validation and fixtures.
FUEL_MODEL_TABLE: dict[int, FuelModelParameters] = {
    FuelModelId.GR1.value: FuelModelParameters(
        fuel_model_id=FuelModelId.GR1.value,
        name="GR1",
        load_kg_per_m2=0.17,
        surface_area_to_volume_ratio=2200.0,
        fuel_bed_depth_m=0.30,
    ),
    FuelModelId.GR4.value: FuelModelParameters(
        fuel_model_id=FuelModelId.GR4.value,
        name="GR4",
        load_kg_per_m2=0.62,
        surface_area_to_volume_ratio=1500.0,
        fuel_bed_depth_m=0.75,
    ),
    FuelModelId.SH5.value: FuelModelParameters(
        fuel_model_id=FuelModelId.SH5.value,
        name="SH5",
        load_kg_per_m2=1.45,
        surface_area_to_volume_ratio=1800.0,
        fuel_bed_depth_m=1.00,
    ),
    FuelModelId.TL3.value: FuelModelParameters(
        fuel_model_id=FuelModelId.TL3.value,
        name="TL3",
        load_kg_per_m2=0.80,
        surface_area_to_volume_ratio=2000.0,
        fuel_bed_depth_m=0.40,
    ),
    FuelModelId.UNBURNABLE.value: FuelModelParameters(
        fuel_model_id=FuelModelId.UNBURNABLE.value,
        name="UNBURNABLE",
        load_kg_per_m2=0.0,
        surface_area_to_volume_ratio=0.0,
        fuel_bed_depth_m=0.0,
    ),
}


def is_valid_fuel_model_id(model_id: int) -> bool:
    """Return True if model_id is a recognized Scott & Burgan fuel model code."""
    return model_id in VALID_FUEL_MODEL_IDS
