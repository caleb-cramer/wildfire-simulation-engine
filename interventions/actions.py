"""Shared intervention action payloads and deployment results."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class DeploymentLog:
    """Record of a single asset deployment attempt."""

    sector_id: int
    asset_type: str
    success: bool
    message: str


@dataclass
class InterventionResult:
    """Outcome of an intervention apply call."""

    cost: float
    cells_affected: int
    logs: list[DeploymentLog] = field(default_factory=list)
    defensive_mode: bool = False

    @property
    def succeeded(self) -> bool:
        return any(log.success for log in self.logs) if self.logs else False


@dataclass(frozen=True)
class HandCrewAction:
    """Deploy hand crews along a cell path within a command sector."""

    sector_id: int
    path: tuple[tuple[int, int], ...]
    work_fraction: float = 1.0
    """Fraction of one work unit applied this step (0, 1]."""


@dataclass(frozen=True)
class DozerAction:
    """Deploy dozer line clearing along a cell path within a command sector."""

    sector_id: int
    path: tuple[tuple[int, int], ...]


@dataclass(frozen=True)
class WaterDropAction:
    """Instant aerial suppression over a rectangular cell bounding box."""

    sector_id: int
    center_row: int
    center_col: int
    half_height: int = 1
    half_width: int = 1
