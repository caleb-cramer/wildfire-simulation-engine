"""Abstract base classes for hot-swappable simulation components."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from config.engine_config import EngineConfig
    from core.structures import SimulationGrid, SimulationState
    from data.ingestion import IngestionResult


class BaseWildfireSolver(ABC):
    """
    Black-box propagation solver protocol.

    Implementations apply spatial derivation loops or cellular automata
    state transitions over delta time and return the mutated grid state.
    """

    @abstractmethod
    def step(self, grid_state: SimulationGrid, dt: float) -> SimulationGrid:
        """
        Advance fire propagation by dt seconds.

        Args:
            grid_state: Current simulation grid (contiguous memory channels).
            dt: Integration time step in seconds.

        Returns:
            Newly mutated SimulationGrid after propagation.
        """
        ...


class InterventionPolicy(ABC):
    """
    Spatial-temporal operator that mutates grid state layers during execution.

    Each deployment strategy computes direct costs, operation limits, and
    state impacts. Implementations must respect grid boundary checks.
    """

    @abstractmethod
    def apply(self, state: SimulationState, actions: Any) -> SimulationState:
        """
        Apply intervention actions to the simulation state.

        Args:
            state: Current simulation state (grid + optional weather context).
            actions: Deployment-specific action payload (paths, bounding boxes, etc.).

        Returns:
            Updated simulation state after intervention mutations.
        """
        ...

    @abstractmethod
    def compute_cost(self, actions: Any) -> float:
        """Return the direct deployment cost for the given actions."""
        ...


class EnvironmentalDataSource(ABC):
    """
    Protocol for loading historical environmental data into normalized structures.

    Future implementations will parse GeoTIFF, NetCDF4, and weather time-series.
    """

    @abstractmethod
    def load(self, config: EngineConfig) -> IngestionResult:
        """
        Load and normalize environmental data for a backtest domain.

        Args:
            config: Engine configuration specifying domain extent and season.

        Returns:
            IngestionResult with a fully initialized SimulationGrid.
        """
        ...
