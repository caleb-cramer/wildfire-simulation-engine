"""Abstract base class for Monte Carlo Tree Search resource allocators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from core.structures import SimulationState


class BaseAllocator(ABC):
    """
    Protocol for lookahead allocators that select intervention actions.

    MCTS implementations will clone SimulationState, roll out solver steps,
    and evaluate MetricsTracker scores to choose optimal resource placement.
    """

    @abstractmethod
    def select_actions(
        self,
        state: SimulationState,
        budget: float,
    ) -> Any:
        """
        Choose intervention actions given the current state and remaining budget.

        Args:
            state: Current simulation snapshot (cloneable for rollouts).
            budget: Remaining asset deployment budget for this decision horizon.

        Returns:
            Allocator-specific action payload for InterventionPolicy.apply().
        """
        ...

    @abstractmethod
    def evaluate_rollout(self, state: SimulationState) -> float:
        """
        Score a terminal or truncated rollout state for MCTS backpropagation.

        Higher scores indicate preferable fire containment / cost outcomes.
        """
        ...
