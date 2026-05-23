"""Shared action payloads for engine orchestration and MCTS decisions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class EngineAction:
    """Single deployable asset action routed to an intervention handler."""

    asset_type: str
    payload: Any


@dataclass(frozen=True)
class ActionBatch:
    """One or more interventions to apply before a solver step."""

    actions: tuple[EngineAction, ...]

    @classmethod
    def single(cls, asset_type: str, payload: Any) -> ActionBatch:
        return cls(actions=(EngineAction(asset_type=asset_type, payload=payload),))

    @classmethod
    def noop(cls) -> ActionBatch:
        return cls(actions=())

    @property
    def is_noop(self) -> bool:
        return len(self.actions) == 0


@dataclass(frozen=True)
class MCTSAction:
    """Macro-sector tactical choice for tree expansion."""

    sector_id: int
    asset_type: str
    """One of ``water_drop``, ``dozer``, ``hand_crew``, or ``noop``."""

    @property
    def key(self) -> tuple[int, str]:
        return (self.sector_id, self.asset_type)
