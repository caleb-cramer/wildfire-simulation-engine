"""Main simulation orchestration loop and state manager."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from config.engine_config import EngineConfig
from core.interfaces import BaseWildfireSolver, InterventionPolicy
from core.metrics import MetricsTracker, StepMetrics
from core.structures import SimulationState

if TYPE_CHECKING:
    from allocators.actions import ActionBatch, EngineAction
    from allocators.base_allocator import BaseAllocator


@dataclass(frozen=True)
class ScheduledIntervention:
    """Pre-planned intervention keyed to a simulation step index."""

    step: int
    asset_type: str
    action: Any


class WildfireEngine:
    """
    Orchestrates weather sync, intervention deployment, solver propagation,
    and per-step metrics aggregation for backtesting and MCTS rollouts.
    """

    def __init__(
        self,
        config: EngineConfig,
        state: SimulationState,
        solver: BaseWildfireSolver | None = None,
        intervention: InterventionPolicy | None = None,
        interventions: dict[str, InterventionPolicy] | None = None,
        allocator: BaseAllocator | None = None,
        metrics: MetricsTracker | None = None,
        budget_usd: float = float("inf"),
        schedule: list[ScheduledIntervention] | None = None,
    ) -> None:
        self.config = config
        self.state = state
        self.solver = solver
        self.allocator = allocator
        self.budget_usd = budget_usd
        self.metrics = metrics or MetricsTracker.from_cell_size(
            config.grid.cell_size_m
        )
        self.schedule = schedule or []

        registry: dict[str, InterventionPolicy] = {}
        if interventions:
            registry.update(interventions)
        if intervention is not None:
            asset_type = getattr(intervention, "asset_type", "default")
            registry[asset_type] = intervention
        self._interventions = registry

        self._schedule_by_step: dict[int, list[ScheduledIntervention]] = {}
        for item in self.schedule:
            self._schedule_by_step.setdefault(item.step, []).append(item)

    @property
    def interventions(self) -> dict[str, InterventionPolicy]:
        return dict(self._interventions)

    def validate_invariants(self) -> None:
        """Run all simulation invariant checks on config and state."""
        if self.state.weather is not None:
            if self.state.weather.num_timesteps != self.config.time.num_steps:
                raise ValueError(
                    f"weather num_timesteps {self.state.weather.num_timesteps} "
                    f"!= config num_steps {self.config.time.num_steps}"
                )
        self.state.validate_invariants()

    def _sync_weather_to_grid(self) -> None:
        """Apply the weather matrix row for ``current_step`` to spatial wind layers."""
        weather = self.state.weather
        if weather is None:
            return
        step = self.state.current_step
        if step >= weather.num_timesteps:
            raise ValueError(
                f"current_step {step} >= weather num_timesteps {weather.num_timesteps}"
            )
        grid = self.state.grid
        grid.wind_u_ms[:, :] = weather.wind_u[step]
        grid.wind_v_ms[:, :] = weather.wind_v[step]

    def _apply_action_batch(self, batch: ActionBatch | EngineAction | None) -> float:
        from allocators.actions import ActionBatch, EngineAction

        if batch is None:
            return 0.0
        if isinstance(batch, EngineAction):
            batch = ActionBatch.single(batch.asset_type, batch.payload)

        total_cost = 0.0
        for item in batch.actions:
            if item.asset_type == "noop":
                continue
            handler = self._interventions.get(item.asset_type)
            if handler is None:
                raise KeyError(f"No intervention handler registered for {item.asset_type!r}")
            handler.apply(self.state, item.payload)
            result = getattr(handler, "last_result", None)
            if result is not None:
                total_cost += result.cost
            else:
                total_cost += handler.compute_cost(item.payload)
        return total_cost

    def _resolve_step_actions(
        self, actions: ActionBatch | EngineAction | None
    ) -> ActionBatch | EngineAction | None:
        if actions is not None:
            return actions
        if self.allocator is not None:
            remaining = self.budget_usd - self.metrics.cumulative_asset_cost
            return self.allocator.select_actions(self.state, remaining)
        scheduled = self._schedule_by_step.get(self.state.current_step)
        if not scheduled:
            return None
        from allocators.actions import ActionBatch, EngineAction

        return ActionBatch(
            actions=tuple(
                EngineAction(asset_type=item.asset_type, payload=item.action)
                for item in scheduled
            )
        )

    def step(
        self,
        dt: float | None = None,
        *,
        actions: ActionBatch | EngineAction | None = None,
    ) -> StepMetrics:
        """
        Advance the simulation by one time step.

        Order: weather sync → intervention(s) → solver propagation → metrics.
        """
        if self.state.current_step >= self.config.time.num_steps:
            raise ValueError(
                f"current_step {self.state.current_step} >= "
                f"configured num_steps {self.config.time.num_steps}"
            )

        step_dt = self.config.time.dt_seconds if dt is None else dt
        if step_dt <= 0.0:
            raise ValueError("dt must be positive")

        self._sync_weather_to_grid()
        batch = self._resolve_step_actions(actions)
        cost_delta = self._apply_action_batch(batch)

        if self.solver is not None:
            self.solver.step(self.state.grid, step_dt)

        metrics = self.metrics.record(self.state, asset_cost_delta=cost_delta)
        self.state.current_step += 1
        return metrics

    def run(
        self,
        *,
        actions_per_step: list[ActionBatch | EngineAction | None] | None = None,
    ) -> SimulationState:
        """Execute the full backtest run for ``config.time.num_steps`` steps."""
        self.validate_invariants()
        num_steps = self.config.time.num_steps
        for step_idx in range(num_steps):
            if self.state.current_step >= num_steps:
                break
            step_actions = None
            if actions_per_step is not None:
                step_actions = actions_per_step[step_idx]
            self.step(actions=step_actions)
        return self.state
