"""Monte Carlo Tree Search allocator for macro-sector resource deployment."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from allocators.actions import ActionBatch, EngineAction, MCTSAction
from allocators.base_allocator import BaseAllocator
from core.boundary import inner_slice
from core.metrics import MetricsTracker
from core.structures import SimulationGrid, SimulationState
from interventions.actions import DozerAction, HandCrewAction, WaterDropAction
from interventions.base_intervention import BaseIntervention
from interventions.dozers import DozerIntervention
from interventions.hand_crews import HandCrewIntervention
from interventions.water_drops import WaterDropIntervention

if TYPE_CHECKING:
    from core.interfaces import BaseWildfireSolver


@dataclass(frozen=True)
class MCTSConfig:
    """Search hyperparameters for macro-sector lookahead."""

    num_simulations: int = 64
    horizon_steps: int = 6
    exploration_constant: float = math.sqrt(2.0)
    dt_seconds: float = 60.0
    boundary_width: int = 1
    asset_types: tuple[str, ...] = ("water_drop", "dozer", "hand_crew")
    defensive_rollout_weight: float = 4.0
    """Bias rollout sampling toward high-value sectors without active fire."""


@dataclass
class _MCTSNode:
    """
    Lightweight tree statistics — no SimulationState stored here.

    Grid snapshots live only in the parallel ``_state_pool`` indexed by ``state_id``.
    """

    parent_idx: int | None
    action: MCTSAction | None
    state_id: int
    visits: int = 0
    total_reward: float = 0.0
    children: dict[tuple[int, str], int] = field(default_factory=dict)
    untried_actions: list[MCTSAction] = field(default_factory=list)


class MCTSAllocator(BaseAllocator):
    """
    Macro-sector MCTS agent using UCT selection and VaR+cost rollout rewards.

    State cloning uses ``SimulationState.clone()`` (NumPy array copies only).
    """

    _ASSET_TYPES: tuple[str, ...] = ("water_drop", "dozer", "hand_crew")

    def __init__(
        self,
        solver: BaseWildfireSolver,
        interventions: dict[str, BaseIntervention] | None = None,
        config: MCTSConfig | None = None,
        cell_size_m: float = 30.0,
    ) -> None:
        self.solver = solver
        self.config = config or MCTSConfig()
        self.cell_size_m = cell_size_m
        self._interventions: dict[str, BaseIntervention] = (
            interventions
            if interventions is not None
            else {
                "water_drop": WaterDropIntervention(
                    boundary_width=self.config.boundary_width
                ),
                "dozer": DozerIntervention(boundary_width=self.config.boundary_width),
                "hand_crew": HandCrewIntervention(
                    boundary_width=self.config.boundary_width
                ),
            }
        )
        self._routing = HandCrewIntervention(boundary_width=self.config.boundary_width)
        self._nodes: list[_MCTSNode] = []
        self._state_pool: list[SimulationState] = []
        self._last_root_stats: dict[tuple[int, str], int] = {}

    def evaluate_rollout(self, state: SimulationState) -> float:
        """
        Terminal reward: negative cumulative VaR loss plus suppression costs.

        Higher is better (less economic damage and lower spend).
        """
        tracker = MetricsTracker.from_cell_size(self.cell_size_m)
        tracker.record(state)
        return -(tracker.cumulative_var_usd + tracker.cumulative_asset_cost)

    def evaluate_tracker(self, tracker: MetricsTracker) -> float:
        """Score an accumulated rollout metrics tracker."""
        return -(tracker.cumulative_var_usd + tracker.cumulative_asset_cost)

    def select_actions(
        self,
        state: SimulationState,
        budget: float,
    ) -> ActionBatch:
        """Run ``num_simulations`` UCT iterations and return the root's best action."""
        cfg = self.config
        self._nodes = []
        self._state_pool = []

        root_state_id = self._pool_state(state.clone())
        root_untried = self._legal_actions(self._state_pool[root_state_id], budget)
        self._nodes.append(
            _MCTSNode(
                parent_idx=None,
                action=None,
                state_id=root_state_id,
                untried_actions=root_untried,
            )
        )

        for _ in range(cfg.num_simulations):
            self._simulate(root_idx=0, budget=budget)

        root = self._nodes[0]
        if not root.children:
            return ActionBatch.noop()

        best_key = max(root.children, key=lambda key: self._nodes[root.children[key]].visits)
        best_child = self._nodes[root.children[best_key]]
        self._last_root_stats = {
            key: self._nodes[idx].visits for key, idx in root.children.items()
        }
        return self._materialize_batch(
            self._state_pool[root_state_id], best_child.action, budget
        )

    @property
    def last_root_visit_counts(self) -> dict[tuple[int, str], int]:
        """Visit counts for each expanded root child (for convergence tests)."""
        return dict(self._last_root_stats)

    def _pool_state(self, state: SimulationState) -> int:
        self._state_pool.append(state)
        return len(self._state_pool) - 1

    def _simulate(self, root_idx: int, budget: float) -> None:
        node_idx = root_idx
        path: list[int] = [node_idx]

        while (
            not self._nodes[node_idx].untried_actions
            and self._nodes[node_idx].children
        ):
            node_idx = self._select_child_uct(node_idx)
            path.append(node_idx)

        node = self._nodes[node_idx]

        if node.untried_actions:
            action = node.untried_actions.pop()
            rollout_state = self._state_pool[node.state_id].clone()
            self._apply_mcts_action(rollout_state, action, budget)
            child_state_id = self._pool_state(rollout_state)
            child_idx = len(self._nodes)
            node.children[action.key] = child_idx
            self._nodes.append(
                _MCTSNode(
                    parent_idx=node_idx,
                    action=action,
                    state_id=child_state_id,
                    untried_actions=self._legal_actions(rollout_state, budget),
                )
            )
            node_idx = child_idx
            path.append(node_idx)

        reward = self._rollout(
            self._state_pool[node.state_id].clone(), budget
        )

        for idx in path:
            self._nodes[idx].visits += 1
            self._nodes[idx].total_reward += reward

    def _select_child_uct(self, node_idx: int) -> int:
        node = self._nodes[node_idx]
        log_parent = math.log(max(node.visits, 1))
        best_score = -float("inf")
        best_child_idx = next(iter(node.children.values()))
        for child_idx in node.children.values():
            child = self._nodes[child_idx]
            if child.visits == 0:
                return child_idx
            exploit = child.total_reward / child.visits
            explore = self.config.exploration_constant * math.sqrt(
                log_parent / child.visits
            )
            score = exploit + explore
            if score > best_score:
                best_score = score
                best_child_idx = child_idx
        return best_child_idx

    def _rollout(self, state: SimulationState, budget: float) -> float:
        cfg = self.config
        tracker = MetricsTracker.from_cell_size(self.cell_size_m)
        tracker.record(state)
        remaining = budget

        for _ in range(cfg.horizon_steps):
            if state.current_step >= 10_000:
                break
            legal = self._legal_actions(state, remaining)
            if not legal:
                break
            action = self._sample_rollout_action(state, legal)
            cost = self._apply_mcts_action(state, action, remaining)
            remaining -= cost
            self.solver.step(state.grid, cfg.dt_seconds)
            state.current_step += 1
            tracker.record(state, asset_cost_delta=cost)

        return self.evaluate_tracker(tracker)

    def _legal_actions(
        self, state: SimulationState, budget: float
    ) -> list[MCTSAction]:
        grid = state.grid
        sl_r, sl_c = inner_slice(grid.shape, self.config.boundary_width)
        inner_sectors = grid.command_sector_id[sl_r, sl_c]
        sector_ids = np.unique(inner_sectors)
        sector_ids = sector_ids[sector_ids > 0]

        actions: list[MCTSAction] = [MCTSAction(sector_id=0, asset_type="noop")]

        for sector_id in sector_ids:
            sid = int(sector_id)
            sector_value = float(
                np.sum(grid.economic_value_usd_per_m2[self._routing.sector_mask(grid, sid)])
            )
            has_fire = np.any(self._routing.active_perimeter_in_sector(grid, sid))
            has_defense = np.any(
                self._routing.defensive_high_value_mask(grid, sid)
            )
            if not has_fire and not has_defense and sector_value <= 0.0:
                continue

            for asset_type in self.config.asset_types:
                est_cost = self._estimate_cost(asset_type)
                if est_cost <= budget:
                    actions.append(MCTSAction(sector_id=sid, asset_type=asset_type))

        return actions

    def _estimate_cost(self, asset_type: str) -> float:
        handler = self._interventions[asset_type]
        if asset_type == "water_drop":
            return handler.compute_cost(
                WaterDropAction(sector_id=1, center_row=0, center_col=0)
            )
        if asset_type == "dozer":
            return handler.compute_cost(DozerAction(sector_id=1, path=((1, 1),)))
        return handler.compute_cost(
            HandCrewAction(sector_id=1, path=((1, 1), (1, 2), (1, 3)))
        )

    def _apply_mcts_action(
        self, state: SimulationState, action: MCTSAction, budget: float
    ) -> float:
        if action.asset_type == "noop":
            return 0.0
        batch = self._materialize_batch(state, action, budget)
        total = 0.0
        for item in batch.actions:
            handler = self._interventions[item.asset_type]
            handler.apply(state, item.payload)
            result = handler.last_result
            total += result.cost if result is not None else handler.compute_cost(item.payload)
        return total

    def _materialize_batch(
        self,
        state: SimulationState,
        action: MCTSAction | None,
        budget: float,
    ) -> ActionBatch:
        if action is None or action.asset_type == "noop":
            return ActionBatch.noop()

        payload = self._build_payload(state, action)
        if payload is None:
            return ActionBatch.noop()
        est = self._estimate_cost(action.asset_type)
        if est > budget:
            return ActionBatch.noop()
        return ActionBatch.single(action.asset_type, payload)

    def _build_payload(
        self, state: SimulationState, action: MCTSAction
    ) -> DozerAction | HandCrewAction | WaterDropAction | None:
        grid = state.grid
        sector_id = action.sector_id
        bw = self.config.boundary_width
        rows, cols = grid.shape.rows, grid.shape.cols

        targets, defensive, _ = self._routing.resolve_sector_targets(grid, sector_id)
        if not np.any(targets):
            if not defensive:
                return None
            targets = self._routing.defensive_high_value_mask(grid, sector_id)
            if not np.any(targets):
                return None

        flat = np.flatnonzero(targets)
        anchor_r = int(flat[0] // cols)
        anchor_c = int(flat[0] % cols)

        if action.asset_type == "water_drop":
            return WaterDropAction(
                sector_id=sector_id,
                center_row=anchor_r,
                center_col=anchor_c,
                half_height=1,
                half_width=1,
            )

        if action.asset_type == "dozer":
            path = tuple(
                (
                    min(rows - bw - 1, max(bw, anchor_r + offset)),
                    anchor_c,
                )
                for offset in range(-1, 2)
            )
            return DozerAction(sector_id=sector_id, path=path)

        path_len = min(3, rows - 2 * bw)
        path = tuple(
            (anchor_r, min(cols - bw - 1, anchor_c + offset))
            for offset in range(path_len)
        )
        return HandCrewAction(sector_id=sector_id, path=path)

    def _sample_rollout_action(
        self, state: SimulationState, legal: list[MCTSAction]
    ) -> MCTSAction:
        """Economically weighted sampling biased toward defensive high-value sectors."""
        if len(legal) == 1:
            return legal[0]

        grid = state.grid
        cfg = self.config
        scores = np.empty(len(legal), dtype=np.float64)
        for idx, action in enumerate(legal):
            if action.asset_type == "noop":
                scores[idx] = 1.0
                continue
            econ = self.sector_economic_score(grid, action.sector_id)
            has_fire = np.any(
                self._routing.active_perimeter_in_sector(grid, action.sector_id)
            )
            if has_fire:
                scores[idx] = max(econ, 1.0)
            else:
                scores[idx] = econ * cfg.defensive_rollout_weight + 1.0

        total = float(np.sum(scores))
        if total <= 0.0:
            return legal[int(np.random.randint(0, len(legal)))]
        probs = scores / total
        choice = int(np.random.choice(len(legal), p=probs))
        return legal[choice]

    @staticmethod
    def sector_economic_score(grid: SimulationGrid, sector_id: int) -> float:
        """Total economic value density in a sector (used by tests)."""
        mask = grid.command_sector_id == sector_id
        return float(np.sum(grid.economic_value_usd_per_m2[mask]))
