"""Verification harness for MCTS allocator convergence and engine integration."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from allocators.actions import ActionBatch, MCTSAction
from allocators.mcts_allocator import MCTSAllocator, MCTSConfig
from core.boundary import enforce_fixed_border
from core.engine import WildfireEngine
from core.metrics import MetricsTracker
from core.structures import BurnState, GridShape, SimulationGrid, SimulationState
from data.fuel_models import FuelModelId
from interventions.dozers import DozerIntervention
from interventions.hand_crews import HandCrewIntervention
from interventions.water_drops import WaterDropIntervention
from solvers.empirical_rothermel import RothermelConfig, RothermelSolver


def _make_sector_grid(rows: int = 15, cols: int = 15) -> SimulationGrid:
    shape = GridShape(rows=rows, cols=cols)
    grid = SimulationGrid.empty(shape)
    grid.fuel_load_kg_per_m2[:, :] = 0.62
    grid.fuel_moisture_pct[:, :] = 8.0
    grid.fuel_model_id[:] = FuelModelId.GR4.value
    grid.elevation_m[:, :] = 100.0
    grid.economic_value_usd_per_m2[:, :] = 500.0
    grid.command_sector_id[: rows // 2, : cols // 2] = 1
    grid.command_sector_id[: rows // 2, cols // 2 :] = 2
    grid.command_sector_id[rows // 2 :, : cols // 2] = 3
    grid.command_sector_id[rows // 2 :, cols // 2 :] = 4
    enforce_fixed_border(grid)
    return grid


def _defensive_priority_grid() -> SimulationGrid:
    """
    Two-sector domain: fire on the border in steep sector 2, flat high-value sector 1.

    Sector 2 dozer paths fail slope constraints; MCTS should converge on defensive
    dozer deployment in sector 1.
    """
    grid = _make_sector_grid()
    rows, cols = grid.shape.rows, grid.shape.cols
    grid.command_sector_id[:, :] = 1
    grid.command_sector_id[:, cols // 2 :] = 2
    grid.economic_value_usd_per_m2[:, :] = 100.0
    grid.economic_value_usd_per_m2[grid.command_sector_id == 1] = 80_000.0
    grid.economic_value_usd_per_m2[grid.command_sector_id == 2] = 400.0
    split_col = cols // 2
    grid.elevation_m[:, :split_col] = 100.0
    grid.elevation_m[:, split_col:] = 250.0
    grid.wind_u_ms[:, :] = -4.0
    grid.wind_v_ms[:, :] = 0.0
    RothermelSolver.ignite_cell(grid, 5, split_col, 2000.0)
    RothermelSolver.ignite_cell(grid, 6, split_col, 2000.0)
    return grid


def _make_allocator(
    *,
    num_simulations: int = 120,
    horizon_steps: int = 8,
    asset_types: tuple[str, ...] | None = None,
) -> MCTSAllocator:
    solver = RothermelSolver(
        config=RothermelConfig(ignition_threshold=0.15, wind_coupling=0.05)
    )
    return MCTSAllocator(
        solver=solver,
        interventions={
            "water_drop": WaterDropIntervention(),
            "dozer": DozerIntervention(),
            "hand_crew": HandCrewIntervention(),
        },
        config=MCTSConfig(
            num_simulations=num_simulations,
            horizon_steps=horizon_steps,
            exploration_constant=1.414,
            dt_seconds=60.0,
            asset_types=asset_types or ("dozer",),
            defensive_rollout_weight=6.0,
        ),
        cell_size_m=30.0,
    )


def _make_engine_config(num_steps: int = 5):
    from datetime import datetime, timezone

    from config.engine_config import EngineConfig, GridConfig, Season, TimeConfig

    return EngineConfig(
        grid=GridConfig(
            rows=15,
            cols=15,
            cell_size_m=30.0,
            origin_lat=34.0,
            origin_lon=-118.0,
            domain_radius_m=500.0,
        ),
        time=TimeConfig(
            start_time=datetime(2020, 8, 1, 12, 0, tzinfo=timezone.utc),
            dt_seconds=60.0,
            num_steps=num_steps,
            season=Season.SUMMER,
        ),
    )


class TestRolloutReward:
    def test_evaluate_rollout_penalizes_var_and_costs(self) -> None:
        grid = _make_sector_grid()
        grid.state[5, 5] = BurnState.BURNED
        grid.economic_value_usd_per_m2[5, 5] = 10_000.0
        state = SimulationState(grid=grid)
        allocator = _make_allocator(num_simulations=4)

        tracker = MetricsTracker.from_cell_size(30.0)
        tracker.record(state)
        tracker.cumulative_asset_cost = 2_500.0

        reward = allocator.evaluate_tracker(tracker)
        assert reward == -(tracker.cumulative_var_usd + 2_500.0)
        assert reward < 0.0


class TestMCTSNodeMemory:
    def test_nodes_do_not_embed_simulation_state(self) -> None:
        from allocators.mcts_allocator import _MCTSNode

        fields = {f.name: f.type for f in dataclasses.fields(_MCTSNode)}
        assert "SimulationState" not in str(fields.values())


class TestUCTSelection:
    def test_unvisited_child_preferred(self) -> None:
        allocator = _make_allocator(num_simulations=1)
        allocator._nodes = [
            type("N", (), {
                "visits": 10,
                "children": {(1, "water_drop"): 1, (2, "dozer"): 2},
            })()
        ]
        allocator._nodes.extend([
            type("C", (), {"visits": 5, "total_reward": 10.0})(),
            type("C", (), {"visits": 0, "total_reward": 0.0})(),
        ])
        chosen = allocator._select_child_uct(0)
        assert chosen == 2


class TestDefensiveConvergence:
    def test_mcts_converges_on_defensive_priorities(self) -> None:
        np.random.seed(42)
        grid = _defensive_priority_grid()
        state = SimulationState(grid=grid, current_step=0)
        allocator = _make_allocator(num_simulations=250, horizon_steps=12)

        batch = allocator.select_actions(state, budget=500_000.0)
        visits = allocator.last_root_visit_counts

        assert visits, "MCTS should expand at least one root child"
        sector1_visits = sum(
            count for (sector, _), count in visits.items() if sector == 1
        )
        sector2_visits = sum(
            count for (sector, _), count in visits.items() if sector == 2
        )
        assert sector1_visits > sector2_visits, (
            "Search tree should allocate more visits to high-value sector 1 "
            f"({sector1_visits}) than fire sector 2 ({sector2_visits}): {visits}"
        )
        assert any(
            sector == 1 and asset != "noop" for (sector, asset) in visits
        ), "Sector 1 defensive branches should be explored"
        assert not batch.is_noop
        assert batch.actions[0].payload.sector_id == 1


class TestEngineIntegration:
    def test_engine_step_with_allocator_and_solver(self) -> None:
        np.random.seed(0)
        config = _make_engine_config(num_steps=3)
        grid = _defensive_priority_grid()
        state = SimulationState(grid=grid, current_step=0)
        solver = RothermelSolver(
            config=RothermelConfig(ignition_threshold=0.2, wind_coupling=0.03)
        )
        allocator = _make_allocator(num_simulations=30, horizon_steps=4)

        engine = WildfireEngine(
            config=config,
            state=state,
            solver=solver,
            interventions={
                "water_drop": WaterDropIntervention(),
                "dozer": DozerIntervention(),
                "hand_crew": HandCrewIntervention(),
            },
            allocator=allocator,
            budget_usd=500_000.0,
        )

        metrics_before_cost = engine.metrics.cumulative_asset_cost
        engine.step()
        assert engine.state.current_step == 1
        assert len(engine.metrics.history) == 1
        assert engine.metrics.cumulative_asset_cost >= metrics_before_cost

    def test_engine_run_completes_all_steps(self) -> None:
        config = _make_engine_config(num_steps=4)
        grid = _make_sector_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)
        state = SimulationState(grid=grid, current_step=0)
        solver = RothermelSolver()

        engine = WildfireEngine(
            config=config,
            state=state,
            solver=solver,
        )
        result = engine.run()
        assert result.current_step == 4
        assert len(engine.metrics.history) == 4

    def test_engine_applies_explicit_action_batch(self) -> None:
        from interventions.actions import WaterDropAction

        config = _make_engine_config(num_steps=2)
        grid = _make_sector_grid()
        RothermelSolver.ignite_cell(grid, 7, 7, 2000.0)
        state = SimulationState(grid=grid, current_step=0)
        solver = RothermelSolver()
        water = WaterDropIntervention()

        engine = WildfireEngine(
            config=config,
            state=state,
            solver=solver,
            interventions={"water_drop": water},
        )
        batch = ActionBatch.single(
            "water_drop",
            WaterDropAction(sector_id=4, center_row=7, center_col=7),
        )
        engine.step(actions=batch)
        assert grid.fuel_moisture_pct[7, 7] == 300.0
        assert engine.metrics.cumulative_asset_cost > 0.0
