"""Local entrypoint for executing historical backtests."""

from __future__ import annotations

from datetime import datetime, timezone

from allocators.actions import ActionBatch
from config.engine_config import EngineConfig, GridConfig, Season, TimeConfig
from core.engine import ScheduledIntervention, WildfireEngine
from core.structures import BurnState, SimulationState
from data.ingestion import BoundingBoxQuery, load_domain_from_bbox
from interventions.actions import DozerAction
from interventions.dozers import DozerIntervention
from interventions.hand_crews import HandCrewIntervention
from interventions.water_drops import WaterDropIntervention
from solvers.empirical_rothermel import RothermelConfig, RothermelSolver


def build_example_config() -> EngineConfig:
    """15×15 domain, 20 one-minute steps (~20 minutes simulated time)."""
    return EngineConfig(
        grid=GridConfig(
            rows=15,
            cols=15,
            cell_size_m=30.0,
            origin_lat=34.05,
            origin_lon=-118.25,
            domain_radius_m=1000.0,
            boundary_width=1,
        ),
        time=TimeConfig(
            start_time=datetime(2020, 8, 15, 12, 0, tzinfo=timezone.utc),
            dt_seconds=60.0,
            num_steps=20,
            season=Season.SUMMER,
        ),
    )


def build_example_state(config: EngineConfig) -> SimulationState:
    """
    Load a bbox domain, ignite a fire in sector 4, set wind and economic layers.
    """
    query = BoundingBoxQuery(
        min_lat=34.00,
        max_lat=34.05,
        min_lon=-118.30,
        max_lon=-118.25,
        rows=config.grid.rows,
        cols=config.grid.cols,
        cell_size_m=config.grid.cell_size_m,
        season=config.time.season,
        boundary_width=config.grid.boundary_width,
    )
    grid = load_domain_from_bbox(query).grid

    # High-value sector 1 (top-left), lower value elsewhere
    grid.economic_value_usd_per_m2[grid.command_sector_id == 1] = 40_000.0
    grid.economic_value_usd_per_m2[grid.command_sector_id == 4] = 800.0

    # Westerly wind (m/s) pushes fire toward sector 1
    grid.wind_u_ms[:, :] = -2.5
    grid.wind_v_ms[:, :] = 0.0

    # Ignite fire in sector 4 (bottom-right quadrant)
    RothermelSolver.ignite_cell(grid, row=10, col=11, intensity=1800.0)
    RothermelSolver.ignite_cell(grid, row=10, col=12, intensity=1800.0)

    return SimulationState(grid=grid, current_step=0)


def print_summary(engine: WildfireEngine) -> None:
    """Print a concise end-of-run metrics report."""
    m = engine.metrics
    last = m.history[-1] if m.history else None
    active = int((engine.state.grid.state == BurnState.ACTIVE).sum())
    burned = int((engine.state.grid.state == BurnState.BURNED).sum())

    print("\n" + "=" * 60)
    print("SIMULATION COMPLETE")
    print("=" * 60)
    print(f"  Steps executed:     {engine.state.current_step}")
    print(f"  Simulated duration: {engine.state.current_step * engine.config.time.dt_seconds / 60:.1f} min")
    print(f"  Active cells:       {active}")
    print(f"  Burned cells:       {burned}")
    print(f"  Cumulative VaR:     ${m.cumulative_var_usd:,.0f}")
    print(f"  Suppression spend:  ${m.cumulative_asset_cost:,.0f}")
    if last is not None:
        print(f"  Perimeter (last step): {last.active_perimeter_m:.0f} m")
    print("=" * 60)

    print("\nPer-step log:")
    print(f"  {'step':>4}  {'active':>6}  {'burned':>6}  {'ΔVaR ($)':>12}  {'cost ($)':>10}")
    for step_metrics in m.history:
        print(
            f"  {step_metrics.step:4d}  "
            f"{step_metrics.active_cell_count:6d}  "
            f"{step_metrics.burned_cell_count:6d}  "
            f"{step_metrics.delta_var_usd:12,.0f}  "
            f"{step_metrics.cumulative_asset_cost:10,.0f}"
        )


def run_example_backtest() -> None:
    """
    Example backtest you can run locally:

        python main.py

    Scenario:
      - 15×15 grid loaded from a lat/lon bounding box (Summer moisture)
      - Fire ignited in sector 4 with westward wind
      - Dozer firebreak deployed at step 2 (vertical line blocking spread)
      - Rothermel CA solver propagates fire for 20 steps
    """
    config = build_example_config()
    state = build_example_state(config)

    rows = config.grid.rows
    break_col = 9
    dozer_path = tuple((r, break_col) for r in range(1, rows - 1))

    solver = RothermelSolver(
        config=RothermelConfig(
            ignition_threshold=0.25,
            wind_coupling=0.04,
            cell_size_m=config.grid.cell_size_m,
        )
    )
    interventions = {
        "dozer": DozerIntervention(),
        "hand_crew": HandCrewIntervention(),
        "water_drop": WaterDropIntervention(),
    }
    schedule = [
        ScheduledIntervention(
            step=2,
            asset_type="dozer",
            action=DozerAction(sector_id=3, path=dozer_path),
        ),
    ]

    engine = WildfireEngine(
        config=config,
        state=state,
        solver=solver,
        interventions=interventions,
        schedule=schedule,
        budget_usd=1_000_000.0,
    )

    print("Wildfire Engine — example backtest")
    print(f"  Grid: {config.grid.rows}×{config.grid.cols} @ {config.grid.cell_size_m} m/cell")
    print(f"  Season: {config.time.season.value}  |  Steps: {config.time.num_steps}")
    print(f"  Ignition: sector 4  |  Dozer firebreak at step 2 (col {break_col})")

    engine.validate_invariants()
    engine.run()
    print_summary(engine)


def run_example_single_step() -> None:
    """
    Minimal one-step call pattern (also reachable for experimentation).

    Uncomment in main() to try an explicit water drop instead of the schedule.
    """
    config = build_example_config()
    config.time.num_steps = 1
    state = build_example_state(config)
    from interventions.actions import WaterDropAction

    engine = WildfireEngine(
        config=config,
        state=state,
        solver=RothermelSolver(),
        interventions={"water_drop": WaterDropIntervention()},
    )
    batch = ActionBatch.single(
        "water_drop",
        WaterDropAction(sector_id=4, center_row=10, center_col=11, half_height=1, half_width=1),
    )
    engine.step(actions=batch)
    print(f"Moisture at drop cell: {state.grid.fuel_moisture_pct[10, 11]:.0f}%")


def main() -> None:
    run_example_backtest()
    # run_example_single_step()  # optional: explicit single-step water drop


if __name__ == "__main__":
    main()
