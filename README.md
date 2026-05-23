# Wildfire Simulation Engine

Modular wildfire backtesting framework with vectorized spatial solvers, intervention assets, and Monte Carlo Tree Search (MCTS) resource allocation.

---

## Installation

From the project root (`wildfire_engine/`):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

Requirements: Python 3.11+, NumPy, Pydantic.

---

## Quick start

Run the bundled example backtest:

```bash
python main.py
```

This loads a 15×15 domain, ignites a fire, deploys a dozer firebreak at step 2, runs 20 propagation steps, and prints burn/VaR/cost metrics.

---

## Simulation call flow

Every run follows the same sequence:

```
EngineConfig  +  SimulationState  +  solver  +  (optional) interventions / allocator
        │
        ▼
   WildfireEngine(config, state, solver=..., interventions=..., ...)
        │
        ├── engine.validate_invariants()   # optional but recommended before run
        ├── engine.step()                # one timestep
        └── engine.run()                 # full backtest (config.time.num_steps)
```

Each **step** executes in this order:

1. Sync wind from `WeatherMatrix` (if attached)
2. Apply intervention(s) — explicit actions, MCTS allocator, or scheduled list
3. Advance fire physics via the solver
4. Record metrics (`MetricsTracker`)

---

## 1. Engine configuration (`EngineConfig`)

Top-level bundle validated by Pydantic. Required fields:

```python
from datetime import datetime, timezone
from config.engine_config import EngineConfig, GridConfig, Season, TimeConfig

config = EngineConfig(
    grid=GridConfig(
        rows=15,                    # grid rows (north–south)
        cols=15,                    # grid columns (east–west)
        cell_size_m=30.0,           # cell edge length in meters
        origin_lat=34.05,           # SW corner latitude (degrees)
        origin_lon=-118.25,         # SW corner longitude (degrees)
        domain_radius_m=1000.0,     # nominal domain radius (meters)
        boundary_width=1,           # static unburnable outer ring (cells)
        crs="EPSG:4326",            # optional, default WGS84
    ),
    time=TimeConfig(
        start_time=datetime(2020, 8, 15, 0, 0, tzinfo=timezone.utc),
        dt_seconds=60.0,            # seconds per simulation step
        num_steps=20,               # total steps in engine.run()
        season=Season.SUMMER,       # SPRING | SUMMER | AUTUMN | WINTER
    ),
)
```


| Field                    | Type     | Description                                       |
| ------------------------ | -------- | ------------------------------------------------- |
| `grid.rows`, `grid.cols` | `int`    | Spatial discretization; must fit `boundary_width` |
| `grid.cell_size_m`       | `float`  | Meters per cell; used for area/perimeter metrics  |
| `grid.origin_lat/lon`    | `float`  | Geographic anchor for ingestion                   |
| `grid.domain_radius_m`   | `float`  | Used by mock ingestion to build bbox              |
| `grid.boundary_width`    | `int`    | Outermost ring forced to `UNBURNABLE` (default 1) |
| `time.dt_seconds`        | `float`  | Integration timestep passed to solvers            |
| `time.num_steps`         | `int`    | Steps executed by `engine.run()`                  |
| `time.season`            | `Season` | Modulates initial fuel moisture in ingestion      |


---

## 2. Domain initialization (grid + state)

### Option A — bounding box ingestion (recommended)

```python
from config.engine_config import Season
from data.ingestion import BoundingBoxQuery, load_domain_from_bbox

query = BoundingBoxQuery(
    min_lat=34.00,
    max_lat=34.05,
    min_lon=-118.30,
    max_lon=-118.25,
    rows=15,
    cols=15,
    cell_size_m=30.0,
    season=Season.SUMMER,
    boundary_width=1,
)

ingestion = load_domain_from_bbox(query)
grid = ingestion.grid
```

Populated layers: `state`, `fuel_load_kg_per_m2`, `fuel_moisture_pct`, `elevation_m`, `fuel_model_id`, `wind_u_ms`, `wind_v_ms`, `economic_value_usd_per_m2`, `command_sector_id`, `geo`.

Seasonal moisture constants:


| Season | Default moisture (%) |
| ------ | -------------------- |
| Spring | 12                   |
| Summer | 8                    |
| Autumn | 15                   |
| Winter | 20                   |


### Option B — minimal smoke grid

```python
from data.ingestion import build_empty_ingestion_result

ingestion = build_empty_ingestion_result(
    rows=15,
    cols=15,
    origin_lat=34.05,
    origin_lon=-118.25,
    domain_radius_m=1000.0,
    season=Season.SUMMER,
)
grid = ingestion.grid
```

### Option C — config-driven mock source

```python
from data.ingestion import MockHistoricalDataSource

ingestion = MockHistoricalDataSource().load(config)
grid = ingestion.grid
```

### Build `SimulationState`

```python
from core.structures import SimulationState

state = SimulationState(
    grid=grid,
    weather=None,           # optional WeatherMatrix (see below)
    current_step=0,
)
```

### Common grid mutations before run

```python
import numpy as np
from data.fuel_models import FuelModelId
from solvers.empirical_rothermel import RothermelSolver

# Fuel (if not set by ingestion)
grid.fuel_load_kg_per_m2[:, :] = 0.62
grid.fuel_model_id[:] = FuelModelId.GR4.value

# Wind field (m/s; east = u, north = v)
grid.wind_u_ms[:, :] = -2.0
grid.wind_v_ms[:, :] = 0.0

# Economic exposure for VaR metrics (USD per m²)
grid.economic_value_usd_per_m2[:, :] = 500.0
grid.economic_value_usd_per_m2[grid.command_sector_id == 1] = 50_000.0

# Ignition (row, col indices; must be inner cells, not border)
RothermelSolver.ignite_cell(grid, row=7, col=7, intensity=1800.0)
```

**Burn state enum** (`BurnState`): `UNBURNABLE=0`, `UNBURNED=1`, `ACTIVE=2`, `BURNED=3`.

---

## 3. Optional weather time series

If provided, `engine.step()` copies `weather.wind_u[step]` and `weather.wind_v[step]` onto the grid each step.

```python
import numpy as np
from core.structures import GridShape, WeatherMatrix

num_steps = config.time.num_steps
rows, cols = grid.shape.rows, grid.shape.cols
shape = GridShape(rows=rows, cols=cols)
spatial = (num_steps, rows, cols)

weather = WeatherMatrix(
    wind_u=np.zeros(spatial, dtype=np.float64),
    wind_v=np.full(spatial, 1.5, dtype=np.float64),
    temperature_c=np.full(spatial, 32.0, dtype=np.float64),
    relative_humidity_pct=np.full(spatial, 25.0, dtype=np.float64),
    num_timesteps=num_steps,
    shape=shape,
)

state = SimulationState(grid=grid, weather=weather, current_step=0)
```

**Constraint:** `weather.num_timesteps` must equal `config.time.num_steps`.

---

## 4. Solver selection

### Rothermel cellular automata (default for examples)

```python
from solvers.empirical_rothermel import RothermelConfig, RothermelSolver

solver = RothermelSolver(
    config=RothermelConfig(
        base_spread_rate_m_per_s=0.05,
        wind_coupling=0.04,
        ignition_threshold=0.35,
        cell_size_m=30.0,
    ),
    boundary_width=1,
)
```

### Reaction–diffusion PDE

```python
from solvers.pde_reaction_diffusion import ReactionDiffusionSolver

solver = ReactionDiffusionSolver(boundary_width=1)
# Requires grid.temperature_k and grid.fuel_fraction (set by solver init paths)
```

---

## 5. Interventions

Register handlers by asset type string key:

```python
from interventions.dozers import DozerIntervention
from interventions.hand_crews import HandCrewIntervention
from interventions.water_drops import WaterDropIntervention

interventions = {
    "dozer": DozerIntervention(),
    "hand_crew": HandCrewIntervention(),
    "water_drop": WaterDropIntervention(),
}
```

### Action payloads

```python
from interventions.actions import DozerAction, HandCrewAction, WaterDropAction

DozerAction(
    sector_id=3,
    path=((7, 5), (7, 6), (7, 7)),   # (row, col) tuples
)

HandCrewAction(
    sector_id=1,
    path=((5, 5), (5, 6)),
    work_fraction=1.0,                 # 0 < fraction <= 1
)

WaterDropAction(
    sector_id=4,
    center_row=7,
    center_col=7,
    half_height=1,                     # bbox half-extent in cells
    half_width=1,
)
```

Assets route to **active fire perimeter cells in `sector_id`**, or fall back to **defensive high-value boundary** cells when no fire is present in that sector.

### Engine action wrapper (for manual / batched steps)

```python
from allocators.actions import ActionBatch, EngineAction

batch = ActionBatch.single(
    "water_drop",
    WaterDropAction(sector_id=4, center_row=7, center_col=7),
)

# Multiple assets in one step
batch = ActionBatch(actions=(
    EngineAction("dozer", DozerAction(sector_id=3, path=((7, 8), (7, 9)))),
    EngineAction("hand_crew", HandCrewAction(sector_id=3, path=((6, 8),))),
))
```

### Scheduled interventions

```python
from core.engine import ScheduledIntervention

schedule = [
    ScheduledIntervention(
        step=2,
        asset_type="dozer",
        action=DozerAction(sector_id=3, path=((7, 8), (7, 9), (7, 10))),
    ),
]
```

Applied automatically when no explicit `actions=` argument and no allocator is set.

---

## 6. MCTS allocator (optional)

```python
from allocators.mcts_allocator import MCTSAllocator, MCTSConfig

allocator = MCTSAllocator(
    solver=solver,
    interventions=interventions,
    config=MCTSConfig(
        num_simulations=64,       # tree rollouts per decision
        horizon_steps=6,          # steps simulated per rollout
        exploration_constant=1.414, # UCT C (√2)
        dt_seconds=60.0,
        asset_types=("water_drop", "dozer", "hand_crew"),
        defensive_rollout_weight=4.0,
    ),
    cell_size_m=config.grid.cell_size_m,
)
```

When an allocator is attached, each `engine.step()` calls:

```python
allocator.select_actions(state, remaining_budget_usd)
```

**Reward signal (not normalized):**

```
reward = -(cumulative_var_usd + cumulative_asset_cost)
```

---

## 7. Constructing and running the engine

### Full constructor signature

```python
from core.engine import WildfireEngine
from core.metrics import MetricsTracker

engine = WildfireEngine(
    config=config,
    state=state,
    solver=solver,                          # required for propagation
    interventions=interventions,              # dict[str, InterventionPolicy]
    intervention=None,                        # single handler alternative
    allocator=None,                           # MCTSAllocator
    metrics=MetricsTracker.from_cell_size(30.0),  # optional; auto-created if omitted
    budget_usd=500_000.0,                     # suppression budget cap
    schedule=[],                              # list[ScheduledIntervention]
)
```

### Single step

```python
from allocators.actions import ActionBatch

metrics = engine.step()                                    # auto: schedule / allocator / none
metrics = engine.step(actions=batch)                       # explicit override
metrics = engine.step(dt=30.0)                             # custom timestep (seconds)
```

Returns `StepMetrics` with burned area, perimeter, VaR delta, costs, etc.

### Full run

```python
final_state = engine.run()
```

Or per-step action override:

```python
final_state = engine.run(actions_per_step=[
    None,                    # step 0: no intervention
    batch,                   # step 1: explicit batch
    None,                    # step 2: schedule / allocator
])
```

### Reading results

```python
print(f"Steps completed: {engine.state.current_step}")
print(f"Total VaR (USD):   {engine.metrics.cumulative_var_usd:,.0f}")
print(f"Asset spend (USD): {engine.metrics.cumulative_asset_cost:,.0f}")
print(f"Burned cells:      {engine.metrics.history[-1].burned_cell_count}")

for m in engine.metrics.history:
    print(f"  step {m.step}: burned={m.burned_cell_count} "
          f"active={m.active_cell_count} ΔVaR=${m.delta_var_usd:,.0f}")
```

---

## 8. Complete minimal example (copy-paste)

```python
from datetime import datetime, timezone

from config.engine_config import EngineConfig, GridConfig, Season, TimeConfig
from core.engine import WildfireEngine
from core.structures import SimulationState
from data.ingestion import BoundingBoxQuery, load_domain_from_bbox
from solvers.empirical_rothermel import RothermelSolver

config = EngineConfig(
    grid=GridConfig(
        rows=15, cols=15, cell_size_m=30.0,
        origin_lat=34.05, origin_lon=-118.25, domain_radius_m=1000.0,
    ),
    time=TimeConfig(
        start_time=datetime(2020, 8, 15, tzinfo=timezone.utc),
        dt_seconds=60.0, num_steps=10, season=Season.SUMMER,
    ),
)

ingestion = load_domain_from_bbox(BoundingBoxQuery(
    min_lat=34.00, max_lat=34.05, min_lon=-118.30, max_lon=-118.25,
    rows=15, cols=15, season=Season.SUMMER,
))
grid = ingestion.grid
RothermelSolver.ignite_cell(grid, 7, 7, 1500.0)

state = SimulationState(grid=grid, current_step=0)
engine = WildfireEngine(config=config, state=state, solver=RothermelSolver())
engine.run()

print(f"Burned cells: {engine.metrics.history[-1].burned_cell_count}")
```

---

## 9. Running tests

```bash
pytest -v
```

---

## Project layout

```
wildfire_engine/
├── config/engine_config.py    # EngineConfig, GridConfig, TimeConfig
├── core/
│   ├── engine.py              # WildfireEngine orchestrator
│   ├── structures.py          # SimulationGrid, SimulationState
│   └── metrics.py             # MetricsTracker, VaR
├── data/ingestion.py          # BoundingBoxQuery, load_domain_from_bbox
├── solvers/                   # Rothermel CA, reaction–diffusion PDE
├── interventions/             # hand_crews, dozers, water_drops
├── allocators/                # MCTSAllocator
├── main.py                    # Runnable example backtest
└── tests/
```

See `ARCHITECTURAL_BLUEPRINT_WILDFIRE_SIM.md` for the full design specification.