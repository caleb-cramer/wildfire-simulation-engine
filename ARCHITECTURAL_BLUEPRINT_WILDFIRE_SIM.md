```markdown
# ARCHITECTURAL COMPONENT BLUEPRINT: WILDFIRE SIMULATION ENGINE & BACKTESTING FRAMEWORK

## 1. System Vision & Design Philosophy
This document serves as the ground-truth specification for initializing a high-performance, modular wildfire simulation engine. The core objective is **historical backtesting and strategic intervention optimization**. The framework must simulate real-world historical fires by mapping coordinate spaces (Latitude/Longitude), temporal factors (Season/Weather matrices), and executing dynamic physical propagation models. 

To remain highly extensible for future computational layers (such as training reinforcement learning agents, optimizing sequential resource distribution, or migrating compute loops directly to parallelized C++/MPI/OpenMP kernels), the codebase must strictly isolate **State Data**, **Environmental Data Ingestion**, **Numerical Mathematical Solvers**, and **Intervention Control Policies**.

---

## 2. Project Directory Layout
Generate the project structure exactly as specified below. Maintain strict separation of concerns:

```text
wildfire_engine/
│
├── config/
│   ├── __init__.py
│   └── engine_config.py         # Global hyperparams, grid scales, and cluster profiles
│
├── data/
│   ├── __init__.py
│   ├── ingestion.py             # Parses GeoTIFF, NetCDF4, and weather time-series
│   └── fuel_models.py           # Standard mapping definitions (e.g., Scott & Burgan 40)
│
├── core/
│   ├── __init__.py
│   ├── engine.py                # Main simulation orchestration loop and state manager
│   ├── structures.py            # Contiguous memory layout definitions & state data schemas
│   └── interfaces.py            # Abstract Base Classes for hot-swappable components
│
├── solvers/
│   ├── __init__.py
│   ├── base_solver.py           # Defines the solver interface (PDE/Cellular Automata)
│   ├── empirical_rothermel.py   # Rothermel surface fire spread implementation
│   └── pde_reaction_diffusion.py # Multi-variant PDE solver via finite differences
│
├── interventions/
│   ├── __init__.py
│   ├── base_intervention.py     # Protocol for deployment, cost calculation, and state mutation
│   ├── hand_crews.py            # Manual fireline cutting (fuel depletion, slow rate)
│   ├── dozers.py                # Heavy machinery line building (instant fuel clearing)
│   └── water_drops.py           # Aerial suppression (probabilistic extinguishing + fuel moisture spike)
│
├── tests/
│   ├── __init__.py
│   ├── test_engine.py           # Unit tests verification of simulation invariant laws
│   └── test_solvers.py          # Verifies mathematical boundary conditions & propagation vector sanity
│
└── main.py                      # Local entrypoint for executing historical backtests

```

---

## 3. Core Data Contracts & Memory Architecture

To guarantee HPC compatibility, memory layouts must avoid deeply nested structures or pointer-chasing patterns. The primary state must rely on contiguous memory layouts or highly vectorizable matrix structures (e.g., NumPy arrays or PyTorch Tensors).

### Grid State Definition (`core/structures.py`)

Define a centralized `SimulationGrid` object that encapsulates the entire environmental canvas.

* **Spatial Mapping:** A bounded bounding-box mapped from standard GIS coordinate systems to a uniform 2D discrete coordinate mesh.
* **State Layers (Contiguous Memory Channels):**
* `State Layer`: Discrete status array containing integers representing the active phase ($0 = \text{Unburnable/Fuel-depleted}$, $1 = \text{Unburned Fuel}$, $2 = \text{Active Combustion}$, $3 = \text{Burned/Ash}$).
* `Combustion Intensity Layer`: Flat floating-point array measuring active heat release rate / flame length over time (**kW/m**).
* `Fuel Load Layer`: Fuel density mass (**kg/m²**).
* `Fuel Moisture Layer`: Percentage content, modulated dynamically by season, weather arrays, and interventions.
* `Elevation/Topography Layer`: Static $z$-axis values used to calculate regional slope vectors ($\nabla z$).
* `Wind Vector Layer`: Dynamically updating 2D spatial vector fields ($\mathbf{v}_{\text{wind}}$) mapped across the grid mesh.



---

## 4. Abstract Interfaces & Hot-Swappable PDE Solvers

The core engine must treat the mathematical calculation of fire front propagation as an isolated black box. Every solver must implement the abstract interface defined in `core/interfaces.py`.

### Solver Interface Protocol

```python
from abc import ABC, abstractmethod
import numpy as np

class BaseWildfireSolver(ABC):
    @abstractmethod
    def step(self, grid_state: "SimulationGrid", dt: float) -> "SimulationGrid":
        """
        Accepts the current simulation grid, applies spatial derivation loops or 
        cellular automata state transition functions over delta time (dt), 
        and returns the newly mutated grid state.
        """
        pass

```

### Required Initial Solver Implementations:

1. **Empirical Cellular Automata Solver (`solvers/empirical_rothermel.py`):** Calculates fire spread vector rates using the Rothermel equation based on localized slope, wind speed alignment, and discrete fuel models. Uses neighborhood transition probabilities to update cell ignition.
2. **Reaction-Diffusion PDE Solver (`solvers/pde_reaction_diffusion.py`):** Computes continuous fire spread using coupled partial differential equations across temperature ($T$) and fuel mass fractions ($Y$):

$$\frac{\partial T}{\partial t} = K \nabla^2 T + R(T, Y) - h(T - T_0) + \mathbf{v}_{\text{wind}} \cdot \nabla T$$


$$\frac{\partial Y}{\partial t} = -R(T, Y)$$



Where $R(T, Y)$ is an Arrhenius reaction term. Implement this using finite difference schemes optimized for fast spatial vectorized operations.

---

## 5. Intervention Strategy Engine & Decision Modeling

Interventions operate as spatial-temporal operators that mutate the `SimulationGrid` state layers during execution. Each asset category must compute its direct deployment costs, operation limits, and state impacts. Interventions must be structured linearly to support horizon-dependent evaluation.

### Asset Types to Construct:

1. **Hand Crews (`interventions/hand_crews.py`):**
* *Behavior:* Deploys as a sequence of path coordinates over time.
* *Impact:* Gradually updates the targeted cell's fuel load layer towards zero along a narrow path width. High flexibility, slow execution speed.


2. **Dozers (`interventions/dozers.py`):**
* *Behavior:* Moves rapidly along wide linear paths.
* *Impact:* Instantly sets the selected grid cell's fuel load to exactly zero, creating an immediate firebreak barrier. Restricted by slope constraints; cannot enter grids where $\nabla z > \text{threshold}$.


3. **Water Drops (`interventions/water_drops.py`):**
* *Behavior:* Spatially bounded multi-cell bounding box impact (instant instantaneous event).
* *Impact:* Instantly spikes the local fuel moisture layer to maximum capacity and scales the current combustion intensity parameter down by a fixed percentage factor.



---

## 6. Data Ingestion & Historic Realism

The ingestion layer must translate localized historical backtesting parameters into the standardized structural layers specified in section 3.

* **Geographic Resolution:** Given a specific coordinate midpoint (Latitude/Longitude) and a target domain radius, query and load underlying fuel composition models.
* **Seasonal Adjustment Factor:** Accepts seasonal timestamps (e.g., Summer vs. Autumn) to modulate standard Live Fuel Moisture (LFM) and Dead Fuel Moisture (DFM) indexes dynamically before initializing the grid state.

---

## 7. Cursor Plan Mode Implementation Instructions

Execute the implementation using Cursor's **Plan Mode** according to the following phased sequence:

* **Phase A: Architecture Mapping & Invariant Schemas**
* First, parse this document completely and establish the data schemas inside `core/structures.py`. Ensure that all variables use type hinting and have descriptive docstrings detailing spatial and mathematical units.
* Implement the explicit data interfaces inside `core/interfaces.py`.


* **Phase B: Spatial Solvers and Vectorized Math Blocks**
* Build the continuous finite-difference reaction-diffusion solver and the cellular automata model inside the `solvers/` subdirectory.
* Ensure all inner computation loops utilize highly optimized array math operations (e.g., sliding window vectorization or contiguous index flattening) to minimize CPU cycle overhead and set up future scaling to GPU/MPI clusters.


* **Phase C: Interventions and Historical Ingestion Hooks**
* Construct the unified intervention system. Ensure that every deployment strategy implements boundary checks (e.g., ensuring water drops don't execute outside grid margins, dozers respect slope thresholds).
* Build mock loading loops inside `data/ingestion.py` that map simple coordinate-bounded queries into fully initialized simulation grid matrices.


* **Phase D: Backtesting Engine Core & Verification Test Harness**
* Write the comprehensive state machine runner inside `core/engine.py` that advances the grid step-by-step, applies active interventions sequentially according to their designated timestamps, and tracks cumulative burn metrics.
* Create standard tests inside the `tests/` directory verifying that fire cannot jump a wide, perfectly clear dozer line under zero-wind settings (verifying state invariant behavior).



```

```