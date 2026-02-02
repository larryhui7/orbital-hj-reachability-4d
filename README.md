# Orbital HJ Reachability (4D)

Hamilton-Jacobi reachability analysis for 4D planar orbital-relative dynamics using the Clohessy-Wiltshire-Hill (CWH) equations.

## Overview

This package computes **Backward Reachable Tubes (BRTs)** for spacecraft proximity operations. Given a keep-out zone around a target spacecraft, the BRT identifies all initial states from which a deputy spacecraft *cannot avoid* entering the keep-out zone within a specified time horizon, despite best-effort control, when facing worst-case disturbances.

### What is Hamilton-Jacobi Reachability?

Hamilton-Jacobi (HJ) reachability is a formal verification method that computes the set of states from which a dynamical system can reach (or avoid) a target set. It solves a partial differential equation (the Hamilton-Jacobi-Isaacs PDE) backward in time to propagate the target set under optimal control and worst-case disturbance.

**Key properties:**
- Provides **safety guarantees** (not just probabilistic bounds)
- Handles **adversarial disturbances** (worst-case analysis)
- Works for **nonlinear dynamics** (though we use linearized CWH here)
- Produces a **value function** whose zero level set is the BRT boundary

## Dynamics: Clohessy-Wiltshire-Hill (CWH) Equations

The CWH equations describe the linearized relative motion of a deputy spacecraft with respect to a chief spacecraft in a circular orbit. This package uses the **4D planar (in-plane)** formulation.

### State Space

```
State: [x, y, vx, vy]
  x  : Radial position (m) - positive outward from Earth
  y  : Along-track position (m) - positive in velocity direction  
  vx : Radial velocity (m/s)
  vy : Along-track velocity (m/s)
```

### Equations of Motion

```
dx/dt  = vx
dy/dt  = vy
dvx/dt = 3n²x + 2n·vy + ux + dx
dvy/dt = -2n·vx + uy + dy
```

Where:
- `n` = mean motion of the chief orbit (rad/s)
- `u = [ux, uy]` = control acceleration (bounded by `u_max`)
- `d = [dx, dy]` = disturbance acceleration (bounded by `d_max`)

## Pipeline

The analysis pipeline consists of two main stages:

### Stage 1: BRT Computation (`run_brt`)

1. **Load Configuration**: Read grid bounds, dynamics parameters, and solver settings from YAML
2. **Create Grid**: Discretize the 4D state space
3. **Define Target Set**: Specify the keep-out zone as a signed distance function
4. **Solve HJI PDE**: Integrate backward in time using level set methods
5. **Save Results**: Store value function snapshots to disk

### Stage 2: Visualization (`make_plots`)

1. **Load Value Function**: Read saved `.npy` files
2. **Generate Contour Plots**: 2D slices of the 4D value function
3. **Plot BRT Boundary**: Zero level set visualization
4. **Time Evolution**: Show how the BRT grows backward in time

## Installation

### Prerequisites

- Python 3.10+
- JAX (CPU or GPU)
- Stanford ASL hj_reachability library

### Dependencies

This package uses the **Stanford ASL hj_reachability** library as the HJ solver backend:

| Package | Purpose | Install |
|---------|---------|---------|
| `numpy` | Array operations | `pip install numpy` |
| `scipy` | Interpolation, optimization | `pip install scipy` |
| `matplotlib` | Visualization | `pip install matplotlib` |
| `pyyaml` | Configuration files | `pip install pyyaml` |
| `jax` / `jaxlib` | Automatic differentiation, GPU | See below |
| `hj_reachability` | HJ PDE solver | `pip install hj_reachability` |

### Installing JAX

JAX installation depends on your hardware:

```bash
# CPU only (all platforms)
pip install jax jaxlib

# GPU with CUDA 12 (Linux)
pip install "jax[cuda12]"

# GPU with CUDA 11 (Linux)
pip install "jax[cuda11_local]"

# Apple Silicon (M1/M2/M3)
pip install jax-metal  # Optional GPU acceleration
```

See the [JAX installation guide](https://github.com/google/jax#installation) for detailed instructions.

### Installing hj_reachability

The Stanford ASL hj_reachability library provides the HJ PDE solver:

```bash
pip install hj_reachability
```

Or install from source for the latest version:

```bash
pip install git+https://github.com/StanfordASL/hj_reachability.git
```

GitHub: https://github.com/StanfordASL/hj_reachability

### Install This Package

```bash
# Clone the repository
git clone <repository-url>
cd orbital-hj-reachability-4d

# Install the package (includes all dependencies)
make install

# Or with development dependencies (pytest, ruff, black, mypy)
make install-dev
```

### Manual Installation

```bash
# Install dependencies first
pip install numpy scipy matplotlib pyyaml jax jaxlib hj_reachability

# Install this package in editable mode
pip install -e .

# Or for development
pip install -e ".[dev]"
```

### Verify Installation

```bash
# Check that the backend is available
python -c "from orbital_hj.backend import check_backend_available; print(check_backend_available())"

# Run smoke tests
pytest tests/test_backend_import.py -v
```

## Usage

### Quick Start

```bash
# Compute the BRT with default settings
make run_brt

# Generate visualization plots
make make_plots

# Or run both
make run_all
```

### Using Scripts Directly

```bash
# Run BRT computation
python scripts/run_brt.py

# With custom config
python scripts/run_brt.py --config configs/custom.yaml

# Verbose output
python scripts/run_brt.py --verbose

# Dry run (validate config without computing)
python scripts/run_brt.py --dry-run

# Generate plots
python scripts/make_plots.py

# Show plots interactively
python scripts/make_plots.py --show
```

### Python API

```python
from orbital_hj import (
    load_config,
    CWHDynamics,
    create_grid,
    KeepOutTarget,
    solve_brt,
    plot_brt_slice,
)

# Load configuration
config = load_config("configs/default.yaml")

# Create grid and dynamics
grid = create_grid(config)
dynamics = CWHDynamics(
    n=config.dynamics.n,
    u_max=config.dynamics.u_max,
    d_max=config.dynamics.d_max,
)

# Define target (keep-out zone)
target = KeepOutTarget(R_KO=50.0)

# Compute BRT
values, snapshots = solve_brt(
    grid=grid,
    dynamics=dynamics,
    target_fn=target,
    T=3600.0,
    dt=5.0,
)

# Visualize
import numpy as np
axes = [np.linspace(b[0], b[1], n) for b, n in zip(config.grid.state_bounds, config.grid.N)]
plot_brt_slice(values, axes[0], axes[1], R_KO=50.0)
```

### Backend API (Advanced)

For direct access to the HJ solver backend with full control over configuration:

```python
from orbital_hj.backend import (
    BRTConfig,
    BRTSolution,
    GridConfig,
    DynamicsConfig,
    SolverConfig,
    compute_brt_value_function,
)
from orbital_hj.dynamics_hj import CWHDynamics
from orbital_hj.target import KeepOutTarget

# Configure the computation
grid_config = GridConfig(
    bounds=[(-500, 500), (-500, 500), (-2, 2), (-2, 2)],
    shape=(45, 45, 25, 25),
)

dynamics_config = DynamicsConfig(
    dynamics_class=CWHDynamics,
    params={"n": 0.00113, "u_max": 0.01, "d_max": 0.001},
    control_mode="min",
    disturbance_mode="max",
)

solver_config = SolverConfig(
    time_horizon=3600.0,
    time_step=5.0,
    accuracy="medium",
    save_times=[0, 600, 1200, 1800, 2400, 3000, 3600],
    seed=42,
)

# Define target function
target = KeepOutTarget(R_KO=50.0)

config = BRTConfig(
    grid=grid_config,
    dynamics=dynamics_config,
    solver=solver_config,
    target_function=target,
    problem_name="orbital_brt",
)

# Compute BRT
solution = compute_brt_value_function(config)

# Access results
print(f"Final value shape: {solution.final_values.shape}")
print(f"Computation time: {solution.metadata['computation_time_seconds']:.2f}s")

# Interpolate at arbitrary points
import numpy as np
query_states = np.array([[100, 200, 0.1, 0.1], [0, 0, 0, 0]])
values = solution.interpolate(query_states)
in_brt = solution.is_in_brt(query_states)

# Get 2D slice for plotting
x_axis, y_axis, slice_2d = solution.slice_2d(dim1=0, dim2=1)

# Save/load results
solution.save("results/value", prefix="brt")
loaded = BRTSolution.load("results/value", prefix="brt")
```

## Configuration

Configuration is specified in YAML files. See `configs/default.yaml` for the full template.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `seed` | Random seed for reproducibility | 42 |
| `grid.N` | Grid points per dimension [x, y, vx, vy] | [45, 45, 25, 25] |
| `grid.bounds` | State space bounds | ±500m, ±2m/s |
| `dynamics.n` | Mean motion (rad/s) | 0.00113 (ISS-like) |
| `dynamics.u_max` | Max control acceleration (m/s²) | 0.01 |
| `dynamics.d_max` | Max disturbance acceleration (m/s²) | 0.001 |
| `target.R_KO` | Keep-out radius (m) | 50 |
| `time.T` | Time horizon (s) | 3600 |
| `time.dt` | Time step (s) | 5 |
| `solver.accuracy` | Solver accuracy level | medium |

### Example Custom Config

```yaml
# configs/high_resolution.yaml
seed: 42

grid:
  bounds:
    x: [-1000.0, 1000.0]
    y: [-1000.0, 1000.0]
    vx: [-5.0, 5.0]
    vy: [-5.0, 5.0]
  N: [81, 81, 41, 41]

dynamics:
  n: 0.00113
  u_max: 0.02
  d_max: 0.002

target:
  R_KO: 100.0
  type: keep_out

time:
  T: 7200.0
  dt: 10.0
  save_times: [0, 1800, 3600, 5400, 7200]

solver:
  accuracy: high
  use_gpu: false
```

## Project Structure

```
orbital-hj-reachability-4d/
├── src/
│   └── orbital_hj/              # Main package
│       ├── __init__.py          # Package exports
│       ├── config.py            # Configuration loading
│       ├── dynamics_hj.py       # CWH dynamics (JAX/hj_reachability)
│       ├── dynamics/            # Standalone dynamics module
│       │   ├── __init__.py
│       │   ├── hcw_planar_4d.py # Control-affine HCW dynamics
│       │   └── bounds.py        # Control/disturbance bounds
│       ├── backend/             # HJ solver backend adapters
│       │   ├── __init__.py
│       │   └── hj_jax.py        # Stanford ASL adapter
│       ├── grid.py              # Grid creation utilities
│       ├── target.py            # Target set definitions
│       ├── solver.py            # BRT solver wrapper
│       ├── plotting.py          # Visualization functions
│       ├── utils.py             # Utility functions
│       └── cli.py               # Command-line interface
├── configs/
│   └── default.yaml             # Default configuration
├── scripts/
│   ├── run_brt.py               # BRT computation script
│   └── make_plots.py            # Plot generation script
├── notebooks/                   # Jupyter notebooks (optional)
├── results/
│   ├── value/                   # Saved value functions
│   ├── figures/                 # Generated plots
│   └── logs/                    # Computation logs
├── tests/                       # pytest test suite
│   ├── test_hcw_dynamics.py     # HCW dynamics tests
│   ├── test_backend_import.py   # Backend smoke tests
│   └── ...
├── pyproject.toml               # Package configuration
├── requirements.txt             # Dependencies
├── Makefile                     # Build automation
└── README.md                    # This file
```

## Development

### Available Make Commands

```bash
make help          # Show all commands
make install-dev   # Install with dev dependencies
make lint          # Run ruff and mypy
make format        # Format code with black
make test          # Run test suite
make test-cov      # Run tests with coverage
make clean         # Remove caches
```

### Running Tests

```bash
# All tests
make test

# With coverage
make test-cov

# Quick (stop on first failure)
make test-quick
```

### Code Quality

```bash
# Lint
make lint

# Format
make format

# Both
make check
```

## Interpreting Results

### Value Function

The value function `V(x)` represents the "signed distance" to the target set under optimal play:

- **V(x) < 0**: State is inside the BRT → collision unavoidable
- **V(x) = 0**: State is on the BRT boundary
- **V(x) > 0**: State is outside the BRT → safe with proper control

### Plots

1. **Value Contours** (`value_contours.png`): Full value function with color gradient
2. **BRT Slice** (`brt_slice.png`): Binary safe/unsafe regions
3. **Time Evolution** (`time_evolution.png`): How the BRT expands backward in time

## How to Reproduce Figures

This section describes how to generate the figures used in publications and reports.

### Prerequisites

1. Run a BRT computation (or use existing results):
   ```bash
   make run_brt_4d        # Full computation (~10-30 min)
   make run_brt_4d_dry    # Quick test (~1 min)
   ```

2. Locate the output folder:
   ```
   results/value/brt_orbital_4d_YYYYMMDD_HHMMSS/
   ```

### Figure A: BRT x-y Slices at Zero Velocity

Shows the backward reachable tube in the position plane at `vx=0, vy=0`.

```python
import numpy as np
from pathlib import Path
from orbital_hj.plotting import (
    slice_value_function,
    plot_brt_slice,
    save_figure,
    setup_publication_style,
)

# Setup publication style
setup_publication_style()

# Load results
output_dir = Path("results/value/brt_orbital_4d_YYYYMMDD_HHMMSS")
data = np.load(output_dir / "checkpoints/V_t3600.npz")
V = data["values"]

# Load grid axes from config or reconstruct
import yaml
with open(output_dir / "config.yaml") as f:
    config = yaml.safe_load(f)

grid = config["grid"]
x_axis = np.linspace(*grid["x_bounds"], grid["N"][0])
y_axis = np.linspace(*grid["y_bounds"], grid["N"][1])
vx_axis = np.linspace(*grid["vx_bounds"], grid["N"][2])
vy_axis = np.linspace(*grid["vy_bounds"], grid["N"][3])
grid_axes = (x_axis, y_axis, vx_axis, vy_axis)

# Slice at vx=0, vy=0
X, Y, V2d = slice_value_function(V, grid_axes, fixed_dims={2: 0.0, 3: 0.0})

# Create figure
fig, ax = plot_brt_slice(
    X, Y, V2d,
    xlabel="$x$ (m)",
    ylabel="$y$ (m)",
    title="BRT at $v_x=0$, $v_y=0$ (t=-3600s)",
    R_KO=config["keepout"]["radius"],
)

# Save in multiple formats
save_figure(fig, "results/figures/fig_A_brt_xy_slice", formats=["png", "pdf"])
```

### Figure B: BRT Time Evolution

Shows how the BRT grows backward in time.

```python
from orbital_hj.plotting import plot_brt_time_evolution

# Load snapshots at different times
times = [0, 600, 1200, 1800, 2400, 3000, 3600]
slices = []

for t in times:
    data = np.load(output_dir / f"checkpoints/V_t{t:04d}.npz")
    V = data["values"]
    X, Y, V2d = slice_value_function(V, grid_axes, {2: 0.0, 3: 0.0})
    slices.append((X, Y, V2d))

# Plot evolution
fig, ax = plot_brt_time_evolution(
    slices,
    [-t for t in times],  # Negative for backward time
    title="BRT Evolution (vx=0, vy=0)",
    R_KO=50.0,
    time_unit="s",
)

save_figure(fig, "results/figures/fig_B_brt_evolution", formats=["png", "pdf"])
```

### Figure C: Velocity Slices Panel

Shows BRT at different velocity combinations.

```python
from orbital_hj.plotting.contours import plot_velocity_panel

# Load final time value function
data = np.load(output_dir / "checkpoints/V_t3600.npz")
V = data["values"]

# Create panel
fig, axes = plot_velocity_panel(
    V,
    grid_axes,
    vx_values=[-0.5, 0.0, 0.5],  # m/s
    vy_values=[-0.5, 0.0, 0.5],  # m/s
    R_KO=50.0,
    suptitle="BRT Slices at Different Velocities (t=-3600s)",
)

save_figure(fig, "results/figures/fig_C_velocity_panel", formats=["png", "pdf"])
```

### Figure D: Value Function Contours

Shows filled contours of the value function.

```python
from orbital_hj.plotting import (
    slice_value_function,
    plot_filled_contours,
    plot_zero_levelset_contour,
    create_figure,
    save_figure,
)

# Create figure
fig, ax = create_figure(figsize=(8, 7))

# Slice and plot
X, Y, V2d = slice_value_function(V, grid_axes, {2: 0.0, 3: 0.0})

plot_filled_contours(ax, X, Y, V2d, cmap="RdBu", colorbar_label="V(x)")
plot_zero_levelset_contour(ax, X, Y, V2d, label="BRT boundary", color="black")

ax.set_xlabel("$x$ (m)")
ax.set_ylabel("$y$ (m)")
ax.set_title("Value Function (t=-3600s)")
ax.set_aspect("equal")
ax.legend()

save_figure(fig, "results/figures/fig_D_value_contours", formats=["png", "pdf"])
```

### Batch Figure Generation

Use the plotting script for automated figure generation:

```bash
python scripts/make_plots.py --input results/value/brt_orbital_4d_YYYYMMDD_HHMMSS
```

Or create all figures at once:

```python
# scripts/generate_paper_figures.py
from orbital_hj.plotting import setup_publication_style
setup_publication_style()

# ... generate all figures as above ...
```

### Output Formats

- **PNG** (300 DPI): For presentations and quick viewing
- **PDF**: For LaTeX documents (vector graphics, smaller file size)
- **SVG**: For web and editing (optional, add to `formats` list)

## Technical Notes

### Computational Considerations

- **Memory**: Grid size scales as O(N⁴). Default 45×45×25×25 ≈ 1.3M points
- **Time**: Computation time depends on grid size and time horizon
- **GPU**: JAX can use GPU acceleration if available

### Numerical Methods

- Level set method with ENO/WENO spatial discretization
- TVD Runge-Kutta time integration
- Lax-Friedrichs numerical Hamiltonian

### Assumptions

1. **Circular chief orbit**: CWH equations assume circular orbit
2. **Linearized dynamics**: Valid for small relative distances (~km scale)
3. **Planar motion**: Only in-plane (x-y) dynamics; out-of-plane decoupled
4. **Bounded control/disturbance**: Box constraints on acceleration

## Future Work

- [ ] 6D formulation (add out-of-plane dynamics)
- [ ] Nonlinear dynamics (numerical orbit propagation)
- [ ] Reach-avoid specifications
- [ ] Online safety filter implementation

## References

1. Mitchell, I. M., Bayen, A. M., & Tomlin, C. J. (2005). A time-dependent Hamilton-Jacobi formulation of reachable sets for continuous dynamic games. *IEEE Transactions on Automatic Control*.

2. Clohessy, W. H., & Wiltshire, R. S. (1960). Terminal guidance system for satellite rendezvous. *Journal of the Aerospace Sciences*.

3. Bansal, S., Chen, M., Herbert, S., & Tomlin, C. J. (2017). Hamilton-Jacobi reachability: A brief overview and recent advances. *IEEE Conference on Decision and Control*.

## License

MIT License - see LICENSE file for details.
