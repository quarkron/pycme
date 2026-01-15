# pycme - Design Document

## Overview

**pycme** is a lightweight, portable Python package for stochastic simulation of chemical reaction networks using the Chemical Master Equation (CME). It provides a functional API with optional GPU acceleration via CuPy.

This project is extracted and simplified from [Lattice Microbes](https://github.com/Luthey-Schulten-Lab/Lattice_Microbes), focusing solely on CME (non-spatial) simulations.

## Design Decisions

### 1. Architecture: Hybrid Python with Optional GPU

- **Core implementation**: Pure Python with NumPy (works everywhere)
- **GPU acceleration**: Optional CuPy backend (NVIDIA GPUs)
- **No C++ required**: Sacrifices ~20-30% peak performance for portability and ease of maintenance

**Rationale**: For small systems (tens of species/reactions), NumPy is fast enough. GPU acceleration is available for users who need it without being a hard requirement.

### 2. API Style: Functional

```python
from pycme import Reaction, simulate

reactions = [
    Reaction(['A', 'B'], ['C'], k=1e-4),      # A + B -> C
    Reaction(['C'], ['A', 'B'], k=1e-2),      # C -> A + B
]

initial_counts = {'A': 100, 'B': 100, 'C': 0}

result = simulate(
    reactions=reactions,
    initial_counts=initial_counts,
    t_max=10.0,
    n_replicates=100,
    backend='auto'  # 'auto' | 'cpu' | 'gpu'
)
```

**Rationale**: Functional style is more Pythonic, easier to use in notebooks, and doesn't require managing simulation object state.

### 3. Output Formats: Multiple

Results are stored internally and can be exported to:
- **NumPy arrays**: `result.to_numpy()` → `(times, counts)` tuple
- **Pandas DataFrame**: `result.to_dataframe()` → tidy format for plotting
- **xarray Dataset**: `result.to_xarray()` → labeled dimensions (species, time, replicate)

**Rationale**: Different use cases need different formats. xarray is best for multi-replicate analysis, pandas for quick plotting, numpy for custom processing.

### 4. Algorithms Implemented

**Phase 1 (MVP):**
- Gillespie Direct Method (exact SSA)

**Phase 2 (Future):**
- Gibson-Bruck Next Reaction Method (more efficient for large networks)
- Tau-leaping (approximate, faster for large molecule counts)

### 5. Dependencies

**Required (CPU-only):**
```
numpy>=1.20
pandas>=1.3
xarray>=0.19
```

**Optional (GPU acceleration):**
```
cupy-cuda11x  # or cupy-cuda12x
```

**Development:**
```
pytest
jupyter
matplotlib
```

### 6. No Complex Serialization

- **No HDF5** (heavy dependency)
- **No Protocol Buffers** (overkill for small systems)
- **Use JSON** for model save/load (human-readable, debuggable)
- **Use pickle** for result caching (fast, Python-native)

## Project Structure

```
pycme/
├── pycme/
│   ├── __init__.py           # Public API exports
│   ├── model.py              # Reaction, Species classes
│   ├── simulate.py           # Main simulate() function
│   ├── result.py             # SimulationResult class with export methods
│   ├── backends.py           # NumPy/CuPy backend selection
│   ├── solvers/
│   │   ├── __init__.py
│   │   ├── base.py           # Abstract Solver interface
│   │   └── gillespie.py      # Gillespie Direct Method
│   ├── io.py                 # JSON save/load for models
│   └── utils.py              # Helper functions
├── examples/
│   ├── simple_binding.ipynb  # A + B <-> C example
│   └── gene_expression.ipynb # Simple gene expression
├── tests/
│   ├── test_model.py
│   ├── test_gillespie.py
│   └── test_result.py
├── pyproject.toml            # Modern Python packaging
├── README.md                 # User documentation
├── DESIGN.md                 # This file
└── CLAUDE.md                 # Claude Code instructions
```

## Algorithm Details

### Gillespie Direct Method

The core algorithm (from Gillespie 1977):

```
1. Initialize: t = 0, X = initial_counts
2. Calculate propensities a_j for all reactions j
3. Calculate total propensity a_0 = sum(a_j)
4. If a_0 == 0: stop (no reactions possible)
5. Generate tau = -ln(U1) / a_0  (time to next reaction)
6. Generate j such that sum(a_1..a_j) > U2 * a_0  (which reaction)
7. Update: t = t + tau, X = X + stoichiometry[j]
8. Record state if needed
9. If t < t_max: goto step 2
```

### Propensity Functions

| Reaction Type | Propensity Formula |
|---------------|-------------------|
| ∅ → A (zeroth order) | `a = k` |
| A → ... (first order) | `a = k * [A]` |
| A + B → ... (second order) | `a = k * [A] * [B]` |
| A + A → ... (second order, same species) | `a = k * [A] * ([A] - 1) / 2` |

### Volume Scaling

For second-order reactions, the user provides deterministic rate constants (units: 1/(M·s) or L/(mol·s)). These are converted to stochastic rate constants:

```
k_stochastic = k_deterministic / (N_A * V)
```

Where:
- N_A = 6.022e23 (Avogadro's number)
- V = volume in liters

**API decision**: User can optionally specify volume. If not specified, rates are assumed to already be in stochastic units (1/s for first order, 1/(molecule·s) for second order).

## Backend Architecture

### Backend Selection

```python
# pycme/backends.py

import numpy as np

try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False

def get_array_module(backend='auto'):
    """
    Returns numpy or cupy module based on backend selection.

    Args:
        backend: 'auto' | 'cpu' | 'gpu'

    Returns:
        Module (numpy or cupy)
    """
    if backend == 'auto':
        return cp if GPU_AVAILABLE else np
    elif backend == 'gpu':
        if not GPU_AVAILABLE:
            raise RuntimeError(
                "GPU backend requested but CuPy is not installed. "
                "Install with: pip install cupy-cuda11x (or cupy-cuda12x)"
            )
        return cp
    else:  # 'cpu'
        return np
```

### Solver Implementation Pattern

Solvers use the array module abstraction so the same code works for CPU and GPU:

```python
def gillespie_direct(xp, reactions, initial_counts, t_max, rng):
    """
    xp: array module (numpy or cupy)
    """
    counts = xp.array(initial_counts)
    propensities = xp.zeros(n_reactions)

    # Same code works for both backends
    while t < t_max:
        # Calculate propensities
        for i, rxn in enumerate(reactions):
            propensities[i] = rxn.propensity(counts)

        a0 = xp.sum(propensities)
        if a0 == 0:
            break

        # ... rest of algorithm
```

## Data Flow

```
User Code                      pycme Internals
──────────                     ───────────────

Reaction('A + B -> C', k=1e-4)
           │
           ▼
    ┌─────────────┐
    │  model.py   │  Parse reaction string, validate
    │  Reaction   │  Store reactants, products, rate
    └─────────────┘
           │
           ▼
simulate(reactions, counts, t_max)
           │
           ▼
    ┌─────────────┐
    │ backends.py │  Select numpy or cupy
    └─────────────┘
           │
           ▼
    ┌─────────────┐
    │ gillespie.py│  Build stoichiometry matrix
    │             │  Run SSA loop
    │             │  Record trajectory
    └─────────────┘
           │
           ▼
    ┌─────────────┐
    │  result.py  │  Store times, counts, metadata
    │ Simulation  │  Provide export methods
    │   Result    │
    └─────────────┘
           │
           ▼
result.to_dataframe()  →  pandas DataFrame
result.to_numpy()      →  (times, counts) arrays
result.to_xarray()     →  xarray Dataset
```

## Implementation Phases

### Phase 1: Core MVP (Current Goal)

- [x] Project structure created
- [x] Design document (this file)
- [ ] `model.py` - Reaction class with string parsing
- [ ] `backends.py` - NumPy/CuPy selection
- [ ] `solvers/gillespie.py` - Gillespie Direct Method
- [ ] `result.py` - SimulationResult with export methods
- [ ] `simulate.py` - Main API function
- [ ] `__init__.py` - Public exports
- [ ] Basic tests
- [ ] Example notebook

### Phase 2: Polish

- [ ] JSON save/load for models
- [ ] Better error messages and validation
- [ ] Performance profiling
- [ ] More examples
- [ ] Documentation

### Phase 3: Extensions (Future)

- [ ] Next Reaction Method solver
- [ ] Tau-leaping solver
- [ ] Time-varying rate constants
- [ ] Events/interventions during simulation
- [ ] Parameter scanning utilities

## Reference Implementation

The algorithm is based on Lattice Microbes' CME implementation:

- **Python model building**: `Lattice_Microbes/src/pylm/pyLM/CME.py`
- **C++ Gillespie solver**: `Lattice_Microbes/src/cme/GillespieDSolver.cpp`
- **Propensity functions**: `Lattice_Microbes/src/cme/CMESolver.cpp` (lines 809-850)

Key adaptations:
1. Removed HDF5/Protocol Buffer serialization → JSON
2. Removed SWIG bindings → Pure Python or CuPy
3. Removed spatial (RDME) components → CME only
4. Simplified reaction type system → Infer from reactant count

## Usage Examples

### Basic Usage

```python
from pycme import Reaction, simulate

# Define reactions
reactions = [
    Reaction(['A', 'B'], ['C'], k=1e-4),
    Reaction(['C'], ['A', 'B'], k=1e-2),
]

# Run simulation
result = simulate(
    reactions=reactions,
    initial_counts={'A': 100, 'B': 100, 'C': 0},
    t_max=10.0,
)

# Plot results
df = result.to_dataframe()
df.plot(x='time', y=['A', 'B', 'C'])
```

### Multiple Replicates

```python
result = simulate(
    reactions=reactions,
    initial_counts={'A': 100, 'B': 100, 'C': 0},
    t_max=10.0,
    n_replicates=1000,
    backend='gpu',  # Use GPU for many replicates
)

# Get mean and std across replicates
ds = result.to_xarray()
mean_counts = ds['counts'].mean(dim='replicate')
std_counts = ds['counts'].std(dim='replicate')
```

### With Volume (Deterministic Rate Constants)

```python
# If you have deterministic rate constants (e.g., from literature)
# specify volume to auto-convert to stochastic rates

result = simulate(
    reactions=reactions,
    initial_counts={'A': 100, 'B': 100, 'C': 0},
    t_max=10.0,
    volume=1e-15,  # 1 femtoliter (typical E. coli volume)
)
```

## Testing Strategy

1. **Unit tests**: Each module tested independently
2. **Integration tests**: Full simulate() calls with known results
3. **Validation tests**: Compare against Lattice Microbes output for same model
4. **Performance tests**: Benchmark CPU vs GPU backends

## License

To be determined. Options:
- MIT (permissive, matches most scientific Python packages)
- Apache 2.0 (permissive with patent clause)
- GPL (if derived from GPL components)

Check Lattice Microbes license for compatibility requirements.
