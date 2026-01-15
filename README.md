# pycme

Lightweight Python package for stochastic simulation of chemical reaction networks using the Chemical Master Equation (CME).

## Features

- **Simple functional API**: `simulate(reactions, counts, t_max)`
- **Multiple output formats**: NumPy arrays, pandas DataFrames, xarray Datasets
- **Optional GPU acceleration**: Via CuPy (install separately)
- **Minimal dependencies**: NumPy and SciPy required; pandas/xarray optional

## Installation

### Recommended: Create a Virtual Environment

Before installing pycme, it's recommended to create a virtual environment to isolate dependencies:

```bash
# Create a virtual environment
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Basic (CPU only)
```bash
pip install -e .
```

### With pandas and xarray support
```bash
pip install -e ".[full]"
```

### With GPU support (requires NVIDIA GPU)
```bash
pip install -e ".[full,gpu]"
```

## Quick Start

```python
from pycme import Reaction, simulate

# Define reactions: A + B <-> C
reactions = [
    Reaction(['A', 'B'], ['C'], k=1e-4),  # A + B -> C
    Reaction(['C'], ['A', 'B'], k=1e-2),  # C -> A + B
]

# Run simulation
result = simulate(
    reactions=reactions,
    initial_counts={'A': 100, 'B': 100, 'C': 0},
    t_max=10.0,
    n_replicates=100,
)

# Analyze results
df = result.to_dataframe(replicate=0)
df.plot(x='time', y=['A', 'B', 'C'])
```

## API Reference

### Reaction

Define a chemical reaction:

```python
# Explicit reactants/products
rxn = Reaction(['A', 'B'], ['C'], k=1e-4)

# From string (convenience)
rxn = Reaction.from_string('A + B -> C', k=1e-4)

# Zeroth order (production)
rxn = Reaction([], ['A'], k=10.0)

# First order (degradation)
rxn = Reaction(['A'], [], k=0.1)

# Self-reaction (dimerization)
rxn = Reaction(['A', 'A'], ['A2'], k=1e-5)
```

### simulate()

Run stochastic simulation:

```python
result = simulate(
    reactions=reactions,          # List of Reaction objects
    initial_counts={'A': 100},    # Initial molecule counts
    t_max=10.0,                   # Simulation end time
    n_replicates=1,               # Number of independent runs
    volume=None,                  # Volume (for rate conversion)
    seed=None,                    # Random seed
    backend='auto',               # 'auto', 'cpu', or 'gpu'
    record_every=None,            # Recording interval
)
```

### SimulationResult

Access results in multiple formats:

```python
# NumPy arrays
times, counts = result.to_numpy(replicate=0)

# pandas DataFrame
df = result.to_dataframe()

# xarray Dataset (for multi-replicate analysis)
ds = result.to_xarray(interpolate_times=np.linspace(0, 10, 101))
mean_counts = ds['counts'].mean(dim='replicate')
```

## Rate Constants

For **first-order reactions** (A -> B), the rate constant has units 1/s.

For **second-order reactions** (A + B -> C):
- If `volume` is not specified: rate constant is in stochastic units (1/(molecule·s))
- If `volume` is specified: rate constant is in deterministic units (1/(M·s)) and will be converted automatically

```python
# Stochastic rate constants (direct)
result = simulate(reactions, counts, t_max=10.0)

# Deterministic rate constants (auto-converted)
result = simulate(reactions, counts, t_max=10.0, volume=1e-15)  # 1 femtoliter
```

## Examples

See the `examples/` directory for Jupyter notebooks:
- `simple_binding.ipynb`: A + B <-> C equilibrium

## Algorithm

pycme uses Gillespie's Direct Method (Stochastic Simulation Algorithm), which generates exact samples from the Chemical Master Equation:

1. Compute all reaction propensities
2. Sample time to next reaction: τ ~ Exp(Σ propensities)
3. Select reaction proportional to propensities
4. Update molecule counts
5. Repeat until t_max

Reference: Gillespie, D.T. (1977). "Exact Stochastic Simulation of Coupled Chemical Reactions". J. Phys. Chem. 81(25): 2340-2361.

## Development

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/

# Run specific test
pytest tests/test_gillespie.py -v
```

## License

MIT License

## Acknowledgments

This package is inspired by and adapted from [Lattice Microbes](https://github.com/Luthey-Schulten-Lab/Lattice_Microbes).
