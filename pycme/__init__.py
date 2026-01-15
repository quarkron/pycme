"""
pycme - Lightweight stochastic simulation of chemical reaction networks.

A portable Python package for sampling trajectories from the Chemical Master
Equation (CME) using the Gillespie algorithm with optional GPU acceleration.

Quick Start
-----------
>>> from pycme import Reaction, simulate
>>>
>>> # Define reactions
>>> reactions = [
...     Reaction(['A', 'B'], ['C'], k=1e-4),  # A + B -> C
...     Reaction(['C'], ['A', 'B'], k=1e-2),  # C -> A + B
... ]
>>>
>>> # Run simulation
>>> result = simulate(
...     reactions=reactions,
...     initial_counts={'A': 100, 'B': 100, 'C': 0},
...     t_max=10.0,
... )
>>>
>>> # Analyze
>>> df = result.to_dataframe()
>>> df.plot(x='time', y=['A', 'B', 'C'])

Features
--------
- Functional API: Simple `simulate(reactions, counts, t_max)` interface
- Multiple output formats: NumPy, pandas, xarray
- Optional GPU acceleration via CuPy
- Minimal dependencies: NumPy is the only required dependency

See Also
--------
- DESIGN.md: Architecture and implementation details
- examples/: Jupyter notebooks with usage examples
"""

__version__ = '0.1.0'

# Core classes
from .model import Reaction, get_all_species, build_stoichiometry_matrix

# Main API
from .simulate import simulate

# Result container
from .result import SimulationResult, combine_results

# Backend utilities
from .backends import (
    is_gpu_available,
    get_backend_name,
    print_backend_info
)

# Public API
__all__ = [
    # Version
    '__version__',

    # Core classes
    'Reaction',
    'SimulationResult',

    # Main function
    'simulate',

    # Utilities
    'get_all_species',
    'build_stoichiometry_matrix',
    'combine_results',
    'is_gpu_available',
    'get_backend_name',
    'print_backend_info',
]
