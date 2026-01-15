"""
Main simulation API for pycme.

This module provides the high-level `simulate()` function that users
interact with. It handles model setup, solver selection, and result
collection.
"""

from typing import List, Dict, Optional, Union
import numpy as np

from .model import Reaction, get_all_species
from .result import SimulationResult
from .solvers.gillespie import GillespieSolver
from .backends import BackendType, get_backend_name


def simulate(
    reactions: List[Reaction],
    initial_counts: Dict[str, int],
    t_max: float,
    n_replicates: int = 1,
    volume: Optional[float] = None,
    seed: Optional[int] = None,
    backend: BackendType = 'auto',
    solver: str = 'gillespie',
    max_steps: Optional[int] = None,
    record_every: Optional[float] = None,
    verbose: bool = False
) -> SimulationResult:
    """
    Run stochastic simulation of a chemical reaction network.

    This is the main entry point for pycme simulations.

    Parameters
    ----------
    reactions : List[Reaction]
        List of reactions defining the chemical system.
    initial_counts : Dict[str, int]
        Initial molecule counts for each species.
        Species not in this dict are initialized to 0.
    t_max : float
        Maximum simulation time.
    n_replicates : int
        Number of independent trajectory replicates to run.
    volume : float, optional
        System volume in liters. If provided, second-order rate constants
        are assumed to be in deterministic units (1/(M*s)) and will be
        converted to stochastic units.
    seed : int, optional
        Random seed for reproducibility. Each replicate uses seed+i.
    backend : {'auto', 'cpu', 'gpu'}
        Computation backend. Currently only 'cpu' is implemented.
        GPU acceleration is planned for parallel replicate execution.
    solver : str
        Solver algorithm. Currently only 'gillespie' is implemented.
    max_steps : int, optional
        Maximum number of reaction steps per trajectory.
    record_every : float, optional
        Record state every this many time units.
        If None, record every reaction event.
    verbose : bool
        Print progress information.

    Returns
    -------
    SimulationResult
        Container with simulation results, exportable to numpy, pandas, or xarray.

    Examples
    --------
    >>> from pycme import Reaction, simulate
    >>>
    >>> # Define a simple binding reaction: A + B <-> C
    >>> reactions = [
    ...     Reaction(['A', 'B'], ['C'], k=1e-4),
    ...     Reaction(['C'], ['A', 'B'], k=1e-2),
    ... ]
    >>>
    >>> # Run simulation
    >>> result = simulate(
    ...     reactions=reactions,
    ...     initial_counts={'A': 100, 'B': 100, 'C': 0},
    ...     t_max=10.0,
    ...     n_replicates=100,
    ... )
    >>>
    >>> # Analyze results
    >>> df = result.to_dataframe(replicate=0)
    >>> df.plot(x='time', y=['A', 'B', 'C'])

    Notes
    -----
    For reproducibility, provide a seed. Replicate i will use seed+i as its
    random seed, ensuring consistent results across runs.

    The Gillespie Direct Method is exact but can be slow for systems with
    many fast reactions. For such systems, consider using tau-leaping
    (not yet implemented).
    """
    # Validate inputs
    if not reactions:
        raise ValueError("No reactions provided")
    if t_max <= 0:
        raise ValueError(f"t_max must be positive, got {t_max}")
    if n_replicates < 1:
        raise ValueError(f"n_replicates must be >= 1, got {n_replicates}")

    # Get all species from reactions
    all_species = get_all_species(reactions)

    # Add any species from initial_counts that aren't in reactions
    for species in initial_counts:
        if species not in all_species:
            all_species.append(species)
    all_species = sorted(set(all_species))

    # Build initial counts array
    initial_array = np.zeros(len(all_species), dtype=np.int64)
    for species, count in initial_counts.items():
        if species in all_species:
            idx = all_species.index(species)
            initial_array[idx] = count

    # Select solver
    if solver.lower() == 'gillespie':
        SolverClass = GillespieSolver
    else:
        raise ValueError(f"Unknown solver '{solver}'. Available: 'gillespie'")

    # Print info if verbose
    if verbose:
        backend_name = get_backend_name(backend)
        print(f"pycme simulation")
        print(f"  Species: {', '.join(all_species)}")
        print(f"  Reactions: {len(reactions)}")
        print(f"  Replicates: {n_replicates}")
        print(f"  Solver: {solver}")
        print(f"  Backend: {backend_name}")
        print(f"  t_max: {t_max}")
        if volume:
            print(f"  Volume: {volume:.2e} L")

    # Run simulations
    all_times = []
    all_counts = []

    for i in range(n_replicates):
        # Create solver for this replicate
        solver_instance = SolverClass(
            reactions=reactions,
            species=all_species,
            initial_counts=initial_array,
            volume=volume
        )

        # Determine seed for this replicate
        rep_seed = None if seed is None else seed + i

        # Run trajectory
        times, counts = solver_instance.run(
            t_max=t_max,
            seed=rep_seed,
            max_steps=max_steps,
            record_every=record_every
        )

        all_times.append(times)
        all_counts.append(counts)

        if verbose and n_replicates > 1 and (i + 1) % max(1, n_replicates // 10) == 0:
            print(f"  Completed {i + 1}/{n_replicates} replicates")

    # Build result
    metadata = {
        'solver': solver,
        'backend': get_backend_name(backend),
        't_max': t_max,
        'n_replicates': n_replicates,
    }
    if volume:
        metadata['volume'] = volume
    if seed is not None:
        metadata['seed'] = seed

    result = SimulationResult(
        species=all_species,
        times=all_times,
        counts=all_counts,
        metadata=metadata
    )

    if verbose:
        print(f"  Done!")

    return result
