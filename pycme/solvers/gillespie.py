"""
Gillespie Direct Method (Stochastic Simulation Algorithm).

This is the classic exact algorithm for sampling trajectories from the
Chemical Master Equation. Based on Gillespie (1977).

Reference:
    Gillespie, D.T. (1977). "Exact Stochastic Simulation of Coupled
    Chemical Reactions". J. Phys. Chem. 81(25): 2340-2361.
"""

from typing import List, Optional, Tuple
import numpy as np

from .base import BaseSolver
from ..model import Reaction


class GillespieSolver(BaseSolver):
    """
    Gillespie's Direct Method (exact SSA).

    This solver generates exact samples from the Chemical Master Equation
    using the classic direct method:

    1. Compute all reaction propensities
    2. Sample time to next reaction: tau ~ Exp(sum of propensities)
    3. Select reaction proportional to propensities
    4. Update state according to stoichiometry
    5. Repeat until t_max or no reactions possible

    This implementation is NumPy-based and runs on CPU. For GPU acceleration,
    the solver would need to be adapted for CuPy, but the main SSA loop
    is inherently sequential so GPU benefits are mainly for running
    many replicates in parallel.

    Examples
    --------
    >>> from pycme.model import Reaction
    >>> reactions = [
    ...     Reaction(['A', 'B'], ['C'], k=1e-4),
    ...     Reaction(['C'], ['A', 'B'], k=1e-2),
    ... ]
    >>> species = ['A', 'B', 'C']
    >>> initial = np.array([100, 100, 0])
    >>> solver = GillespieSolver(reactions, species, initial)
    >>> times, counts = solver.run(t_max=10.0)
    """

    def run(
        self,
        t_max: float,
        seed: Optional[int] = None,
        max_steps: Optional[int] = None,
        record_every: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run a single Gillespie trajectory.

        Parameters
        ----------
        t_max : float
            Maximum simulation time.
        seed : int, optional
            Random seed for reproducibility.
        max_steps : int, optional
            Maximum number of reaction steps. Default is 10 million.
        record_every : float, optional
            Record state every this many time units.
            If None, record every reaction event (can use lots of memory).

        Returns
        -------
        times : numpy.ndarray
            Array of time points.
        counts : numpy.ndarray
            Species counts at each time point. Shape: (n_times, n_species)
        """
        # Initialize random number generator
        rng = np.random.default_rng(seed)

        # Set default max steps
        if max_steps is None:
            max_steps = 10_000_000

        # Initialize state
        t = 0.0
        counts = self.initial_counts.copy()

        # Storage for trajectory
        if record_every is None:
            # Record every event - pre-allocate and resize as needed
            times_list = [0.0]
            counts_list = [counts.copy()]
        else:
            # Record at fixed intervals
            n_records = int(np.ceil(t_max / record_every)) + 1
            times_arr = np.zeros(n_records, dtype=np.float64)
            counts_arr = np.zeros((n_records, self.n_species), dtype=np.int64)
            times_arr[0] = 0.0
            counts_arr[0] = counts.copy()
            next_record_time = record_every
            record_idx = 1

        # Main SSA loop
        step = 0
        while t < t_max and step < max_steps:
            # Compute propensities
            propensities = self.compute_all_propensities(counts)
            total_propensity = propensities.sum()

            # Check if any reactions are possible
            if total_propensity <= 0:
                break

            # Sample time to next reaction: tau ~ Exp(total_propensity)
            tau = rng.exponential(1.0 / total_propensity)
            t_new = t + tau

            # Don't go past t_max
            if t_new > t_max:
                break

            # Select which reaction fires (weighted by propensity)
            r = rng.random() * total_propensity
            cumsum = 0.0
            rxn_idx = 0
            for i in range(self.n_reactions):
                cumsum += propensities[i]
                if cumsum > r:
                    rxn_idx = i
                    break

            # Update time
            t = t_new

            # Update counts via stoichiometry
            counts += self.stoichiometry[rxn_idx]

            # Ensure non-negative (shouldn't happen, but safety check)
            counts = np.maximum(counts, 0)

            # Record state
            if record_every is None:
                times_list.append(t)
                counts_list.append(counts.copy())
            else:
                # Record at fixed intervals
                while record_idx < n_records and t >= next_record_time:
                    times_arr[record_idx] = next_record_time
                    counts_arr[record_idx] = counts.copy()
                    next_record_time += record_every
                    record_idx += 1

            step += 1

        # Finalize output
        if record_every is None:
            times = np.array(times_list)
            counts_out = np.array(counts_list)
        else:
            # Fill remaining records with final state
            while record_idx < n_records:
                times_arr[record_idx] = next_record_time
                counts_arr[record_idx] = counts.copy()
                next_record_time += record_every
                record_idx += 1
            times = times_arr
            counts_out = counts_arr

        return times, counts_out


def run_gillespie_trajectory(
    reactions: List[Reaction],
    species: List[str],
    initial_counts: np.ndarray,
    t_max: float,
    seed: Optional[int] = None,
    volume: Optional[float] = None,
    max_steps: Optional[int] = None,
    record_every: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function to run a single Gillespie trajectory.

    Parameters
    ----------
    reactions : List[Reaction]
        List of reactions.
    species : List[str]
        Ordered list of species names.
    initial_counts : numpy.ndarray
        Initial molecule counts.
    t_max : float
        Maximum simulation time.
    seed : int, optional
        Random seed.
    volume : float, optional
        System volume in liters (for rate constant conversion).
    max_steps : int, optional
        Maximum reaction steps.
    record_every : float, optional
        Recording interval.

    Returns
    -------
    times : numpy.ndarray
        Time points.
    counts : numpy.ndarray
        Species counts at each time point.
    """
    solver = GillespieSolver(reactions, species, initial_counts, volume=volume)
    return solver.run(t_max, seed=seed, max_steps=max_steps, record_every=record_every)
