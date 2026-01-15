"""
Base solver interface for pycme.

All solvers inherit from BaseSolver and implement the run() method.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Optional, Tuple
import numpy as np

from ..model import Reaction


class BaseSolver(ABC):
    """
    Abstract base class for stochastic simulation solvers.

    Subclasses must implement the `run()` method.

    Parameters
    ----------
    reactions : List[Reaction]
        List of reactions in the system.
    species : List[str]
        Ordered list of species names.
    initial_counts : numpy.ndarray
        Initial molecule counts for each species.
    volume : float, optional
        System volume in liters. If provided, second-order rate constants
        are assumed to be in deterministic units (1/(M*s)) and will be
        converted to stochastic units.
    """

    def __init__(
        self,
        reactions: List[Reaction],
        species: List[str],
        initial_counts: np.ndarray,
        volume: Optional[float] = None
    ):
        self.reactions = reactions
        self.species = species
        self.n_species = len(species)
        self.n_reactions = len(reactions)
        self.initial_counts = initial_counts.copy()
        self.volume = volume

        # Build species index map
        self.species_to_idx = {s: i for i, s in enumerate(species)}

        # Build stoichiometry matrix: S[rxn, species] = net change
        self.stoichiometry = self._build_stoichiometry_matrix()

        # Extract and optionally convert rate constants
        self.rate_constants = self._build_rate_constants()

        # Build reactant indices for propensity calculation
        self.reactant_indices = self._build_reactant_indices()

    def _build_stoichiometry_matrix(self) -> np.ndarray:
        """Build the stoichiometry matrix."""
        S = np.zeros((self.n_reactions, self.n_species), dtype=np.int32)

        for i, rxn in enumerate(self.reactions):
            for s in rxn.reactants:
                S[i, self.species_to_idx[s]] -= 1
            for s in rxn.products:
                S[i, self.species_to_idx[s]] += 1

        return S

    def _build_rate_constants(self) -> np.ndarray:
        """
        Extract rate constants, converting from deterministic to stochastic
        units if volume is specified.
        """
        AVOGADRO = 6.02214076e23

        k = np.zeros(self.n_reactions, dtype=np.float64)

        for i, rxn in enumerate(self.reactions):
            k[i] = rxn.k

            # Convert deterministic to stochastic rate constants
            if self.volume is not None and rxn.order == 2:
                # k_stochastic = k_deterministic / (N_A * V)
                k[i] = rxn.k / (AVOGADRO * self.volume)

        return k

    def _build_reactant_indices(self) -> List[Tuple[int, ...]]:
        """
        Build reactant index tuples for each reaction.

        Returns list where each element is a tuple of species indices
        that are reactants for that reaction.
        """
        indices = []
        for rxn in self.reactions:
            rxn_indices = tuple(self.species_to_idx[s] for s in rxn.reactants)
            indices.append(rxn_indices)
        return indices

    def compute_propensity(self, rxn_idx: int, counts: np.ndarray) -> float:
        """
        Compute the propensity for a single reaction.

        Parameters
        ----------
        rxn_idx : int
            Reaction index.
        counts : numpy.ndarray
            Current species counts.

        Returns
        -------
        float
            Propensity value.
        """
        rxn = self.reactions[rxn_idx]
        k = self.rate_constants[rxn_idx]
        indices = self.reactant_indices[rxn_idx]

        if rxn.order == 0:
            # Zeroth order: a = k
            return k

        elif rxn.order == 1:
            # First order: a = k * [A]
            return k * counts[indices[0]]

        elif rxn.order == 2:
            if rxn.is_self_reaction:
                # A + A -> ...: a = k * [A] * ([A] - 1) / 2
                n = counts[indices[0]]
                if n < 2:
                    return 0.0
                return k * n * (n - 1) / 2
            else:
                # A + B -> ...: a = k * [A] * [B]
                return k * counts[indices[0]] * counts[indices[1]]

        else:
            # Higher order (rare, but handle it)
            propensity = k
            for idx in indices:
                propensity *= counts[idx]
            return propensity

    def compute_all_propensities(self, counts: np.ndarray) -> np.ndarray:
        """
        Compute propensities for all reactions.

        Parameters
        ----------
        counts : numpy.ndarray
            Current species counts.

        Returns
        -------
        numpy.ndarray
            Array of propensity values.
        """
        propensities = np.zeros(self.n_reactions, dtype=np.float64)
        for i in range(self.n_reactions):
            propensities[i] = self.compute_propensity(i, counts)
        return propensities

    @abstractmethod
    def run(
        self,
        t_max: float,
        seed: Optional[int] = None,
        max_steps: Optional[int] = None,
        record_every: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Run a single trajectory simulation.

        Parameters
        ----------
        t_max : float
            Maximum simulation time.
        seed : int, optional
            Random seed for reproducibility.
        max_steps : int, optional
            Maximum number of reaction steps.
        record_every : float, optional
            Record state every this many time units.
            If None, record every reaction event.

        Returns
        -------
        times : numpy.ndarray
            Array of time points.
        counts : numpy.ndarray
            Array of species counts at each time point.
            Shape: (n_timepoints, n_species)
        """
        pass
