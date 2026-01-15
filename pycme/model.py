"""
Reaction model definitions for pycme.

This module provides the Reaction class for defining chemical reactions
in a stochastic simulation.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Union, Optional
import re


@dataclass
class Reaction:
    """
    Represents a chemical reaction for stochastic simulation.

    Can be created in two ways:

    1. Explicit reactants/products:
       >>> Reaction(['A', 'B'], ['C'], k=1e-4)

    2. String parsing (convenience):
       >>> Reaction.from_string('A + B -> C', k=1e-4)

    Attributes
    ----------
    reactants : List[str]
        List of reactant species names. Use [] for zeroth-order reactions.
        For A + A -> C, use ['A', 'A'].
    products : List[str]
        List of product species names. Use [] for degradation reactions.
    k : float
        Rate constant. Units depend on reaction order:
        - Zeroth order: molecules/s
        - First order: 1/s
        - Second order: 1/(molecule*s) (stochastic) or 1/(M*s) (deterministic)
    name : str, optional
        Human-readable name for the reaction.

    Examples
    --------
    >>> # Binding reaction: A + B -> C
    >>> rxn1 = Reaction(['A', 'B'], ['C'], k=1e-4)

    >>> # Unbinding reaction: C -> A + B
    >>> rxn2 = Reaction(['C'], ['A', 'B'], k=1e-2)

    >>> # Dimerization: A + A -> A2
    >>> rxn3 = Reaction(['A', 'A'], ['A2'], k=1e-5)

    >>> # Degradation: A -> (nothing)
    >>> rxn4 = Reaction(['A'], [], k=0.1)

    >>> # Production: (nothing) -> A
    >>> rxn5 = Reaction([], ['A'], k=10.0)
    """

    reactants: List[str]
    products: List[str]
    k: float
    name: Optional[str] = None

    def __post_init__(self):
        """Validate reaction after initialization."""
        if self.k < 0:
            raise ValueError(f"Rate constant k must be non-negative, got {self.k}")

        # Validate species names (alphanumeric + underscore)
        all_species = self.reactants + self.products
        for species in all_species:
            if not re.match(r'^[A-Za-z_][A-Za-z0-9_]*$', species):
                raise ValueError(
                    f"Invalid species name '{species}'. "
                    "Species names must start with a letter or underscore "
                    "and contain only alphanumeric characters and underscores."
                )

    @classmethod
    def from_string(cls, reaction_str: str, k: float, name: Optional[str] = None) -> 'Reaction':
        """
        Create a Reaction from a string representation.

        Parameters
        ----------
        reaction_str : str
            Reaction in format 'A + B -> C + D' or 'A + B <-> C + D'.
            Use '0' or empty for no reactants/products.
        k : float
            Rate constant.
        name : str, optional
            Reaction name.

        Returns
        -------
        Reaction
            Parsed reaction object.

        Examples
        --------
        >>> Reaction.from_string('A + B -> C', k=1e-4)
        >>> Reaction.from_string('-> A', k=10.0)  # Production
        >>> Reaction.from_string('A ->', k=0.1)   # Degradation
        """
        # Split on arrow
        if '<->' in reaction_str or '<=>' in reaction_str:
            raise ValueError(
                "Reversible reactions not supported in from_string(). "
                "Create two separate Reaction objects instead."
            )

        if '->' not in reaction_str:
            raise ValueError(
                f"Invalid reaction string '{reaction_str}'. "
                "Must contain '->' arrow."
            )

        left, right = reaction_str.split('->')
        reactants = cls._parse_species_list(left.strip())
        products = cls._parse_species_list(right.strip())

        return cls(reactants=reactants, products=products, k=k, name=name)

    @staticmethod
    def _parse_species_list(species_str: str) -> List[str]:
        """Parse a species list like 'A + B + A' into ['A', 'B', 'A']."""
        if not species_str or species_str == '0':
            return []

        # Split by + and strip whitespace
        species = [s.strip() for s in species_str.split('+')]

        # Filter out empty strings
        species = [s for s in species if s and s != '0']

        # Handle stoichiometry like '2A' -> ['A', 'A']
        expanded = []
        for s in species:
            match = re.match(r'^(\d+)\s*([A-Za-z_][A-Za-z0-9_]*)$', s)
            if match:
                count = int(match.group(1))
                name = match.group(2)
                expanded.extend([name] * count)
            else:
                expanded.append(s)

        return expanded

    @property
    def order(self) -> int:
        """
        Return the reaction order (number of reactant molecules).

        Returns
        -------
        int
            0 for production, 1 for first-order, 2 for second-order, etc.
        """
        return len(self.reactants)

    @property
    def is_self_reaction(self) -> bool:
        """
        Check if this is a self-reaction (e.g., A + A -> A2).

        Returns
        -------
        bool
            True if all reactants are the same species.
        """
        if self.order < 2:
            return False
        return len(set(self.reactants)) == 1

    def get_species(self) -> List[str]:
        """
        Get all unique species involved in this reaction.

        Returns
        -------
        List[str]
            Sorted list of unique species names.
        """
        return sorted(set(self.reactants + self.products))

    def stoichiometry(self, species: str) -> int:
        """
        Get the net stoichiometric change for a species.

        Parameters
        ----------
        species : str
            Species name.

        Returns
        -------
        int
            Net change (products - reactants). Negative means consumed.
        """
        return self.products.count(species) - self.reactants.count(species)

    def __str__(self) -> str:
        """Human-readable string representation."""
        left = ' + '.join(self.reactants) if self.reactants else '∅'
        right = ' + '.join(self.products) if self.products else '∅'
        name_str = f" ({self.name})" if self.name else ""
        return f"{left} -> {right}, k={self.k:.2e}{name_str}"

    def __repr__(self) -> str:
        return f"Reaction({self.reactants!r}, {self.products!r}, k={self.k!r})"


def get_all_species(reactions: List[Reaction]) -> List[str]:
    """
    Extract all unique species from a list of reactions.

    Parameters
    ----------
    reactions : List[Reaction]
        List of Reaction objects.

    Returns
    -------
    List[str]
        Sorted list of all unique species names.
    """
    species_set = set()
    for rxn in reactions:
        species_set.update(rxn.get_species())
    return sorted(species_set)


def build_stoichiometry_matrix(reactions: List[Reaction], species: List[str]):
    """
    Build the stoichiometry matrix for a reaction system.

    Parameters
    ----------
    reactions : List[Reaction]
        List of reactions.
    species : List[str]
        List of species names (defines column order).

    Returns
    -------
    numpy.ndarray
        Stoichiometry matrix of shape (n_reactions, n_species).
        S[i, j] = net change in species j when reaction i fires.
    """
    import numpy as np

    n_reactions = len(reactions)
    n_species = len(species)
    species_to_idx = {s: i for i, s in enumerate(species)}

    S = np.zeros((n_reactions, n_species), dtype=np.int32)

    for i, rxn in enumerate(reactions):
        for s in rxn.reactants:
            S[i, species_to_idx[s]] -= 1
        for s in rxn.products:
            S[i, species_to_idx[s]] += 1

    return S
