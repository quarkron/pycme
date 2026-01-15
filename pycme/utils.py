"""
Utility functions for pycme.
"""

from typing import List, Dict
import numpy as np

from .model import Reaction


def validate_reactions(reactions: List[Reaction]) -> None:
    """
    Validate a list of reactions for common issues.

    Parameters
    ----------
    reactions : List[Reaction]
        Reactions to validate.

    Raises
    ------
    ValueError
        If any validation check fails.
    """
    if not reactions:
        raise ValueError("No reactions provided")

    for i, rxn in enumerate(reactions):
        if rxn.k < 0:
            raise ValueError(f"Reaction {i} has negative rate constant: {rxn.k}")

        # Check for reactions that produce and consume same species
        # (These are valid but might indicate a typo)
        common = set(rxn.reactants) & set(rxn.products)
        if common:
            import warnings
            warnings.warn(
                f"Reaction {i} has species appearing as both reactant and product: {common}. "
                "This is valid (e.g., catalysis) but may indicate a typo."
            )


def estimate_simulation_time(
    reactions: List[Reaction],
    initial_counts: Dict[str, int],
    t_max: float,
    n_replicates: int = 1
) -> Dict[str, float]:
    """
    Estimate simulation time and memory usage.

    This is a rough estimate based on reaction rates and counts.

    Parameters
    ----------
    reactions : List[Reaction]
        Reactions in the system.
    initial_counts : Dict[str, int]
        Initial molecule counts.
    t_max : float
        Simulation time.
    n_replicates : int
        Number of replicates.

    Returns
    -------
    dict
        Estimates including:
        - 'estimated_steps': Rough number of reaction events
        - 'estimated_memory_mb': Memory for storing trajectory
        - 'complexity_note': Human-readable complexity assessment
    """
    # Very rough estimation
    total_molecules = sum(initial_counts.values())
    max_rate = max(rxn.k for rxn in reactions) if reactions else 0

    # Estimate steps based on total propensity
    # This is very rough - actual depends on system dynamics
    estimated_propensity = max_rate * total_molecules
    estimated_steps = int(estimated_propensity * t_max * 2)  # Factor of 2 for safety
    estimated_steps = max(estimated_steps, 1000)  # Minimum

    # Memory estimate: 8 bytes per count, n_species columns, estimated_steps rows
    n_species = len(set(
        s for rxn in reactions for s in rxn.get_species()
    ) | set(initial_counts.keys()))

    bytes_per_replicate = estimated_steps * n_species * 8 + estimated_steps * 8  # counts + times
    memory_mb = (bytes_per_replicate * n_replicates) / (1024 * 1024)

    # Complexity assessment
    if estimated_steps < 10_000:
        complexity = "Simple (fast)"
    elif estimated_steps < 1_000_000:
        complexity = "Moderate"
    else:
        complexity = "Complex (may be slow)"

    return {
        'estimated_steps': estimated_steps,
        'estimated_memory_mb': memory_mb,
        'complexity_note': complexity,
        'n_species': n_species,
        'n_reactions': len(reactions),
    }


def reactions_to_string(reactions: List[Reaction]) -> str:
    """
    Format a list of reactions as a readable string.

    Parameters
    ----------
    reactions : List[Reaction]
        Reactions to format.

    Returns
    -------
    str
        Multi-line string with one reaction per line.
    """
    lines = []
    for i, rxn in enumerate(reactions):
        lines.append(f"R{i}: {rxn}")
    return '\n'.join(lines)
