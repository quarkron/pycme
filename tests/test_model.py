"""
Tests for pycme.model module.
"""

import pytest
import numpy as np

from pycme.model import Reaction, get_all_species, build_stoichiometry_matrix


class TestReaction:
    """Tests for Reaction class."""

    def test_basic_creation(self):
        """Test basic reaction creation."""
        rxn = Reaction(['A', 'B'], ['C'], k=1e-4)

        assert rxn.reactants == ['A', 'B']
        assert rxn.products == ['C']
        assert rxn.k == 1e-4
        assert rxn.order == 2
        assert not rxn.is_self_reaction

    def test_self_reaction(self):
        """Test self-reaction detection."""
        rxn = Reaction(['A', 'A'], ['A2'], k=1e-5)

        assert rxn.order == 2
        assert rxn.is_self_reaction

    def test_zeroth_order(self):
        """Test zeroth-order (production) reaction."""
        rxn = Reaction([], ['A'], k=10.0)

        assert rxn.order == 0
        assert not rxn.is_self_reaction

    def test_first_order(self):
        """Test first-order reaction."""
        rxn = Reaction(['A'], ['B'], k=0.1)

        assert rxn.order == 1
        assert not rxn.is_self_reaction

    def test_degradation(self):
        """Test degradation reaction (no products)."""
        rxn = Reaction(['A'], [], k=0.1)

        assert rxn.order == 1
        assert rxn.products == []

    def test_stoichiometry(self):
        """Test stoichiometry calculation."""
        rxn = Reaction(['A', 'B'], ['C'], k=1e-4)

        assert rxn.stoichiometry('A') == -1
        assert rxn.stoichiometry('B') == -1
        assert rxn.stoichiometry('C') == 1
        assert rxn.stoichiometry('D') == 0  # Not involved

    def test_stoichiometry_self_reaction(self):
        """Test stoichiometry for self-reaction."""
        rxn = Reaction(['A', 'A'], ['A2'], k=1e-5)

        assert rxn.stoichiometry('A') == -2
        assert rxn.stoichiometry('A2') == 1

    def test_get_species(self):
        """Test getting all species from reaction."""
        rxn = Reaction(['A', 'B'], ['C', 'D'], k=1e-4)

        species = rxn.get_species()
        assert sorted(species) == ['A', 'B', 'C', 'D']

    def test_negative_rate_raises(self):
        """Test that negative rate constant raises error."""
        with pytest.raises(ValueError, match="non-negative"):
            Reaction(['A'], ['B'], k=-1.0)

    def test_invalid_species_name_raises(self):
        """Test that invalid species names raise error."""
        with pytest.raises(ValueError, match="Invalid species name"):
            Reaction(['123invalid'], ['B'], k=1.0)

    def test_str_representation(self):
        """Test string representation."""
        rxn = Reaction(['A', 'B'], ['C'], k=1e-4)
        s = str(rxn)

        assert 'A' in s
        assert 'B' in s
        assert 'C' in s
        assert '->' in s


class TestReactionFromString:
    """Tests for Reaction.from_string() method."""

    def test_simple_reaction(self):
        """Test parsing simple reaction."""
        rxn = Reaction.from_string('A + B -> C', k=1e-4)

        assert rxn.reactants == ['A', 'B']
        assert rxn.products == ['C']
        assert rxn.k == 1e-4

    def test_production_reaction(self):
        """Test parsing production reaction."""
        rxn = Reaction.from_string('-> A', k=10.0)

        assert rxn.reactants == []
        assert rxn.products == ['A']

    def test_degradation_reaction(self):
        """Test parsing degradation reaction."""
        rxn = Reaction.from_string('A ->', k=0.1)

        assert rxn.reactants == ['A']
        assert rxn.products == []

    def test_multiple_products(self):
        """Test parsing reaction with multiple products."""
        rxn = Reaction.from_string('C -> A + B', k=1e-2)

        assert rxn.reactants == ['C']
        assert sorted(rxn.products) == ['A', 'B']

    def test_stoichiometry_coefficient(self):
        """Test parsing reaction with stoichiometry coefficient."""
        rxn = Reaction.from_string('2A -> A2', k=1e-5)

        assert rxn.reactants == ['A', 'A']
        assert rxn.products == ['A2']

    def test_reversible_raises(self):
        """Test that reversible reaction notation raises error."""
        with pytest.raises(ValueError, match="Reversible"):
            Reaction.from_string('A + B <-> C', k=1e-4)

    def test_no_arrow_raises(self):
        """Test that missing arrow raises error."""
        with pytest.raises(ValueError, match="arrow"):
            Reaction.from_string('A + B C', k=1e-4)


class TestGetAllSpecies:
    """Tests for get_all_species function."""

    def test_basic(self):
        """Test extracting species from reaction list."""
        reactions = [
            Reaction(['A', 'B'], ['C'], k=1e-4),
            Reaction(['C'], ['D'], k=1e-2),
        ]

        species = get_all_species(reactions)
        assert sorted(species) == ['A', 'B', 'C', 'D']

    def test_empty_list(self):
        """Test with empty reaction list."""
        species = get_all_species([])
        assert species == []

    def test_duplicate_species(self):
        """Test that duplicates are removed."""
        reactions = [
            Reaction(['A'], ['B'], k=1.0),
            Reaction(['B'], ['A'], k=1.0),
        ]

        species = get_all_species(reactions)
        assert sorted(species) == ['A', 'B']


class TestBuildStoichiometryMatrix:
    """Tests for build_stoichiometry_matrix function."""

    def test_basic(self):
        """Test building stoichiometry matrix."""
        reactions = [
            Reaction(['A', 'B'], ['C'], k=1e-4),  # A + B -> C
            Reaction(['C'], ['A', 'B'], k=1e-2),  # C -> A + B
        ]
        species = ['A', 'B', 'C']

        S = build_stoichiometry_matrix(reactions, species)

        # Reaction 0: A + B -> C
        assert S[0, 0] == -1  # A consumed
        assert S[0, 1] == -1  # B consumed
        assert S[0, 2] == 1   # C produced

        # Reaction 1: C -> A + B
        assert S[1, 0] == 1   # A produced
        assert S[1, 1] == 1   # B produced
        assert S[1, 2] == -1  # C consumed

    def test_self_reaction(self):
        """Test stoichiometry for self-reaction."""
        reactions = [
            Reaction(['A', 'A'], ['A2'], k=1e-5),  # 2A -> A2
        ]
        species = ['A', 'A2']

        S = build_stoichiometry_matrix(reactions, species)

        assert S[0, 0] == -2  # Two A consumed
        assert S[0, 1] == 1   # One A2 produced
