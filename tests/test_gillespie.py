"""
Tests for pycme Gillespie solver.
"""

import pytest
import numpy as np

from pycme import Reaction, simulate, SimulationResult
from pycme.solvers.gillespie import GillespieSolver


class TestGillespieSolver:
    """Tests for GillespieSolver class."""

    def test_simple_decay(self):
        """Test first-order decay: A -> 0."""
        reactions = [Reaction(['A'], [], k=0.1)]
        species = ['A']
        initial = np.array([1000])

        solver = GillespieSolver(reactions, species, initial)
        times, counts = solver.run(t_max=100.0, seed=42)

        # Should decay towards zero
        assert counts[-1, 0] < counts[0, 0]

        # Check trajectory is monotonically decreasing
        assert np.all(np.diff(counts[:, 0]) <= 0)

    def test_production(self):
        """Test zeroth-order production: 0 -> A."""
        reactions = [Reaction([], ['A'], k=10.0)]
        species = ['A']
        initial = np.array([0])

        solver = GillespieSolver(reactions, species, initial)
        times, counts = solver.run(t_max=10.0, seed=42)

        # Should increase
        assert counts[-1, 0] > counts[0, 0]

        # Check trajectory is monotonically increasing
        assert np.all(np.diff(counts[:, 0]) >= 0)

    def test_reversible_equilibrium(self):
        """Test A + B <-> C approaches equilibrium."""
        kf = 1e-3
        kr = 1e-1

        reactions = [
            Reaction(['A', 'B'], ['C'], k=kf),
            Reaction(['C'], ['A', 'B'], k=kr),
        ]
        species = ['A', 'B', 'C']
        initial = np.array([100, 100, 0])

        solver = GillespieSolver(reactions, species, initial)
        times, counts = solver.run(t_max=1000.0, seed=42, record_every=1.0)

        # Should reach some equilibrium - C should increase from 0
        assert counts[-1, 2] > 0

        # Conservation: A + C should equal initial A
        # (since A and B start equal and react 1:1)
        final_sum = counts[-1, 0] + counts[-1, 2]
        initial_sum = initial[0]
        # Allow some tolerance due to discrete nature
        assert abs(final_sum - initial_sum) <= 1

    def test_self_reaction(self):
        """Test dimerization: A + A -> A2."""
        reactions = [Reaction(['A', 'A'], ['A2'], k=1e-4)]
        species = ['A', 'A2']
        initial = np.array([100, 0])

        solver = GillespieSolver(reactions, species, initial)
        times, counts = solver.run(t_max=1000.0, seed=42)

        # A should decrease, A2 should increase
        assert counts[-1, 0] < counts[0, 0]
        assert counts[-1, 1] > counts[0, 1]

        # Conservation: A + 2*A2 should be constant (= initial A)
        for i in range(len(counts)):
            total = counts[i, 0] + 2 * counts[i, 1]
            assert total == initial[0]

    def test_reproducibility_with_seed(self):
        """Test that same seed gives same results."""
        reactions = [Reaction(['A'], ['B'], k=0.1)]
        species = ['A', 'B']
        initial = np.array([100, 0])

        solver1 = GillespieSolver(reactions, species, initial)
        times1, counts1 = solver1.run(t_max=10.0, seed=12345)

        solver2 = GillespieSolver(reactions, species, initial)
        times2, counts2 = solver2.run(t_max=10.0, seed=12345)

        np.testing.assert_array_equal(times1, times2)
        np.testing.assert_array_equal(counts1, counts2)

    def test_different_seeds_differ(self):
        """Test that different seeds give different results."""
        reactions = [Reaction(['A'], ['B'], k=0.1)]
        species = ['A', 'B']
        initial = np.array([100, 0])

        solver1 = GillespieSolver(reactions, species, initial)
        times1, counts1 = solver1.run(t_max=10.0, seed=1)

        solver2 = GillespieSolver(reactions, species, initial)
        times2, counts2 = solver2.run(t_max=10.0, seed=2)

        # Very unlikely to be exactly equal with different seeds
        # (unless both reach absorbing state)
        # Just check they're not identical
        assert not (np.array_equal(times1, times2) and np.array_equal(counts1, counts2))

    def test_record_every(self):
        """Test recording at fixed intervals."""
        reactions = [Reaction(['A'], ['B'], k=0.1)]
        species = ['A', 'B']
        initial = np.array([100, 0])

        solver = GillespieSolver(reactions, species, initial)
        times, counts = solver.run(t_max=10.0, seed=42, record_every=0.5)

        # Should have approximately t_max / record_every + 1 points
        expected_points = int(10.0 / 0.5) + 1
        assert len(times) == expected_points

        # Times should be at regular intervals
        np.testing.assert_array_almost_equal(
            times, np.arange(0, 10.5, 0.5)
        )

    def test_max_steps_limit(self):
        """Test that max_steps limits simulation."""
        # Fast reaction that would run many steps
        reactions = [Reaction([], ['A'], k=1000.0)]
        species = ['A']
        initial = np.array([0])

        solver = GillespieSolver(reactions, species, initial)
        times, counts = solver.run(t_max=1000.0, seed=42, max_steps=100)

        # Should stop early due to max_steps
        # (with k=1000, we'd expect ~1000 events per time unit)
        assert len(times) <= 101  # 100 steps + initial

    def test_no_reactions_possible(self):
        """Test behavior when no reactions are possible."""
        # A -> B, but start with no A
        reactions = [Reaction(['A'], ['B'], k=0.1)]
        species = ['A', 'B']
        initial = np.array([0, 100])

        solver = GillespieSolver(reactions, species, initial)
        times, counts = solver.run(t_max=10.0, seed=42)

        # Should return immediately with just initial state
        assert len(times) == 1
        assert times[0] == 0.0
        np.testing.assert_array_equal(counts[0], initial)


class TestSimulateFunction:
    """Tests for the main simulate() function."""

    def test_basic_simulation(self):
        """Test basic simulation with simulate()."""
        reactions = [
            Reaction(['A', 'B'], ['C'], k=1e-4),
            Reaction(['C'], ['A', 'B'], k=1e-2),
        ]

        result = simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 100, 'C': 0},
            t_max=10.0,
            seed=42
        )

        assert isinstance(result, SimulationResult)
        assert result.n_replicates == 1
        assert result.n_species == 3
        assert set(result.species) == {'A', 'B', 'C'}

    def test_multiple_replicates(self):
        """Test running multiple replicates."""
        reactions = [Reaction(['A'], ['B'], k=0.1)]

        result = simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 0},
            t_max=10.0,
            n_replicates=10,
            seed=42
        )

        assert result.n_replicates == 10

        # Each replicate should have data
        for i in range(10):
            times, counts = result.to_numpy(replicate=i)
            assert len(times) > 0
            assert counts.shape[1] == 2

    def test_replicates_differ(self):
        """Test that replicates are different (stochastic)."""
        reactions = [Reaction(['A'], ['B'], k=0.1)]

        result = simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 0},
            t_max=10.0,
            n_replicates=5,
            seed=42
        )

        # Get final counts for each replicate
        final_counts = []
        for i in range(5):
            _, counts = result.to_numpy(replicate=i)
            final_counts.append(counts[-1, 0])  # Final A count

        # Not all should be the same (would be very unlikely)
        assert len(set(final_counts)) > 1

    def test_volume_scaling(self):
        """Test that volume scaling affects second-order reactions."""
        # Same reaction, different volumes
        reactions = [Reaction(['A', 'B'], ['C'], k=1e6)]  # Large deterministic rate

        result1 = simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 100, 'C': 0},
            t_max=1.0,
            volume=1e-15,  # 1 femtoliter
            seed=42
        )

        result2 = simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 100, 'C': 0},
            t_max=1.0,
            volume=1e-12,  # 1 picoliter (1000x larger)
            seed=42
        )

        # Larger volume = lower stochastic rate = less reaction
        _, counts1 = result1.to_numpy(replicate=0)
        _, counts2 = result2.to_numpy(replicate=0)

        # Smaller volume should have more C produced
        assert counts1[-1, 2] > counts2[-1, 2]

    def test_missing_initial_counts(self):
        """Test that species not in initial_counts start at 0."""
        reactions = [Reaction(['A'], ['B'], k=0.1)]

        result = simulate(
            reactions=reactions,
            initial_counts={'A': 100},  # B not specified
            t_max=1.0,
            seed=42
        )

        _, counts = result.to_numpy(replicate=0)

        # B should start at 0
        b_idx = result.species.index('B')
        assert counts[0, b_idx] == 0

    def test_empty_reactions_raises(self):
        """Test that empty reaction list raises error."""
        with pytest.raises(ValueError, match="No reactions"):
            simulate(
                reactions=[],
                initial_counts={'A': 100},
                t_max=1.0
            )

    def test_negative_time_raises(self):
        """Test that negative t_max raises error."""
        with pytest.raises(ValueError, match="positive"):
            simulate(
                reactions=[Reaction(['A'], ['B'], k=0.1)],
                initial_counts={'A': 100},
                t_max=-1.0
            )
