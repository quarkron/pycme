"""
Tests for pycme.result module.
"""

import pytest
import numpy as np

from pycme import Reaction, simulate, SimulationResult, combine_results


class TestSimulationResult:
    """Tests for SimulationResult class."""

    @pytest.fixture
    def sample_result(self):
        """Create a sample result for testing."""
        reactions = [
            Reaction(['A', 'B'], ['C'], k=1e-4),
            Reaction(['C'], ['A', 'B'], k=1e-2),
        ]
        return simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 100, 'C': 0},
            t_max=10.0,
            n_replicates=3,
            seed=42
        )

    def test_n_replicates(self, sample_result):
        """Test n_replicates property."""
        assert sample_result.n_replicates == 3

    def test_n_species(self, sample_result):
        """Test n_species property."""
        assert sample_result.n_species == 3

    def test_to_numpy_single(self, sample_result):
        """Test to_numpy with single replicate."""
        times, counts = sample_result.to_numpy(replicate=0)

        assert isinstance(times, np.ndarray)
        assert isinstance(counts, np.ndarray)
        assert times.ndim == 1
        assert counts.ndim == 2
        assert counts.shape[1] == 3  # 3 species

    def test_to_numpy_all(self, sample_result):
        """Test to_numpy with all replicates."""
        times, counts = sample_result.to_numpy()

        assert isinstance(times, list)
        assert isinstance(counts, list)
        assert len(times) == 3
        assert len(counts) == 3

    def test_to_numpy_invalid_replicate(self, sample_result):
        """Test to_numpy with invalid replicate index."""
        with pytest.raises(IndexError):
            sample_result.to_numpy(replicate=10)

    def test_to_dataframe_single(self, sample_result):
        """Test to_dataframe with single replicate."""
        df = sample_result.to_dataframe(replicate=0)

        assert 'time' in df.columns
        assert 'A' in df.columns
        assert 'B' in df.columns
        assert 'C' in df.columns
        assert 'replicate' not in df.columns

    def test_to_dataframe_all(self, sample_result):
        """Test to_dataframe with all replicates."""
        df = sample_result.to_dataframe()

        assert 'time' in df.columns
        assert 'replicate' in df.columns
        assert df['replicate'].nunique() == 3

    def test_to_dataframe_no_replicate_column(self, sample_result):
        """Test to_dataframe without replicate column."""
        df = sample_result.to_dataframe(include_replicate_column=False)

        assert 'replicate' not in df.columns

    def test_to_xarray_interpolated(self, sample_result):
        """Test to_xarray with interpolation."""
        interp_times = np.linspace(0, 10, 21)
        ds = sample_result.to_xarray(interpolate_times=interp_times)

        assert 'counts' in ds
        assert 'time' in ds.dims
        assert 'replicate' in ds.dims
        assert 'species' in ds.dims

        # Check dimensions
        assert ds.dims['replicate'] == 3
        assert ds.dims['time'] == 21
        assert ds.dims['species'] == 3

    def test_summary(self, sample_result):
        """Test summary method."""
        summary = sample_result.summary()

        assert 'Species' in summary
        assert 'Replicates: 3' in summary

    def test_repr(self, sample_result):
        """Test __repr__."""
        r = repr(sample_result)
        assert 'SimulationResult' in r
        assert 'n_species=3' in r
        assert 'n_replicates=3' in r


class TestCombineResults:
    """Tests for combine_results function."""

    def test_combine_two_results(self):
        """Test combining two results."""
        reactions = [Reaction(['A'], ['B'], k=0.1)]

        result1 = simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 0},
            t_max=1.0,
            n_replicates=2,
            seed=1
        )

        result2 = simulate(
            reactions=reactions,
            initial_counts={'A': 100, 'B': 0},
            t_max=1.0,
            n_replicates=3,
            seed=100
        )

        combined = combine_results([result1, result2])

        assert combined.n_replicates == 5

    def test_combine_empty_raises(self):
        """Test that empty list raises error."""
        with pytest.raises(ValueError):
            combine_results([])

    def test_combine_different_species_raises(self):
        """Test that different species raise error."""
        result1 = SimulationResult(
            species=['A', 'B'],
            times=[np.array([0, 1])],
            counts=[np.array([[100, 0], [90, 10]])]
        )

        result2 = SimulationResult(
            species=['X', 'Y'],  # Different species
            times=[np.array([0, 1])],
            counts=[np.array([[100, 0], [90, 10]])]
        )

        with pytest.raises(ValueError, match="different species"):
            combine_results([result1, result2])
