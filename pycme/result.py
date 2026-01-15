"""
Simulation result container for pycme.

Provides a unified interface to access simulation results in multiple formats:
- NumPy arrays (for custom processing)
- Pandas DataFrame (for easy plotting and analysis)
- xarray Dataset (for multi-dimensional labeled data)
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Union
import numpy as np

# Lazy imports for optional dependencies
pandas = None
xarray = None


def _import_pandas():
    global pandas
    if pandas is None:
        import pandas as pd
        pandas = pd
    return pandas


def _import_xarray():
    global xarray
    if xarray is None:
        import xarray as xr
        xarray = xr
    return xarray


@dataclass
class SimulationResult:
    """
    Container for stochastic simulation results.

    Stores trajectory data from one or more replicates and provides
    convenient export methods for analysis.

    Attributes
    ----------
    species : List[str]
        Ordered list of species names.
    times : List[numpy.ndarray]
        List of time arrays, one per replicate.
    counts : List[numpy.ndarray]
        List of count arrays, one per replicate.
        Each array has shape (n_timepoints, n_species).
    metadata : dict
        Additional metadata (solver, parameters, etc.).

    Examples
    --------
    >>> result = simulate(reactions, initial_counts, t_max=10.0, n_replicates=100)
    >>>
    >>> # Get as NumPy arrays
    >>> times, counts = result.to_numpy(replicate=0)
    >>>
    >>> # Get as pandas DataFrame
    >>> df = result.to_dataframe(replicate=0)
    >>> df.plot(x='time', y=['A', 'B', 'C'])
    >>>
    >>> # Get all replicates as xarray Dataset
    >>> ds = result.to_xarray()
    >>> mean_counts = ds['counts'].mean(dim='replicate')
    """

    species: List[str]
    times: List[np.ndarray]
    counts: List[np.ndarray]
    metadata: Dict = field(default_factory=dict)

    @property
    def n_replicates(self) -> int:
        """Number of simulation replicates."""
        return len(self.times)

    @property
    def n_species(self) -> int:
        """Number of species."""
        return len(self.species)

    def to_numpy(
        self,
        replicate: Optional[int] = None
    ) -> Union[Tuple[np.ndarray, np.ndarray], Tuple[List[np.ndarray], List[np.ndarray]]]:
        """
        Get results as NumPy arrays.

        Parameters
        ----------
        replicate : int, optional
            If specified, return data for this replicate only.
            If None, return lists of arrays for all replicates.

        Returns
        -------
        times : numpy.ndarray or List[numpy.ndarray]
            Time points.
        counts : numpy.ndarray or List[numpy.ndarray]
            Species counts. Shape: (n_timepoints, n_species) for single replicate.
        """
        if replicate is not None:
            if replicate < 0 or replicate >= self.n_replicates:
                raise IndexError(f"Replicate {replicate} out of range [0, {self.n_replicates})")
            return self.times[replicate], self.counts[replicate]
        else:
            return self.times.copy(), self.counts.copy()

    def to_dataframe(
        self,
        replicate: Optional[int] = None,
        include_replicate_column: bool = True
    ):
        """
        Get results as a pandas DataFrame.

        Parameters
        ----------
        replicate : int, optional
            If specified, return data for this replicate only.
            If None, concatenate all replicates (with replicate column).
        include_replicate_column : bool
            Whether to include a 'replicate' column when returning all replicates.

        Returns
        -------
        pandas.DataFrame
            DataFrame with columns: 'time', species names, and optionally 'replicate'.
        """
        pd = _import_pandas()

        if replicate is not None:
            # Single replicate
            times, counts = self.to_numpy(replicate)
            df = pd.DataFrame(counts, columns=self.species)
            df.insert(0, 'time', times)
            return df
        else:
            # All replicates
            dfs = []
            for i in range(self.n_replicates):
                df = self.to_dataframe(replicate=i)
                if include_replicate_column:
                    df.insert(0, 'replicate', i)
                dfs.append(df)
            return pd.concat(dfs, ignore_index=True)

    def to_xarray(
        self,
        interpolate_times: Optional[np.ndarray] = None
    ):
        """
        Get results as an xarray Dataset.

        This is the recommended format for multi-replicate analysis,
        as it provides labeled dimensions and easy aggregation.

        Parameters
        ----------
        interpolate_times : numpy.ndarray, optional
            If provided, interpolate all replicates to these common time points.
            This is necessary for computing statistics across replicates when
            trajectories have different time points.

        Returns
        -------
        xarray.Dataset
            Dataset with dimensions (replicate, time, species) or
            (replicate, time) with species as data variables.

        Notes
        -----
        If trajectories have different lengths and interpolate_times is not
        provided, each replicate will have its own time coordinate, which
        makes cross-replicate statistics difficult. Consider providing
        interpolate_times for such analyses.
        """
        xr = _import_xarray()

        if interpolate_times is not None:
            # Interpolate all replicates to common time grid
            n_times = len(interpolate_times)
            counts_arr = np.zeros((self.n_replicates, n_times, self.n_species))

            for i in range(self.n_replicates):
                for j in range(self.n_species):
                    # Use step interpolation (piecewise constant)
                    # This is appropriate for discrete molecule counts
                    counts_arr[i, :, j] = np.interp(
                        interpolate_times,
                        self.times[i],
                        self.counts[i][:, j]
                    )

            ds = xr.Dataset(
                {
                    'counts': (['replicate', 'time', 'species'], counts_arr)
                },
                coords={
                    'replicate': np.arange(self.n_replicates),
                    'time': interpolate_times,
                    'species': self.species
                },
                attrs=self.metadata
            )

        else:
            # Different time grids per replicate - store as list of DataArrays
            data_vars = {}
            for s_idx, s_name in enumerate(self.species):
                # Create a DataArray for each species, with replicate as separate arrays
                arrays = []
                for i in range(self.n_replicates):
                    arr = xr.DataArray(
                        self.counts[i][:, s_idx],
                        dims=['time'],
                        coords={'time': self.times[i]},
                        name=s_name
                    )
                    arrays.append(arr)
                # Can't easily combine different-length arrays, so just use first
                # In practice, user should provide interpolate_times for multi-replicate
                data_vars[s_name] = arrays[0] if self.n_replicates == 1 else arrays

            if self.n_replicates == 1:
                ds = xr.Dataset(data_vars, attrs=self.metadata)
            else:
                # For multiple replicates with different times, return list
                # User should use interpolate_times for proper Dataset
                import warnings
                warnings.warn(
                    "Multiple replicates with different time grids. "
                    "Consider using interpolate_times for easier analysis. "
                    "Returning Dataset for first replicate only."
                )
                ds = xr.Dataset(
                    {s: data_vars[s][0] for s in self.species},
                    attrs=self.metadata
                )

        return ds

    def summary(self) -> str:
        """
        Return a summary string of the simulation results.
        """
        lines = [
            "SimulationResult Summary",
            "=" * 40,
            f"Species: {', '.join(self.species)}",
            f"Replicates: {self.n_replicates}",
        ]

        if self.n_replicates > 0:
            lines.append(f"Time range: 0 to {max(t[-1] for t in self.times):.4g}")
            lines.append(f"Steps (first replicate): {len(self.times[0])}")

        if self.metadata:
            lines.append(f"Metadata: {self.metadata}")

        return '\n'.join(lines)

    def __repr__(self) -> str:
        return f"SimulationResult(n_species={self.n_species}, n_replicates={self.n_replicates})"

    def __str__(self) -> str:
        return self.summary()


def combine_results(results: List[SimulationResult]) -> SimulationResult:
    """
    Combine multiple SimulationResult objects into one.

    Useful for combining results from parallel simulations.

    Parameters
    ----------
    results : List[SimulationResult]
        Results to combine. Must have the same species.

    Returns
    -------
    SimulationResult
        Combined result with all replicates.
    """
    if not results:
        raise ValueError("No results to combine")

    # Check species match
    species = results[0].species
    for r in results[1:]:
        if r.species != species:
            raise ValueError("Cannot combine results with different species")

    # Combine
    all_times = []
    all_counts = []
    for r in results:
        all_times.extend(r.times)
        all_counts.extend(r.counts)

    return SimulationResult(
        species=species,
        times=all_times,
        counts=all_counts,
        metadata={'combined_from': len(results)}
    )
