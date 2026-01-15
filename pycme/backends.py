"""
Backend selection for pycme.

This module handles runtime selection between NumPy (CPU) and CuPy (GPU)
backends. The same simulation code can run on either backend by using
the array module abstraction.

Usage
-----
>>> xp = get_array_module('auto')  # Returns numpy or cupy
>>> arr = xp.array([1, 2, 3])      # Works with either backend
"""

import numpy as np
from typing import Literal, Union

# Try to import CuPy
try:
    import cupy as cp
    GPU_AVAILABLE = True
except ImportError:
    cp = None
    GPU_AVAILABLE = False


BackendType = Literal['auto', 'cpu', 'gpu']


def get_array_module(backend: BackendType = 'auto'):
    """
    Get the array module (numpy or cupy) based on backend selection.

    Parameters
    ----------
    backend : {'auto', 'cpu', 'gpu'}
        Backend selection:
        - 'auto': Use GPU if CuPy is available, else CPU
        - 'cpu': Force NumPy (always available)
        - 'gpu': Force CuPy (raises error if unavailable)

    Returns
    -------
    module
        Either numpy or cupy module.

    Raises
    ------
    RuntimeError
        If 'gpu' is requested but CuPy is not installed.

    Examples
    --------
    >>> xp = get_array_module('auto')
    >>> counts = xp.array([100, 50, 0])
    >>> xp.sum(counts)
    150
    """
    if backend == 'auto':
        return cp if GPU_AVAILABLE else np
    elif backend == 'gpu':
        if not GPU_AVAILABLE:
            raise RuntimeError(
                "GPU backend requested but CuPy is not installed.\n"
                "Install with: pip install cupy-cuda11x  (or cupy-cuda12x)\n"
                "Or use backend='cpu' for NumPy-based simulation."
            )
        return cp
    elif backend == 'cpu':
        return np
    else:
        raise ValueError(f"Unknown backend '{backend}'. Use 'auto', 'cpu', or 'gpu'.")


def get_backend_name(backend: BackendType = 'auto') -> str:
    """
    Get the name of the backend that will be used.

    Parameters
    ----------
    backend : {'auto', 'cpu', 'gpu'}
        Backend selection.

    Returns
    -------
    str
        'numpy' or 'cupy'
    """
    if backend == 'auto':
        return 'cupy' if GPU_AVAILABLE else 'numpy'
    elif backend == 'gpu':
        return 'cupy'
    else:
        return 'numpy'


def is_gpu_available() -> bool:
    """
    Check if GPU backend (CuPy) is available.

    Returns
    -------
    bool
        True if CuPy is installed and a CUDA GPU is accessible.
    """
    return GPU_AVAILABLE


def to_numpy(arr) -> np.ndarray:
    """
    Convert an array to NumPy, regardless of backend.

    Parameters
    ----------
    arr : array-like
        NumPy array or CuPy array.

    Returns
    -------
    numpy.ndarray
        NumPy array (copied from GPU if necessary).
    """
    if GPU_AVAILABLE and isinstance(arr, cp.ndarray):
        return cp.asnumpy(arr)
    return np.asarray(arr)


def get_random_generator(backend: BackendType = 'auto', seed: int = None):
    """
    Get a random number generator for the specified backend.

    Parameters
    ----------
    backend : {'auto', 'cpu', 'gpu'}
        Backend selection.
    seed : int, optional
        Random seed for reproducibility.

    Returns
    -------
    Generator
        NumPy or CuPy random generator.
    """
    xp = get_array_module(backend)

    if xp is np:
        return np.random.default_rng(seed)
    else:
        # CuPy random generator
        if seed is not None:
            cp.random.seed(seed)
        return cp.random


def print_backend_info():
    """Print information about available backends."""
    print("pycme Backend Information")
    print("=" * 40)
    print(f"NumPy version: {np.__version__}")
    print(f"NumPy available: Yes (always)")

    if GPU_AVAILABLE:
        print(f"CuPy version: {cp.__version__}")
        print(f"CuPy available: Yes")
        try:
            device = cp.cuda.Device()
            print(f"GPU device: {device.id}")
            props = cp.cuda.runtime.getDeviceProperties(device.id)
            print(f"GPU name: {props['name'].decode()}")
            mem = device.mem_info
            print(f"GPU memory: {mem[1] / 1e9:.1f} GB total, {mem[0] / 1e9:.1f} GB free")
        except Exception as e:
            print(f"GPU info error: {e}")
    else:
        print("CuPy available: No")
        print("  Install with: pip install cupy-cuda11x (or cupy-cuda12x)")
