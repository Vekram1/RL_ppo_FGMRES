"""Utilities for obtaining right-hand-side vectors for SuiteSparse problems."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import loadmat

try:
    from .suite_sparse import SuiteSparseDataError, ensure_matrix_file
except ImportError:  # pragma: no cover - support running as a script/module.
    from suite_sparse import SuiteSparseDataError, ensure_matrix_file  # type: ignore

DEFAULT_RANDOM_SEED = 0

def load_rhs(
    group: str,
    name: str,
    *,
    size: Optional[int] = None,
    matrix_shape: Optional[tuple[int, int]] = None,
    cache_root: Path | str = "../data",
    seed: Optional[int] = DEFAULT_RANDOM_SEED,
    force_random: bool = False,
) -> np.ndarray:
    """Return a right-hand-side vector for the given SuiteSparse problem."""
    inferred_size = matrix_shape[0] if matrix_shape is not None else size
    if inferred_size is None:
        raise ValueError("Provide either 'size' or 'matrix_shape' to determine vector length.")

    if not force_random:
        try:
            rhs = _load_rhs_from_problem(group, name, cache_root=cache_root)
            if rhs is not None:
                if rhs.shape[0] != inferred_size:
                    raise SuiteSparseDataError(
                        f"Loaded RHS length {rhs.shape[0]} does not match required {inferred_size}"
                    )
                return rhs
        except SuiteSparseDataError:
            pass

    rng_seed = DEFAULT_RANDOM_SEED
    rng = np.random.default_rng(rng_seed)

    return rng.standard_normal(inferred_size)


def _load_rhs_from_problem(
    group: str,
    name: str,
    *,
    cache_root: Path | str = "../data",
) -> Optional[np.ndarray]:
    """Attempt to read the stored RHS vector from the SuiteSparse ``Problem`` struct."""
    matrix_path = ensure_matrix_file(group, name, cache_root=cache_root, fmt="mat")
    matfile = loadmat(matrix_path)
    if "Problem" not in matfile:
        raise SuiteSparseDataError(f"No 'Problem' structure in {matrix_path}")

    problem = matfile["Problem"][0, 0]
    if "b" not in problem.dtype.names:
        raise SuiteSparseDataError(f"No RHS 'b' stored for {group}/{name}")

    vector = problem["b"]
    if vector is None or vector.size == 0:
        raise SuiteSparseDataError(f"Empty RHS vector for {group}/{name}")
    return np.asarray(vector).astype(np.float64).ravel()


__all__ = ["load_rhs"]
