"""Public API surface for linear-solver and data utilities."""

from .gmres_solver import GMRESResult, run_gmres, summarize_history
from .rhs import load_rhs
from .suite_sparse import (
    DEFAULT_BASE_URL,
    MatrixBundle,
    SuiteSparseDataError,
    ensure_matrix_file,
    load_matrix,
)

__all__ = [
    "DEFAULT_BASE_URL",
    "MatrixBundle",
    "SuiteSparseDataError",
    "ensure_matrix_file",
    "load_matrix",
    "load_rhs",
    "GMRESResult",
    "run_gmres",
    "summarize_history",
]
