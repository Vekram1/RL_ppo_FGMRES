"""Download and load matrices from the SuiteSparse Matrix Collection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Tuple

import numpy as np
import requests
from requests import Response
from scipy.io import loadmat, mmread
from scipy.sparse import csr_matrix

DEFAULT_BASE_URL = "https://suitesparse-collection-website.herokuapp.com/mat"


class SuiteSparseDataError(RuntimeError):
    """Raised when a SuiteSparse resource cannot be downloaded or parsed."""


@dataclass(frozen=True)
class MatrixBundle:
    """Container bundling a matrix with metadata."""

    group: str
    name: str
    path: Path
    format: str
    shape: Tuple[int, int]
    nnz: int
    matrix: csr_matrix


_SUPPORTED_FORMATS = ("mat", "mtx")


def ensure_matrix_file(
    group: str,
    name: str,
    *,
    fmt: str = "mat",
    cache_root: Path | str = "data",
    base_url: str = DEFAULT_BASE_URL,
    session: Optional[requests.Session] = None,
) -> Path:
    """Ensure that the requested SuiteSparse matrix file exists locally."""
    if fmt not in _SUPPORTED_FORMATS:
        raise ValueError(f"Unsupported format '{fmt}'. Expected one of {_SUPPORTED_FORMATS}.")

    cache_dir = Path(cache_root) / group / name
    cache_dir.mkdir(parents=True, exist_ok=True)
    target_path = cache_dir / f"{name}.{fmt}"
    if target_path.exists():
        return target_path

    url = f"{base_url}/{group}/{name}.{fmt}"
    try:
        _download_file(url, target_path, session=session)
    except requests.RequestException as exc:
        raise SuiteSparseDataError(f"Failed to download {url}: {exc}") from exc

    return target_path


def load_matrix(
    group: str,
    name: str,
    *,
    cache_root: Path | str = "../data",
    formats: Iterable[str] = _SUPPORTED_FORMATS,
) -> MatrixBundle:
    """Load a SuiteSparse matrix as CSR along with metadata."""
    tried_errors: list[str] = []
    for fmt in formats:
        try:
            path = ensure_matrix_file(group, name, fmt=fmt, cache_root=cache_root)
            matrix = _load_csr_from_path(path, fmt)
        except (SuiteSparseDataError, OSError, ValueError) as exc:
            tried_errors.append(f"{fmt}: {exc}")
            continue

        matrix = matrix.astype(np.float64)
        return MatrixBundle(
            group=group,
            name=name,
            path=path,
            format=fmt,
            shape=matrix.shape,
            nnz=int(matrix.nnz),
            matrix=matrix.tocsr(),
        )

    error_msg = "; ".join(tried_errors) or "unknown error"
    raise SuiteSparseDataError(
        f"Unable to load SuiteSparse matrix {group}/{name}. Attempts: {error_msg}"
    )


def _download_file(
    url: str,
    destination: Path,
    *,
    session: Optional[requests.Session] = None,
    chunk_size: int = 1 << 20,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    sess = session or requests.Session()
    response: Response = sess.get(url, stream=True, timeout=60)
    response.raise_for_status()
    with destination.open("wb") as fh:
        for chunk in response.iter_content(chunk_size=chunk_size):
            if chunk:
                fh.write(chunk)


def _load_csr_from_path(path: Path, fmt: str) -> csr_matrix:
    if fmt == "mat":
        return _load_from_mat(path)
    if fmt == "mtx":
        return _load_from_mtx(path)
    raise ValueError(f"Unsupported format '{fmt}'.")


def _load_from_mat(path: Path) -> csr_matrix:
    try:
        matfile = loadmat(path)
    except FileNotFoundError as exc:
        raise SuiteSparseDataError(f"Matrix file not found: {path}") from exc

    matrix = None
    if "Problem" in matfile:
        problem = matfile["Problem"][0, 0]
        if "A" in problem.dtype.names:
            matrix = problem["A"]
    if matrix is None and "A" in matfile:
        matrix = matfile["A"]
    if matrix is None:
        raise SuiteSparseDataError(f"No matrix 'A' stored in {path}")
    return csr_matrix(matrix)


def _load_from_mtx(path: Path) -> csr_matrix:
    try:
        matrix = mmread(path)
    except FileNotFoundError as exc:
        raise SuiteSparseDataError(f"Matrix file not found: {path}") from exc
    return csr_matrix(matrix)


__all__ = [
    "DEFAULT_BASE_URL",
    "MatrixBundle",
    "SuiteSparseDataError",
    "ensure_matrix_file",
    "load_matrix",
]


if __name__ == "__main__":
    print("Hello")
    load_matrix('Grund','poli3',cache_root=Path('../data'))
