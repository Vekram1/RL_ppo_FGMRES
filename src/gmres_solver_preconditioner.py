"""GMRES with fixed block-size QR preconditioning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres as scipy_gmres
from scipy.linalg import qr, solve_triangular

try:
    from .gmres_solver import GMRESResult, summarize_history
except ImportError:  # pragma: no cover - fallback for script execution.
    from gmres_solver import GMRESResult, summarize_history  # type: ignore


@dataclass
class BlockQR:
    start: int
    stop: int
    Q: np.ndarray
    R: np.ndarray

    def apply_inverse(self, vec: np.ndarray) -> np.ndarray:
        """Apply blockwise M^{-1} = R^{-1} Q^T."""
        block = vec[self.start : self.stop]
        if block.size == 0:
            return np.zeros_like(block)
        qtb = self.Q.T @ block
        z = solve_triangular(self.R, qtb, lower=False)
        return z


def partition_indices(n: int, block_size: int) -> List[Tuple[int, int]]:
    blocks = []
    for start in range(0, n, block_size):
        stop = min(start + block_size, n)
        blocks.append((start, stop))
    return blocks


def compute_block_qr_preconditioner(A: csr_matrix, block_size: int) -> List[BlockQR]:
    n = A.shape[0]
    if A.shape[0] != A.shape[1]:
        raise ValueError("Matrix must be square for block QR preconditioning.")
    blocks: List[BlockQR] = []
    for start, stop in partition_indices(n, block_size):
        block = A[start:stop, start:stop].toarray()
        if block.size == 0:
            continue
        Q, R = qr(block, mode="economic")
        blocks.append(BlockQR(start=start, stop=stop, Q=Q, R=R))
    return blocks


def build_linear_operator(blocks: Sequence[BlockQR], n: int) -> LinearOperator:
    def matvec(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x, dtype=np.float64)
        for block in blocks:
            out[block.start : block.stop] = block.apply_inverse(x)
        return out

    return LinearOperator((n, n), matvec=matvec, dtype=np.float64)


def run_gmres_block_qr(
    A: csr_matrix,
    b: np.ndarray,
    *,
    block_size: int = 15,
    restart: int = 50,
    rtol: float = 1e-5,
    atol: float = 0.0,
    maxiter: Optional[int] = None,
) -> GMRESResult:
    residuals: List[float] = []

    def _callback(value) -> None:
        residuals.append(float(value))

    blocks = compute_block_qr_preconditioner(A, block_size)
    M = build_linear_operator(blocks, A.shape[0])


    x, info = scipy_gmres(
        A=A,
        b=b,
        restart=restart,
        maxiter=maxiter,
        rtol=rtol,
        atol=atol,
        callback=_callback,
        callback_type="pr_norm",
        M=M,
    )

    history = [(0, float(np.linalg.norm(b)))]
    history.extend((idx, val) for idx, val in enumerate(residuals, start=1))
    return GMRESResult(solution=x, info=info, residual_history=history)


def plot_residual_history(
    history: Iterable[Tuple[int, float]] | GMRESResult,
    *,
    normalize: bool = True,
    title: Optional[str] = None,
    label: Optional[str] = None,
    savepath: Optional[str] = None,
    show: bool = True,
):
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for plotting residual history.") from exc

    if isinstance(history, GMRESResult):
        pairs = history.residual_history
        title = title or "GMRES residual history"
    else:
        pairs = list(history)

    if not pairs:
        raise ValueError("Empty residual history; nothing to plot.")

    iters, residuals = zip(*pairs)
    values = np.asarray(residuals, dtype=float)
    if normalize and values[0] != 0:
        values = values / values[0]

    plt.figure(figsize=(12, 8))
    plt.semilogy(iters, values, marker="o", ms=3, label=label or "GMRES (block QR)")
    plt.xlabel("Iteration")
    plt.ylabel("Relative residual" if normalize else "Residual")
    plt.title(title or "GMRES residual history")
    plt.grid(True, which="both", ls="--", alpha=0.5)
    if label:
        plt.legend()
    plt.tight_layout()

    if savepath:
        plt.savefig(savepath, dpi=150)
    if show:
        plt.show()
    else:
        plt.close()


def _demo() -> None:
    try:
        from .suite_sparse import load_matrix
        from .rhs import load_rhs
    except ImportError:  # pragma: no cover
        from suite_sparse import load_matrix  # type: ignore
        from rhs import load_rhs  # type: ignore

    group, name = "Grund", "poli3"
    bundle = load_matrix(group, name)
    rhs = load_rhs(group, name, matrix_shape=bundle.shape)

    block_size = 64
    result = run_gmres_block_qr(bundle.matrix, rhs, block_size=block_size, restart=10, maxiter=500)
    print(
        f"Converged={result.converged} iterations={len(result.residual_history)-1} "
        f"final_residual={result.final_residual:.3e}"
    )
    print(summarize_history(result.residual_history))
    try:
        plot_residual_history(
            result,
            title=f"Block-QR GMRES (block={block_size}) on {group}/{name}",
            show=True,
            normalize=False
        )
    except RuntimeError as exc:
        print(f"Plotting skipped: {exc}")


if __name__ == "__main__":
    _demo()
