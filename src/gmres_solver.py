"""Restarted GMRES baseline (no preconditioning) using SciPy."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import gmres as scipy_gmres

try:  # Support running both as a package module and as a script.
    from .suite_sparse import MatrixBundle
except ImportError:  # pragma: no cover - fallback for ``python gmres_solver.py``.
    from suite_sparse import MatrixBundle  # type: ignore


@dataclass
class GMRESResult:
    """Summary of a GMRES solve with residual history."""

    solution: np.ndarray
    info: int
    residual_history: List[Tuple[int, float]]

    @property
    def converged(self) -> bool:
        return self.info == 0

    @property
    def final_residual(self) -> float:
        return self.residual_history[-1][1] if self.residual_history else float("nan")


def run_gmres(
    A: csr_matrix,
    b: np.ndarray,
    *,
    restart: int = 25,
    rtol: float = 1e-5,
    atol: float = 0,
    maxiter: Optional[int] = None,
) -> GMRESResult:
    """Run restarted GMRES and record per-iteration residual norms."""

    residuals: List[float] = []

    def _callback(value) -> None:
        residuals.append(float(value))
        

    solver_kwargs = dict(
        A=A,
        b=b,
        restart=restart,
        rtol=rtol,
        atol=atol,
        maxiter=maxiter,
        callback=_callback,
    )

    x, info = scipy_gmres(callback_type="pr_norm", **solver_kwargs)
    history = [(0, float(np.linalg.norm(b)))]
    history.extend((idx, val) for idx, val in enumerate(residuals, start=1))
    return GMRESResult(solution=x, info=info, residual_history=history)


def summarize_history(history: Sequence[Tuple[int, float]]) -> str:
    """Format iteration/residual pairs for quick inspection."""
    print(len(history))

    lines = ["iter,residual"]
    lines.extend(f"{it},{res:.4e}" for it, res in history)
    return "\n".join(lines)


def plot_residual_history(
    history: Iterable[Tuple[int, float]] | GMRESResult,
    *,
    normalize: bool = True,
    title: Optional[str] = None,
    label: Optional[str] = None,
    savepath: Optional[str] = None,
    show: bool = True,
):
    """Plot (relative) residuals vs iteration using Matplotlib."""

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - plotting is optional.
        raise RuntimeError("matplotlib is required for plotting residual history.") from exc

    if isinstance(history, GMRESResult):
        pairs = history.residual_history
        title = title or f"GMRES (restart result, info={history.info})"
    else:
        pairs = list(history)

    if not pairs:
        raise ValueError("Empty residual history; nothing to plot.")

    iters, residuals = zip(*pairs)
    values = np.asarray(residuals, dtype=float)
    if normalize and values[0] != 0:
        values = values / values[0]

    plt.figure(figsize=(12,8))
    plt.semilogy(iters, values, marker="o", ms=3, label=label or "GMRES")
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
        from .rhs import load_rhs
        from .suite_sparse import load_matrix
    except ImportError:  # pragma: no cover - script invocation.
        from rhs import load_rhs  # type: ignore
        from suite_sparse import load_matrix  # type: ignore

    group, name = "Grund", "poli3"
    bundle = load_matrix(group, name)
    rhs = load_rhs(group, name, matrix_shape=bundle.shape)

    restart = 10
    result = run_gmres(bundle.matrix, rhs, restart=restart)
    print(
        f"Converged={result.converged} iterations={len(result.residual_history)-1} "
        f"final_residual={result.final_residual:.3e}"
    )
    print(result.residual_history)
    print(summarize_history(result.residual_history))
    plot_residual_history(
        result,
        title=f"GMRES (restart={restart}) on {group}/{name}",
        savepath=None,
        normalize=False
    )

if __name__ == "__main__":
    _demo()
