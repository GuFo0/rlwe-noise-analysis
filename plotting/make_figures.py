from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.monte_carlo import SimulationResult, load_results
from rlwe_core.theory import OperationPrediction, k_max_from_dfr, predict_operation

_OP_TITLES = {
    "add_plain": "1. Ciphertext + Plaintext (Ct + Pt)",
    "add_ct": "2. Ciphertext + Ciphertext (Ct + Ct)",
    "mul_plain": "3. Ciphertext x Plaintext (Ct x Pt)",
    "mul_ct": "4. Ciphertext x Ciphertext (Ct x Ct)",
}

_OP_ORDER = ("add_plain", "add_ct", "mul_plain", "mul_ct")


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "legend.fontsize": 8.5,
            "figure.titlesize": 13,
            "axes.grid": True,
            "grid.alpha": 0.3,
        }
    )


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_std_growth(
    results: dict[str, SimulationResult],
    preds: dict[str, OperationPrediction],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    for ax, op in zip(axes.flat, _OP_ORDER):
        res, pred = results[op], preds[op]
        k = res.k
        # Mask points heavily wrapped modulo q (> 0.4 * q) so wrap artifact does not mislead log plot
        unwrapped = res.emp_max_median < 0.4 * float(res.params.q)

        ax.plot(
            k,
            pred.std_theory,
            "-",
            lw=2.0,
            color="#1f77b4",
            label="Theory std (spectral)" if op == "mul_ct" else "Theory std",
        )
        if pred.std_naive is not None:
            ax.plot(
                k,
                pred.std_naive,
                "--",
                lw=1.7,
                color="#ff7f0e",
                label="Naive independence std",
            )

        ax.plot(
            k[unwrapped],
            res.emp_std[unwrapped],
            "o",
            ms=4.0,
            color="#d62728",
            alpha=0.85,
            label="Empirical std (Monte Carlo)",
        )
        ax.axhline(
            res.params.tau,
            color="black",
            ls=":",
            lw=1.3,
            label=r"Boundary $\tau = q/(2t)$",
        )

        if op in ("mul_plain", "mul_ct"):
            ax.set_yscale("log")
        ax.set_title(
            f"{_OP_TITLES[op]}\n(n={res.params.n}, t={res.params.t}, r_t(q)={res.params.r_t_q})"
        )
        ax.set_xlabel("Operation depth k")
        ax.set_ylabel(r"Coefficient std. dev. $\sigma_k$")
        ax.legend(loc="best")

    fig.suptitle(
        "Error Standard Deviation Growth: Theory vs. Monte Carlo", fontweight="bold"
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_std_growth")


def plot_max_norm_vs_threshold(
    results: dict[str, SimulationResult],
    preds: dict[str, OperationPrediction],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    for ax, op in zip(axes.flat, _OP_ORDER):
        res, pred = results[op], preds[op]
        k = res.k

        ax.fill_between(
            k,
            res.emp_max_q05,
            res.emp_max_q95,
            color="#1f77b4",
            alpha=0.20,
            label="Empirical 5%–95% band",
        )
        ax.plot(
            k,
            res.emp_max_median,
            "o-",
            ms=3.0,
            lw=1.4,
            color="#1f77b4",
            label=r"Empirical median $\|v_{\mathrm{dec},k}\|_\infty$",
        )
        ax.plot(
            k,
            pred.median_max_norm,
            "--",
            lw=1.8,
            color="#2ca02c",
            label="Theory median max norm",
        )
        ax.plot(
            k,
            pred.worst_case,
            "-.",
            lw=1.4,
            color="#7f7f7f",
            label="Worst-case bound (FV12)",
        )
        ax.axhline(
            res.params.tau,
            color="#d62728",
            ls="--",
            lw=1.6,
            label=r"Failure threshold $\tau$",
        )
        ax.axhline(
            0.5 * float(res.params.q),
            color="#9467bd",
            ls=":",
            lw=1.1,
            label="Mod-q wrap limit (q/2)",
        )

        if op in ("mul_plain", "mul_ct"):
            ax.set_yscale("log")
        ax.set_title(_OP_TITLES[op])
        ax.set_xlabel("Operation depth k")
        ax.set_ylabel(r"Max decryption error $\|v_{\mathrm{dec},k}\|_\infty$")
        ax.legend(loc="best")

    fig.suptitle(
        r"Maximum Error $\|v_{\mathrm{dec},k}\|_\infty$ vs. Decryption Boundary $\tau$",
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_max_norm_vs_threshold")


def plot_dfr_curves(
    results: dict[str, SimulationResult],
    preds: dict[str, OperationPrediction],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    for ax, op in zip(axes.flat, _OP_ORDER):
        res, pred = results[op], preds[op]
        k = res.k
        yerr_low = np.clip(res.emp_dfr - res.dfr_ci_low, 0.0, None)
        yerr_high = np.clip(res.dfr_ci_high - res.emp_dfr, 0.0, None)

        ax.plot(
            k,
            pred.dfr_indep,
            "-",
            lw=2.0,
            color="#1f77b4",
            label=r"Theory $\mathrm{DFR}_{\mathrm{indep}}(k)$",
        )
        ax.plot(k, pred.dfr_union, "--", lw=1.5, color="#ff7f0e", label="Union bound")
        ax.errorbar(
            k,
            res.emp_dfr,
            yerr=[yerr_low, yerr_high],
            fmt="o",
            ms=3.8,
            capsize=2.5,
            lw=1.0,
            color="#d62728",
            label="Empirical DFR (95% Wilson CI)",
        )

        th_50 = k_max_from_dfr(pred.dfr_indep, 0.50)
        emp_50 = res.emp_k_max(0.50)
        if th_50 is not None:
            ax.axvline(
                th_50,
                color="#1f77b4",
                ls=":",
                lw=1.3,
                label=f"Theory k_max(50%) = {th_50}",
            )
        if emp_50 is not None:
            ax.axvline(
                emp_50,
                color="#d62728",
                ls="-.",
                lw=1.3,
                label=f"Empirical k_max(50%) = {emp_50}",
            )

        ax.set_ylim(-0.04, 1.05)
        ax.set_title(_OP_TITLES[op])
        ax.set_xlabel("Operation depth k")
        ax.set_ylabel("Decryption Failure Rate (DFR)")
        ax.legend(loc="best")

    fig.suptitle("Decryption Failure Rate (DFR) and Max Safe Depth", fontweight="bold")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig_dfr_curves")


def main() -> None:
    _configure_style()
    results_path = _PROJECT_ROOT / "results" / "simulation_results.json"
    out_dir = _PROJECT_ROOT / "figures"

    results = load_results(results_path)
    preds = {
        op: predict_operation(op, res.params, res.max_k) for op, res in results.items()
    }

    plot_std_growth(results, preds, out_dir)
    plot_max_norm_vs_threshold(results, preds, out_dir)
    plot_dfr_curves(results, preds, out_dir)
    print(f"Generated figures in {out_dir}")


if __name__ == "__main__":
    main()
