from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.monte_carlo import load_results, run_monte_carlo, save_results
from rlwe_core.params import RLWEParams
from rlwe_core.theory import k_max_analytical, predict_add_plain


def _plot_comparison(div_res, nondiv_res, out_dir: Path) -> None:
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2))

    div_pred = predict_add_plain(div_res.params, div_res.max_k)
    k = div_res.k

    # Left panel: Std dev growth
    ax = axes[0]
    ax.plot(
        k,
        div_pred.std_theory,
        "-",
        lw=2.0,
        color="#2ca02c",
        label="Theory (t | q, q=5100)",
    )
    ax.plot(
        k[::10],
        div_res.emp_std[::10],
        "s",
        ms=4.5,
        color="#2ca02c",
        label="Empirical (t | q, q=5100)",
    )

    if nondiv_res is not None:
        nondiv_pred = predict_add_plain(nondiv_res.params, nondiv_res.max_k)
        ax.plot(
            nondiv_res.k,
            nondiv_pred.std_theory,
            "-",
            lw=2.0,
            color="#1f77b4",
            label="Theory (t nmid q, q=5116)",
        )
        ax.plot(
            nondiv_res.k[::10],
            nondiv_res.emp_std[::10],
            "o",
            ms=4.0,
            color="#d62728",
            label="Empirical (t nmid q, q=5116)",
        )

    ax.axhline(
        div_res.params.tau,
        color="black",
        ls=":",
        lw=1.3,
        label=r"Boundary $\tau \approx 150$",
    )
    ax.set_title("Ct + Pt Error Std. Dev.: Dividing vs. Non-Dividing")
    ax.set_xlabel("Operation depth k")
    ax.set_ylabel(r"Coefficient std. dev. $\sigma_k$")
    ax.legend(loc="best", fontsize=8.5)

    # Right panel: DFR comparison
    ax = axes[1]
    ax.plot(
        k, div_pred.dfr_indep, "-", lw=2.0, color="#2ca02c", label="Theory DFR (t | q)"
    )
    ax.plot(
        k[::10],
        div_res.emp_dfr[::10],
        "s",
        ms=4.5,
        color="#2ca02c",
        label="Empirical DFR (t | q)",
    )

    if nondiv_res is not None:
        nondiv_pred = predict_add_plain(nondiv_res.params, nondiv_res.max_k)
        ax.plot(
            nondiv_res.k,
            nondiv_pred.dfr_indep,
            "-",
            lw=2.0,
            color="#1f77b4",
            label="Theory DFR (t nmid q)",
        )
        ax.plot(
            nondiv_res.k[::10],
            nondiv_res.emp_dfr[::10],
            "o",
            ms=4.0,
            color="#d62728",
            label="Empirical DFR (t nmid q)",
        )

    ax.set_ylim(-0.04, 1.05)
    ax.set_title("Ct + Pt Decryption Failure Rate (DFR)")
    ax.set_xlabel("Operation depth k")
    ax.set_ylabel("DFR")
    ax.legend(loc="best", fontsize=8.5)

    fig.suptitle(
        r"Effect of $t \mid q$ vs. $t \nmid q$ on Ciphertext + Plaintext ($\Delta = 300$, $t = 17$)",
        fontweight="bold",
    )
    fig.tight_layout()

    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / "fig_add_plain_dividing.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "fig_add_plain_dividing.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    # 5100 = 300 * 17 -> exact same Delta = 300 as q = 5116, but r_t(q) = 0
    params = RLWEParams(n=256, q=5100, t=17, sigma=3.2)
    print(f"Running dividing Ct + Pt: {params.summary()}")

    div_res = run_monte_carlo(
        op_name="add_plain",
        params=params,
        max_k=200,
        n_trials=1000,
        seed=505,
        progress=True,
    )

    out_json = _PROJECT_ROOT / "results" / "add_plain_dividing.json"
    save_results({"add_plain_dividing": div_res}, out_json)

    k_th_50 = k_max_analytical("add_plain", params, target_dfr=0.50)
    print(f"\nSaved dividing results to {out_json}")
    print(
        f"Std dev at k=0: {div_res.emp_std[0]:.4f} | at k=200: {div_res.emp_std[-1]:.4f}"
    )
    print(f"Total failures across all steps: {int(np.sum(div_res.n_failures))}")
    print(
        f"Theoretical k_max: {k_th_50} | Empirical k_max(50%): {div_res.emp_k_max(0.50)}"
    )

    main_json = _PROJECT_ROOT / "results" / "simulation_results.json"
    nondiv_res = (
        load_results(main_json).get("add_plain") if main_json.exists() else None
    )
    fig_dir = _PROJECT_ROOT / "figures"
    _plot_comparison(div_res, nondiv_res, fig_dir)
    print(f"Saved comparison figure to {fig_dir / 'fig_add_plain_dividing.png'}")


if __name__ == "__main__":
    main()
