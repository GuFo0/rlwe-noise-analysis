from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from experiments.monte_carlo import SimulationResult, run_monte_carlo, save_results
from rlwe_core.params import RLWEParams
from rlwe_core.theory import k_max_from_dfr, predict_operation


def _fmt_k(val: int | None) -> str:
    return "None" if val is None else str(val)


def main() -> None:
    # Operation-specific configurations (all non-dividing t nmid q regimes)
    configs = [
        ("add_plain", RLWEParams(n=256, q=5116, t=17, sigma=3.2), 200, 1000, 101),
        ("add_ct", RLWEParams(n=256, q=5116, t=17, sigma=3.2), 160, 1000, 202),
        ("mul_plain", RLWEParams(n=64, q=3_800_000, t=3, sigma=3.2), 7, 1000, 303),
        ("mul_ct", RLWEParams(n=128, q=(1 << 35) + 3, t=5, sigma=3.2), 4, 300, 404),
    ]

    results: dict[str, SimulationResult] = {}
    for op_name, params, max_k, n_trials, seed in configs:
        print(f"\n--- Running {op_name}: {params.summary()} ---")
        results[op_name] = run_monte_carlo(
            op_name=op_name,
            params=params,
            max_k=max_k,
            n_trials=n_trials,
            seed=seed,
            progress=True,
        )

    out_file = _PROJECT_ROOT / "results" / "simulation_results.json"
    save_results(results, out_file)
    print(f"\nSaved simulation outputs to {out_file}")

    print("\n=== Maximum Operational Depth Comparison (k_max) ===")
    header = (
        f"{'Operation':<12} | {'tau':>11} | "
        f"{'k_max(1%) Th':>12} | {'k_max(1%) Emp':>13} | "
        f"{'k_max(50%) Th':>13} | {'k_max(50%) Emp':>14}"
    )
    print(header)
    print("-" * len(header))

    for op_name, res in results.items():
        pred = predict_operation(op_name, res.params, res.max_k)
        th_01 = k_max_from_dfr(pred.dfr_indep, 0.01)
        emp_01 = res.emp_k_max(0.01)
        th_50 = k_max_from_dfr(pred.dfr_indep, 0.50)
        emp_50 = res.emp_k_max(0.50)
        print(
            f"{op_name:<12} | {res.params.tau:>11.2f} | "
            f"{_fmt_k(th_01):>12} | {_fmt_k(emp_01):>13} | "
            f"{_fmt_k(th_50):>13} | {_fmt_k(emp_50):>14}"
        )


if __name__ == "__main__":
    main()
