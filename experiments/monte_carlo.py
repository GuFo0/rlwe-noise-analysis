from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.special import erfcinv

from rlwe_core.bfv import BFVScheme, _scale_plaintext
from rlwe_core.params import RLWEParams
from rlwe_core.ring import center_mod, negacyclic_mul, scale_and_round, sub_mod


def wilson_ci(
    successes: int, total: int, confidence: float = 0.95
) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 1.0
    if total <= 0:
        return 0.0, 1.0
    if not (0.0 < confidence < 1.0):
        raise ValueError(f"confidence must be in (0, 1), got {confidence}.")

    z = math.sqrt(2.0) * float(erfcinv(1.0 - confidence))
    z2 = z * z

    p_hat = successes / total
    denom = 1.0 + z2 / total
    center = (p_hat + z2 / (2.0 * total)) / denom
    half_width = (
        z * math.sqrt((p_hat * (1.0 - p_hat) + z2 / (4.0 * total)) / total)
    ) / denom
    return max(0.0, center - half_width), min(1.0, center + half_width)


@dataclass(frozen=True)
class SimulationResult:
    op_name: str
    params: RLWEParams
    max_k: int
    n_trials: int
    seed: int
    k: np.ndarray
    emp_std: np.ndarray
    emp_max_median: np.ndarray
    emp_max_q05: np.ndarray
    emp_max_q95: np.ndarray
    emp_dfr: np.ndarray
    dfr_ci_low: np.ndarray
    dfr_ci_high: np.ndarray
    n_failures: np.ndarray

    def emp_k_max(self, target_dfr: float = 0.01) -> int | None:
        valid = np.where(self.emp_dfr <= target_dfr)[0]
        if valid.size == 0:
            return None
        return int(valid[-1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "op_name": self.op_name,
            "params": {
                "n": self.params.n,
                "q": str(self.params.q),
                "t": self.params.t,
                "sigma": self.params.sigma,
                "worst_case_z": self.params.worst_case_z,
            },
            "max_k": self.max_k,
            "n_trials": self.n_trials,
            "seed": self.seed,
            "k": self.k.tolist(),
            "emp_std": self.emp_std.tolist(),
            "emp_max_median": self.emp_max_median.tolist(),
            "emp_max_q05": self.emp_max_q05.tolist(),
            "emp_max_q95": self.emp_max_q95.tolist(),
            "emp_dfr": self.emp_dfr.tolist(),
            "dfr_ci_low": self.dfr_ci_low.tolist(),
            "dfr_ci_high": self.dfr_ci_high.tolist(),
            "n_failures": self.n_failures.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulationResult:
        p_raw = data["params"]
        params = RLWEParams(
            n=int(p_raw["n"]),
            q=int(p_raw["q"]),
            t=int(p_raw["t"]),
            sigma=float(p_raw["sigma"]),
            worst_case_z=float(p_raw.get("worst_case_z", 6.0)),
        )
        return cls(
            op_name=data["op_name"],
            params=params,
            max_k=int(data["max_k"]),
            n_trials=int(data["n_trials"]),
            seed=int(data["seed"]),
            k=np.array(data["k"], dtype=np.int64),
            emp_std=np.array(data["emp_std"], dtype=np.float64),
            emp_max_median=np.array(data["emp_max_median"], dtype=np.float64),
            emp_max_q05=np.array(data["emp_max_q05"], dtype=np.float64),
            emp_max_q95=np.array(data["emp_max_q95"], dtype=np.float64),
            emp_dfr=np.array(data["emp_dfr"], dtype=np.float64),
            dfr_ci_low=np.array(data["dfr_ci_low"], dtype=np.float64),
            dfr_ci_high=np.array(data["dfr_ci_high"], dtype=np.float64),
            n_failures=np.array(data["n_failures"], dtype=np.int64),
        )


def save_results(results: dict[str, SimulationResult], path: str | Path) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {name: res.to_dict() for name, res in results.items()}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_results(path: str | Path) -> dict[str, SimulationResult]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {name: SimulationResult.from_dict(val) for name, val in raw.items()}


def _measure_step(
    bfv: BFVScheme, ct, m_acc: np.ndarray, s: np.ndarray
) -> tuple[np.ndarray, bool]:
    """Single-pass evaluation returning (effective_decryption_error, failed)."""
    p = bfv.params
    cs = bfv.evaluate(ct, s)
    m_dec = center_mod(scale_and_round(cs, p.t, p.q), p.t)
    failed = not np.array_equal(m_dec, m_acc)

    delta_m = _scale_plaintext(m_acc, p.delta, p.b_m)
    v = sub_mod(cs, delta_m, p.q)

    if p.r_t_q == 0:
        err_dec = v.astype(np.float64)
    elif v.dtype != object and m_acc.dtype != object:
        v_max = max(abs(int(v.min())), abs(int(v.max())))
        if p.t * v_max + p.r_t_q * p.b_m <= (1 << 61):
            err_dec = v.astype(np.float64) - (p.r_t_q / float(p.t)) * m_acc.astype(
                np.float64
            )
        else:
            num = [int(vi) * p.t - p.r_t_q * int(mi) for vi, mi in zip(v, m_acc)]
            err_dec = np.array([val / float(p.t) for val in num], dtype=np.float64)
    else:
        num = [int(vi) * p.t - p.r_t_q * int(mi) for vi, mi in zip(v, m_acc)]
        err_dec = np.array([val / float(p.t) for val in num], dtype=np.float64)

    return err_dec, failed


def run_monte_carlo(
    op_name: str,
    params: RLWEParams,
    max_k: int,
    n_trials: int = 500,
    seed: int = 42,
    progress: bool = True,
) -> SimulationResult:
    valid_ops = ("add_plain", "add_ct", "mul_plain", "mul_ct")
    if op_name not in valid_ops:
        raise ValueError(f"op_name must be one of {valid_ops}, got {op_name!r}.")

    steps = max_k + 1
    sum_sq = np.zeros(steps, dtype=np.float64)
    max_norms = np.zeros((n_trials, steps), dtype=np.float64)
    failures = np.zeros(steps, dtype=np.int64)

    bfv = BFVScheme(params, seed=seed)
    report_every = max(1, n_trials // 5)

    for trial in range(n_trials):
        s = bfv.keygen()
        m_acc = bfv.sampler.uniform_ring(params.n, params.t)
        ct_acc = bfv.encrypt_sk(m_acc, s)

        err_0, fail_0 = _measure_step(bfv, ct_acc, m_acc, s)
        sum_sq[0] += float(np.sum(err_0 * err_0))
        max_norms[trial, 0] = float(np.max(np.abs(err_0)))
        if fail_0:
            failures[0] += 1

        for step in range(1, steps):
            m_new = bfv.sampler.uniform_ring(params.n, params.t)

            if op_name == "add_plain":
                ct_acc = bfv.add_plain(ct_acc, m_new)
                m_acc = center_mod(m_acc + m_new, params.t)
            elif op_name == "add_ct":
                ct_new = bfv.encrypt_sk(m_new, s)
                ct_acc = bfv.add(ct_acc, ct_new)
                m_acc = center_mod(m_acc + m_new, params.t)
            elif op_name == "mul_plain":
                ct_acc = bfv.mul_plain(ct_acc, m_new)
                m_acc = center_mod(negacyclic_mul(m_acc, m_new), params.t)
            elif op_name == "mul_ct":
                ct_new = bfv.encrypt_sk(m_new, s)
                ct_acc = bfv.mul(ct_acc, ct_new)
                m_acc = center_mod(negacyclic_mul(m_acc, m_new), params.t)

            err_k, fail_k = _measure_step(bfv, ct_acc, m_acc, s)
            sum_sq[step] += float(np.sum(err_k * err_k))
            max_norms[trial, step] = float(np.max(np.abs(err_k)))
            if fail_k:
                failures[step] += 1

        if progress and ((trial + 1) % report_every == 0 or trial + 1 == n_trials):
            print(f"[{op_name}] trial {trial + 1}/{n_trials}")

    emp_std = np.sqrt(sum_sq / (n_trials * params.n))
    emp_max_median = np.median(max_norms, axis=0)
    emp_max_q05 = np.quantile(max_norms, 0.05, axis=0)
    emp_max_q95 = np.quantile(max_norms, 0.95, axis=0)
    emp_dfr = failures / float(n_trials)

    ci_low = np.empty(steps, dtype=np.float64)
    ci_high = np.empty(steps, dtype=np.float64)
    for idx in range(steps):
        ci_low[idx], ci_high[idx] = wilson_ci(int(failures[idx]), n_trials)

    return SimulationResult(
        op_name=op_name,
        params=params,
        max_k=max_k,
        n_trials=n_trials,
        seed=seed,
        k=np.arange(steps, dtype=np.int64),
        emp_std=emp_std,
        emp_max_median=emp_max_median,
        emp_max_q05=emp_max_q05,
        emp_max_q95=emp_max_q95,
        emp_dfr=emp_dfr,
        dfr_ci_low=ci_low,
        dfr_ci_high=ci_high,
        n_failures=failures,
    )
