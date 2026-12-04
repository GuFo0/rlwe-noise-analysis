from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import erfc, erfcinv

from .distributions import RingSampler
from .params import RLWEParams


@dataclass(frozen=True)
class OperationPrediction:
    op_name: str
    k: np.ndarray
    std_theory: np.ndarray
    worst_case: np.ndarray
    median_max_norm: np.ndarray
    q05_max_norm: np.ndarray
    q95_max_norm: np.ndarray
    dfr_indep: np.ndarray
    dfr_union: np.ndarray
    std_naive: np.ndarray | None = None


def dfr_from_std(sigma_k: float, params: RLWEParams) -> tuple[float, float]:
    if sigma_k <= 0.0:
        return 0.0, 0.0

    t_over_sqrt2 = params.tau / (math.sqrt(2.0) * sigma_k)
    p_coeff = float(erfc(t_over_sqrt2))
    dfr_union = min(1.0, params.n * p_coeff)

    if p_coeff <= 0.0:
        return 0.0, 0.0
    if p_coeff >= 1.0:
        return 1.0, 1.0

    dfr_indep = -math.expm1(
        params.n * math.log1p(-p_coeff)
    )  # this remain valid also in CtxCt
    return min(1.0, max(0.0, dfr_indep)), dfr_union


def max_norm_quantile(
    sigma_k: float, params: RLWEParams, quantile: float = 0.5
) -> float:
    if sigma_k <= 0.0:
        return 0.0
    if not (0.0 < quantile < 1.0):
        raise ValueError(f"quantile must be in (0, 1), got {quantile}.")

    p_coeff = -math.expm1(math.log(quantile) / params.n)
    return float(math.sqrt(2.0) * sigma_k * erfcinv(p_coeff))


def _build_prediction(
    op_name: str,
    k_arr: np.ndarray,
    std_theory: np.ndarray,
    worst_case: np.ndarray,
    params: RLWEParams,
    std_naive: np.ndarray | None = None,
) -> OperationPrediction:
    m = len(k_arr)
    med = np.empty(m, dtype=np.float64)
    q05 = np.empty(m, dtype=np.float64)
    q95 = np.empty(m, dtype=np.float64)
    dfr_i = np.empty(m, dtype=np.float64)
    dfr_u = np.empty(m, dtype=np.float64)

    for idx, sig in enumerate(std_theory):
        s_val = float(sig)
        med[idx] = max_norm_quantile(s_val, params, 0.5)
        q05[idx] = max_norm_quantile(s_val, params, 0.05)
        q95[idx] = max_norm_quantile(s_val, params, 0.95)
        dfr_i[idx], dfr_u[idx] = dfr_from_std(s_val, params)

    return OperationPrediction(
        op_name=op_name,
        k=k_arr,
        std_theory=std_theory,
        worst_case=worst_case,
        median_max_norm=med,
        q05_max_norm=q05,
        q95_max_norm=q95,
        dfr_indep=dfr_i,
        dfr_union=dfr_u,
        std_naive=std_naive,
    )


def _dec_leak_var(params: RLWEParams) -> float:
    return ((params.r_t_q / float(params.t)) ** 2) * params.m_var


def _dec_leak_wc(params: RLWEParams) -> float:
    return (params.r_t_q * params.b_m) / float(params.t)


def predict_add_plain(params: RLWEParams, max_k: int) -> OperationPrediction:
    k = np.arange(0, max_k + 1, dtype=np.int64)
    c_r = _dec_leak_var(params)
    var_dec = (params.sigma_0**2) + (k + 1) * c_r
    std_theory = np.sqrt(var_dec)
    worst_case = params.b_error + k * float(params.r_t_q) + _dec_leak_wc(params)
    return _build_prediction("add_plain", k, std_theory, worst_case, params)


def predict_add_ct(params: RLWEParams, max_k: int) -> OperationPrediction:
    k = np.arange(0, max_k + 1, dtype=np.int64)
    c_r = _dec_leak_var(params)
    var_dec = (k + 1) * ((params.sigma_0**2) + c_r)
    std_theory = np.sqrt(var_dec)
    worst_case = (
        (k + 1) * params.b_error + k * float(params.r_t_q) + _dec_leak_wc(params)
    )
    return _build_prediction("add_ct", k, std_theory, worst_case, params)


def predict_mul_plain(params: RLWEParams, max_k: int) -> OperationPrediction:
    k = np.arange(0, max_k + 1, dtype=np.int64)
    n = float(params.n)
    alpha_pt = n * params.sigma_m2
    w_pt = (
        (float(params.r_t_q) ** 2) * n * (params.sigma_m2**2) / (float(params.t) ** 2)
    )
    c_r = _dec_leak_var(params)

    var_v = np.empty(max_k + 1, dtype=np.float64)
    worst_case = np.empty(max_k + 1, dtype=np.float64)

    var_v[0] = params.sigma_0**2
    wc_v = params.b_error
    wc_leak = _dec_leak_wc(params)
    worst_case[0] = wc_v + wc_leak

    b_m = float(params.b_m)
    r_step_wc = float(params.r_t_q) * n * (b_m**2) / float(params.t)

    for step in range(1, max_k + 1):
        var_v[step] = alpha_pt * var_v[step - 1] + w_pt
        wc_v = n * b_m * wc_v + r_step_wc
        worst_case[step] = wc_v + wc_leak

    std_theory = np.sqrt(var_v + c_r)
    return _build_prediction("mul_plain", k, std_theory, worst_case, params)


def predict_mul_ct(
    params: RLWEParams,
    max_k: int,
    n_key_samples: int = 256,
    seed: int = 0,
) -> OperationPrediction:
    k = np.arange(0, max_k + 1, dtype=np.int64)
    n = params.n
    t = float(params.t)
    q = float(params.q)
    r_t_q = float(params.r_t_q)
    sig0_sq = params.sigma_0**2
    c_r = _dec_leak_var(params)

    # Spectral key power |s(zeta_m)|^2 across odd 2n-th roots of unity via twisted FFT
    sampler = RingSampler(seed=seed)
    s_batch = np.stack([sampler.secret_binary(n) for _ in range(n_key_samples)], axis=0)
    twiddle = np.exp(1j * np.pi * np.arange(n) / n)
    s_freq = np.fft.fft(s_batch * twiddle, axis=1)
    lam = np.real(s_freq * np.conj(s_freq))

    p_0 = np.full((n_key_samples, n), n * sig0_sq, dtype=np.float64)
    p_prev = p_0.copy()
    r_fresh = (n / 12.0) * lam
    r_prev_sum = r_fresh.copy()
    lam_pow = lam.copy()
    round_sum = (n / 12.0) * (1.0 + lam)

    var_v_spec = np.empty(max_k + 1, dtype=np.float64)
    var_v_naive = np.empty(max_k + 1, dtype=np.float64)
    worst_case = np.empty(max_k + 1, dtype=np.float64)

    var_v_spec[0] = sig0_sq
    var_v_naive[0] = sig0_sq

    wc_v = params.b_error
    wc_leak = _dec_leak_wc(params)
    worst_case[0] = wc_v + wc_leak

    var_v_prev_naive = sig0_sq
    var_r_fresh_naive = n / 24.0
    s_norm2_naive = n / 2.0
    s_pow_naive = s_norm2_naive
    round_naive = (1.0 + s_norm2_naive) / 12.0

    b_m = float(params.b_m)
    b_0 = params.b_error
    s_l1_sum_wc = float(n)
    s_l1_pow_wc = float(n)
    norm_r_fresh_wc = 0.5 * n + 1.0
    round_s_wc_sum = 1.0 + float(n)

    for step in range(1, max_k + 1):
        # Spectral recursion (captures binary-key correlation & low-frequency growth)
        lam_pow = lam_pow * lam
        round_sum = round_sum + (n / 12.0) * lam_pow
        p_curr = (
            (t**2) * (r_prev_sum * p_0 + r_fresh * p_prev)
            + n * params.sigma_m2 * (p_0 + p_prev)
            + ((t / q) ** 2) * p_prev * p_0
            + (r_t_q**2)
            * (
                n * params.sigma_m2 * (r_prev_sum + r_fresh)
                + (n * params.sigma_m2) ** 2 / (t**2)
            )
            + round_sum
        )
        var_v_spec[step] = float(np.mean(p_curr) / n)
        p_prev = p_curr
        r_prev_sum = r_prev_sum + (n / 12.0) * lam_pow

        # Naive coefficient-independence recursion (textbook baseline)
        var_r_prev_naive = var_r_prev_naive if step > 1 else var_r_fresh_naive
        if step > 1:
            s_pow_naive *= n / 2.0
            var_r_prev_naive += s_pow_naive / 12.0
        round_naive += (s_pow_naive * (n / 2.0)) / 12.0

        var_v_curr_naive = (
            (t**2)
            * n
            * (var_r_prev_naive * sig0_sq + var_r_fresh_naive * var_v_prev_naive)
            + n * params.sigma_m2 * (sig0_sq + var_v_prev_naive)
            + ((t / q) ** 2) * n * var_v_prev_naive * sig0_sq
            + (r_t_q**2)
            * (
                n * params.sigma_m2 * (var_r_prev_naive + var_r_fresh_naive)
                + n * (params.sigma_m2**2) / (t**2)
            )
            + round_naive
        )
        var_v_naive[step] = var_v_curr_naive
        var_v_prev_naive = var_v_curr_naive

        # Worst-case FV12 bound
        norm_r_prev_wc = 0.5 * s_l1_sum_wc + 1.0
        s_l1_pow_wc *= n
        round_s_wc_sum += s_l1_pow_wc

        wc_v = (
            (t * norm_r_prev_wc + n * b_m) * b_0
            + (t * norm_r_fresh_wc + n * b_m) * wc_v
            + (t / q) * n * wc_v * b_0
            + r_t_q * (norm_r_prev_wc * b_m + norm_r_fresh_wc * b_m + (n * b_m**2) / t)
            + (r_t_q * float(params.delta) / q) * n * (b_m**2)
            + 0.5 * round_s_wc_sum
        )
        worst_case[step] = wc_v + wc_leak
        s_l1_sum_wc += s_l1_pow_wc

    std_theory = np.sqrt(var_v_spec + c_r)
    std_naive = np.sqrt(var_v_naive + c_r)
    return _build_prediction(
        "mul_ct", k, std_theory, worst_case, params, std_naive=std_naive
    )


def predict_operation(
    op_name: str, params: RLWEParams, max_k: int
) -> OperationPrediction:
    dispatch = {
        "add_plain": predict_add_plain,
        "add_ct": predict_add_ct,
        "mul_plain": predict_mul_plain,
        "mul_ct": predict_mul_ct,
    }
    if op_name not in dispatch:
        raise ValueError(
            f"Unknown op_name {op_name!r}. Expected one of {tuple(dispatch)}."
        )
    return dispatch[op_name](params, max_k)


def k_max_from_dfr(dfr_curve: np.ndarray, target_dfr: float) -> int | None:
    if not (0.0 < target_dfr < 1.0):
        raise ValueError(f"target_dfr must be in (0, 1), got {target_dfr}.")
    valid = np.where(dfr_curve <= target_dfr)[0]
    if valid.size == 0:
        return None
    return int(valid[-1])


def k_max_analytical(
    op_name: str, params: RLWEParams, target_dfr: float = 0.01
) -> float | None:
    sig_crit = params.sigma_crit(target_dfr)
    sig_crit_sq = sig_crit**2
    sig0_sq = params.sigma_0**2
    c_r = _dec_leak_var(params)

    if sig0_sq + c_r > sig_crit_sq:
        return None

    if op_name == "add_plain":
        if params.divides_exactly:
            return math.inf
        return float(math.floor((sig_crit_sq - sig0_sq) / c_r) - 1)

    if op_name == "add_ct":
        return float(math.floor(sig_crit_sq / (sig0_sq + c_r)) - 1)

    if op_name == "mul_plain":
        alpha_pt = float(params.n) * params.sigma_m2
        w_pt = (
            (float(params.r_t_q) ** 2)
            * float(params.n)
            * (params.sigma_m2**2)
            / (float(params.t) ** 2)
        )
        if alpha_pt <= 1.0 and w_pt == 0.0:
            return math.inf
        var_v = sig0_sq
        k = 0
        while var_v + c_r <= sig_crit_sq and k < 10_000:
            next_var = alpha_pt * var_v + w_pt
            if next_var + c_r > sig_crit_sq:
                break
            var_v = next_var
            k += 1
        return float(k)

    if op_name == "mul_ct":
        pred = predict_mul_ct(
            params, max_k=30
        )  # 30 is unreachable in theory, maybe remove it later with something more reliable
        res = k_max_from_dfr(pred.dfr_indep, target_dfr)
        return None if res is None else float(res)

    raise ValueError(f"Unknown op_name {op_name!r}.")
