from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow running directly via `python tests/test_bfv_core.py` from any working directory
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from rlwe_core.bfv import BFVScheme
from rlwe_core.distributions import RingSampler
from rlwe_core.params import RLWEParams
from rlwe_core.ring import (
    center_mod,
    negacyclic_mul,
    negacyclic_mul_mod,
    scale_and_round,
)


def _expect_raises(exc_type: type[Exception], fn, *args, **kwargs) -> None:
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised.")


# ----------------------------------------------------------------------
# # 1. Parameters: validation, big-int precision, and tiny-DFR stability
# ----------------------------------------------------------------------
def test_params_validation_and_bigint() -> None:
    # Non-power-of-two n and q <= t must be rejected
    _expect_raises(ValueError, RLWEParams, n=6, q=100, t=5)
    _expect_raises(ValueError, RLWEParams, n=8, q=5, t=5)

    # Big modulus (> 2^53) where float division q/t would lose low-order bits
    q_big = (1 << 65) + 1  # 2^65 mod 5 == 2, so (2^65 + 1) mod 5 == 3
    p = RLWEParams(n=64, q=q_big, t=5)
    assert p.delta == q_big // 5
    assert p.r_t_q == 3
    assert p.divides_exactly is False

    # Very small target DFR must not underflow to 0.0 or explode to inf
    sig_tiny = p.sigma_crit(1e-20)
    assert np.isfinite(sig_tiny) and sig_tiny > 0.0
    assert p.sigma_crit(0.01) < p.sigma_crit(0.5)


# ----------------------------------------------------------------------
# # 2. Ring math: centered mod boundaries and negacyclic wrap (x^n = -1)
# ----------------------------------------------------------------------
def test_ring_center_mod_and_negacyclic_wrap() -> None:
    arr = np.array([-3, -2, -1, 0, 1, 2, 3, 4], dtype=np.int64)

    # Even modulus 4 -> (-2, 2] = {-1, 0, 1, 2}
    assert np.array_equal(
        center_mod(arr, 4), np.array([1, 2, -1, 0, 1, 2, -1, 0])
    )  # Odd modulus 5 -> (-2.5, 2.5] = {-2, -1, 0, 1, 2}
    assert np.array_equal(center_mod(arr, 5), np.array([2, -2, -1, 0, 1, 2, -2, -1]))

    # In Z[x]/(x^4 + 1): x^3 * x = x^4 = -1
    x3 = np.array([0, 0, 0, 1], dtype=np.int64)
    x1 = np.array([0, 1, 0, 0], dtype=np.int64)
    assert np.array_equal(negacyclic_mul(x3, x1), np.array([-1, 0, 0, 0]))


# ----------------------------------------------------------------------
# # 3. Ring math: algebraic laws, overflow fallback, and exact rounding
# ----------------------------------------------------------------------
def _naive_negacyclic_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Reference O(n^2) pure-Python big-int negacyclic multiplication."""
    n = len(a)
    out = [0] * n
    for i in range(n):
        ai = int(a[i])
        for j in range(n):
            idx = i + j
            if idx < n:
                out[idx] += ai * int(b[j])
            else:
                out[idx - n] -= ai * int(b[j])
    return np.array(out, dtype=object)


def test_ring_identities_and_bigint_overflow() -> None:
    sampler = RingSampler(seed=7)
    n, q_small = 32, 1009
    a = sampler.uniform_ring(n, q_small)
    b = sampler.uniform_ring(n, q_small)
    c = sampler.uniform_ring(n, q_small)

    assert np.array_equal(
        negacyclic_mul_mod(a, b, q_small), negacyclic_mul_mod(b, a, q_small)
    )
    lhs = negacyclic_mul_mod(a, center_mod(b + c, q_small), q_small)
    rhs = center_mod(
        negacyclic_mul_mod(a, b, q_small) + negacyclic_mul_mod(a, c, q_small), q_small
    )
    assert np.array_equal(lhs, rhs)

    # Big-int fallback check: products reach ~ n * q^2 ~ 2^93, far beyond int64
    q_med = (1 << 45) + 3
    a_big = sampler.uniform_ring(n, q_med)
    b_big = sampler.uniform_ring(n, q_med)
    prod = negacyclic_mul(a_big, b_big)
    ref = _naive_negacyclic_mul(a_big, b_big)
    assert [int(x) for x in prod] == [int(x) for x in ref]

    # Basic symmetric rounding check
    vals = np.array([10, -10, 5, -5], dtype=np.int64)
    assert np.array_equal(
        scale_and_round(vals, num=1, den=10), np.array([1, -1, 1, -1])
    )

    # Exact rounding above float64 precision (2^53): single-bit boundary at 2^70
    q_huge = (1 << 70) + 7
    k = 123456789
    below_half = q_huge * k + (q_huge // 2)  # fraction = k + 0.4999... -> rounds to k
    above_half = (
        q_huge * k + (q_huge // 2) + 1
    )  # fraction = k + 0.5000... -> rounds to k + 1
    rounded = scale_and_round(
        np.array([below_half, above_half], dtype=object), num=1, den=q_huge
    )
    assert [int(x) for x in rounded] == [k, k + 1]


# ----------------------------------------------------------------------
# # 4. Distributions: seed determinism, intervals, and empirical moments
# ----------------------------------------------------------------------
def test_distributions() -> None:
    s1 = RingSampler(seed=42)
    s2 = RingSampler(seed=42)

    assert np.array_equal(s1.secret_binary(128), s2.secret_binary(128))
    assert np.array_equal(s1.uniform_ring(128, 1024), s2.uniform_ring(128, 1024))
    assert np.array_equal(
        s1.uniform_ring(32, (1 << 65) + 1),
        s2.uniform_ring(32, (1 << 65) + 1),
    )
    assert np.array_equal(
        s1.discrete_gaussian(128, input_sigma=3.2, tail_mult=10.0),
        s2.discrete_gaussian(128, input_sigma=3.2, tail_mult=10.0),
    )

    # Check exact coefficient support sets and moments
    sec = s1.secret_binary(10_000)
    assert set(np.unique(sec)).issubset({0, 1})
    assert 0.45 < float(np.mean(sec)) < 0.55

    u_even = s1.uniform_ring(10_000, 4)
    assert set(np.unique(u_even)).issubset({-1, 0, 1, 2})
    assert 0.40 < float(np.mean(u_even)) < 0.60

    u_odd = s1.uniform_ring(10_000, 5)
    assert set(np.unique(u_odd)).issubset({-2, -1, 0, 1, 2})
    assert -0.10 < float(np.mean(u_odd)) < 0.10

    gauss = s1.discrete_gaussian(50_000, input_sigma=3.2, tail_mult=10.0)
    assert 3.05 < float(np.std(gauss)) < 3.35
    assert -0.10 < float(np.mean(gauss)) < 0.10


# ----------------------------------------------------------------------
# # 5. BFV: fresh encrypt/decrypt & exact failure boundary verification
# ----------------------------------------------------------------------
def test_bfv_encrypt_decrypt_and_boundary() -> None:
    for q in (1024, (1 << 65) + 1):
        params = RLWEParams(n=64, q=q, t=5, sigma=3.2)
        bfv = BFVScheme(params, seed=99)
        s = bfv.keygen()

        for _ in range(10):
            m = bfv.sampler.uniform_ring(params.n, params.t)
            ct = bfv.encrypt_sk(m, s)
            assert np.array_equal(bfv.decrypt(ct, s), m)
            v = bfv.critical_noise(ct, m, s)
            v_max = max(abs(int(v.min())), abs(int(v.max())))
            assert v_max < 8.0 * params.sigma

    # Boundary check: accumulate Ct + Ct under tiny q so noise crosses tau cleanly
    p_small = RLWEParams(n=64, q=256, t=5, sigma=3.2)  # tau = 25.6, q/2 = 128
    bfv_small = BFVScheme(p_small, seed=123)
    s = bfv_small.keygen()
    m_acc = bfv_small.sampler.uniform_ring(p_small.n, p_small.t)
    ct_acc = bfv_small.encrypt_sk(m_acc, s)

    saw_success = False
    saw_failure = False
    for _ in range(35):
        m_new = bfv_small.sampler.uniform_ring(p_small.n, p_small.t)
        ct_new = bfv_small.encrypt_sk(m_new, s)
        ct_acc = bfv_small.add(ct_acc, ct_new)
        m_acc = center_mod(m_acc + m_new, p_small.t)

        err_dec = bfv_small.effective_decryption_error(ct_acc, m_acc, s)
        max_err = float(np.max(np.abs(err_dec)))
        decrypted_ok = np.array_equal(bfv_small.decrypt(ct_acc, s), m_acc)

        if max_err < p_small.tau - 1e-12:
            assert decrypted_ok, (
                f"Expected success when max_err={max_err} < tau={p_small.tau}"
            )
            saw_success = True
        elif max_err > p_small.tau + 1e-12:
            assert not decrypted_ok, (
                f"Expected failure when max_err={max_err} > tau={p_small.tau}"
            )
            saw_failure = True

    assert saw_success and saw_failure


# ----------------------------------------------------------------------
# # 6. BFV: correctness of all 4 homomorphic operations (small & big q)
# ----------------------------------------------------------------------
def test_bfv_four_operations() -> None:
    # 6a. Ct + Pt: t | q gives zero added noise; t nmid q bounds noise step by r_t(q)
    for q, exact_zero_noise in ((1000, True), (1004, False)):
        p = RLWEParams(n=64, q=q, t=5, sigma=3.2)
        bfv = BFVScheme(p, seed=11)
        s = bfv.keygen()
        m1 = bfv.sampler.uniform_ring(p.n, p.t)
        m2 = bfv.sampler.uniform_ring(p.n, p.t)
        ct1 = bfv.encrypt_sk(m1, s)

        v_before = bfv.critical_noise(ct1, m1, s)
        ct_sum = bfv.add_plain(ct1, m2)
        m_sum = center_mod(m1 + m2, p.t)
        assert np.array_equal(bfv.decrypt(ct_sum, s), m_sum)

        v_after = bfv.critical_noise(ct_sum, m_sum, s)
        if exact_zero_noise:
            assert np.array_equal(v_after, v_before)
        else:
            assert int(np.max(np.abs(v_after - v_before))) <= p.r_t_q

    # 6b. Ct + Ct (including mixed-degree addition) & Ct x Pt
    p_mid = RLWEParams(n=64, q=(1 << 22) + 3, t=5, sigma=3.2)
    bfv_mid = BFVScheme(p_mid, seed=22)
    s = bfv_mid.keygen()
    m1 = bfv_mid.sampler.uniform_ring(p_mid.n, p_mid.t)
    m2 = bfv_mid.sampler.uniform_ring(p_mid.n, p_mid.t)
    ct1 = bfv_mid.encrypt_sk(m1, s)
    ct2 = bfv_mid.encrypt_sk(m2, s)

    assert np.array_equal(
        bfv_mid.decrypt(bfv_mid.add(ct1, ct2), s), center_mod(m1 + m2, p_mid.t)
    )
    assert np.array_equal(
        bfv_mid.decrypt(bfv_mid.mul_plain(ct1, m2), s),
        center_mod(negacyclic_mul(m1, m2), p_mid.t),
    )

    # 6c. Ct x Ct: degree-2, degree-3 chain, mixed-degree add, and big-int path
    p_mul = RLWEParams(n=64, q=(1 << 45) + 3, t=5, sigma=3.2)
    bfv_mul = BFVScheme(p_mul, seed=33)
    s = bfv_mul.keygen()
    m1 = bfv_mul.sampler.uniform_ring(p_mul.n, p_mul.t)
    m2 = bfv_mul.sampler.uniform_ring(p_mul.n, p_mul.t)
    m3 = bfv_mul.sampler.uniform_ring(p_mul.n, p_mul.t)
    ct1 = bfv_mul.encrypt_sk(m1, s)
    ct2 = bfv_mul.encrypt_sk(m2, s)
    ct3 = bfv_mul.encrypt_sk(m3, s)

    ct12 = bfv_mul.mul(ct1, ct2)
    assert ct12.degree == 2
    m12 = center_mod(negacyclic_mul(m1, m2), p_mul.t)
    assert np.array_equal(bfv_mul.decrypt(ct12, s), m12)

    # Mixed-degree Ct + Ct: degree-2 ciphertext + degree-1 ciphertext
    ct12_plus_3 = bfv_mul.add(ct12, ct3)
    assert ct12_plus_3.degree == 2
    assert np.array_equal(
        bfv_mul.decrypt(ct12_plus_3, s), center_mod(m12 + m3, p_mul.t)
    )

    # Chained Ct x Ct -> degree 3
    ct123 = bfv_mul.mul(ct12, ct3)
    assert ct123.degree == 3
    m123 = center_mod(negacyclic_mul(m12, m3), p_mul.t)
    assert np.array_equal(bfv_mul.decrypt(ct123, s), m123)

    # Full big-int (> 2^61) Ct x Ct end-to-end check
    p_huge = RLWEParams(n=32, q=(1 << 65) + 1, t=5, sigma=3.2)
    bfv_huge = BFVScheme(p_huge, seed=44)
    s_huge = bfv_huge.keygen()
    mh1 = bfv_huge.sampler.uniform_ring(p_huge.n, p_huge.t)
    mh2 = bfv_huge.sampler.uniform_ring(p_huge.n, p_huge.t)
    ct_h = bfv_huge.mul(
        bfv_huge.encrypt_sk(mh1, s_huge), bfv_huge.encrypt_sk(mh2, s_huge)
    )
    assert np.array_equal(
        bfv_huge.decrypt(ct_h, s_huge), center_mod(negacyclic_mul(mh1, mh2), p_huge.t)
    )


if __name__ == "__main__":
    tests = [
        test_params_validation_and_bigint,
        test_ring_center_mod_and_negacyclic_wrap,
        test_ring_identities_and_bigint_overflow,
        test_distributions,
        test_bfv_encrypt_decrypt_and_boundary,
        test_bfv_four_operations,
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print("All BFV core tests passed.")
