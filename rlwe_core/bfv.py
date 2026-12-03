from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .distributions import RingSampler
from .params import RLWEParams
from .ring import (
    add_mod,
    center_mod,
    negacyclic_mul,
    negacyclic_mul_mod,
    scale_and_round,
    sub_mod,
)

_INT64_SAFE_LIMIT = 1 << 61


class Relinearizer(Protocol):
    def relinearize(self, ct: Ciphertext) -> Ciphertext: ...


@dataclass(frozen=True)
class Ciphertext:
    components: tuple[np.ndarray, ...]

    def __post_init__(self) -> None:
        if len(self.components) < 2:
            raise ValueError(
                f"Ciphertext must have at least 2 components, got {len(self.components)}."
            )
        n = len(self.components[0])
        for idx, c in enumerate(self.components):
            if c.ndim != 1 or len(c) != n:
                raise ValueError(
                    f"Component {idx} has shape {c.shape}, expected ({n},)."
                )

    @property
    def degree(self) -> int:
        return len(self.components) - 1


def _scale_plaintext(m_centered: np.ndarray, delta: int, b_m: int) -> np.ndarray:
    if m_centered.dtype != object and delta * b_m <= _INT64_SAFE_LIMIT:
        return m_centered.astype(np.int64, copy=False) * delta
    return np.array([int(x) * delta for x in m_centered], dtype=object)


def _add_unreduced(acc: np.ndarray | None, term: np.ndarray) -> np.ndarray:
    if acc is None:
        return term.copy()
    if acc.dtype != object and term.dtype != object:
        a_max = max(abs(int(acc.min())), abs(int(acc.max()))) if acc.size else 0
        t_max = max(abs(int(term.min())), abs(int(term.max()))) if term.size else 0
        if a_max + t_max <= _INT64_SAFE_LIMIT:
            return acc + term
    return np.array([int(x) + int(y) for x, y in zip(acc, term)], dtype=object)


class BFVScheme:
    def __init__(
        self,
        params: RLWEParams,
        sampler: RingSampler | None = None,
        seed: int | None = None,
        relinearizer: Relinearizer | None = None,
    ) -> None:
        self.params = params
        self.sampler = (
            sampler
            if sampler is not None
            else RingSampler(seed=seed, default_sigma=params.sigma)
        )
        self.relinearizer = relinearizer

    def _validate_poly(self, poly: np.ndarray, name: str = "polynomial") -> np.ndarray:
        arr = np.asarray(poly)
        if arr.shape != (self.params.n,):
            raise ValueError(
                f"{name} must have shape ({self.params.n},), got {arr.shape}."
            )
        return arr

    def keygen(self) -> np.ndarray:
        return self.sampler.secret_binary(self.params.n)

    def encrypt_sk(self, m: np.ndarray, s: np.ndarray) -> Ciphertext:
        p = self.params
        s_arr = self._validate_poly(s, "s")
        m_centered = center_mod(self._validate_poly(m, "m"), p.t)

        a = self.sampler.uniform_ring(p.n, p.q)
        e = self.sampler.discrete_gaussian(p.n, input_sigma=p.sigma, tail_mult=10.0)

        delta_m = _scale_plaintext(m_centered, p.delta, p.b_m)
        a_s = negacyclic_mul_mod(a, s_arr, p.q)
        c0 = sub_mod(add_mod(delta_m, e, p.q), a_s, p.q)
        return Ciphertext((c0, a))

    # ? Evaluate [C(s)]_q with Horner's Method
    def evaluate(self, ct: Ciphertext, s: np.ndarray) -> np.ndarray:
        p = self.params
        s_arr = self._validate_poly(s, "s")
        acc = center_mod(ct.components[-1], p.q)
        for j in range(ct.degree - 1, -1, -1):
            acc = add_mod(negacyclic_mul_mod(acc, s_arr, p.q), ct.components[j], p.q)
        return acc

    def decrypt(self, ct: Ciphertext, s: np.ndarray) -> np.ndarray:
        p = self.params
        cs = self.evaluate(ct, s)
        return center_mod(scale_and_round(cs, p.t, p.q), p.t)

    # ? Noise stored inside the ciphertext
    def critical_noise(
        self, ct: Ciphertext, m_true: np.ndarray, s: np.ndarray
    ) -> np.ndarray:
        p = self.params
        m_centered = center_mod(self._validate_poly(m_true, "m_true"), p.t)
        delta_m = _scale_plaintext(m_centered, p.delta, p.b_m)
        cs = self.evaluate(ct, s)
        return sub_mod(cs, delta_m, p.q)

    # ? Exact error that decrypt actually hits when rounding.
    def effective_decryption_error(
        self, ct: Ciphertext, m_true: np.ndarray, s: np.ndarray
    ) -> np.ndarray:
        p = self.params
        m_centered = center_mod(self._validate_poly(m_true, "m_true"), p.t)
        v = self.critical_noise(ct, m_centered, s)

        # ? Basically when t does not divide q the message leaks a small error during decryption
        if p.r_t_q == 0:
            return v.astype(np.float64)

        if v.dtype != object and m_centered.dtype != object:
            v_max = max(abs(int(v.min())), abs(int(v.max())))
            if p.t * v_max + p.r_t_q * p.b_m <= _INT64_SAFE_LIMIT:
                return v.astype(np.float64) - (
                    p.r_t_q / float(p.t)
                ) * m_centered.astype(np.float64)

        num = [int(vi) * p.t - p.r_t_q * int(mi) for vi, mi in zip(v, m_centered)]
        return np.array([val / float(p.t) for val in num], dtype=np.float64)

    def add_plain(self, ct: Ciphertext, m_plain: np.ndarray) -> Ciphertext:
        p = self.params
        m_centered = center_mod(self._validate_poly(m_plain, "m_plain"), p.t)
        delta_m = _scale_plaintext(m_centered, p.delta, p.b_m)
        new_c0 = add_mod(ct.components[0], delta_m, p.q)
        return Ciphertext((new_c0, *ct.components[1:]))

    def add(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        p = self.params
        max_len = max(len(ct1.components), len(ct2.components))
        zeros = np.zeros(p.n, dtype=np.int64)
        comps = []
        for j in range(max_len):
            a = ct1.components[j] if j < len(ct1.components) else zeros
            b = ct2.components[j] if j < len(ct2.components) else zeros
            comps.append(add_mod(a, b, p.q))
        return Ciphertext(tuple(comps))

    def mul_plain(self, ct: Ciphertext, m_plain: np.ndarray) -> Ciphertext:
        p = self.params
        m_centered = center_mod(self._validate_poly(m_plain, "m_plain"), p.t)
        comps = tuple(negacyclic_mul_mod(c, m_centered, p.q) for c in ct.components)
        return Ciphertext(comps)

    # ! WITHOUT RELINEARIZATION SPECIFICALLY FOR THE PROPOUSE OF THIS PROJECT
    def mul(self, ct1: Ciphertext, ct2: Ciphertext) -> Ciphertext:
        p = self.params
        out_len = ct1.degree + ct2.degree + 1
        d_tilde: list[np.ndarray | None] = [None] * out_len

        for i, c1_i in enumerate(ct1.components):
            for j, c2_j in enumerate(ct2.components):
                prod = negacyclic_mul(c1_i, c2_j)
                d_tilde[i + j] = _add_unreduced(d_tilde[i + j], prod)

        out_comps = tuple(
            center_mod(scale_and_round(d_ell, p.t, p.q), p.q)
            for d_ell in d_tilde
            if d_ell is not None
        )
        result = Ciphertext(out_comps)
        if self.relinearizer is not None:
            result = self.relinearizer.relinearize(result)
        return result
