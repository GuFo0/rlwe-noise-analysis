"""
Parameter container and derived algebraic/statistical constants for scale-invariant BFV RLWE over R_q = Z_q[x] / (x^n + 1).

Notation follows Fan & Vercauteren (2012), "Somewhat Practical Fully Homomorphic Encryption" (https://eprint.iacr.org/2012/144).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

from scipy.special import erfcinv


@dataclass(frozen=True)
class RLWEParams:
    """
    Immutable parameter specification for BFV RLWE noise analysis.

    Attributes:
        n: Ring dimension (must be a power of 2, n >= 2), defining x^n + 1.
        q: Ciphertext modulus (q > t).
        t: Plaintext modulus (int, t >= 2). Supports both t | q and t !| q.
        sigma: Discrete Gaussian error standard deviation parameter.
        worst_case_z: Tail multiplier used for worst-case fresh noise bound B
            B = worst_case_z * sigma.
    """

    n: int
    q: int
    t: int
    sigma: float = 3.2  # Standard heuristic parameter
    worst_case_z: float = 6.0  # Standard heuristic parameter

    def __post_init__(self) -> None:
        if not isinstance(self.n, int) or self.n < 2 or (self.n & (self.n - 1)) != 0:
            raise ValueError(
                f"Ring dimension n must be a power of 2 >= 2, got {self.n!r}."
            )
        if not isinstance(self.t, int) or self.t < 2:
            raise ValueError(
                f"Plaintext modulus t must be an integer >= 2, got {self.t!r}."
            )
        if not isinstance(self.q, int) or self.q <= self.t:
            raise ValueError(
                f"Ciphertext modulus q must be an integer > t ({self.t}), got {self.q!r}."
            )
        if self.sigma <= 0.0:
            raise ValueError(
                f"Error standard deviation sigma must be > 0, got {self.sigma!r}."
            )
        if self.worst_case_z <= 0.0:
            raise ValueError(f"worst_case_z must be > 0, got {self.worst_case_z!r}.")

        if self.delta < 2:
            warnings.warn(
                f"Scaling factor Delta = floor(q/t) = {self.delta} < 2; "
                "fresh ciphertexts have virtually zero noise margin.",
                UserWarning,
                stacklevel=2,
            )

    # # Algebraic BFV constants (FV12, Section 3)
    @property
    def delta(self) -> int:
        """Message scaling factor Delta = floor(q / t)"""
        return self.q // self.t

    @property
    def r_t_q(self) -> int:
        """Scalar remainder r_t(q) = q mod t in {0, ..., t - 1}."""
        return self.q % self.t

    @property
    def divides_exactly(self) -> bool:
        """True iff t divides q exactly"""
        return self.r_t_q == 0

    @property
    def expansion_factor(self) -> int:
        """Worst-case ring expansion factor"""
        return self.n

    # # Decryption boundary & input distribution moments
    @property
    def tau(self) -> float:
        """Exact decryption failure threshold"""
        return self.q / (2.0 * self.t)

    @property
    def tau_critical_noise(self) -> float:
        """
        Conservative threshold on pure critical noise ||v||_inf directly:
        tau - (r_t(q) * floor(t/2)) / t. Equals tau when t | q.
        """
        return self.tau - (self.r_t_q * self.b_m) / float(self.t)

    @property
    def b_m(self) -> int:
        """Maximum coefficient magnitude of centered R_t"""
        return self.t // 2

    @property
    def m_mean(self) -> float:
        """Mean E[m_i] of uniform centered coefficients in (-t/2, t/2]."""
        return 0.0 if (self.t % 2 == 1) else 0.5

    @property
    def m_var(self) -> float:
        """Variance Var(m_i) = (t^2 - 1) / 12 of uniform coefficients in R_t."""
        return (self.t * self.t - 1) / 12.0

    @property
    def sigma_m2(self) -> float:
        """
        Second moment E[m_i^2] of centered uniform coefficients in (-t/2, t/2]:
        (t^2 - 1) / 12 for odd t, and (t^2 + 2) / 12 for even t.
        """
        if self.t % 2 == 1:
            return (self.t * self.t - 1) / 12.0
        return (self.t * self.t + 2) / 12.0

    @property
    def sigma_0(self) -> float:
        """Fresh noise standard deviation for symmetric BFV (sigma_0 = sigma)."""
        return float(self.sigma)

    @property
    def b_error(self) -> float:
        """Worst-case high-probability bound B on fresh noise coefficients."""
        return self.worst_case_z * self.sigma

    @property
    def log2_q(self) -> float:
        """Base-2 logarithm of ciphertext modulus q (safe for large ints)."""
        bits = self.q.bit_length()
        if bits <= 1000:
            return math.log2(self.q)
        shift = bits - 53
        return shift + math.log2(self.q >> shift)

    # # Statistical failure threshold helpers
    def sigma_crit(self, target_dfr: float = 0.5) -> float:
        """
        Maximum coefficient standard deviation sigma_crit such that the
        i.i.d. Gaussian maximum over n coefficients crosses tau with
        probability `target_dfr`:
            1 - (1 - erfc(tau / (sqrt(2) * sigma_crit)))^n = target_dfr.

        Uses log1p/expm1 to prevent floating-point underflow for tiny DFRs.
        """
        if not (0.0 < target_dfr < 1.0):
            raise ValueError(
                f"target_dfr must lie strictly in (0, 1), got {target_dfr!r}."
            )

        # p_coeff = 1 - (1 - target_dfr)^(1/n)
        p_coeff = -math.expm1(math.log1p(-target_dfr) / self.n)
        z_over_sqrt2 = float(erfcinv(p_coeff))
        return self.tau / (math.sqrt(2.0) * z_over_sqrt2)

    def summary(self) -> str:
        return (
            f"RLWEParams(n={self.n}, q={self.q} [~{self.log2_q:.2f} bits], "
            f"t={self.t}, sigma={self.sigma}) | "
            f"Delta={self.delta}, r_t(q)={self.r_t_q}, "
            f"tau={self.tau:.2f}, sigma_crit(50%)={self.sigma_crit(0.5):.2f}, "
            f"sigma_crit(1%)={self.sigma_crit(0.01):.2f}"
        )


# # Optional convenience presets for quick experimentation
def preset_additive(
    n: int = 256, sigma: float = 3.2, fast_ct_pt: bool = True
) -> RLWEParams:
    """Preset (and fast) for observing additive failures (Ct + Ct and Ct + Pt)."""
    if fast_ct_pt:
        return RLWEParams(n=n, q=5116, t=17, sigma=sigma)
    return RLWEParams(n=n, q=1024, t=5, sigma=sigma)


def preset_mult_plain(n: int = 256, sigma: float = 3.2) -> RLWEParams:
    """Preset for Ciphertext x Plaintext (t=5, q=2^25 + 1, r_t(q)=3)."""
    return RLWEParams(n=n, q=(1 << 25) + 1, t=5, sigma=sigma)


def preset_mult_ct(n: int = 256, sigma: float = 3.2) -> RLWEParams:
    """Preset for Ciphertext x Ciphertext (t=5, q=2^42 + 1, r_t(q)=0? -> +3 for r_t(q)=2)."""
    # ! (t non-dividing q case)
    return RLWEParams(n=n, q=(1 << 42) + 3, t=5, sigma=sigma)
