from __future__ import annotations

import numpy as np

_INT64_SAFE_LIMIT = 1 << 61

# * R = Z[x]/(x^n + 1)
# * R_q = Z_q[x]/(x^n + 1)
# * a,b in R
# ? a_max = max(abs(int(a_arr.min())), abs(int(a_arr.max()))) is the infinite norm of a


def _to_bigints(a: np.ndarray) -> list[int]:
    return [int(x) for x in a]


def center_mod(a: np.ndarray, modulus: int) -> np.ndarray:
    if modulus <= 0:
        raise ValueError(f"modulus must be positive, got {modulus}.")

    arr = np.asarray(a)
    half = modulus >> 1  # better for negative signs

    # moduling the whole polynomial
    if arr.dtype != object and modulus <= _INT64_SAFE_LIMIT:
        r = arr.astype(np.int64, copy=False) % modulus
        return np.where(r > half, r - modulus, r)

    vals = [x - modulus if x > half else x for x in (int(v) % modulus for v in arr)]
    dtype = np.int64 if modulus <= _INT64_SAFE_LIMIT else object
    return np.array(vals, dtype=dtype)


def add_mod(a: np.ndarray, b: np.ndarray, modulus: int) -> np.ndarray:
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: {a_arr.shape} vs {b_arr.shape}.")

    if a_arr.dtype != object and b_arr.dtype != object and modulus <= _INT64_SAFE_LIMIT:
        a_max = max(abs(int(a_arr.min())), abs(int(a_arr.max()))) if a_arr.size else 0
        b_max = max(abs(int(b_arr.min())), abs(int(b_arr.max()))) if b_arr.size else 0
        if a_max + b_max <= _INT64_SAFE_LIMIT:
            return center_mod(
                a_arr.astype(np.int64, copy=False) + b_arr.astype(np.int64, copy=False),
                modulus,
            )

    # ? used only on demand, if the operation exceed the SAFE_LIMIT
    sums = np.array([int(x) + int(y) for x, y in zip(a_arr, b_arr)], dtype=object)
    return center_mod(sums, modulus)


def sub_mod(a: np.ndarray, b: np.ndarray, modulus: int) -> np.ndarray:
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if a_arr.shape != b_arr.shape:
        raise ValueError(f"Shape mismatch: {a_arr.shape} vs {b_arr.shape}.")

    if a_arr.dtype != object and b_arr.dtype != object and modulus <= _INT64_SAFE_LIMIT:
        a_max = max(abs(int(a_arr.min())), abs(int(a_arr.max()))) if a_arr.size else 0
        b_max = max(abs(int(b_arr.min())), abs(int(b_arr.max()))) if b_arr.size else 0
        if a_max + b_max <= _INT64_SAFE_LIMIT:
            return center_mod(
                a_arr.astype(np.int64, copy=False) - b_arr.astype(np.int64, copy=False),
                modulus,
            )

    # ? used only on demand, if the operation exceed the SAFE_LIMIT
    diffs = np.array([int(x) - int(y) for x, y in zip(a_arr, b_arr)], dtype=object)
    return center_mod(diffs, modulus)


# ? we need a non-modular multiplication for BFV
def negacyclic_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_arr, b_arr = np.asarray(a), np.asarray(b)
    if a_arr.ndim != 1 or a_arr.shape != b_arr.shape:
        raise ValueError(
            f"Expected matching 1D polynomials, got {a_arr.shape} and {b_arr.shape}."
        )

    n = len(a_arr)
    if n == 0:
        return np.array([], dtype=np.int64)

    if a_arr.dtype != object and b_arr.dtype != object:
        a_max = max(abs(int(a_arr.min())), abs(int(a_arr.max())))
        b_max = max(abs(int(b_arr.min())), abs(int(b_arr.max())))
        if n * a_max * b_max <= _INT64_SAFE_LIMIT:
            p = np.convolve(
                a_arr.astype(np.int64, copy=False), b_arr.astype(np.int64, copy=False)
            )
            out = p[:n].copy()
            if n > 1:
                out[: n - 1] -= p[n:]
            return out

    # ? used only on demand, if the operation exceed the SAFE_LIMIT
    a_obj = np.array(_to_bigints(a_arr), dtype=object)
    b_obj = np.array(_to_bigints(b_arr), dtype=object)
    p = np.convolve(a_obj, b_obj)
    out = p[:n].copy()
    # ? this beacuse x^n === -1
    if n > 1:
        out[: n - 1] -= p[n:]
    return out


def negacyclic_mul_mod(a: np.ndarray, b: np.ndarray, modulus: int) -> np.ndarray:
    return center_mod(negacyclic_mul(a, b), modulus)


# ? for large integers we lose precision
def scale_and_round(a: np.ndarray, num: int, den: int) -> np.ndarray:
    if den <= 0:
        raise ValueError(f"den must be positive, got {den}.")

    arr = np.asarray(a)
    if arr.size == 0:
        return np.array([], dtype=np.int64)

    if arr.dtype != object:
        a_max = max(abs(int(arr.min())), abs(int(arr.max())))
        if 2 * a_max * abs(num) + den <= _INT64_SAFE_LIMIT:
            y = arr.astype(np.int64, copy=False) * num
            rounded = (2 * np.abs(y) + den) // (2 * den)
            return np.where(y < 0, -rounded, rounded)

    # ? used only on demand, if the operation exceed the SAFE_LIMIT
    two_den = 2 * den
    out = []
    for v in arr:
        y = int(v) * num
        if y >= 0:
            out.append((2 * y + den) // two_den)
        else:
            out.append(-((2 * (-y) + den) // two_den))

    max_out = max(abs(x) for x in out)
    dtype = np.int64 if max_out <= _INT64_SAFE_LIMIT else object
    return np.array(out, dtype=dtype)
