"""Statistical route confidence bounds & 3-tier arbitration (pure Python + math, no scipy)."""
from __future__ import annotations

import math
from typing import Tuple


def _check_finite(val: float, name: str) -> float:
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"Non-finite value for {name}: {val}")
    return f


def time_decay_factor(age_days: float, half_life_days: float = 14.0) -> float:
    age = max(0.0, _check_finite(age_days, "age_days"))
    hl = _check_finite(half_life_days, "half_life_days")
    if hl <= 0.0:
        raise ValueError("half_life_days must be > 0")
    return 0.5 ** (age / hl)


def wilson95_lcb(
    successes: float,
    total: float,
    z: float = 1.959963984540054,
) -> float:
    s = _check_finite(successes, "successes")
    n = _check_finite(total, "total")
    zf = _check_finite(z, "z")
    if n <= 0.0:
        return 0.0
    p = max(0.0, min(1.0, s / n))
    z2 = zf * zf
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    rad = zf * math.sqrt(max(0.0, (p * (1.0 - p) + z2 / (4.0 * n)) / n))
    return max(0.0, min(1.0, (center - rad) / denom))


def _betacf(a: float, b: float, x: float) -> float:
    """Continued fraction for incomplete beta via modified Lentz's method."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def beta_lcb90(
    successes: float,
    failures: float,
    alpha0: float = 1.0,
    beta0: float = 2.0,
    q: float = 0.10,
) -> float:
    """Exact q-quantile of Beta(alpha0 + successes, beta0 + failures) via 45-step bisection."""
    s = max(0.0, _check_finite(successes, "successes"))
    f = max(0.0, _check_finite(failures, "failures"))
    a = _check_finite(alpha0, "alpha0") + s
    b = _check_finite(beta0, "beta0") + f
    qf = _check_finite(q, "q")
    if a <= 0.0 or b <= 0.0:
        raise ValueError("Beta parameters must be > 0")
    if not (0.0 < qf < 1.0):
        raise ValueError("q must be in (0, 1)")

    lo, hi = 0.0, 1.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < qf:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def edge_route_lcb(succ_decayed: float, fail_decayed: float) -> Tuple[float, float, float]:
    s = max(0.0, _check_finite(succ_decayed, "succ_decayed"))
    f = max(0.0, _check_finite(fail_decayed, "fail_decayed"))
    w95 = wilson95_lcb(s, s + f)
    b90 = beta_lcb90(s, f)
    return min(w95, b90), w95, b90


def classify_route_track(
    d_masked: float,
    p_route: float,
    n_eff: float,
    edge_class: str = "STATIC_NAV",
    is_mse: bool = False,
    has_certified_skill: bool = False,
    l1_locked: bool = False,
) -> str:
    if (
        not l1_locked
        and d_masked <= 0.0625
        and p_route >= 0.70
        and n_eff >= 10.0
        and edge_class in ("STATIC_NAV", "SLOT_TYPE")
        and not is_mse
    ):
        return "L1_REFLEX"
    if has_certified_skill or (d_masked <= 0.15 and p_route >= 0.35):
        return "L2_SOFT_HINT"
    return "L3_EXPLORE"
