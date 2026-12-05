"""P_route: online Beta(alpha, beta) tier-routing policy deciding whether to skip L1.5 and go straight to L2."""
from __future__ import annotations

import time
from typing import Optional, Tuple

from src.shell.store import ShellMemoryStore

PRIOR: Tuple[float, float] = (1.0, 1.0)
_MAX_TOTAL = 60.0  # cap on alpha+beta so the policy stays adaptive


class RoutePolicyMatrix:
    """Per-(package, activity) Beta success statistics for the L1.5 tier."""

    TIER = "l15"

    def __init__(self, store: ShellMemoryStore, half_life_days: float = 14.0) -> None:
        self.store = store
        self.half_life_days = float(half_life_days)

    def _decay(self, age_s: float) -> float:
        if self.half_life_days <= 0.0:
            return 1.0
        return float(0.5 ** (max(0.0, float(age_s)) / (self.half_life_days * 86400.0)))

    @staticmethod
    def _version_mismatch(stored: str, current: str) -> bool:
        return bool(stored) and bool(current) and stored != current

    def _effective(
        self, package: str, activity: str, tier: str, app_version: str, now: float
    ) -> Optional[Tuple[float, float, int]]:
        rec = self.store.get_route_record(package, activity, tier)
        if rec is None:
            return None
        alpha, beta, ver, probe, ts = rec
        if self._version_mismatch(ver, app_version):
            return PRIOR[0], PRIOR[1], 0
        d = self._decay(now - ts)
        return PRIOR[0] + d * (alpha - PRIOR[0]), PRIOR[1] + d * (beta - PRIOR[1]), probe

    def record_tier_outcome(
        self,
        package: str,
        activity: str,
        tier: str,
        success: bool,
        app_version: str = "",
        now: Optional[float] = None,
    ) -> None:
        ts = time.time() if now is None else float(now)
        eff = self._effective(package, activity, tier, app_version, ts)
        alpha, beta, probe = eff if eff is not None else (PRIOR[0], PRIOR[1], 0)
        if success:
            alpha += 1.0
        else:
            beta += 1.0
        total = alpha + beta
        if total > _MAX_TOTAL:
            scale = _MAX_TOTAL / total
            alpha = max(1.0, alpha * scale)
            beta = max(1.0, beta * scale)
        rec = self.store.get_route_record(package, activity, tier)
        stored_ver = rec[2] if rec is not None else ""
        eff_ver = app_version or stored_ver
        self.store.upsert_route_record(package, activity, tier, eff_ver, alpha, beta, probe, ts)

    def should_skip_l15(
        self,
        package: str,
        activity: str,
        app_version: str = "",
        min_trials: float = 4.0,
        min_success_rate: float = 0.25,
        explore_every: int = 8,
        now: Optional[float] = None,
    ) -> bool:
        ts = time.time() if now is None else float(now)
        eff = self._effective(package, activity, self.TIER, app_version, ts)
        if eff is None:
            return False
        alpha, beta, probe = eff
        trials = (alpha - PRIOR[0]) + (beta - PRIOR[1])
        if trials < float(min_trials):
            return False
        if alpha / (alpha + beta) >= float(min_success_rate):
            return False
        # Route is poor: skip L1.5, but probe it once after every `explore_every` skips.
        if int(probe) >= int(explore_every):
            self.store.update_route_probe_counter(package, activity, self.TIER, 0)
            return False
        self.store.update_route_probe_counter(package, activity, self.TIER, int(probe) + 1)
        return True
