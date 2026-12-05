"""Anti-oscillation ring log (maxlen=8) for no-response & A->B->A loop detection."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Optional, Set, Tuple

from src.common.coords import NormPoint
from src.common.imaging import hamming_distance


@dataclass(frozen=True)
class ActionLogEntry:
    before_phash: int
    after_phash: int
    grid_x: int
    grid_y: int
    norm_pt: NormPoint
    is_recovery: bool = False


@dataclass(frozen=True)
class OscillationAlert:
    code: str  # "NO_RESPONSE_2X" | "OSCILLATION_ABA"
    reason: str
    blacklisted_points: List[NormPoint]


class AntiOscillationGuard:
    """Maintains length-8 ring log of (pHash, grid_xy) to detect deadlocks & A->B->A loops."""

    def __init__(
        self,
        maxlen: int = 8,
        grid_bins: int = 20,
        same_state_hamming: int = 4,
    ) -> None:
        self.maxlen = maxlen
        self.grid_bins = grid_bins
        self.same_state_hamming = same_state_hamming
        self.ring_log: Deque[ActionLogEntry] = deque(maxlen=maxlen)
        self._blacklist: Dict[int, Set[Tuple[int, int]]] = {}
        self._blacklist_pts: Dict[int, List[NormPoint]] = {}

    def _to_grid(self, pt: NormPoint) -> Tuple[int, int]:
        gx = min(self.grid_bins - 1, max(0, int(pt.x * self.grid_bins)))
        gy = min(self.grid_bins - 1, max(0, int(pt.y * self.grid_bins)))
        return gx, gy

    def _similar(self, h1: int, h2: int) -> bool:
        return hamming_distance(h1, h2) <= self.same_state_hamming

    def _find_state_key(self, phash: int) -> Optional[int]:
        for k in self._blacklist:
            if self._similar(k, phash):
                return k
        return None

    def _add_blacklist(self, phash: int, pt: NormPoint) -> None:
        key = self._find_state_key(phash)
        if key is None:
            key = phash
            self._blacklist[key] = set()
            self._blacklist_pts[key] = []
        g = self._to_grid(pt)
        if g not in self._blacklist[key]:
            self._blacklist[key].add(g)
            self._blacklist_pts[key].append(pt)

    def is_blacklisted(self, phash: int, pt: NormPoint) -> bool:
        key = self._find_state_key(phash)
        if key is None:
            return False
        return self._to_grid(pt) in self._blacklist[key]

    def get_blacklisted_norm_points(self, phash: int) -> List[NormPoint]:
        key = self._find_state_key(phash)
        return list(self._blacklist_pts.get(key, [])) if key is not None else []

    def record(
        self,
        before_phash: int,
        after_phash: int,
        pt: NormPoint,
        is_recovery: bool = False,
    ) -> Optional[OscillationAlert]:
        gx, gy = self._to_grid(pt)
        entry = ActionLogEntry(
            before_phash=before_phash,
            after_phash=after_phash,
            grid_x=gx,
            grid_y=gy,
            norm_pt=pt,
            is_recovery=is_recovery,
        )
        self.ring_log.append(entry)

        # 1. Consecutive 2x no-response detection
        if len(self.ring_log) >= 2:
            e1, e2 = self.ring_log[-2], self.ring_log[-1]
            if (
                not e2.is_recovery
                and self._similar(e1.before_phash, e1.after_phash)
                and self._similar(e2.before_phash, e2.after_phash)
                and self._similar(e1.before_phash, e2.before_phash)
            ):
                self._add_blacklist(e1.before_phash, e1.norm_pt)
                self._add_blacklist(e2.before_phash, e2.norm_pt)
                return OscillationAlert(
                    code="NO_RESPONSE_2X",
                    reason="Consecutive 2 actions produced no UI state change.",
                    blacklisted_points=[e1.norm_pt, e2.norm_pt],
                )

        # 2. A -> B -> A oscillation detection within 2-step cycle
        if len(self.ring_log) >= 2:
            e_prev, e_curr = self.ring_log[-2], self.ring_log[-1]
            if (
                not e_curr.is_recovery
                and not self._similar(e_prev.before_phash, e_prev.after_phash)
                and self._similar(e_prev.after_phash, e_curr.before_phash)
                and self._similar(e_prev.before_phash, e_curr.after_phash)
            ):
                self._add_blacklist(e_prev.before_phash, e_prev.norm_pt)
                self._add_blacklist(e_curr.before_phash, e_curr.norm_pt)
                return OscillationAlert(
                    code="OSCILLATION_ABA",
                    reason="Detected A->B->A UI oscillation loop; blacklisting points & escalating.",
                    blacklisted_points=[e_prev.norm_pt, e_curr.norm_pt],
                )

        return None
