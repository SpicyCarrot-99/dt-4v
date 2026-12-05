"""Safety guardrails: FLAG_SECURE black-frame circuit breaker & red-zone confirmation."""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable, Iterable, Optional, Tuple
import numpy as np

from src.common.imaging import compute_body_luma_stats
from src.common.types import ForegroundApp


DEFAULT_RED_ZONE_PACKAGES = (
    "com.eg.android.AlipayGphone",
    "com.unionpay",
    "com.icbc",
    "com.chinamworld.main",
    "com.cmbchina.pb",
    "com.bankcomm.Bankcomm",
    "com.abchina.ebank",
    "com.boc.bocop",
    "com.pingan.paces.ccms",
    "com.paypal.android.p2pmobile",
)

RED_ZONE_PKG_KEYWORDS = ("bank", "pay", "wallet", "finance", "ebank")

SENSITIVE_ACTION_PATTERN = re.compile(
    r"(付款|支付|转账|下单|删除|卸载|发送|验证码|密码|确认收货|立即购买|pay|transfer|checkout|delete|uninstall|send|otp|password)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SafetyViolation:
    code: str
    reason: str
    requires_human_confirm: bool = False


class SafetyGuard:
    """Hard circuit breaker for FLAG_SECURE black frames and sensitive red-zone actions."""

    def __init__(
        self,
        black_var_threshold: float = 4.0,
        black_mean_threshold: float = 12.0,
        red_zone_packages: Iterable[str] = DEFAULT_RED_ZONE_PACKAGES,
    ) -> None:
        self.black_var_threshold = black_var_threshold
        self.black_mean_threshold = black_mean_threshold
        self.red_zone_packages = set(red_zone_packages)

    def check_frame(self, frame: np.ndarray) -> Optional[SafetyViolation]:
        var, mean = compute_body_luma_stats(frame)
        if var < self.black_var_threshold and mean < self.black_mean_threshold:
            return SafetyViolation(
                code="FLAG_SECURE_BLACK_FRAME",
                reason=f"Near-black frame detected (var={var:.2f}, mean={mean:.2f}); possible FLAG_SECURE.",
                requires_human_confirm=False,
            )
        return None

    def is_red_zone_package(self, fg: ForegroundApp) -> bool:
        pkg = (fg.package or "").lower()
        if fg.package in self.red_zone_packages:
            return True
        if any(k in pkg for k in RED_ZONE_PKG_KEYWORDS):
            return True
        # WeChat Pay / Wallet activity
        if "com.tencent.mm" in pkg and ("wallet" in fg.activity.lower() or "pay" in fg.activity.lower()):
            return True
        return False

    def check_action(
        self,
        fg: ForegroundApp,
        action_desc: str,
        ocr_text: str = "",
        confirm_callback: Optional[Callable[[str], bool]] = None,
    ) -> Tuple[bool, Optional[SafetyViolation]]:
        """Return (allowed, violation). Blocks unless human confirm_callback returns True."""
        reasons = []
        if self.is_red_zone_package(fg):
            reasons.append(f"red-zone package '{fg.package}'")
        combined = f"{action_desc} {ocr_text}".strip()
        m = SENSITIVE_ACTION_PATTERN.search(combined)
        if m:
            reasons.append(f"sensitive keyword '{m.group(1)}'")

        if not reasons:
            return True, None

        msg = "Safety pause: " + " + ".join(reasons)
        if confirm_callback is not None and confirm_callback(msg):
            return True, None

        return False, SafetyViolation(
            code="RED_ZONE_CONFIRM_REQUIRED",
            reason=msg,
            requires_human_confirm=True,
        )
