import numpy as np

from src.common.types import ForegroundApp
from src.guardrails.safety import SafetyGuard


def test_flag_secure_black_frame_circuit_breaker() -> None:
    guard = SafetyGuard()
    black_frame = np.zeros((2400, 1080, 3), dtype=np.uint8)
    # Even with bright status bar at top 2%, body variance is 0 -> must trip
    black_frame[0:40, :] = 220
    v = guard.check_frame(black_frame)
    assert v is not None
    assert v.code == "FLAG_SECURE_BLACK_FRAME"


def test_red_zone_package_and_sensitive_action_blocked_without_confirm() -> None:
    guard = SafetyGuard()
    alipay = ForegroundApp(package="com.eg.android.AlipayGphone", activity=".PayActivity")

    allowed, v1 = guard.check_action(alipay, "tap button", confirm_callback=None)
    assert allowed is False
    assert v1 is not None and v1.requires_human_confirm is True

    normal_app = ForegroundApp(package="com.android.settings", activity=".Settings")
    allowed2, v2 = guard.check_action(normal_app, "点击立即付款", confirm_callback=lambda _: False)
    assert allowed2 is False
    assert v2 is not None

    allowed3, v3 = guard.check_action(normal_app, "点击立即付款", confirm_callback=lambda _: True)
    assert allowed3 is True
    assert v3 is None
