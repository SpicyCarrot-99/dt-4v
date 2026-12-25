"""An explicit Android foreground target, not a generic UI success oracle."""
import re

from src.common.types import ForegroundApp

_PACKAGE = re.compile(r"[A-Za-z][A-Za-z0-9_]*(?:\.[A-Za-z0-9_]+)+")
_ACTIVITY = re.compile(r"\.?[A-Za-z_$][\w$]*(?:\.[A-Za-z_$][\w$]*)*", re.ASCII)


def parse_expected(raw) -> ForegroundApp:
    if not isinstance(raw, dict) or set(raw) != {"package", "activity"}:
        raise ValueError("expected_foreground requires exactly package and activity")
    package, activity = raw["package"], raw["activity"]
    if not isinstance(package, str) or not _PACKAGE.fullmatch(package):
        raise ValueError("invalid expected_foreground.package")
    if not isinstance(activity, str) or not _ACTIVITY.fullmatch(activity) or "." not in activity:
        raise ValueError("invalid expected_foreground.activity (use .Class or full.name.Class)")
    return ForegroundApp(package, activity)


def matches(expected: ForegroundApp, observed: ForegroundApp) -> bool:
    def full(fg):
        return fg.package + fg.activity if fg.activity.startswith(".") else fg.activity

    return expected.package == observed.package and full(expected) == full(observed)
