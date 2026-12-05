"""Abstract L0 interfaces (portable from Windows PC host to Android on-device)."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional, Tuple

from src.common.coords import NormPoint
from src.common.types import ForegroundApp, FramePacket


class VideoSource(ABC):
    @abstractmethod
    def start(self) -> None:
        ...

    @abstractmethod
    def stop(self) -> None:
        ...

    @abstractmethod
    def get_latest_frame(self) -> Optional[FramePacket]:
        ...

    @abstractmethod
    def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0) -> Optional[FramePacket]:
        ...

    @abstractmethod
    def get_resolution(self) -> Tuple[int, int]:
        """Return (width, height) for internal boundary scaling only."""
        ...


class TouchBus(ABC):
    @abstractmethod
    def tap(self, pt: NormPoint, humanize: bool = False) -> None:
        ...

    @abstractmethod
    def swipe(
        self,
        start: NormPoint,
        end: NormPoint,
        duration_ms: int = 250,
        steps: int = 10,
        humanize: bool = False,
    ) -> None:
        ...

    @abstractmethod
    def press_back(self) -> None:
        ...

    @abstractmethod
    def inject_text(self, text: str) -> None:
        ...


class ProtocolBus(ABC):
    @abstractmethod
    def launch_intent(self, uri_or_component: str) -> bool:
        ...

    @abstractmethod
    def get_foreground_app(self) -> ForegroundApp:
        ...

    def get_app_version(self, package: str) -> str:
        return ""

    def get_device_id(self) -> str:
        return ""
