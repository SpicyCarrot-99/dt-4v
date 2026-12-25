"""DT-4V Latency Benchmark: outputs P50 / P95 / P99 across all hot-path stages."""
from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from typing import Callable, List, Tuple

try:
    import av  # type: ignore
except ImportError:
    av = None  # type: ignore

import cv2
import numpy as np

from src.common.coords import NormBox, NormPoint
from src.common.imaging import compute_block_grid_similarity, compute_phash64, to_gray
from src.common.types import ForegroundApp
from src.l0_bus.interfaces import TouchBus, VideoSource
from src.l0_bus.ring_buffer import LatestFrameRingBuffer
from src.l0_bus.scrcpy_pipe import ScrcpyVideoPipe
from src.l0_bus.touch_injector import ScrcpyTouchInjector
from src.shell.controller import ShellController
from src.track_a.policy import PixelCondition, TrackAPolicy, TrackARule
from src.track_a.realtime_loop import OpenCVTemplateDetector, RealtimePixelLoop
from src.track_b.l1_utg import SQLiteUTG


def _bench(name: str, fn: Callable[[], None], iters: int = 200) -> Tuple[float, float, float]:
    # Warmup
    for _ in range(10):
        fn()
    times_ms: List[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    p50, p95, p99 = float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(np.percentile(arr, 99))
    print(f"{name:<36} | P50={p50:6.3f}ms | P95={p95:6.3f}ms | P99={p99:6.3f}ms")
    return p50, p95, p99


def report_targets(track_a_p95: float, policy_p95: float, shell_p95: float, v30_p95: float) -> int:
    """Print every original P95 gate; the command succeeds only when all pass."""
    results = (
        ("Track A", track_a_p95, "<= 45.0", track_a_p95 <= 45.0),
        ("Track A Policy", policy_p95, "<= 45.0", policy_p95 <= 45.0),
        ("Shell-Main", shell_p95, "< 5.0", shell_p95 < 5.0),
        ("v3.0 500-Node Hot Path", v30_p95, "< 5.0", v30_p95 < 5.0),
    )
    for name, value, target, passed in results:
        print(f"{name} P95 = {value:.3f}ms (target {target}ms): {'PASS' if passed else 'FAIL'}")
    return 0 if all(passed for _, _, _, passed in results) else 1


def main() -> int:
    print("DT-4V Latency Benchmark (1080x2400 synthetic frame)")
    print("-" * 78)

    frame = np.random.randint(0, 255, (2400, 1080, 3), dtype=np.uint8)
    tmpl = frame[1000:1080, 480:560].copy()
    gray1 = to_gray(frame)
    gray2 = gray1.copy()

    # 1. RingBuffer
    rb = LatestFrameRingBuffer()
    _bench("L0 RingBuffer push+get", lambda: (rb.push(frame), rb.get_latest()), iters=300)

    # 2. TouchInjector 32B pack + loopback socket send
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    cli = socket.create_connection(("127.0.0.1", srv.getsockname()[1]))
    conn, _ = srv.accept()
    drain_stop = threading.Event()

    def _drain() -> None:
        while not drain_stop.is_set():
            try:
                conn.settimeout(0.05)
                if not conn.recv(4096):
                    break
            except socket.timeout:
                continue
            except OSError:
                break

    t_drain = threading.Thread(target=_drain, daemon=True)
    t_drain.start()
    injector = ScrcpyTouchInjector(lambda: cli, lambda: (1080, 2400), wait_fn=lambda _: None)
    _bench("L0 TouchInjector 32B tap", lambda: injector.tap(NormPoint(0.5, 0.5), humanize=False), iters=300)
    drain_stop.set()
    cli.close()
    conn.close()
    srv.close()

    # 3. Track A full cycle (ROI crop + OpenCV template + tap)
    class _BenchVideo(VideoSource):
        def start(self) -> None: pass
        def stop(self) -> None: pass
        def get_latest_frame(self): return rb.get_latest()
        def wait_for_frame(self, after_seq: int = 0, timeout: float = 1.0): return rb.get_latest()
        def get_resolution(self): return (1080, 2400)

    class _NoopTouch(TouchBus):
        def tap(self, pt: NormPoint, humanize: bool = False) -> None: pass
        def swipe(self, start: NormPoint, end: NormPoint, duration_ms: int = 250, steps: int = 10, humanize: bool = False) -> None: pass
        def press_back(self) -> None: pass
        def inject_text(self, text: str) -> None: pass

    rb.push(frame)
    det = OpenCVTemplateDetector(tmpl, threshold=0.8)
    loop = RealtimePixelLoop(_BenchVideo(), _NoopTouch(), det, roi=NormBox(0.3, 0.3, 0.7, 0.7), cooldown_s=0.0)
    _, track_a_p95, _ = _bench("Track A full cycle (ROI+Match+Tap)", lambda: loop.step_once(frame), iters=150)

    # 4. Track B 8x12 SettleDetector block diff
    _bench("Track B 8x12 Block Grid Diff", lambda: compute_block_grid_similarity(gray1, gray2), iters=200)

    # 5. PyAV H.264 single-frame encode + ScrcpyVideoPipe.decode_h264_packet
    if av is not None:
        enc = av.CodecContext.create("libx264", "w")
        enc.width, enc.height = 640, 1280
        enc.pix_fmt = "yuv420p"
        enc.options = {"preset": "ultrafast", "tune": "zerolatency"}
        av_frm = av.VideoFrame.from_ndarray(cv2.resize(frame, (640, 1280)), format="bgr24")
        h264_pkts = [bytes(p) for p in enc.encode(av_frm)] + [bytes(p) for p in enc.encode(None)]
        h264_annexb = b"".join(h264_pkts)
        dec_pipe = ScrcpyVideoPipe(adb_path="", server_path="")
        _bench("L0 PyAV H.264 decode_packet", lambda: dec_pipe.decode_h264_packet(h264_annexb), iters=60)
    else:
        print(f"{'L0 PyAV H.264 decode_packet':<36} | [SKIP] PyAV (av) not installed")

    # 6. Track B pHash + SQLite UTG lookup
    tmp_dir = tempfile.TemporaryDirectory()
    utg = None
    shell = None
    try:
        tmp_db = os.path.join(tmp_dir.name, "dt4v_bench_utg.db")
        utg = SQLiteUTG(tmp_db)
        h = compute_phash64(frame)
        sid = utg.upsert_state("com.android.settings", ".Settings", h)
        utg.upsert_edge(sid, "step1", "tap", NormPoint(0.5, 0.5))
        _bench(
            "Track B pHash64 + UTG lookup",
            lambda: utg.lookup_edge(utg.match_state("com.android.settings", ".Settings", compute_phash64(frame))[0], "step1"),
            iters=100,
        )

        # 7. Track A Policy Engine (P95 <= 45.0ms)
        policy = TrackAPolicy(
            [
                TrackARule(
                    id="bench_rule",
                    priority=10,
                    roi=NormBox(0.3, 0.3, 0.7, 0.7),
                    match=PixelCondition(kind="template", template_detector=det),
                    cooldown_s=0.0,
                )
            ]
        )
        _, policy_p95, _ = _bench(
            "Track A Policy Engine evaluate",
            lambda: policy.evaluate(frame, now=time.perf_counter()),
            iters=150,
        )

        # 8. Shell-Main full cycle (1080x2400 + disk SQLite WAL, P95 < 5.0ms)
        shell_db = os.path.join(tmp_dir.name, "dt4v_bench_shell.db")
        shell = ShellController(db_path=shell_db)
        fg = ForegroundApp(package="com.android.settings", activity=".Settings")

        def _shell_cycle() -> None:
            ctx = shell.prepare_step(frame, fg, device_id="bench-dev", app_version="1.0(1)")
            shell.transform_tap(NormPoint(0.5, 0.5), "l15", ctx)
            shell.should_skip_l15(ctx)

        _, shell_p95, _ = _bench("Shell-Main full cycle (WAL)", _shell_cycle, iters=200)
    finally:
        if utg is not None:
            utg.close()
        if shell is not None:
            shell.close()
        tmp_dir.cleanup()

    v30_p95 = bench_v30_hot_path_500_nodes()

    print("-" * 78)
    return report_targets(track_a_p95, policy_p95, shell_p95, v30_p95)


def bench_v30_hot_path_500_nodes(n_nodes: int = 500, n_iters: int = 100) -> float:
    import tempfile
    from src.common.imaging import compute_grid_sig_384
    from src.common.types import NormPoint
    from src.shell.controller import ShellContext, ShellController
    from src.shell.stats import edge_route_lcb
    from src.track_b.l1_utg import SQLiteUTG

    tmp_dir = tempfile.TemporaryDirectory()
    db_path = os.path.join(tmp_dir.name, "bench_v30.db")
    utg = SQLiteUTG(db_path)
    shell = ShellController(conn=utg.conn)
    try:
        frame = np.zeros((240, 120, 3), dtype=np.uint8)
        sig = compute_grid_sig_384(frame)
        mask = b"\xff" * 48
        for i in range(n_nodes):
            utg.upsert_state(
                "com.bench.app",
                f"Act{i % 10}",
                i,
                grid_sig_384=sig,
                mask_static_384=mask,
            )
        ctx = ShellContext(
            package="com.bench.app",
            activity="Act0",
            app_version="3.0",
            device_id="dev0",
            orientation_bucket="portrait",
            skeleton_hash="00000000",
        )
        pt = NormPoint(0.5, 0.5)

        def _hot_step() -> None:
            utg.match_state_detailed("com.bench.app", "Act0", 0, grid_sig_384=sig)
            shell.transform_tap(pt, "tap_0", ctx)
            edge_route_lcb(12.0, 1.0)

        times_ms = []
        for _ in range(n_iters):
            t0 = time.perf_counter()
            _hot_step()
            times_ms.append((time.perf_counter() - t0) * 1000.0)
        p50 = float(np.percentile(times_ms, 50))
        p95 = float(np.percentile(times_ms, 95))
        p99 = float(np.percentile(times_ms, 99))
        print(f"{'9. v3.0 500-Node Hot Path':36s} | P50={p50:6.3f}ms | P95={p95:6.3f}ms | P99={p99:6.3f}ms")
        return p95
    finally:
        utg.close()
        tmp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
