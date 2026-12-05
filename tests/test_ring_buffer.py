import threading
import numpy as np

from src.l0_bus.ring_buffer import LatestFrameRingBuffer


def test_latest_frame_wins_overwrites_without_backlog() -> None:
    rb = LatestFrameRingBuffer()
    for i in range(50):
        f = np.full((10, 10, 3), i, dtype=np.uint8)
        rb.push(f)

    latest = rb.get_latest()
    assert latest is not None
    assert latest.seq == 50
    assert int(latest.frame[0, 0, 0]) == 49
    assert rb.push_count == 50
    assert rb.dropped_count == 49


def test_ring_buffer_multithread_safety() -> None:
    rb = LatestFrameRingBuffer()
    stop = threading.Event()

    def producer() -> None:
        for i in range(200):
            rb.push(np.full((4, 4, 3), i % 255, dtype=np.uint8))
        stop.set()

    def consumer() -> None:
        last_seq = 0
        while not stop.is_set():
            pkt = rb.wait_for_frame(after_seq=last_seq, timeout=0.05)
            if pkt is not None:
                assert pkt.seq > last_seq
                last_seq = pkt.seq

    t1 = threading.Thread(target=producer)
    t2 = threading.Thread(target=consumer)
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert rb.push_count == 200
