from src.common.coords import NormPoint
from src.guardrails.anti_oscillation import AntiOscillationGuard


def test_anti_oscillation_aba_detected_within_2_cycles_and_blacklisted() -> None:
    guard = AntiOscillationGuard(maxlen=8)
    hash_a = 0x0000000000000000
    hash_b = 0xFFFFFFFFFFFFFFFF
    pt_a = NormPoint(0.25, 0.30)
    pt_b = NormPoint(0.75, 0.70)

    # Step 1: A -> B
    alert1 = guard.record(hash_a, hash_b, pt_a)
    assert alert1 is None

    # Step 2: B -> A (completes A->B->A cycle)
    alert2 = guard.record(hash_b, hash_a, pt_b)
    assert alert2 is not None
    assert alert2.code == "OSCILLATION_ABA"
    assert guard.is_blacklisted(hash_a, pt_a)
    assert guard.is_blacklisted(hash_b, pt_b)


def test_anti_oscillation_no_response_2x() -> None:
    guard = AntiOscillationGuard(maxlen=8)
    hash_a = 0x1234567890ABCDEF
    pt = NormPoint(0.5, 0.5)

    assert guard.record(hash_a, hash_a, pt) is None
    alert = guard.record(hash_a, hash_a, pt)
    assert alert is not None
    assert alert.code == "NO_RESPONSE_2X"
    assert guard.is_blacklisted(hash_a, pt)
