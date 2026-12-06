"""Fast image hashing, 8x12 block grid differencing, and luma statistics."""
from __future__ import annotations

from typing import Optional, Sequence, Tuple
import cv2
import numpy as np


def to_gray(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def compute_phash64(image: np.ndarray) -> int:
    """Compute 64-bit perceptual hash (32x32 DCT -> 8x8 low-freq median threshold)."""
    gray = to_gray(image)
    small = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    dct = cv2.dct(small)
    low = dct[:8, :8].flatten()
    # Exclude DC component [0] when computing median for brightness invariance
    med = float(np.median(low[1:]))
    bits = (low > med).astype(np.uint8)
    h = 0
    for b in bits:
        h = (h << 1) | int(b)
    return h


def phash_to_hex(h: int) -> str:
    return f"{h:016x}"


def hamming_distance(a: int, b: int) -> int:
    return (int(a) ^ int(b)).bit_count()


def compute_block_grid_similarity(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    rows: int = 12,
    cols: int = 8,
) -> np.ndarray:
    """Vectorized 12x8 (rows x cols) block similarity matrix in [0.0, 1.0]."""
    cell_w, cell_h = 24, 24
    target_w, target_h = cols * cell_w, rows * cell_h
    p = cv2.resize(prev_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    c = cv2.resize(curr_gray, (target_w, target_h), interpolation=cv2.INTER_AREA)
    diff = np.abs(p.astype(np.int16) - c.astype(np.int16))
    blocks = diff.reshape(rows, cell_h, cols, cell_w).mean(axis=(1, 3))
    sim = 1.0 - (blocks / 255.0)
    return np.clip(sim, 0.0, 1.0)


def compute_block_diff_entropy(sim_grid: np.ndarray) -> Tuple[float, float, float]:
    """Return (entropy_bits, mean_diff, active_block_ratio) from 12x8 similarity grid."""
    diff_grid = np.clip(1.0 - sim_grid, 0.0, 1.0)
    mean_diff = float(diff_grid.mean())
    active_ratio = float((diff_grid > 0.03).mean())
    total = float(diff_grid.sum())
    if total <= 1e-9:
        return 0.0, 0.0, 0.0
    probs = (diff_grid.flatten() / total)
    probs = probs[probs > 1e-12]
    entropy = float(-np.sum(probs * np.log2(probs)))
    return entropy, mean_diff, active_ratio


def compute_body_luma_stats(image: np.ndarray, margin_ratio: float = 0.05) -> Tuple[float, float]:
    """Compute (variance, mean) of body luma excluding top/bottom system bars."""
    gray = to_gray(image)
    h = gray.shape[0]
    m = max(0, int(round(h * margin_ratio)))
    body = gray[m : max(m + 1, h - m), :]
    return float(np.var(body)), float(np.mean(body))


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def compute_grid_sig_384(frame_bgr: np.ndarray) -> bytes:
    """Compute 384-bit (48B) 24x16 grid signature comparing each cell >= global mean."""
    gray = to_gray(frame_bgr)
    small = cv2.resize(gray, (16, 24), interpolation=cv2.INTER_AREA)
    mean_val = float(small.mean())
    bits = (small >= mean_val).astype(np.uint8).reshape(-1)
    return np.packbits(bits).tobytes()


def masked_hamming_ratio(
    sig_a: bytes,
    sig_b: bytes,
    mask_static: Optional[bytes] = None,
) -> float:
    """Vectorized masked Hamming distance ratio in [0.0, 1.0] over 48-byte (384-bit) signatures."""
    if len(sig_a) != 48 or len(sig_b) != 48:
        raise ValueError(f"Expected 48-byte signatures, got {len(sig_a)} and {len(sig_b)}")
    a = np.frombuffer(sig_a, dtype=np.uint8)
    b = np.frombuffer(sig_b, dtype=np.uint8)
    if mask_static is None:
        diff = int(_POPCOUNT_LUT[np.bitwise_xor(a, b)].sum())
        return diff / 384.0
    if len(mask_static) != 48:
        raise ValueError(f"Expected 48-byte mask_static, got {len(mask_static)}")
    m = np.frombuffer(mask_static, dtype=np.uint8)
    diff = int(_POPCOUNT_LUT[np.bitwise_and(np.bitwise_xor(a, b), m)].sum())
    denom = max(1, int(_POPCOUNT_LUT[m].sum()))
    return diff / float(denom)


def compute_static_mask_from_frames(
    frames: Sequence[np.ndarray],
    var_percentile: float = 65.0,
) -> Tuple[bytes, bytes]:
    """Compute (mask_static_384 [48B], wgrid_quant [384B]) from a sequence of frames."""
    if not frames:
        return b"\xff" * 48, bytes([255] * 384)
    grids = np.stack(
        [cv2.resize(to_gray(f), (16, 24), interpolation=cv2.INTER_AREA).astype(np.float32) for f in frames],
        axis=0,
    )
    var_map = np.var(grids, axis=0).reshape(-1)
    thresh = max(15.0, float(np.percentile(var_map, var_percentile)))
    static_bits = (var_map <= thresh).astype(np.uint8)
    mask_bytes = np.packbits(static_bits).tobytes()

    max_var = max(1e-6, float(var_map.max()))
    importance = np.clip(1.0 - (var_map / max_var), 0.0, 1.0)
    wgrid_quant = np.round(importance * 255.0).astype(np.uint8).tobytes()
    return mask_bytes, wgrid_quant
