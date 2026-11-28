"""Split long recordings (HTTP endpoint) into pieces the model handles like a voice command.

The model is computed on at most `max_s` seconds at a time: graphics memory grows with the longest piece
(2.5 GiB idle, 3.0 GiB after 30 s), and every piece is one turn in the shared queue, so a Wyoming request
(Home Assistant) waits at most behind one piece, never behind the whole file.

A cut is placed at the quietest moment between max_s - window_s and max_s after the start of the piece:
energy in 10 ms frames, smoothed over 200 ms, minimum of that - a pause between words or sentences if there
is one. Recordings up to max_s are not split at all (same result as one pass).
"""
from __future__ import annotations

import numpy as np

FRAME = 160          # 10 ms at 16 kHz
SMOOTH_FRAMES = 20   # 200 ms


def chunk_bounds(samples: np.ndarray, rate: int = 16000, max_s: float = 20.0,
                 window_s: float = 6.0) -> list[tuple[int, int]]:
    """[(start, end), ...] sample indices covering the whole signal, each piece at most max_s long."""
    n = int(samples.size)
    limit = int(max_s * rate)
    if n <= limit:
        return [(0, n)]
    window = int(min(window_s, max_s / 2) * rate)
    frame = max(1, FRAME * rate // 16000)
    bounds, start = [], 0
    while n - start > limit:
        lo, hi = start + limit - window, start + limit
        seg = samples[lo:hi].astype(np.float64)
        frames = seg[: seg.size // frame * frame].reshape(-1, frame)
        energy = (frames * frames).mean(axis=1)
        k = min(SMOOTH_FRAMES, energy.size)
        smooth = np.convolve(energy, np.ones(k) / k, mode="valid")
        cut = lo + (int(np.argmin(smooth)) + k // 2) * frame
        cut = min(max(cut, lo), hi)
        bounds.append((start, cut))
        start = cut
    bounds.append((start, n))
    return bounds
