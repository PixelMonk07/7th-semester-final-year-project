"""Frequency-domain equalization helpers."""
import numpy as np


def equalize_grid(received_grid: np.ndarray, taps: np.ndarray) -> np.ndarray:
    """Perfect-CSI one-tap frequency-domain equalization for a static channel."""
    fft_size = received_grid.shape[1]
    h = np.fft.fft(taps, n=fft_size)
    h_shifted = np.fft.fftshift(h)
    safe_h = np.where(np.abs(h_shifted) < 1e-10, 1e-10 + 0j, h_shifted)
    return received_grid / safe_h[None, :]
