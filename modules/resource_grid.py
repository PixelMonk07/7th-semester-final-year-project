"""Simplified NR-style resource-grid mapping.

Uses 12 subcarriers per resource block and a centered DC guard.
This is an educational resource grid, not a complete PDSCH/DM-RS implementation.
"""
import numpy as np


def active_subcarrier_indices(fft_size: int, num_rb: int) -> np.ndarray:
    n_active = int(num_rb) * 12
    if n_active >= fft_size:
        raise ValueError("12 * num_rb must be smaller than FFT size.")
    half = n_active // 2
    center = fft_size // 2
    offsets = np.concatenate((np.arange(-half, 0), np.arange(1, n_active - half + 1)))
    indices = center + offsets
    if np.any(indices < 0) or np.any(indices >= fft_size):
        raise ValueError("Active subcarriers do not fit in the selected FFT size.")
    return indices.astype(int)


def map_symbols(symbols: np.ndarray, num_ofdm_symbols: int, fft_size: int,
                num_rb: int) -> tuple[np.ndarray, np.ndarray]:
    indices = active_subcarrier_indices(fft_size, num_rb)
    capacity = num_ofdm_symbols * len(indices)
    if len(symbols) != capacity:
        raise ValueError(f"Expected {capacity} QAM symbols, received {len(symbols)}.")
    grid = np.zeros((num_ofdm_symbols, fft_size), dtype=np.complex128)
    grid[:, indices] = symbols.reshape(num_ofdm_symbols, len(indices))
    return grid, indices


def extract_symbols(grid: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return grid[:, indices].reshape(-1)
