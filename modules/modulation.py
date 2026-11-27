import numpy as np

def bits_per_symbol(scheme):
    if scheme == "QPSK": return 2
    if scheme == "16-QAM": return 4
    raise ValueError("Use QPSK or 16-QAM")

def _g2b(g):
    b = np.asarray(g, dtype=int).copy()
    shift = 1
    while np.any(b >> shift):
        b ^= b >> shift
        shift <<= 1
    return b

def _b2g(b):
    b = np.asarray(b, dtype=int)
    return b ^ (b >> 1)

def modulate(bits, scheme):
    bits = np.asarray(bits, dtype=np.uint8).reshape(-1)
    k = bits_per_symbol(scheme)
    if len(bits) % k: raise ValueError(f"Bit count must be divisible by {k}")
    half = k // 2
    b = bits.reshape(-1, k)
    ig = b[:, :half] @ (1 << np.arange(half-1, -1, -1))
    qg = b[:, half:] @ (1 << np.arange(half-1, -1, -1))
    side = 2 ** half
    norm = np.sqrt(2/3 * (side**2 - 1))
    return ((2*_g2b(ig)-(side-1)) + 1j*(2*_g2b(qg)-(side-1))) / norm

def demodulate(symbols, scheme):
    symbols = np.asarray(symbols).reshape(-1)
    k = bits_per_symbol(scheme); half = k//2; side = 2**half
    norm = np.sqrt(2/3 * (side**2-1))
    levels = np.arange(-(side-1), side, 2)
    ii = np.argmin(np.abs(symbols.real[:,None]*norm-levels), axis=1)
    qi = np.argmin(np.abs(symbols.imag[:,None]*norm-levels), axis=1)
    ig, qg = _b2g(ii), _b2g(qi)
    out = np.empty((len(symbols), k), dtype=np.uint8)
    for j in range(half):
        shift = half-1-j
        out[:,j] = (ig >> shift) & 1
        out[:,half+j] = (qg >> shift) & 1
    return out.reshape(-1)
