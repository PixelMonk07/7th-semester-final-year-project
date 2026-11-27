import numpy as np
from .modulation import bits_per_symbol

def bit_error_rate(tx, rx):
    tx=np.asarray(tx,dtype=np.uint8).ravel(); rx=np.asarray(rx,dtype=np.uint8).ravel()
    if len(tx)!=len(rx): raise ValueError("Bit arrays must have equal lengths")
    errors=int(np.count_nonzero(tx!=rx))
    return (errors/len(tx) if len(tx) else 0.0), errors

def net_throughput(modulation, ber, active_fraction, fft_size, cp_length):
    cp_eff=fft_size/(fft_size+cp_length)
    return bits_per_symbol(modulation)*active_fraction*cp_eff*max(0.0,1.0-ber)
