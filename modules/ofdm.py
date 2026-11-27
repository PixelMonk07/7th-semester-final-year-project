import numpy as np

def ofdm_modulate(grid, cp_length):
    n = grid.shape[1]
    if not 0 < cp_length < n: raise ValueError("Invalid cyclic prefix length")
    time = np.fft.ifft(np.fft.ifftshift(grid, axes=1), axis=1) * np.sqrt(n)
    return np.concatenate([time[:, -cp_length:], time], axis=1).reshape(-1)

def ofdm_demodulate(waveform, fft_size, cp_length, num_symbols):
    block = fft_size + cp_length
    if len(waveform) != block*num_symbols: raise ValueError("Waveform size mismatch")
    useful = np.asarray(waveform).reshape(num_symbols, block)[:, cp_length:]
    return np.fft.fftshift(np.fft.fft(useful, axis=1)/np.sqrt(fft_size), axes=1)

def channel_frequency_response(taps, fft_size):
    return np.fft.fftshift(np.fft.fft(taps, n=fft_size))
