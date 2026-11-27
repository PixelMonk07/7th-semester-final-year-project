import numpy as np
C = 299_792_458.0

def thz_link_budget(carrier_hz=300e9, distance_m=10.0, absorption_db_per_km=0.5):
    fspl = 20*np.log10(4*np.pi*distance_m*carrier_hz/C)
    absorption = absorption_db_per_km*distance_m/1000
    return {"fspl_db": float(fspl), "molecular_absorption_db": float(absorption),
            "total_large_scale_loss_db": float(fspl+absorption)}

def make_thz_channel(fft_size=1024, carrier_hz=300e9, distance_m=10.0,
                     absorption_db_per_km=0.5):
    # Educational static three-path THz-inspired channel.
    taps = np.array([1+0j, .28*np.exp(1j*.7), .12*np.exp(-1j*1.1)])
    # Molecular absorption contributes a small frequency-dependent attenuation.
    offsets = np.fft.fftshift(np.fft.fftfreq(fft_size))*fft_size*30e3
    absorption_db = absorption_db_per_km*distance_m/1000*(1+np.abs(offsets)/carrier_hz)
    tilt = 10**(-absorption_db/20)
    H = np.fft.fftshift(np.fft.fft(taps, n=fft_size))*tilt
    H /= np.sqrt(np.mean(np.abs(H)**2))
    impulse = np.fft.ifft(np.fft.ifftshift(H))
    taps = impulse[:3]
    taps /= np.sqrt(np.sum(np.abs(taps)**2))
    return taps, thz_link_budget(carrier_hz, distance_m, absorption_db_per_km)

def apply_thz_channel(signal, snr_db, rng, fft_size=1024, carrier_hz=300e9,
                      distance_m=10.0, absorption_db_per_km=.5):
    taps, budget = make_thz_channel(fft_size, carrier_hz, distance_m, absorption_db_per_km)
    faded = np.convolve(signal, taps, mode="full")[:len(signal)]
    p = np.mean(np.abs(faded)**2)
    noise_p = p/(10**(snr_db/10))
    noise = np.sqrt(noise_p/2)*(rng.standard_normal(len(faded))+1j*rng.standard_normal(len(faded)))
    return faded+noise, taps, budget
