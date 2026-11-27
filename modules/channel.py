import numpy as np

C = 299_792_458.0


def thz_link_budget(carrier_hz=300e9, distance_m=10.0, absorption_db_per_km=0.5):
    if carrier_hz <= 0 or distance_m <= 0 or absorption_db_per_km < 0:
        raise ValueError("Carrier and distance must be positive; absorption cannot be negative")
    fspl = 20 * np.log10(4 * np.pi * distance_m * carrier_hz / C)
    absorption = absorption_db_per_km * distance_m / 1000
    return {
        "fspl_db": float(fspl),
        "molecular_absorption_db": float(absorption),
        "total_large_scale_loss_db": float(fspl + absorption),
    }


def make_thz_channel(fft_size=1024, carrier_hz=300e9, distance_m=10.0,
                     absorption_db_per_km=0.5):
    """Educational static three-path THz-inspired frequency-selective channel."""
    taps = np.array([1 + 0j, .28 * np.exp(1j * .7), .12 * np.exp(-1j * 1.1)])
    offsets = np.fft.fftshift(np.fft.fftfreq(fft_size)) * fft_size * 30e3
    absorption_db = absorption_db_per_km * distance_m / 1000 * (1 + np.abs(offsets) / carrier_hz)
    tilt = 10 ** (-absorption_db / 20)
    H = np.fft.fftshift(np.fft.fft(taps, n=fft_size)) * tilt
    H /= np.sqrt(np.mean(np.abs(H) ** 2))
    impulse = np.fft.ifft(np.fft.ifftshift(H))
    taps = impulse[:3]
    taps /= np.sqrt(np.sum(np.abs(taps) ** 2))
    return taps, thz_link_budget(carrier_hz, distance_m, absorption_db_per_km)


def blockage_profile(time_s, scenario="Blockage and recovery", blockage_start_s=5.0,
                     blockage_end_s=8.0, max_blockage_db=20.0, fade_duration_s=1.0, duration_s=12.0):
    """Return (extra_loss_db, state) for a deterministic time-varying scenario.

    States: Normal, Degraded, Blocked. Blockage is an additional large-scale
    attenuation applied to the signal, while receiver noise remains unchanged.
    """
    t = float(time_s)
    if scenario == "Normal LOS":
        return 0.0, "Normal"
    if scenario == "Gradual degradation":
        # Smoothly increase attenuation over the simulated interval (0..12 s).
        loss = max_blockage_db * np.clip(t / max(float(duration_s), 1e-6), 0.0, 1.0)
        state = "Normal" if loss < 3 else ("Degraded" if loss < max_blockage_db * .75 else "Blocked")
        return float(loss), state
    if scenario == "Sudden blockage":
        active = t >= blockage_start_s
        return (float(max_blockage_db), "Blocked") if active else (0.0, "Normal")
    if scenario != "Blockage and recovery":
        raise ValueError("Unknown channel scenario")

    start = float(blockage_start_s)
    end = max(float(blockage_end_s), start)
    fade = max(float(fade_duration_s), 1e-6)
    if t < start:
        return 0.0, "Normal"
    if t < start + fade:
        loss = max_blockage_db * np.clip((t - start) / fade, 0.0, 1.0)
        return float(loss), "Degraded" if loss < max_blockage_db * .75 else "Blocked"
    if t <= end:
        return float(max_blockage_db), "Blocked"
    if t < end + fade:
        loss = max_blockage_db * (1 - np.clip((t - end) / fade, 0.0, 1.0))
        return float(loss), "Blocked" if loss >= max_blockage_db * .75 else "Degraded"
    return 0.0, "Normal"


def apply_thz_channel(signal, snr_db, rng, fft_size=1024, carrier_hz=300e9,
                      distance_m=10.0, absorption_db_per_km=.5,
                      blockage_loss_db=0.0):
    """Apply multipath, blockage attenuation and AWGN.

    snr_db is the unblocked receive-referenced SNR. Noise power is set against
    the unblocked signal power; blockage attenuates the signal but not noise.
    """
    if blockage_loss_db < 0:
        raise ValueError("Blockage loss cannot be negative")
    taps, budget = make_thz_channel(fft_size, carrier_hz, distance_m, absorption_db_per_km)
    faded = np.convolve(signal, taps, mode="full")[:len(signal)]
    reference_power = np.mean(np.abs(faded) ** 2)
    attenuation = 10 ** (-float(blockage_loss_db) / 20)
    blocked_signal = faded * attenuation
    noise_power = reference_power / (10 ** (float(snr_db) / 10))
    noise = np.sqrt(noise_power / 2) * (
        rng.standard_normal(len(faded)) + 1j * rng.standard_normal(len(faded))
    )
    budget["blockage_loss_db"] = float(blockage_loss_db)
    budget["effective_snr_db"] = float(snr_db - blockage_loss_db)
    return blocked_signal + noise, taps, budget
