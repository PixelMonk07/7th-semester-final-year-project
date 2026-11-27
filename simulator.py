import numpy as np
from modules.modulation import modulate, demodulate, bits_per_symbol
from modules.ofdm import ofdm_modulate, ofdm_demodulate, channel_frequency_response
from modules.channel import apply_thz_channel, blockage_profile
from modules.ml_selector import AdaptiveModulationSelector
from modules.metrics import bit_error_rate, net_throughput

STRATEGIES = ["Fixed QPSK", "Fixed 16-QAM", "Conventional Adaptive", "ML Adaptive"]


def run_link(modulation="QPSK", snr_db=15, seed=7, fft_size=1024,
             num_data_subcarriers=600, num_ofdm_symbols=14, cp_length=72,
             carrier_ghz=300, distance_m=10, absorption_db_per_km=.5,
             blockage_loss_db=0.0, channel_state="Normal"):
    if num_data_subcarriers >= fft_size:
        raise ValueError("Data carriers must be fewer than FFT size")
    if blockage_loss_db < 0:
        raise ValueError("Blockage loss cannot be negative")
    k = bits_per_symbol(modulation)
    n_qam = num_data_subcarriers * num_ofdm_symbols
    rng = np.random.default_rng(seed)
    tx_bits = rng.integers(0, 2, n_qam * k, dtype=np.uint8)
    tx_symbols = modulate(tx_bits, modulation)
    half = num_data_subcarriers // 2
    center = fft_size // 2
    indices = np.r_[np.arange(center-half, center),
                    np.arange(center+1, center+1+(num_data_subcarriers-half))]
    if indices[-1] >= fft_size:
        raise ValueError("Active carriers exceed FFT")
    grid = np.zeros((num_ofdm_symbols, fft_size), complex)
    grid[:, indices] = tx_symbols.reshape(num_ofdm_symbols, num_data_subcarriers)
    tx_wave = ofdm_modulate(grid, cp_length)
    rx_wave, taps, budget = apply_thz_channel(
        tx_wave, snr_db, rng, fft_size, carrier_ghz * 1e9, distance_m,
        absorption_db_per_km, blockage_loss_db
    )
    rx_grid = ofdm_demodulate(rx_wave, fft_size, cp_length, num_ofdm_symbols)
    H = channel_frequency_response(taps, fft_size)
    H = np.where(np.abs(H) < 1e-9, 1e-9 + 0j, H)
    eq = rx_grid / H[None, :]
    rx_symbols = eq[:, indices].reshape(-1)
    rx_bits = demodulate(rx_symbols, modulation)
    ber, errors = bit_error_rate(tx_bits, rx_bits)
    throughput = net_throughput(modulation, ber, num_data_subcarriers / fft_size,
                                fft_size, cp_length)
    return {
        "modulation": modulation, "snr_db": float(snr_db),
        "effective_snr_db": float(snr_db - blockage_loss_db),
        "blockage_loss_db": float(blockage_loss_db), "channel_state": channel_state,
        "tx_bits": tx_bits, "rx_bits": rx_bits, "tx_symbols": tx_symbols,
        "rx_symbols": rx_symbols, "tx_waveform": tx_wave, "rx_waveform": rx_wave,
        "ber": ber, "bit_errors": errors, "total_bits": len(tx_bits),
        "throughput_bps_hz": throughput, "channel_taps": taps, "link_budget": budget,
        "carrier_ghz": carrier_ghz, "distance_m": distance_m,
        "fft_size": fft_size, "cp_length": cp_length, "active_indices": indices,
    }


def run_adaptive_link(snr_db=15, selector=None, seed=7, **kwargs):
    selector = selector or AdaptiveModulationSelector().train()
    scheme = selector.predict(snr_db)
    result = run_link(scheme, snr_db, seed, **kwargs)
    result["ml_selected_modulation"] = scheme
    return result


def _conventional_threshold_db(target_ber=1e-3):
    """Find the theoretical uncoded 16-QAM SNR threshold for target BER."""
    model = AdaptiveModulationSelector(target_ber=target_ber).train()
    # The selector's threshold is a transparent baseline derived from the same
    # approximate BER policy, not a claim of an empirically optimal threshold.
    return model.threshold_db()


def _choose_adaptive(strategy, effective_snr_db, model, target_ber,
                     previous_modulation=None, hysteresis_db=2.0):
    threshold = _conventional_threshold_db(target_ber)
    if strategy == "Conventional Adaptive":
        candidate = "16-QAM" if effective_snr_db >= threshold else "QPSK"
    elif strategy == "ML Adaptive":
        candidate = model.predict(effective_snr_db)
    else:
        raise ValueError("Adaptive strategy must be Conventional Adaptive or ML Adaptive")

    # Hysteresis avoids toggling when SNR fluctuates near the decision boundary.
    if previous_modulation == "16-QAM" and candidate == "QPSK":
        if effective_snr_db >= threshold - hysteresis_db:
            return "16-QAM"
    if previous_modulation == "QPSK" and candidate == "16-QAM":
        if effective_snr_db < threshold + hysteresis_db:
            return "QPSK"
    return candidate


def performance_sweep(snr_values, seed=10, target_ber=1e-3, **kwargs):
    model = AdaptiveModulationSelector(target_ber=target_ber).train()
    threshold = _conventional_threshold_db(target_ber)
    rows = []
    for i, snr in enumerate(snr_values):
        schemes = [
            ("Fixed QPSK", "QPSK"),
            ("Fixed 16-QAM", "16-QAM"),
            ("Conventional Adaptive", "16-QAM" if snr >= threshold else "QPSK"),
            ("ML Adaptive", model.predict(snr)),
        ]
        for j, (strategy, scheme) in enumerate(schemes):
            r = run_link(scheme, snr, seed + i, **kwargs)
            rows.append({
                "SNR (dB)": float(snr), "Strategy": strategy,
                "Modulation": scheme, "BER": r["ber"],
                "Throughput (bit/s/Hz)": r["throughput_bps_hz"],
                "Target BER": target_ber, "Reliability met": r["ber"] <= target_ber,
            })
    return rows


def run_dynamic_experiment(scenario="Blockage and recovery", strategy="ML Adaptive",
                           base_snr_db=24, duration_s=12, step_s=.5,
                           blockage_start_s=5, blockage_end_s=8,
                           blockage_loss_db=20, target_ber=1e-3,
                           hysteresis_db=2, seed=100, **link_kwargs):
    """Run one strategy over a changing channel and return per-frame records."""
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy must be one of {STRATEGIES}")
    model = AdaptiveModulationSelector(target_ber=target_ber).train()
    times = np.arange(0, duration_s + step_s / 2, step_s)
    rows = []
    previous = None
    for frame, time_s in enumerate(times):
        loss, state = blockage_profile(
            time_s, scenario, blockage_start_s, blockage_end_s, blockage_loss_db,
            duration_s=duration_s
        )
        effective_snr = base_snr_db - loss
        if strategy == "Fixed QPSK":
            modulation = "QPSK"
        elif strategy == "Fixed 16-QAM":
            modulation = "16-QAM"
        else:
            modulation = _choose_adaptive(strategy, effective_snr, model, target_ber,
                                          previous, hysteresis_db)
        result = run_link(
            modulation, base_snr_db, seed + frame, blockage_loss_db=loss,
            channel_state=state, **link_kwargs
        )
        previous = modulation
        rows.append({
            "Time (s)": float(time_s), "Strategy": strategy,
            "Channel state": state, "Base SNR (dB)": float(base_snr_db),
            "Blockage loss (dB)": float(loss),
            "Effective SNR (dB)": float(effective_snr),
            "Modulation": modulation, "BER": result["ber"],
            "Bit errors": result["bit_errors"], "Total bits": result["total_bits"],
            "Throughput (bit/s/Hz)": result["throughput_bps_hz"],
            "Target BER": float(target_ber),
            "Reliability met": bool(result["ber"] <= target_ber),
        })
    return rows


def compare_dynamic_strategies(scenario="Blockage and recovery", strategies=None, **kwargs):
    strategies = strategies or STRATEGIES
    rows = []
    for index, strategy in enumerate(strategies):
        rows.extend(run_dynamic_experiment(strategy=strategy, seed=kwargs.get("seed", 100), **{
            k: v for k, v in kwargs.items() if k != "seed"
        }))
    return rows


def summarize_dynamic_results(rows):
    """Summarise per-frame outcomes; BER is weighted by transmitted bit count."""
    summaries = []
    for strategy in dict.fromkeys(row["Strategy"] for row in rows):
        group = [row for row in rows if row["Strategy"] == strategy]
        total_bits = sum(row["Total bits"] for row in group)
        total_errors = sum(row["Bit errors"] for row in group)
        mods = [row["Modulation"] for row in group]
        summaries.append({
            "Strategy": strategy,
            "Average BER (weighted)": total_errors / total_bits if total_bits else 0.0,
            "Average throughput (bit/s/Hz)": float(np.mean([r["Throughput (bit/s/Hz)"] for r in group])),
            "Target-BER compliance (%)": 100 * np.mean([r["Reliability met"] for r in group]),
            "16-QAM usage (%)": 100 * np.mean([m == "16-QAM" for m in mods]),
            "Modulation switches": sum(a != b for a, b in zip(mods, mods[1:])),
            "Frames": len(group),
        })
    return summaries
