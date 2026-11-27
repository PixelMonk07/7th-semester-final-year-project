import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

from simulator import (
    run_link, run_adaptive_link, performance_sweep,
    compare_dynamic_strategies, summarize_dynamic_results, STRATEGIES,
)
from modules.ml_selector import AdaptiveModulationSelector

st.set_page_config(page_title="ML Adaptive THz-OFDM", page_icon="📡", layout="wide")
st.title("Performance Analysis of ML-Based Adaptive OFDM")
st.subheader("over a THz-Inspired Wireless Channel")
st.caption("QPSK / 16-QAM • OFDM FFT/IFFT and cyclic prefix • ML adaptation • Dynamic blockage")

with st.sidebar:
    st.header("Link configuration")
    snr = st.slider("Unblocked receive-referenced SNR (dB)", -5, 35, 24)
    mode = st.selectbox("Single-link mode", ["ML Adaptive", "Fixed QPSK", "Fixed 16-QAM"])
    carrier = st.selectbox("Carrier frequency (GHz)", [140, 220, 300], index=2)
    distance = st.slider("Distance (m)", 1, 100, 10)
    absorption = st.select_slider("Absorption coefficient (dB/km)", [.1, .5, 1., 2., 5.], value=.5)
    target_ber = st.select_slider("Target BER", [1e-2, 1e-3, 1e-4], value=1e-3, format_func=lambda x: f"{x:.0e}")
    hysteresis = st.slider("Adaptive switching hysteresis (dB)", 0.0, 5.0, 2.0, .5)
    seed = st.number_input("Random seed", 0, 999999, 7)
    run = st.button("Run single transmission", type="primary", use_container_width=True)

model = AdaptiveModulationSelector(target_ber=target_ber).train()
link_kwargs = {"carrier_ghz": carrier, "distance_m": distance,
               "absorption_db_per_km": absorption}
if run or "single_result" not in st.session_state:
    if mode == "ML Adaptive":
        result = run_adaptive_link(snr, model, int(seed), **link_kwargs)
    else:
        scheme = "QPSK" if mode == "Fixed QPSK" else "16-QAM"
        result = run_link(scheme, snr, int(seed), **link_kwargs)
    st.session_state.single_result = result

r = st.session_state.single_result
a, b, c, d = st.columns(4)
a.metric("Selected modulation", r["modulation"])
b.metric("Measured BER", f'{r["ber"]:.3e}')
c.metric("Net throughput", f'{r["throughput_bps_hz"]:.3f} bit/s/Hz')
d.metric("Transmitted bits", f'{r["total_bits"]:,}')
st.info(
    f'SNR: {r["snr_db"]} dB | Carrier: {r["carrier_ghz"]} GHz | '
    f'Distance: {r["distance_m"]} m | FSPL: {r["link_budget"]["fspl_db"]:.2f} dB | '
    f'Absorption: {r["link_budget"]["molecular_absorption_db"]:.5f} dB'
)
st.caption("The SNR control is the unblocked receive-referenced SNR. Dynamic blockage attenuates signal power while receiver noise remains fixed. FSPL and molecular absorption are separately reported as link-budget context.")

t1, t2, t3, t4 = st.tabs([
    "Constellation & waveform", "Four-strategy comparison",
    "Dynamic blockage simulation", "Model & assumptions"
])

with t1:
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 5))
        n = min(1500, len(r["tx_symbols"]))
        ax.scatter(r["tx_symbols"][:n].real, r["tx_symbols"][:n].imag, s=12, label="TX")
        ax.scatter(r["rx_symbols"][:n].real, r["rx_symbols"][:n].imag, s=12, alpha=.5, label="RX equalized")
        ax.set_title(r["modulation"] + " constellation")
        ax.set_xlabel("I"); ax.set_ylabel("Q"); ax.grid(); ax.axis("equal"); ax.legend()
        st.pyplot(fig); plt.close(fig)
    with right:
        n = min(600, len(r["tx_waveform"]))
        fig, ax = plt.subplots(figsize=(7, 5))
        ax.plot(r["tx_waveform"][:n].real, label="Transmitted")
        ax.plot(r["rx_waveform"][:n].real, alpha=.7, label="Received")
        ax.set_title("OFDM time-domain waveform")
        ax.set_xlabel("Sample"); ax.grid(); ax.legend()
        st.pyplot(fig); plt.close(fig)

with t2:
    st.write("Compare fixed modulation with conventional threshold-based and ML-based adaptation under identical unblocked SNR points.")
    if st.button("Run four-strategy SNR sweep", key="run_static_sweep"):
        with st.spinner("Running four-strategy SNR sweep..."):
            st.session_state.static_sweep = pd.DataFrame(performance_sweep(
                list(range(-5, 36, 5)), int(seed), target_ber=target_ber, **link_kwargs
            ))
    if "static_sweep" in st.session_state:
        df = st.session_state.static_sweep
        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, group in df.groupby("Strategy"):
                ax.semilogy(group["SNR (dB)"], np.maximum(group["BER"], 1e-6), marker="o", label=name)
            ax.axhline(target_ber, linestyle="--", label="Target BER")
            ax.set_title("BER vs SNR"); ax.set_xlabel("SNR (dB)"); ax.set_ylabel("BER")
            ax.grid(True, which="both"); ax.legend(fontsize=8)
            st.pyplot(fig); plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, group in df.groupby("Strategy"):
                ax.plot(group["SNR (dB)"], group["Throughput (bit/s/Hz)"], marker="o", label=name)
            ax.set_title("Throughput vs SNR"); ax.set_xlabel("SNR (dB)")
            ax.set_ylabel("Net throughput (bit/s/Hz)"); ax.grid(); ax.legend(fontsize=8)
            st.pyplot(fig); plt.close(fig)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download SNR sweep CSV", df.to_csv(index=False),
                           "thz_ofdm_four_strategy_snr_sweep.csv", "text/csv")
    else:
        st.info("Run the SNR sweep to generate the comparison graphs and CSV report.")

with t3:
    st.write("Simulate an indoor link whose signal is attenuated by an obstacle. The receiver noise floor stays fixed, so the effective SNR falls during blockage.")
    c1, c2, c3 = st.columns(3)
    with c1:
        scenario = st.selectbox("Channel scenario", [
            "Blockage and recovery", "Normal LOS", "Gradual degradation", "Sudden blockage"
        ])
        duration = st.slider("Simulation duration (seconds)", 6, 30, 12)
    with c2:
        block_start = st.slider("Blockage starts (seconds)", 1, 20, 5)
        block_end = st.slider("Blockage ends (seconds)", 2, 25, 8)
    with c3:
        block_loss = st.slider("Maximum blockage attenuation (dB)", 5, 35, 20)
        time_step = st.select_slider("Frame interval (seconds)", [.25, .5, 1.0], value=.5)

    if block_end <= block_start:
        st.warning("Blockage end time should be later than its start time.")
    if st.button("Run dynamic four-strategy experiment", type="primary", key="run_dynamic"):
        if block_end <= block_start and scenario == "Blockage and recovery":
            st.error("Please set the blockage end time later than the start time.")
        else:
            with st.spinner("Simulating channel variation and four transmission strategies..."):
                dynamic_rows = compare_dynamic_strategies(
                    scenario=scenario, strategies=STRATEGIES,
                    base_snr_db=snr, duration_s=duration, step_s=time_step,
                    blockage_start_s=block_start, blockage_end_s=block_end,
                    blockage_loss_db=block_loss, target_ber=target_ber,
                    hysteresis_db=hysteresis, seed=int(seed), **link_kwargs
                )
                st.session_state.dynamic_rows = pd.DataFrame(dynamic_rows)
                st.session_state.dynamic_summary = pd.DataFrame(summarize_dynamic_results(dynamic_rows))

    if "dynamic_rows" in st.session_state:
        df = st.session_state.dynamic_rows
        summary = st.session_state.dynamic_summary
        st.markdown("#### Experiment summary")
        st.dataframe(summary, use_container_width=True, hide_index=True)
        st.markdown("#### Channel and adaptation timeline")
        fig, ax = plt.subplots(figsize=(11, 4))
        channel = df[df["Strategy"] == "ML Adaptive"]
        ax.plot(channel["Time (s)"], channel["Effective SNR (dB)"], marker="o", label="Effective SNR")
        ax.plot(channel["Time (s)"], channel["Blockage loss (dB)"], linestyle="--", label="Blockage attenuation")
        ax.set_xlabel("Time (s)"); ax.set_ylabel("dB"); ax.grid(); ax.legend()
        ax.set_title("Time-varying channel condition (same channel for all strategies)")
        st.pyplot(fig); plt.close(fig)

        plot1, plot2 = st.columns(2)
        with plot1:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, group in df.groupby("Strategy"):
                ax.step(group["Time (s)"], group["Modulation"].map({"QPSK": 2, "16-QAM": 4}), where="post", label=name)
            ax.set_yticks([2, 4], ["QPSK", "16-QAM"])
            ax.set_xlabel("Time (s)"); ax.set_title("Selected modulation over time")
            ax.grid(); ax.legend(fontsize=7)
            st.pyplot(fig); plt.close(fig)
        with plot2:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, group in df.groupby("Strategy"):
                ax.plot(group["Time (s)"], group["Throughput (bit/s/Hz)"], marker=".", label=name)
            ax.set_xlabel("Time (s)"); ax.set_ylabel("bit/s/Hz")
            ax.set_title("Throughput over time"); ax.grid(); ax.legend(fontsize=7)
            st.pyplot(fig); plt.close(fig)

        plot3, plot4 = st.columns(2)
        with plot3:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name, group in df.groupby("Strategy"):
                ax.semilogy(group["Time (s)"], np.maximum(group["BER"], 1e-6), marker=".", label=name)
            ax.axhline(target_ber, linestyle="--", label="Target BER")
            ax.set_xlabel("Time (s)"); ax.set_ylabel("BER")
            ax.set_title("Measured BER over time"); ax.grid(True, which="both"); ax.legend(fontsize=7)
            st.pyplot(fig); plt.close(fig)
        with plot4:
            compliance = df.groupby("Strategy")["Reliability met"].mean().mul(100).sort_values()
            fig, ax = plt.subplots(figsize=(7, 4))
            compliance.plot(kind="barh", ax=ax)
            ax.set_xlim(0, 100); ax.set_xlabel("Frames meeting target BER (%)")
            ax.set_title("Reliability compliance"); ax.grid(axis="x")
            st.pyplot(fig); plt.close(fig)

        st.markdown("#### Per-frame simulation data")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button("Download dynamic experiment CSV", df.to_csv(index=False),
                           "thz_ofdm_dynamic_blockage_frames.csv", "text/csv")
        st.download_button("Download strategy summary CSV", summary.to_csv(index=False),
                           "thz_ofdm_dynamic_blockage_summary.csv", "text/csv")
        st.caption("Reliability compliance is calculated from measured frame BER. With finite frame lengths, a measured BER of zero means no bit errors were observed in that frame; it does not prove the true BER is exactly zero.")
    else:
        st.info("Choose a scenario and run the dynamic experiment to see SNR, modulation, BER, throughput and reliability timelines.")

with t4:
    st.write("The ML selector is a shallow DecisionTreeClassifier trained on synthetic labels generated from approximate uncoded BER curves.")
    st.write(f"Approximate 16-QAM decision threshold for the selected target BER: {model.threshold_db():.2f} dB.")
    st.write(f"Reliability target: {target_ber:.0e}; adaptive switching hysteresis: {hysteresis:.1f} dB.")
    st.write("Conventional adaptive modulation uses the analytical threshold directly. ML adaptive modulation uses the trained decision tree. Both are compared with fixed QPSK and fixed 16-QAM.")
    st.warning("Educational simplified baseband model, not a validated THz propagation model or a complete 3GPP NR modem. The blockage profile is a configurable attenuation scenario, not a calibrated human-body diffraction model. Receiver uses perfect channel knowledge for one-tap equalisation. Pilots, channel estimation, coding, MIMO, beamforming, Doppler and RF hardware impairments are not modelled.")
