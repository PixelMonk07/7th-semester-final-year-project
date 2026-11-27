import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from simulator import run_link,run_adaptive_link,performance_sweep
from modules.ml_selector import AdaptiveModulationSelector

st.set_page_config(page_title="ML Adaptive THz-OFDM",page_icon="📡",layout="wide")
st.title("Performance Analysis of ML-Based Adaptive OFDM")
st.subheader("over a THz-Inspired Wireless Channel")
st.caption("QPSK / 16-QAM • OFDM FFT/IFFT and cyclic prefix • ML modulation selection")

with st.sidebar:
    st.header("Simulation controls")
    snr=st.slider("Receive-referenced SNR (dB)",-5,35,18)
    mode=st.selectbox("Mode",["ML Adaptive","Fixed QPSK","Fixed 16-QAM"])
    carrier=st.selectbox("Carrier frequency (GHz)",[140,220,300],index=2)
    distance=st.slider("Distance (m)",1,100,10)
    absorption=st.select_slider("Absorption coefficient (dB/km)",[.1,.5,1.,2.,5.],value=.5)
    seed=st.number_input("Random seed",0,999999,7)
    run=st.button("Run transmission",type="primary",use_container_width=True)

model=AdaptiveModulationSelector(target_ber=1e-3).train()
if run or "result" not in st.session_state:
    kw={"carrier_ghz":carrier,"distance_m":distance,"absorption_db_per_km":absorption}
    if mode=="ML Adaptive": r=run_adaptive_link(snr,model,int(seed),**kw)
    else: r=run_link("QPSK" if mode=="Fixed QPSK" else "16-QAM",snr,int(seed),**kw)
    st.session_state.result=r
    st.session_state.sweep=None
r=st.session_state.result
a,b,c,d=st.columns(4)
a.metric("Selected modulation",r["modulation"])
b.metric("Measured BER",f'{r["ber"]:.3e}')
c.metric("Net throughput",f'{r["throughput_bps_hz"]:.3f} bit/s/Hz')
d.metric("Transmitted bits",f'{r["total_bits"]:,}')
st.info(f'SNR: {r["snr_db"]} dB | Carrier: {r["carrier_ghz"]} GHz | Distance: {r["distance_m"]} m | FSPL: {r["link_budget"]["fspl_db"]:.2f} dB | Absorption: {r["link_budget"]["molecular_absorption_db"]:.5f} dB')
st.caption("SNR is defined after large-scale path-loss compensation/AGC. FSPL and molecular absorption are separately reported as link-budget context.")
t1,t2,t3=st.tabs(["Constellation","OFDM waveform","Performance graphs"])
with t1:
    fig,ax=plt.subplots(figsize=(7,5)); n=min(1500,len(r["tx_symbols"]))
    ax.scatter(r["tx_symbols"][:n].real,r["tx_symbols"][:n].imag,s=12,label="TX")
    ax.scatter(r["rx_symbols"][:n].real,r["rx_symbols"][:n].imag,s=12,alpha=.5,label="RX equalized")
    ax.set_title(r["modulation"]+" constellation"); ax.set_xlabel("I"); ax.set_ylabel("Q")
    ax.grid(); ax.axis("equal"); ax.legend(); st.pyplot(fig); plt.close(fig)
with t2:
    n=min(600,len(r["tx_waveform"])); fig,ax=plt.subplots(figsize=(10,4))
    ax.plot(r["tx_waveform"][:n].real,label="Transmitted")
    ax.plot(r["rx_waveform"][:n].real,alpha=.7,label="Received")
    ax.set_title("OFDM time-domain waveform"); ax.set_xlabel("Sample"); ax.grid(); ax.legend()
    st.pyplot(fig); plt.close(fig)
with t3:
    st.write("Compare fixed QPSK, fixed 16-QAM and ML-selected adaptive modulation.")
    if st.button("Run BER and throughput sweep"):
        with st.spinner("Running SNR sweep..."):
            st.session_state.sweep=pd.DataFrame(performance_sweep(
                list(range(-5,36,5)),int(seed),carrier_ghz=carrier,distance_m=distance,
                absorption_db_per_km=absorption))
    if st.session_state.sweep is not None:
        df=st.session_state.sweep
        left,right=st.columns(2)
        with left:
            fig,ax=plt.subplots(figsize=(7,4))
            for name,g in df.groupby("Mode"):
                ax.semilogy(g["SNR (dB)"],np.maximum(g["BER"],1e-6),marker="o",label=name)
            ax.set_title("BER vs SNR"); ax.set_xlabel("SNR (dB)"); ax.set_ylabel("BER")
            ax.grid(True,which="both"); ax.legend(); st.pyplot(fig); plt.close(fig)
        with right:
            fig,ax=plt.subplots(figsize=(7,4))
            for name,g in df.groupby("Mode"):
                ax.plot(g["SNR (dB)"],g["Throughput (bit/s/Hz)"],marker="o",label=name)
            ax.set_title("Throughput vs SNR"); ax.set_xlabel("SNR (dB)")
            ax.set_ylabel("Net throughput (bit/s/Hz)"); ax.grid(); ax.legend()
            st.pyplot(fig); plt.close(fig)
        st.dataframe(df,use_container_width=True)
        st.download_button("Download CSV",df.to_csv(index=False),
                           "thz_adaptive_ofdm_performance.csv","text/csv")
    else: st.info("Click the sweep button to generate the two performance graphs.")
with st.expander("ML model and assumptions"):
    st.write("A shallow DecisionTreeClassifier uses SNR (dB) as input and predicts QPSK or 16-QAM. Training labels are generated from approximate uncoded theoretical BER curves with target BER 1e-3.")
    st.write(f"Approximate 16-QAM selection threshold: {model.threshold_db():.2f} dB.")
    st.write("THz-inspired channel: 300-GHz-class carrier link budget, configurable molecular absorption coefficient, static three-path multipath and AWGN. Receiver uses perfect channel knowledge for one-tap equalization.")
    st.warning("Educational simplified baseband model, not a validated THz propagation model or a complete 3GPP NR modem. No pilots, channel estimation, coding, MIMO, beamforming, Doppler or RF hardware impairments.")
