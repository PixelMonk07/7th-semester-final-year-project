import numpy as np
from modules.modulation import modulate, demodulate, bits_per_symbol
from modules.ofdm import ofdm_modulate, ofdm_demodulate, channel_frequency_response
from modules.channel import apply_thz_channel
from modules.ml_selector import AdaptiveModulationSelector
from modules.metrics import bit_error_rate, net_throughput

def run_link(modulation="QPSK", snr_db=15, seed=7, fft_size=1024,
             num_data_subcarriers=600, num_ofdm_symbols=14, cp_length=72,
             carrier_ghz=300, distance_m=10, absorption_db_per_km=.5):
    if num_data_subcarriers >= fft_size: raise ValueError("Data carriers must be fewer than FFT size")
    k=bits_per_symbol(modulation); n_qam=num_data_subcarriers*num_ofdm_symbols
    rng=np.random.default_rng(seed)
    tx_bits=rng.integers(0,2,n_qam*k,dtype=np.uint8)
    tx_symbols=modulate(tx_bits,modulation)
    half=num_data_subcarriers//2; center=fft_size//2
    indices=np.r_[np.arange(center-half,center),
                  np.arange(center+1,center+1+(num_data_subcarriers-half))]
    if indices[-1]>=fft_size: raise ValueError("Active carriers exceed FFT")
    grid=np.zeros((num_ofdm_symbols,fft_size),complex)
    grid[:,indices]=tx_symbols.reshape(num_ofdm_symbols,num_data_subcarriers)
    tx_wave=ofdm_modulate(grid,cp_length)
    rx_wave,taps,budget=apply_thz_channel(tx_wave,snr_db,rng,fft_size,carrier_ghz*1e9,
                                          distance_m,absorption_db_per_km)
    rx_grid=ofdm_demodulate(rx_wave,fft_size,cp_length,num_ofdm_symbols)
    H=channel_frequency_response(taps,fft_size)
    H=np.where(np.abs(H)<1e-9,1e-9+0j,H)
    eq=rx_grid/H[None,:]
    rx_symbols=eq[:,indices].reshape(-1)
    rx_bits=demodulate(rx_symbols,modulation)
    ber,errors=bit_error_rate(tx_bits,rx_bits)
    throughput=net_throughput(modulation,ber,num_data_subcarriers/fft_size,fft_size,cp_length)
    return {"modulation":modulation,"snr_db":float(snr_db),"tx_bits":tx_bits,"rx_bits":rx_bits,
            "tx_symbols":tx_symbols,"rx_symbols":rx_symbols,"tx_waveform":tx_wave,
            "rx_waveform":rx_wave,"ber":ber,"bit_errors":errors,"total_bits":len(tx_bits),
            "throughput_bps_hz":throughput,"channel_taps":taps,"link_budget":budget,
            "carrier_ghz":carrier_ghz,"distance_m":distance_m,"fft_size":fft_size,
            "cp_length":cp_length,"active_indices":indices}

def run_adaptive_link(snr_db=15, selector=None, seed=7, **kwargs):
    selector=selector or AdaptiveModulationSelector().train()
    scheme=selector.predict(snr_db)
    result=run_link(scheme,snr_db,seed,**kwargs)
    result["ml_selected_modulation"]=scheme
    return result

def performance_sweep(snr_values,seed=10,**kwargs):
    model=AdaptiveModulationSelector().train()
    rows=[]
    for i,snr in enumerate(snr_values):
        for mode,scheme in [("QPSK","QPSK"),("16-QAM","16-QAM")]:
            r=run_link(scheme,snr,seed+i,**kwargs)
            rows.append({"SNR (dB)":snr,"Mode":mode,"Modulation":scheme,
                         "BER":r["ber"],"Throughput (bit/s/Hz)":r["throughput_bps_hz"]})
        r=run_adaptive_link(snr,model,seed+i,**kwargs)
        rows.append({"SNR (dB)":snr,"Mode":"ML Adaptive","Modulation":r["modulation"],
                     "BER":r["ber"],"Throughput (bit/s/Hz)":r["throughput_bps_hz"]})
    return rows
