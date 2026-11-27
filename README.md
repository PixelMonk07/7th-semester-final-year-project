# Performance Analysis of ML-Based Adaptive OFDM over a THz-Inspired Wireless Channel

## Implemented scope
1. OFDM transmitter/receiver: IFFT, FFT and cyclic prefix.
2. QPSK and 16-QAM.
3. Simplified THz-inspired propagation channel.
4. SNR-driven Decision Tree modulation selection.
5. BER vs SNR and throughput vs SNR.

## Windows installation
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
If activation is blocked:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## Execute
```powershell
python main.py
python main.py --mode QPSK --snr 10
python main.py --mode 16-QAM --snr 20
python main.py --mode ML --snr 18 --distance 10 --carrier 300
streamlit run app.py
python -m pytest -v
```
Open http://localhost:8501 for the dashboard.

## Files modified from the previous version
Modify: requirements.txt, simulator.py, main.py, app.py, modules/channel.py, modules/modulation.py, modules/metrics.py, tests/test_project.py.
Retain/replace: modules/ofdm.py.
New: modules/ml_selector.py.

## Model details and limitations
The DecisionTreeClassifier is trained on synthetic labels derived from approximate uncoded BER equations, with target BER 1e-3. Its only input is SNR (dB); its output is QPSK or 16-QAM. It is a small supervised policy model, not a neural network and not trained on measured field data.

The THz-inspired channel calculates free-space path loss at the selected carrier and molecular absorption loss, and applies a normalized three-tap static multipath response plus AWGN. The SNR slider is receive-referenced after large-scale path-loss compensation/AGC; path loss is displayed separately. This avoids treating the very large free-space attenuation as if it were directly represented by the SNR slider.

Net throughput is approximate spectral efficiency in bit/s/Hz:
bits per symbol × active-subcarrier fraction × FFT/(FFT+CP) × (1-BER).
It is not an absolute data rate in bit/s.

This is an educational THz-inspired baseband model for final semester project purpose, not a measured/validated THz propagation model or complete 3GPP NR modem. It uses perfect channel knowledge for equalization and omits pilot-based channel estimation, coding, MIMO, beamforming, Doppler, synchronization and RF hardware impairments.