# ML-Based Adaptive OFDM over a THz-Inspired Wireless Channel

**An educational 5G NR-inspired Python and Streamlit project for modulation adaptation, OFDM transmission, THz-style channel analysis, and dynamic blockage evaluation.**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![NumPy](https://img.shields.io/badge/NumPy-Simulation-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-Decision_Tree-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)

---

## Abstract

Modern 5G New Radio systems use Orthogonal Frequency Division Multiplexing (OFDM) to transmit data over frequency-selective wireless channels. This project presents a software baseband implementation of an adaptive OFDM communication link and studies QPSK and 16-QAM modulation under a THz-inspired channel.

A shallow decision-tree classifier predicts the modulation scheme from the link SNR. The ML Adaptive strategy is compared with fixed QPSK, fixed 16-QAM, and a conventional threshold-based adaptive strategy. The project also evaluates four dynamic channel scenarios: normal line-of-sight operation, gradual degradation, sudden blockage, and blockage followed by recovery.

The simulator reports constellation diagrams, OFDM waveforms, bit error rate (BER), net spectral efficiency, effective SNR, modulation switches, target-BER compliance, and throughput. It is implemented as both a Streamlit dashboard and a command-line application.

---

## Project Objectives

- Demonstrate OFDM modulation and demodulation using IFFT/FFT processing and a cyclic prefix.
- Compare Gray-mapped QPSK and 16-QAM digital modulation schemes.
- Model a simplified multipath THz-inspired frequency-selective channel.
- Estimate link loss using free-space path loss and molecular absorption terms.
- Implement ML-based adaptive modulation using SNR as the input feature.
- Compare ML adaptation with fixed and conventional threshold-based adaptation.
- Analyze performance during normal, degraded, and blocked channel conditions.
- Measure BER, throughput, target-BER reliability, and modulation switching behavior.
- Provide reproducible simulations and downloadable result reports.

---

## System Architecture

```mermaid
flowchart LR
    A[Random Bit Generation] --> B[Modulation<br/>QPSK / 16-QAM]
    B --> C[OFDM Resource Grid]
    C --> D[IFFT + Cyclic Prefix]
    D --> E[THz-Inspired Channel]
    E --> F[AWGN + Blockage]
    F --> G[CP Removal + FFT]
    G --> H[Perfect-CSI Equalization]
    H --> I[Demodulation]
    I --> J[BER and Throughput Analysis]
    
    K[Effective SNR] --> L[ML Decision Tree]
    L --> B
    K --> M[Conventional Threshold]
    M --> B
```

### End-to-End Adaptive Transmission Flow

```mermaid
flowchart TD
    A[User Configuration] --> B[Generate Transmitted Bits]
    B --> C[Estimate Effective SNR]
    C --> D{Adaptation Strategy}
    D -->|Fixed| E[Select QPSK or 16-QAM]
    D -->|Conventional| F[Compare SNR with BER Threshold]
    D -->|ML| G[Decision-Tree Prediction]
    F --> E
    G --> E
    E --> H[Transmit through OFDM Link]
    H --> I[Apply Channel, Noise and Blockage]
    I --> J[Equalize and Demodulate]
    J --> K[Calculate BER and Throughput]
    K --> L[Display and Export Results]
```

---

## Simulation Model

### 1. OFDM Modulation

The simulator uses a configurable FFT and NR-style centered resource-grid mapping:

| Parameter | Default | Description |
|---|---:|---|
| Numerology index | 1 | Used as 30 kHz subcarrier spacing in the configuration |
| FFT size | 1024 | Number of OFDM subcarriers |
| OFDM symbols per frame | 14 | NR-inspired frame structure |
| Resource blocks | 24 | 12 subcarriers per resource block |
| Active data subcarriers | 600 | Configurable in the Python simulation |
| Cyclic prefix length | 72 samples | IFFT-time protection against symbol dispersion |
| Random seed | 7 | Controls reproducible random data and noise |

The OFDM transmission process is:

1. Generate random binary data.
2. Map bits to QPSK or 16-QAM symbols.
3. Place symbols on a centered subset of FFT bins.
4. Insert zero-valued subcarriers for guard positions.
5. Apply IFFT and add the cyclic prefix.

### 2. Modulation Schemes

| Scheme | Bits per symbol | Spectral efficiency | Characteristics |
|---|---:|---:|---|
| QPSK | 2 | 2 bit/symbol | More robust at low SNR |
| 16-QAM | 4 | 4 bit/symbol | Higher capacity at moderate-to-high SNR |

Both schemes use Gray-code-related level mapping through binary/Gray conversion in the implementation.

### 3. THz-Inspired Channel

The educational channel combines:

- A static three-tap multipath impulse response.
- Frequency-selective molecular absorption variation across subcarriers.
- AWGN with configurable receive-referenced SNR.
- Additional signal attenuation for deterministic blockage scenarios.

The large-scale link budget includes:

- Free-space path loss (FSPL).
- Molecular absorption loss.
- Total large-scale loss.
- Effective SNR after blockage attenuation.

For an unblocked receive-referenced SNR \(SNR_0\), signal blockage attenuation \(L_b\) in dB produces:

\[
SNR_{eff}=SNR_0-L_b
\]

The noise power is held fixed, while the received signal is attenuated. This makes the effective SNR model consistent with the blockage implementation.

### 4. ML-Based Adaptive Modulation

The `AdaptiveModulationSelector` is implemented as a `DecisionTreeClassifier` with a maximum depth of three.

The model is trained on synthetic SNR samples from -5 dB to 35 dB. Labels are generated from approximate uncoded BER expressions:

\[
BER_{QPSK} \approx \frac{1}{2}\operatorname{erfc}\left(\sqrt{\frac{SNR}{2}}\right)
\]

\[
BER_{16-QAM} \approx \frac{3}{8}\operatorname{erfc}\left(\sqrt{\frac{SNR}{10}}\right)
\]

The BER threshold is used to label each SNR sample as QPSK or 16-QAM. In the dashboard, the selectable target BER values are \(10^{-2}\), \(10^{-3}\), and \(10^{-4}\).

The conventional adaptive baseline uses the same approximate 16-QAM threshold. The comparison is therefore transparent and does not claim that ML produces a better radio propagation estimate.

### 5. Dynamic Blockage

| Scenario | Behavior |
|---|---|
| Normal LOS | No additional attenuation |
| Gradual degradation | Attenuation increases smoothly over the simulation duration |
| Sudden blockage | Attenuation appears at the selected blockage-start time |
| Blockage and recovery | Attenuation rises, remains active, and then returns to normal |

An optional hysteresis margin reduces frequent modulation switching near the decision boundary.

---

## Performance Metrics

### Bit Error Rate

\[
BER=\frac{\text{Number of incorrect received bits}}
{\text{Total transmitted bits}}
\]

### Net Throughput

The project reports a normalized net spectral efficiency rather than a physical data rate:

\[
\eta=k\times f_a\times f_{CP}\times(1-BER)
\]

where:

- \(k\) is 2 for QPSK or 4 for 16-QAM.
- \(f_a\) is the active-subcarrier fraction.
- \(f_{CP}=N_{FFT}/(N_{FFT}+N_{CP})\) is the cyclic-prefix efficiency.

### Target-BER Compliance

A frame meets the target when its measured frame BER is less than or equal to the configured target BER. Compliance is:

\[
\text{Compliance (\%)}=
\frac{\text{Frames meeting target BER}}{\text{Total frames}}\times100
\]

Dynamic summaries use total bit errors divided by total transmitted bits to calculate weighted average BER.

---

## Repository Structure

```text
5G NR OFDM communication system/
|-- app.py                        # Streamlit interactive dashboard
|-- main.py                       # Command-line entry point
|-- simulator.py                  # Link, SNR sweep and dynamic experiments
|-- config.py                     # Default 5G NR-inspired parameters
|-- requirements.txt              # Python dependencies
|-- test_installation.py          # Optional installation and dependency check
|-- modules/
|   |-- __init__.py
|   |-- modulation.py             # QPSK/16-QAM and Gray conversion
|   |-- demodulation.py           # Demodulation helpers
|   |-- ofdm.py                   # IFFT, FFT and cyclic-prefix operations
|   |-- resource_grid.py          # Resource-block mapping helpers
|   |-- channel.py                # THz-inspired channel and blockage model
|   |-- receiver.py               # Perfect-CSI one-tap equalization
|   |-- ml_selector.py            # Decision-tree adaptive modulation selector
|   `-- metrics.py                # BER and net throughput calculations
|-- tests/
|   |-- conftest.py
|   |-- test_ofdm.py
|   `-- test_project.py           # Link, blockage and strategy tests
|-- results/
|   `-- README.txt                # Export location description
`-- README.md
```

---

## Installation

### Windows PowerShell

```powershell
cd "D:\All Codes\7th sem project\5G NR OFDM communication system"
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If script execution is disabled:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

### System requirements

- Python 3.10 or newer.
- NumPy, SciPy, Matplotlib, pandas, Streamlit, scikit-learn, and pytest.
- A modern web browser for the Streamlit dashboard.

---

## Running the Project

### Streamlit Dashboard

```powershell
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

Dashboard sections:

1. **Constellation & waveform** - View transmitted and equalized received constellations and time-domain OFDM waveforms.
2. **Four-strategy comparison** - Run an SNR sweep comparing fixed QPSK, fixed 16-QAM, conventional adaptation, and ML adaptation.
3. **Dynamic blockage simulation** - Evaluate all strategies over normal, degraded, or blocked channel conditions.
4. **Model & assumptions** - View the selected BER policy, hysteresis configuration, and model limitations.

### Command Line

```powershell
python main.py --mode ML --snr 18 --carrier 300 --distance 10 --seed 7
python main.py --mode QPSK --snr 10
python main.py --mode 16-QAM --snr 20
```

Available arguments:

| Argument | Options / Default | Description |
|---|---|---|
| `--mode` | `ML`, `QPSK`, `16-QAM` | Transmission strategy |
| `--snr` | `18` dB | Unblocked receive-referenced SNR |
| `--distance` | `10` m | Link distance |
| `--carrier` | `300` GHz | Carrier frequency |
| `--seed` | `7` | Reproducible random seed |

---

## Testing

Run the complete test suite:

```powershell
python -m pytest -v
```

The tests cover:

- QPSK and 16-QAM modulation round trips.
- OFDM IFFT/FFT round trips.
- ML output validity.
- THz link-budget calculations.
- Fixed and adaptive link execution.
- Blockage and recovery behavior.
- Effective-SNR reduction under blockage.
- Four-strategy SNR and dynamic comparisons.
- Weighted summary and target-BER compliance.

---

## ECE Experimental Procedure

### Static SNR Evaluation

1. Select a carrier frequency, distance, absorption coefficient, target BER, and random seed.
2. Run a single-link transmission at a known unblocked SNR.
3. Observe the selected modulation, measured BER, throughput, and constellation.
4. Run the four-strategy SNR sweep.
5. Plot BER versus SNR and throughput versus SNR.
6. Compare fixed-modulation behavior with adaptive strategies.

### Dynamic Blockage Evaluation

1. Set the base unblocked SNR and frame interval.
2. Select a blockage scenario.
3. Configure the blockage start/end time and maximum attenuation.
4. Set adaptive switching hysteresis.
5. Run all four strategies using the same channel conditions.
6. Examine effective-SNR timeline, modulation switching, frame BER, throughput, compliance, and summary metrics.
7. Export the frame-level and summary CSV files for offline plotting or reporting.

---

## Results and Interpretation

### Expected Trend

- QPSK is generally more reliable at low SNR.
- 16-QAM provides greater throughput at moderate-to-high SNR.
- Adaptive schemes should switch toward QPSK when effective SNR decreases.
- Adaptive schemes should select 16-QAM when effective SNR improves.
- Blockage increases frame BER and reduces target-BER compliance.
- Hysteresis can reduce switching but may delay reactions near the threshold.

### Reporting Guidance

For a laboratory or project report, include:

- Abstract and problem statement.
- Block diagrams and flowcharts.
- System parameters and assumptions.
- BER versus SNR plots.
- Throughput versus SNR plots.
- Blockage timeline and effective-SNR plots.
- Modulation switching plots.
- Weighted-average BER and target-BER compliance tables.
- Discussion of trade-offs, limitations, and future work.

The repository does not contain a fixed set of claimed experimental results because output varies with selected SNR, distance, absorption, random seed, number of symbols, and blockage settings.

---

## Scope and Limitations

This project is an educational baseband communication simulator. It is not a calibrated THz propagation measurement system or a complete 3GPP NR implementation.

Important limitations include:

- The "THz-inspired" channel is simplified; it is not validated against measured THz data.
- Blockage is modeled by deterministic additional attenuation, not electromagnetic diffraction or physical-optics calculation.
- A static three-tap multipath channel is used.
- The receiver assumes perfect channel-state information.
- One-tap frequency-domain equalization is assumed.
- AWGN is modeled, but RF hardware noise figures and nonlinearities are excluded.
- No channel coding or forward error correction is implemented.
- No HARQ, MIMO, beamforming, Doppler model, timing synchronization, or pilot-based channel estimation is included.
- The ML selector uses a single SNR feature and synthetic approximate-BER labels.
- The ML decision tree is therefore a baseline demonstration, not evidence of ML superiority.
- Throughput is normalized net spectral efficiency in bit/s/Hz, not a physical Ethernet or application-level data rate.
- A finite-frame measured BER of zero means no bit errors were observed in that frame; it does not prove that the true BER is exactly zero.

---

## Key Technologies

- Python
- NumPy
- SciPy
- pandas
- Matplotlib
- Streamlit
- scikit-learn
- pytest

---

## License

No license file is currently included. Add a license to the repository if you intend to distribute or reuse the project publicly.

---

## Citation and Academic Use

If this project is used in a report or presentation, include:

- Project title.
- System architecture.
- SNR, modulation, BER, and throughput results.
- Your selected carrier frequency, distance, absorption coefficient, and random seed.
- The educational THz-inspired and perfect-CSI assumptions.
- A clear distinction between simulated and measured performance.
