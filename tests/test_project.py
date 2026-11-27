import numpy as np
from modules.modulation import modulate,demodulate
from modules.ofdm import ofdm_modulate,ofdm_demodulate
from modules.ml_selector import AdaptiveModulationSelector
from modules.channel import thz_link_budget
from simulator import run_link,run_adaptive_link

def test_qam_roundtrip():
    rng=np.random.default_rng(1)
    for scheme,k in [("QPSK",2),("16-QAM",4)]:
        bits=rng.integers(0,2,1200,dtype=np.uint8)
        assert np.array_equal(bits,demodulate(modulate(bits,scheme),scheme))

def test_ofdm_roundtrip():
    rng=np.random.default_rng(2); grid=rng.normal(size=(14,128))+1j*rng.normal(size=(14,128))
    wave=ofdm_modulate(grid,16)
    assert np.allclose(grid,ofdm_demodulate(wave,128,16,14),atol=1e-10)

def test_ml_outputs_supported_scheme():
    m=AdaptiveModulationSelector().train()
    assert m.predict(0) in ("QPSK","16-QAM")
    assert m.predict(35) in ("QPSK","16-QAM")

def test_thz_budget():
    b=thz_link_budget()
    assert b["fspl_db"]>0 and b["molecular_absorption_db"]>=0

def test_simulation_runs():
    r=run_link("QPSK",20,seed=3)
    assert 0<=r["ber"]<=1 and r["throughput_bps_hz"]>=0

def test_adaptive_runs():
    r=run_adaptive_link(20,seed=4)
    assert r["modulation"] in ("QPSK","16-QAM")

from modules.channel import blockage_profile, apply_thz_channel
from simulator import performance_sweep, run_dynamic_experiment, compare_dynamic_strategies, summarize_dynamic_results


def test_blockage_profile_has_recovery():
    before = blockage_profile(2, "Blockage and recovery", 5, 8, 20)
    during = blockage_profile(6, "Blockage and recovery", 5, 8, 20)
    after = blockage_profile(12, "Blockage and recovery", 5, 8, 20)
    assert before[0] == 0 and before[1] == "Normal"
    assert during[0] > 0
    assert after[0] == 0 and after[1] == "Normal"


def test_blockage_reduces_effective_snr():
    rng = np.random.default_rng(11)
    signal = np.ones(4096, dtype=complex)
    _, _, clear = apply_thz_channel(signal, 20, rng, blockage_loss_db=0)
    _, _, blocked = apply_thz_channel(signal, 20, np.random.default_rng(11), blockage_loss_db=20)
    assert clear["effective_snr_db"] == 20
    assert blocked["effective_snr_db"] == 0


def test_performance_sweep_has_four_strategies():
    rows = performance_sweep([10, 20], seed=5, num_ofdm_symbols=2, num_data_subcarriers=32)
    assert {r["Strategy"] for r in rows} == {
        "Fixed QPSK", "Fixed 16-QAM", "Conventional Adaptive", "ML Adaptive"
    }


def test_dynamic_experiment_and_summary():
    rows = compare_dynamic_strategies(
        scenario="Blockage and recovery", base_snr_db=25, duration_s=4, step_s=1,
        blockage_start_s=1, blockage_end_s=2, blockage_loss_db=20,
        seed=8, num_ofdm_symbols=2, num_data_subcarriers=32,
    )
    assert len(rows) == 4 * 5
    summary = summarize_dynamic_results(rows)
    assert len(summary) == 4
    assert all(0 <= r["Target-BER compliance (%)"] <= 100 for r in summary)


def test_ml_adapts_during_blockage_and_recovers():
    rows = run_dynamic_experiment(
        scenario="Blockage and recovery", strategy="ML Adaptive", base_snr_db=25,
        duration_s=12, step_s=1, blockage_start_s=4, blockage_end_s=8,
        blockage_loss_db=22, target_ber=1e-3, hysteresis_db=2, seed=9,
        num_ofdm_symbols=2, num_data_subcarriers=32,
    )
    before = next(r for r in rows if r["Time (s)"] == 0)
    during = next(r for r in rows if r["Time (s)"] == 6)
    after = next(r for r in rows if r["Time (s)"] == 12)
    assert before["Modulation"] == "16-QAM"
    assert during["Modulation"] == "QPSK"
    assert after["Modulation"] == "16-QAM"
