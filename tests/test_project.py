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
