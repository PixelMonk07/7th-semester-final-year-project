import argparse
from simulator import run_link, run_adaptive_link
from modules.ml_selector import AdaptiveModulationSelector

def main():
    p=argparse.ArgumentParser(description="ML adaptive OFDM over THz-inspired channel")
    p.add_argument("--snr",type=float,default=18)
    p.add_argument("--mode",choices=["QPSK","16-QAM","ML"],default="ML")
    p.add_argument("--distance",type=float,default=10)
    p.add_argument("--carrier",type=float,default=300,help="Carrier in GHz")
    p.add_argument("--seed",type=int,default=7)
    a=p.parse_args()
    kw={"distance_m":a.distance,"carrier_ghz":a.carrier}
    if a.mode=="ML":
        model=AdaptiveModulationSelector().train()
        r=run_adaptive_link(a.snr,model,a.seed,**kw)
        print(f"ML 16-QAM selection threshold (approx.): {model.threshold_db():.2f} dB")
    else: r=run_link(a.mode,a.snr,a.seed,**kw)
    print("\\n=== ML-Based Adaptive OFDM / THz-Inspired Channel ===")
    print("Selected modulation :",r["modulation"])
    print("SNR                 :",r["snr_db"],"dB")
    print("Carrier             :",r["carrier_ghz"],"GHz")
    print("Distance            :",r["distance_m"],"m")
    print("Free-space path loss:",f'{r["link_budget"]["fspl_db"]:.2f} dB')
    print("Molecular absorption:",f'{r["link_budget"]["molecular_absorption_db"]:.5f} dB')
    print("Bits / errors       :",r["total_bits"],"/",r["bit_errors"])
    print("BER                 :",f'{r["ber"]:.6e}')
    print("Throughput          :",f'{r["throughput_bps_hz"]:.4f} bit/s/Hz')

if __name__=="__main__": main()
