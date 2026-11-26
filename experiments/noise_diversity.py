"""Diversity of a directory of background recordings and Gaussianity of the PSD resynthesis.

usage: python noise_diversity.py <directory with SensorData_*.csv>
"""
import glob, os, sys
import numpy as np, pandas as pd
from scipy.signal import welch
from scipy.stats import kurtosis, normaltest
from uxomag import io, noise as N

OUT = "results"; os.makedirs(OUT, exist_ok=True)
rows, psds = [], []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "**", "*.csv"), recursive=True)):
    try:
        df = io.read_hhi_sensordata(f)
    except Exception as e:
        print("skip", os.path.basename(f), e); continue
    res = N.extract_residual(df.value.to_numpy())
    if len(res) < 4096:
        continue
    fr, p = welch(res, fs=1.0, nperseg=1024); band = (fr > 0.01) & (fr < 0.2)
    slope = np.polyfit(np.log10(fr[band]), np.log10(p[band]), 1)[0]
    d = np.hypot(np.diff(df.X), np.diff(df.Y)).sum()
    rows.append(dict(file=os.path.basename(f), n=len(res), samples_per_m=len(df) / d if d > 0 else np.nan, rms_nT=float(res.std()),
                     kurtosis_excess=float(kurtosis(res)), normaltest_p=float(normaltest(res[:5000]).pvalue), psd_slope=float(slope)))
    psds.append(p)
tab = pd.DataFrame(rows); tab.to_csv(f"{OUT}/noise_recordings_stats.csv", index=False)
syn = [kurtosis(N.resynthesize_psd(N.extract_residual(io.read_hhi_sensordata(f).value.to_numpy()), 20000)) for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.csv")))[:6]]
print(tab.round(3).to_string(index=False))
print(f"\n{len(tab)} recordings: RMS {tab.rms_nT.min():.2f}-{tab.rms_nT.max():.2f} nT (median {tab.rms_nT.median():.2f}); slope {tab.psd_slope.min():.2f}..{tab.psd_slope.max():.2f}; "
      f"excess kurtosis median {tab.kurtosis_excess.median():.1f}; resynthesis excess kurtosis median {np.median(syn):.2f}")
