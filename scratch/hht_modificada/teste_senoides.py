"""Valida o porte da HHT modificada (src/iara/processing/hht_modificada.py) com o sinal-teste do HHT.m:
4 senoides de 50, 120, 200 e 1000 Hz (amplitudes 1; 0,5; 0,8; 1,2), Fs = 3000 Hz, 1 s.
Compara o espectro marginal de Hilbert (MHS) de cada método com a HHT pura do repositório (EMD do PyEMD, energia).
Rodar na raiz, no container iara-dev:  python scratch/hht_modificada/teste_senoides.py
Saída: reports/hht_modificada/teste_senoides.png e tempos no terminal."""
import sys
import time
import numpy as np
import matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, "src")
from iara.processing import hht_modificada as H  # noqa: E402
from iara.processing import hht as Hpura  # noqa: E402

OUT = "reports/hht_modificada/"
import os; os.makedirs(OUT, exist_ok=True)  # noqa: E401,E702
FS = 3000
t = np.arange(0, 1 + 1 / FS, 1 / FS)
x = sum(a * np.sin(2 * np.pi * f * t) for f, a in zip([50, 120, 200, 1000], [1, .5, .8, 1.2]))
VERD = [50, 120, 200, 1000]


def picos(fp, mhs, n=4):
    db = 20 * np.log10(mhs + 1e-12)
    p, _ = __import__("scipy.signal", fromlist=["find_peaks"]).find_peaks(db, distance=5)
    p = p[np.argsort(db[p])[::-1][:n]]
    return sorted(np.round(fp[p]).astype(int).tolist())


res = {}
for met, kw in [("emd", {}), ("vmd", {}), ("ceemdan", dict(nr=20)), ("iceemdan", dict(nr=20))]:
    t0 = time.time()
    modos = H.decompor(x, met, rng=0, **kw)
    dt = time.time() - t0
    fp, _, mhs = H.espectro_hilbert(modos, FS, n_bins=512, grade_fixa_hz=(0, 1500))
    res[met] = (fp, mhs)
    print(f"{met:9s} {modos.shape[0]:2d} modos, {dt:6.1f} s, 4 picos mais altos (Hz): {picos(fp, mhs)}")
    if met == "vmd":
        om = H.vmd(x / np.abs(x).max(), alpha=5000, K=6)[3] * FS
        print("          freq. centrais VMD (Hz):", np.round(np.sort(om)).astype(int).tolist())
# adaptativa (fiel ao gráfico do MATLAB) com VMD
fpa, _, mhsa = H.espectro_hilbert(H.decompor(x, "vmd"), FS, n_bins=512)
print("vmd, faixas adaptativas: topo da grade %.0f Hz; picos %s" % (fpa[-1], picos(fpa, mhsa)))

# HHT pura do repositório (PyEMD, 8 IMFs, energia, sem suavizar), mesma grade
imfs = Hpura.compute_emd(x / x.std(), max_imfs=8, max_iter=30)
fg, ms = Hpura.compute_hilbert_marginal_spectrum(imfs, FS, max_freq_hz=1500, n_bins=512)
res["HHT pura (repo)"] = (fg, ms)
print(f"HHT pura  picos: {picos(fg, ms)}")

fig, axs = plt.subplots(len(res), 1, figsize=(9, 2.0 * len(res)), sharex=True)
for ax, (nome, (fp, mhs)) in zip(axs, res.items()):
    ax.plot(fp, 20 * np.log10(mhs + 1e-12), lw=.8)
    for v in VERD:
        ax.axvline(v, color="r", ls=":", lw=.8)
    ax.set_ylim(-80, 3); ax.set_ylabel("dB"); ax.set_title(nome, fontsize=9, loc="left"); ax.grid(alpha=.3)
axs[-1].set_xlabel("frequência (Hz)")
fig.suptitle("Espectro marginal de Hilbert, sinal-teste do HHT.m (linhas vermelhas = 50, 120, 200, 1000 Hz)", fontsize=10)
fig.tight_layout(); fig.savefig(OUT + "teste_senoides.png", dpi=150)
