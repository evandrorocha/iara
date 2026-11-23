"""Compara, em gravações reais do IARA, o espectro marginal da HHT modificada (VMD e EMD de Rilling-Flandrin, porte
de fwdalgoritmohht/) com a HHT pura do repositório (PyEMD, energia) e com o espectro de Fourier (Welch).
Mesma cadeia de sinal da HHT pura: decimação para 2 kHz, uma janela de 2,56 s (5.120 amostras) no meio da
gravação, faixa 1-1000 Hz com 256 faixas fixas.
Gravações: um LARGE com grave forte, um MEDIUM e um SMALL típicos (pela energia do LOFAR em 31-86 Hz).
Rodar na raiz, no container iara-dev:  python scratch/hht_modificada/comparar_gravacoes.py
Saída: reports/hht_modificada/comparar_gravacoes.png e tempos no terminal."""
import sys
import time
import numpy as np, pandas as pd, matplotlib
import scipy.io.wavfile as wavfile
import scipy.signal as ss
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
sys.path.insert(0, "src"); sys.path.insert(0, "scratch")
from iara.processing import hht_modificada as H  # noqa: E402
from iara.processing import hht as Hpura  # noqa: E402
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "reports/hht_modificada/"
FS_ALVO, NB, FMAX = 2000, 256, 1000.0
m = metadata(); m.index = m.index.map(int)
S = pd.read_pickle("data/iara_processed/cache_lofar_espectro_medio.pkl"); S.index = S.index.map(int)
F = (np.arange(1024) + 1) * 16000 / 2048
grave = S.loc[:, (F >= 31) & (F < 86)].mean(1)


def mediana_de(cl):
    g = grave.loc[grave.index.intersection(m.index[m.Target == cl])]
    return int((g - g.median()).abs().idxmin())


esc = {"LARGE (grave forte)": int(grave.loc[grave.index.intersection(m.index[m.Target == 2])].idxmax()),
       "MEDIUM típico": mediana_de(1), "SMALL típico": mediana_de(0)}


def janela(fid):
    ds = m.loc[fid, "Dataset"]
    fs, d = wavfile.read(f"data/iara/{ds}/{ds}-{fid:04d}.wav")
    d = (d[:, 0] if d.ndim > 1 else d).astype(np.float64)
    q = int(round(fs / FS_ALVO))
    x = ss.decimate(d, q, ftype="fir", zero_phase=True); fsd = fs / q
    x = (x - x.mean()) / x.std()
    n = int(2.56 * fsd); i0 = len(x) // 2 - n // 2
    return x[i0:i0 + n], fsd


fig, axs = plt.subplots(len(esc), 1, figsize=(11, 3.0 * len(esc)), sharex=True)
for ax, (nome, fid) in zip(axs, esc.items()):
    x, fsd = janela(fid)
    fw, pw = ss.welch(x, fsd, nperseg=1024)
    curvas = {"Fourier (Welch)": (fw, pw / pw.max())}   # potência ~ amplitude², em dB 10log10
    t0 = time.time()
    imfs = Hpura.compute_emd(x, max_imfs=8, max_iter=30)
    fg, ms = Hpura.compute_hilbert_marginal_spectrum(imfs, fsd, max_freq_hz=FMAX, n_bins=NB)
    tp = time.time() - t0
    curvas["HHT pura (repo: PyEMD, energia)"] = (fg, ms)
    tempos = {"pura": tp}
    for met in ["emd", "vmd"]:
        t0 = time.time()
        modos = H.decompor(x, met)
        fp, _, mhs = H.espectro_hilbert(modos, fsd, n_bins=NB, grade_fixa_hz=(1, FMAX))
        tempos[met] = time.time() - t0
        curvas[f"HHT modificada {met.upper()} (amplitude)"] = (fp, mhs ** 2)   # ao quadrado: mesma escala de energia
    print(f"{nome} (ID {fid}, {m.loc[fid, 'Type'] if 'Type' in m else ''}): tempos (s) " +
          ", ".join(f"{k} {v:.1f}" for k, v in tempos.items()))
    for (rot, (fx, y)), cor in zip(curvas.items(), ["#888", "#d62728", "#2a78d6", "#1baf7a"]):
        ax.plot(fx, 10 * np.log10(y + 1e-12), lw=.9, color=cor, label=rot, alpha=.9)
    ax.set_ylim(-60, 3); ax.set_xlim(0, FMAX); ax.grid(alpha=.3); ax.set_ylabel("dB (rel. ao máximo)")
    ax.set_title(f"{nome}: gravação {fid}, janela de 2,56 s", fontsize=9.5, loc="left")
axs[0].legend(fontsize=7.5, ncol=4, loc="upper right")
axs[-1].set_xlabel("frequência (Hz)")
fig.tight_layout(); fig.savefig(OUT + "comparar_gravacoes.png", dpi=150)
