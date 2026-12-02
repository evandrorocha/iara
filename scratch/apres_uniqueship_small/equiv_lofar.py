"""Validação do LOFAR da UniqueShip: a mesma gravação do IARA pelos dois caminhos.
Gera figura e tabela do slide "Validação: o LOFAR da UniqueShip é o do IARA?".
Rodar na raiz:  PYTHONPATH=src:scratch/uniqueship python scratch/apres_uniqueship_small/equiv_lofar.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.io.wavfile as wavfile  # noqa: E402
import scipy.signal as ss  # noqa: E402
from extrair_lofar import lofar  # noqa: E402  (código que extraiu a UniqueShip: 32 kHz, decimação 2)
from iara.processing.analysis import SpectralAnalysis  # noqa: E402

OUT = "presentation/20261126-uniqueship-small/figuras"
TXT2 = "#52514e"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True, "grid.color": "#e4e3df",
                     "grid.linewidth": 0.6, "legend.frameon": False})
F = (np.arange(1024) + 1) * 16000 / 2048
GRAV = "A-0001"

fs, x = wavfile.read(f"data/iara/A/{GRAV}.wav")
REF = pd.read_pickle("data/iara_processed/lofar_bc1559516c522e2b993895bf5cb2ac94/1.pkl")["df"].values
A, _, _ = SpectralAnalysis.LOFAR.apply(data=x, fs=fs, n_pts=1024, n_overlap=0, decimation_rate=3, integration_interval=0.512)
dif_recalc = np.abs(A.T - REF).max()
B = lofar(ss.resample_poly(x.astype(float), 2, 3))
n = min(len(B), len(REF))
A_, B_ = REF[:n], B[:n]
D = np.abs(A_ - B_)
r = {"fs": fs, "dur": len(x) / fs, "quadros_ref": len(REF), "quadros_us": len(B), "dif_recalc": dif_recalc,
     "dif_media": D.mean(), "dif_p99": np.percentile(D, 99), "dif_baixo": D[:, F < 7500].mean(),
     "dif_alto": D[:, F >= 7500].mean(), "corr_pp": np.corrcoef(A_.ravel(), B_.ravel())[0, 1],
     "corr_medio": np.corrcoef(A_.mean(0), B_.mean(0))[0, 1], "nivel_dp": A_.std()}
print({k: round(float(v), 5) for k, v in r.items()})

fig, ax = plt.subplots(1, 2, figsize=(10, 2.2))
ax[0].plot(F, A_.mean(0), color="#2a78d6", lw=2.5, label="IARA (48 kHz, decimação 3)")
ax[0].plot(F, B_.mean(0), color="#eb6834", lw=1.2, ls="--", label="caminho UniqueShip (32 kHz, decimação 2)")
ax[0].set_xscale("log"); ax[0].set_xlim(8, 8000)  # noqa: E702
ax[0].set_xlabel("frequência (Hz)"); ax[0].set_ylabel("LOFAR médio (dB)")  # noqa: E702
ax[0].set_ylim(top=A_.mean(0).max() * 1.6)
ax[0].legend(loc="upper right", fontsize=9)
ax[1].plot(F, D.mean(0), color=TXT2, lw=1.2)
ax[1].axvline(7500, color="#e4e3df", lw=4, zorder=0)
ax[1].set_xscale("log"); ax[1].set_xlim(8, 8000)  # noqa: E702
ax[1].set_xlabel("frequência (Hz)"); ax[1].set_ylabel("|IARA − UniqueShip| (dB)")  # noqa: E702
fig.tight_layout()
fig.savefig(f"{OUT}/equiv_lofar.pdf")
plt.close(fig)


def b(v, nd):
    return f"{v:.{nd}f}".replace(".", ",")


linhas = [
    ("recalcular o IARA $\\times$ arquivo salvo (máx.)", "0 dB (idêntico)" if r["dif_recalc"] == 0 else f"{r['dif_recalc']:.1e} dB"),
    ("diferença absoluta média", b(r["dif_media"], 3) + " dB"),
    ("diferença absoluta média abaixo / acima de 7,5 kHz", b(r["dif_baixo"], 3) + " / " + b(r["dif_alto"], 3) + " dB"),
    ("percentil 99 da diferença absoluta", b(r["dif_p99"], 2) + " dB"),
    ("desvio-padrão do próprio LOFAR (escala)", b(r["nivel_dp"], 1) + " dB"),
    ("correlação ponto a ponto (todas as células)", b(r["corr_pp"], 4)),
    ("correlação do espectro médio", b(r["corr_medio"], 4)),
]
tex = "\\begin{tabular}{@{}lr@{}}\n\\toprule\nMedida & Valor \\\\\n\\midrule\n"
tex += "".join(f"{a} & {v} \\\\\n" for a, v in linhas) + "\\bottomrule\n\\end{tabular}\n"
open(f"{OUT}/tab_equiv_lofar.tex", "w", encoding="utf-8").write(tex)
open(f"{OUT}/equiv_lofar_nums.tex", "w", encoding="utf-8").write(
    f"\\newcommand{{\\eqDifMedia}}{{{b(r['dif_media'], 3)}}}\n\\newcommand{{\\eqCorr}}{{{b(r['corr_pp'], 4)}}}\n"
    f"\\newcommand{{\\eqQuadros}}{{{n}}}\n\\newcommand{{\\eqDur}}{{{b(r['dur'] / 60, 1)}}}\n")
