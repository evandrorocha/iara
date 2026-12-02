"""LARGE na HHT: uma linha por gravação (HHT pura do repositório: EMD/PyEMD, energia instantânea, 256 faixas de
1-1000 Hz, cada janela normalizada pelo seu máximo; média das janelas, em dB relativo ao máximo), acertadas × erradas
pela CNN LOFAR do artigo (mesmos grupos dos slides com LOFAR, MEL e DEMON).
Medida-resumo: energia média em 31-86 Hz (dB rel. ao máximo), comparada ao SMALL típico (mediana).
Rodar na raiz, no container iara-dev:  python scratch/apres_small_medium/fig_large_uma_linha_hht.py
Saída: presentation/20261116-eda-iara-dados/figuras/large_uma_linha_hht.png"""
import sys
import pickle
import numpy as np, pandas as pd, matplotlib, matplotlib.ticker
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from scipy import stats as st  # noqa: E402
sys.path.insert(0, "notebooks/src"); sys.path.insert(0, "scratch")
import iara_results as R  # noqa: E402
from eval_ship_split_5x2cv import metadata  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
OUT = "presentation/20261116-eda-iara-dados/figuras/"
COL = {"acertada": "#1baf7a", "errada": "#d62728", "SMALL": "#2a78d6"}
m = metadata(); m.index = m.index.map(int)
FH = np.linspace(1.0, 1000.0, 256)
cache = pickle.load(open("data/iara_processed/cache_hht.pkl", "rb"))
S = pd.DataFrame({int(f): 10 * np.log10(np.asarray(w).mean(0) + 1e-6) for f, w in cache.items()}).T

d = pd.concat(R.file_predictions("cnn_lofar").values()); d = d[d.Target == 2]
acc = d.assign(ok=d.Prediction == d.Target).groupby("File").ok.mean(); acc.index = acc.index.astype(int)
g = pd.Series(np.where(acc == 1, "acertada", np.where(acc == 0, "errada", "oscila")), index=acc.index)
A = g.index[g == "acertada"].intersection(S.index); E = g.index[g == "errada"].intersection(S.index)
small = S.loc[S.index.intersection(m.index[m.Target == 0])]
band = (FH >= 31) & (FH < 86)
MED = S.loc[:, band].mean(1)
ref = MED.loc[small.index].median()
u = st.mannwhitneyu(MED.loc[A], MED.loc[E])
print(f"n acertadas {len(A)}, erradas {len(E)}, SMALL {len(small)}")
print(f"SMALL típico 31-86 {ref:.1f} dB | acertadas mediana {MED.loc[A].median():.1f}, acima {100 * (MED.loc[A] > ref).mean():.0f}% | "
      f"erradas mediana {MED.loc[E].median():.1f}, acima {100 * (MED.loc[E] > ref).mean():.0f}% | AUC acertada>errada {u.statistic / len(A) / len(E):.2f} p {u.pvalue:.1g}")
fpk = pd.Series(FH[S.values.argmax(1)], index=S.index)
print(f"pico máximo: acertadas mediana {fpk.loc[A].median():.0f} Hz, erradas {fpk.loc[E].median():.0f} Hz, SMALL {fpk.loc[small.index].median():.0f} Hz")

fig = plt.figure(figsize=(13, 3.8)); gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.95])
axs = [fig.add_subplot(gs[0])]; axs.append(fig.add_subplot(gs[1], sharey=axs[0])); axb = fig.add_subplot(gs[2])
plt.setp(axs[1].get_yticklabels(), visible=False)
sel = FH <= 400
for ax, grp, idx in zip(axs, ["acertada", "errada"], [A, E]):
    X = S.loc[idx]
    ax.axvspan(31, 86, color="#888", alpha=.1)
    for _, r in X.iterrows():
        ax.plot(FH[sel], r.values[sel], color=COL[grp], lw=.5, alpha=.12)
    ax.plot(FH[sel], X.mean().values[sel], color=COL[grp], lw=2.6, label=f"LARGE {grp} (média)")
    ax.plot(FH[sel], small.mean().values[sel], color=COL["SMALL"], lw=1.6, ls=":", label="SMALL, todas (média)")
    # MEDIUM e LARGE inteiros como referência (mesmas cores do boxplot)
    for alvo, nome, cor in [(1, "MEDIUM", "#e08a00"), (2, "LARGE", "#7a4fb0")]:
        Xr = S.loc[S.index.intersection(m.index[m.Target == alvo])]
        ax.plot(FH[sel], Xr.mean().values[sel], color=cor, lw=1.6, ls=":", label=f"{nome}, todas (média)")
    ax.set_title(f"LARGE {grp}s pela CNN LOFAR: {len(X)} gravações", fontsize=9.5)
    ax.text(0.98, 0.97, f"31–86 Hz acima do SMALL típico\n({ref:.1f} dB): ".replace(".", ",") +
            f"{100 * (MED.loc[idx] > ref).mean():.0f}% das gravações", transform=ax.transAxes, ha="right", va="top",
            fontsize=7.5, color="#444")
    ax.set_xlabel("frequência (Hz)"); ax.grid(alpha=.25, lw=.6); ax.set_ylim(-30, 0); ax.set_xlim(0, 400)
axs[0].set_ylabel("HHT média (dB rel. ao máximo)")

med_i = S.index.intersection(m.index[m.Target == 1]); lar_i = S.index.intersection(m.index[m.Target == 2])
vals = [MED.loc[A].values, MED.loc[E].values, MED.loc[small.index].values, MED.loc[med_i].values, MED.loc[lar_i].values]
print("medianas:", [round(float(np.median(v)), 1) for v in vals], "n MEDIUM", len(med_i), "n LARGE", len(lar_i))
bp = axb.boxplot(vals, widths=.55, showfliers=False, patch_artist=True, medianprops=dict(color="k"))
for b, c in zip(bp["boxes"], [COL["acertada"], COL["errada"], COL["SMALL"], "#e08a00", "#7a4fb0"]):
    b.set_facecolor(c); b.set_alpha(.55)
axb.axhline(ref, color=COL["SMALL"], ls=":", lw=1.2)
axb.axvline(3.5, color="#999", lw=.6, ls="--")
axb.set_xticks([1, 2, 3, 4, 5])
axb.set_xticklabels(["LARGE\nacert.", "LARGE\nerradas", "SMALL\n(todas)", "MEDIUM\n(todas)", "LARGE\n(todas)"], fontsize=7.5)
axb.set_ylabel("dB rel. ao máximo"); axb.grid(axis="y", alpha=.25, lw=.6)
axb.set_title("Energia média em 31–86 Hz\npor gravação", fontsize=9.5)
axb.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
h0, l0 = axs[0].get_legend_handles_labels(); h1, l1 = axs[1].get_legend_handles_labels()
fig.legend([h0[0], h1[0], h0[1], h0[2], h0[3]], [l0[0], l1[0], l0[1], l0[2], l0[3]], fontsize=8, frameon=False,
           loc="lower center", ncol=5)
fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(OUT + "large_uma_linha_hht.png", dpi=200); plt.close(fig)
