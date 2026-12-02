"""Matrizes de confusão no SPLIT POR NAVIO (nenhum navio no treino e no teste ao mesmo tempo), mesmo formato de
fig_matrizes_confusao.py (4 classes, por gravação = voto das janelas, somadas nos 10 testes do 5x2cv).
Modelos e folds: scratch/eval_ship_split_5x2cv.py (RF, SVM) e scratch/eval_ship_split_nn_5x2cv.py (MLP, BiGRU), que
treinam com o MESMO código nas duas condições (split_id = por gravação, split_navio = por navio; reports/split_navio/folds.csv).
CNN fora (não treinada no split por navio). BiGRU MEL não treinada nos dois splits: painel vazio.

Saídas: presentation/20261116-eda-iara-dados/figuras/confusao_<modelo>_navio.png,
        reports/small_medium/confusao_split_navio_vs_id.csv (recall por classe e SP nas duas condições)
Rodar na raiz, no container iara-dev:  python scratch/apres_small_medium/fig_matrizes_confusao_navio.py"""
import os
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
sys.path.insert(0, "notebooks/src")
import iara_results as R  # noqa: E402

plt.rcParams.update({"font.size": 10})
OUT = "presentation/20261116-eda-iara-dados/figuras/"
EXT = ["MEL", "LOFAR", "DEMON", "HHT"]
TAG = {"SVM": "svm2000", "RF": "rf", "MLP": "mlp", "BiGRU": "bigru"}
ROT = ["SMALL", "MEDIUM", "LARGE", "BG"]
MR = "results/trainings/multirep"


def matriz(exp):
    if not os.path.isdir(f"{MR}/{exp}"):
        return None
    d = pd.concat(R.file_predictions(exp).values())
    cm = pd.crosstab(d.Target, d.Prediction).reindex(index=range(4), columns=range(4), fill_value=0).values
    return cm / cm.sum(1, keepdims=True)


def sp(rec):
    return np.sqrt(rec.mean() * np.prod(rec) ** .25) * 100


linhas = []
for mod, tag in TAG.items():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.9))
    for ax, ext in zip(axs, EXT):
        rep = ext.lower()
        res = {cond: matriz(f"{cond}_{tag}_{rep}_4c") for cond in ("split_id", "split_navio")}
        for cond, cmn in res.items():
            if cmn is not None:
                rec = np.diag(cmn)
                linhas.append({"modelo": mod, "extracao": ext, "split": cond, "SP_agregado": round(sp(rec), 1),
                               **{f"recall_{c}": round(100 * r, 1) for c, r in zip(ROT, rec)}})
        cmn = res["split_navio"]
        if cmn is None:
            ax.axis("off")
            ax.text(0.5, 0.5, f"{mod} {ext}\nnão treinado\nno split por navio", ha="center", va="center",
                    fontsize=10, color="#666", transform=ax.transAxes)
            continue
        rec = np.diag(cmn)
        ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{100 * cmn[i, j]:.0f}%", ha="center", va="center", fontsize=10,
                        color="white" if cmn[i, j] > .55 else "#222", fontweight="bold" if i == 2 else None)
        ax.add_patch(Rectangle((-.5, 1.5), 4, 1, fill=False, ec="#d62728", lw=2.2))
        ax.set_xticks(range(4)); ax.set_xticklabels(ROT, fontsize=8.5)
        ax.set_yticks(range(4)); ax.set_yticklabels(ROT if ext == "MEL" else [""] * 4, fontsize=8.5)
        ax.set_xlabel("predito", fontsize=9)
        if ext == "MEL":
            ax.set_ylabel("verdadeiro", fontsize=9)
        ax.set_title(f"{mod} {ext}  (SP {sp(rec):.1f})".replace(".", ","), fontsize=10)
    fig.tight_layout(); fig.savefig(OUT + f"confusao_{mod.lower()}_navio.png", dpi=200); plt.close(fig)

T = pd.DataFrame(linhas)
T.to_csv("reports/small_medium/confusao_split_navio_vs_id.csv", index=False)
pd.set_option("display.width", 250)
print(T.to_string(index=False))


# tabela LaTeX e macros para o slide de comparação (só combinações treinadas nas duas condições)
def b(v, nd=1):
    return f"{v:,.{nd}f}".replace(",", "X").replace(".", ",").replace("X", ".")


P = T.pivot_table(index=["modelo", "extracao"], columns="split",
                  values=["SP_agregado"] + [f"recall_{c}" for c in ROT]).dropna()
P = P.reindex([(m, e) for m in TAG for e in EXT if (m, e) in P.index])
tl = []
for (mod, ext), r in P.iterrows():
    cel = []
    for met in ["SP_agregado", "recall_SMALL", "recall_MEDIUM", "recall_LARGE", "recall_BG"]:
        a, n = r[(met, "split_id")], r[(met, "split_navio")]
        cel.append(f"{b(a, 0)} $\\to$ {b(n, 0)}")
    tl.append(f"{mod} & {ext} & " + " & ".join(cel) + " \\\\")
open(OUT + "tab_split_navio_vs_id.tex", "w", encoding="utf-8").write("\n".join(tl) + "\n")
D = {met: P[(met, "split_navio")] - P[(met, "split_id")]
     for met in ["SP_agregado", "recall_SMALL", "recall_MEDIUM", "recall_LARGE", "recall_BG"]}
NUM = {"spNComb": b(len(P), 0), "spNCai": b(int((D["SP_agregado"] < 0).sum()), 0),
       "spDifMed": b(-D["SP_agregado"].mean(), 1), "spDifMin": b(-D["SP_agregado"].max(), 1),
       "spDifMax": b(-D["SP_agregado"].min(), 1),
       "recMedDifSmall": b(-D["recall_SMALL"].mean(), 1), "recMedDifMedium": b(-D["recall_MEDIUM"].mean(), 1),
       "recMedDifLarge": b(-D["recall_LARGE"].mean(), 1), "recMedDifBg": b(D["recall_BG"].mean(), 1),
       "recLargeNavMin": b(P[("recall_LARGE", "split_navio")].min(), 0),
       "recLargeNavMax": b(P[("recall_LARGE", "split_navio")].max(), 0),
       "recMediumNavMax": b(P[("recall_MEDIUM", "split_navio")].max(), 0)}
open(OUT + "nums_split_navio.tex", "w", encoding="utf-8").write(
    "".join(f"\\newcommand{{\\n{k[0].upper() + k[1:]}}}{{{v}}}\n" for k, v in NUM.items()))
print(NUM)
