"""Matrizes de confusão (4 classes, por gravação = voto das janelas, somadas nos 10 testes do 5x2cv com split por
gravação) de 5 modelos × 4 extrações. Uma figura por modelo, com 4 painéis: MEL, LOFAR, DEMON, HHT.
Cada linha é normalizada pelo total da classe verdadeira (= recall na diagonal); a linha LARGE fica destacada.
Rodar na raiz, no container iara-dev:  python scratch/apres_small_medium/fig_matrizes_confusao.py
Saída: presentation/20261116-eda-iara-dados/figuras/confusao_<modelo>.png e reports/small_medium/confusao_modelos.csv"""
import sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
sys.path.insert(0, "notebooks/src")
import iara_results as R  # noqa: E402

plt.rcParams.update({"font.size": 10})
OUT = "presentation/20261116-eda-iara-dados/figuras/"
EXT = ["MEL", "LOFAR", "DEMON", "HHT"]
EXPS = {
    "SVM": ["split_id_svm2000_mel_4c", "split_id_svm2000_lofar_4c",
            "svm_nystroem_2000_demon_C2.0_elasticnet_l1r0.15_4c", "split_id_svm2000_hht_4c"],
    "RF": ["split_id_rf_mel_4c", "split_id_rf_lofar_4c", "rf_demon_n100_balanced_4c", "split_id_rf_hht_4c"],
    "MLP": ["split_id_mlp_mel_4c", "split_id_mlp_lofar_4c", "mlp_demon_h32-16_e30_4c", "split_id_mlp_hht_4c"],
    "CNN": ["cnn_mel_artigo", "cnn_lofar", "cnn2d_demon_w32_b32_e20_4c", "cnn2d_hht_w32_b32_e25_4c"],
    "BiGRU": ["bigru_att_mel5s_h64_s15-5_e20_4c", "split_id_bigru_lofar_4c",
              "bigru_att_demon_h64_s15-5_e20_4c", "bigru_att_hht_h64_s15-5_e20_4c"],
}
ROT = ["SMALL", "MEDIUM", "LARGE", "BG"]
linhas = []
for mod, exps in EXPS.items():
    fig, axs = plt.subplots(1, 4, figsize=(14, 3.9))
    for ax, ext, exp in zip(axs, EXT, exps):
        d = pd.concat(R.file_predictions(exp).values())
        cm = pd.crosstab(d.Target, d.Prediction).reindex(index=range(4), columns=range(4), fill_value=0).values
        cmn = cm / cm.sum(1, keepdims=True)
        rec = np.diag(cmn)
        sp = np.sqrt(rec.mean() * np.prod(rec) ** .25) * 100
        linhas.append({"modelo": mod, "extracao": ext, "exp": exp, "SP_agregado": round(sp, 1),
                       **{f"recall_{c}": round(100 * r, 1) for c, r in zip(ROT, rec)},
                       **{f"LARGE_para_{c}": round(100 * v, 1) for c, v in zip(ROT, cmn[2])}})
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
        ax.set_title(f"{mod} {ext}  (SP {sp:.1f})".replace(".", ","), fontsize=10)
    fig.tight_layout(); fig.savefig(OUT + f"confusao_{mod.lower()}.png", dpi=200); plt.close(fig)
T = pd.DataFrame(linhas)
T.to_csv("reports/small_medium/confusao_modelos.csv", index=False)
pd.set_option("display.width", 250)
print(T.drop(columns="exp").to_string(index=False))
