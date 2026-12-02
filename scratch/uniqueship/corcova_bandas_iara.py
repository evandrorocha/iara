"""IARA, só gravações COM corcova (≥ 1,3): alguma faixa do espectro, fora da corcova, separa SMALL de LARGE (e de MEDIUM)?

Formas do espectro médio por gravação: LOFAR NORM_L2 (0–8 kHz) e PSD 0–24 kHz sem decimação (psd24k), este
normalizado pelo nível total da gravação (dB relativo), para não depender de ganho/distância.
Para cada faixa: regressão logística (StandardScaler) nas sub-bandas da faixa (log), validação agrupada por navio
(StratifiedGroupKFold, 5 dobras, 5 repetições); métrica AUC. Faixa "tudo menos a corcova" = 100 Hz–8 kHz (LOFAR).
Saída: reports/uniqueship/corcova_bandas_iara.csv
Rodar na raiz:  python scratch/uniqueship/corcova_bandas_iara.py
"""
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "scratch")
from eval_ship_split_5x2cv import metadata  # noqa: E402

CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
FL = (np.arange(1024) + 1) * 7.8125
Ln = pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl"); Ln.index = Ln.index.astype(int)
R = pd.read_pickle("data/iara_processed/cache_psd24k_resumo.pkl"); S = R["psd_db"]; F = np.asarray(R["freqs"]); S.index = S.index.astype(int)
m = metadata(); m.index = m.index.astype(int)
m = m[m.index.isin(Ln.index) & m.index.isin(S.index) & (m.Target < 3)].copy()
m["classe"] = m.Target.map(dict(enumerate(CLS)))
m["corcova"] = Ln.loc[m.index, (FL >= 31) & (FL < 86)].mean(axis=1) / Ln.loc[m.index].mean(axis=1)
m = m[m.corcova >= 1.3]
Srel = S.loc[m.index] - 10 * np.log10((10 ** (S.loc[m.index, (F >= 31) & (F < 24000)] / 10)).mean(axis=1)).values[:, None]


def sub(M, f, lo, hi, n=16):
    cols = np.where((f >= lo) & (f < hi))[0]
    return np.column_stack([M.values[:, c].mean(1) for c in np.array_split(cols, min(n, len(cols)))])


FAIXAS = [("LOFAR 31–86 Hz (a corcova)", "L", 31, 86), ("LOFAR 100–500 Hz", "L", 100, 500), ("LOFAR 500 Hz–1 kHz", "L", 500, 1000),
          ("LOFAR 1–2 kHz", "L", 1000, 2000), ("LOFAR 2–4 kHz", "L", 2000, 4000), ("LOFAR 4–8 kHz", "L", 4000, 8000),
          ("LOFAR 100 Hz–8 kHz (sem corcova)", "L", 100, 8000), ("LOFAR inteiro", "L", 0, 8001),
          ("PSD 8–16 kHz", "P", 8000, 16000), ("PSD 16–24 kHz", "P", 16000, 24000), ("PSD 100 Hz–24 kHz", "P", 100, 24000)]
lin = []
for a, b in [("SMALL", "LARGE"), ("SMALL", "MEDIUM")]:
    g = m[m.classe.isin([a, b])]
    y = (g.classe == a).astype(int).values
    grp = g["Ship ID"].astype(str).values
    for nome, fonte, lo, hi in FAIXAS:
        X = sub(np.log(Ln.loc[g.index] + 1e-9), FL, lo, hi) if fonte == "L" else sub(Srel.loc[g.index], F, lo, hi)
        aucs = []
        for rep in range(5):
            p = np.zeros(len(y))
            for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(X, y, grp):
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
                p[te] = clf.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            aucs.append(roc_auc_score(y, p))
        lin.append({"par": f"{a} × {b}", "faixa": nome, "n": len(y), f"n {a}": int(y.sum()), "AUC": np.mean(aucs), "dp": np.std(aucs)})
T = pd.DataFrame(lin)
T.to_csv("reports/uniqueship/corcova_bandas_iara.csv", index=False)
print(T.round(3).to_string(index=False))
