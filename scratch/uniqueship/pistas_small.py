"""Há pista POSITIVA de SMALL no LOFAR, além de "não tem a corcova do LARGE"?

Teste: classificadores binários (regressão logística, StandardScaler) na média NORM_L2 de cada passagem
(data/uniqueship_processed/lofar_norml2_medio_passagem.pkl), validação cruzada agrupada por navio (5 folds), AUC.
  a) SMALL x LARGE sem corcova (corcova < 1,3, como os LARGE que a MLP chama de SMALL)
  b) o mesmo, sem as faixas abaixo de 100 Hz (nada da região da corcova)
  c) SMALL x MEDIUM
  d) SMALL x LARGE sem corcova, uma banda por vez (onde está a informação)
Saída: reports/uniqueship/pistas_small.csv
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

F = (np.arange(1024) + 1) * 7.8125
MP = pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem").loc[MP.index]
P["corcova"] = MP.loc[:, (F >= 31) & (F < 86)].mean(1).values / MP.mean(1).values


def auc(mask_a, mask_b, cols):
    sel = mask_a | mask_b
    X = MP.loc[sel, cols].values
    y = mask_a[sel].astype(int).values
    g = P.loc[sel, "MMSI"].values
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000, class_weight="balanced"))
        pr[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pr), int(y.sum()), int((1 - y).sum()), len(set(g[y == 1])), len(set(g[y == 0]))


S = P.classe == "SMALL"
Lsem = (P.classe == "LARGE") & (P.corcova < 1.3)
Lcom = (P.classe == "LARGE") & (P.corcova >= 1.3)
M = P.classe == "MEDIUM"
todas = MP.columns
acima100 = MP.columns[F >= 100]
lin = []
for nome, a, b, cols in [("SMALL x LARGE com corcova (referência)", S, Lcom, todas),
                         ("SMALL x LARGE sem corcova", S, Lsem, todas),
                         ("SMALL x LARGE sem corcova, só > 100 Hz", S, Lsem, acima100),
                         ("SMALL x MEDIUM", S, M, todas),
                         ("SMALL x MEDIUM, só > 100 Hz", S, M, acima100)]:
    r = auc(a, b, cols)
    lin.append({"teste": nome, "AUC": r[0], "passagens SMALL": r[1], "passagens outra": r[2],
                "navios SMALL": r[3], "navios outra": r[4]})
    print(lin[-1], flush=True)
for lo, hi in [(8, 31), (31, 86), (86, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]:
    cols = MP.columns[(F >= lo) & (F < hi)]
    for nome, b in [("LARGE sem corcova", Lsem), ("MEDIUM", M)]:
        r = auc(S, b, cols)
        lin.append({"teste": f"SMALL x {nome}, só {lo}-{hi} Hz", "AUC": r[0]})
        print(lin[-1], flush=True)
pd.DataFrame(lin).round(3).to_csv("reports/uniqueship/pistas_small.csv", index=False)
print("LARGE sem corcova:", int(Lsem.sum()), "de", int((P.classe == "LARGE").sum()))
