"""Sonda linear nos embeddings do BEATs congelado (extrair_beats.py): o BEATs separa as classes melhor que o LOFAR, e
transfere melhor entre UniqueShip e IARA?

Classificador: StandardScaler + regressão logística multinomial (class_weight balanced, C = 0,1) em cada trecho de
10 s; classe da passagem/gravação = voto dos trechos (empate -> média das probabilidades). Mesmos folds dos
experimentos LOFAR:
  us_us     treino e teste na UniqueShip, split por navio (reports/uniqueship/folds_uniqueship_navio.csv)
  us_iara   treino na metade de treino da UniqueShip, teste no IARA inteiro
  iara_iara treino e teste no IARA, split por navio (reports/split_navio/folds.csv)
  iara_us   treino na metade de treino do IARA, teste na UniqueShip inteira
  misto     treino IARA (metade de treino) + UniqueShip inteira, teste na metade de teste do IARA

Saídas: reports/uniqueship/beats_resumo.csv (exp, fold, SP, recalls), reports/uniqueship/beats_<exp>_pred.parquet
Rodar no container, na raiz:  python scratch/uniqueship/avaliar_beats.py
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import CLS, FOLDS_CSV, fold_files, sp_recalls  # noqa: E402
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "reports/uniqueship"
OFF = 10_000_000

EU = {OFF + k: v for k, v in pd.read_pickle("data/uniqueship_processed/beats_emb.pkl").items() if len(v)}
EI = {k: v for k, v in pd.read_pickle("data/iara_processed/beats_emb.pkl").items() if len(v)}
E = {**EU, **EI}
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
yU = {OFF + int(p): CLS.index(c) for p, c in P.classe.items() if c in CLS and OFF + int(p) in EU}
m = metadata()
yI = {int(i): int(t) for i, t in m.Target.items() if int(i) in EI}
FU = pd.read_csv(f"{OUT}/folds_uniqueship_navio.csv")
FI = pd.read_csv(FOLDS_CSV)


def mat(ids):
    ids = [i for i in ids if i in E]
    X = np.vstack([E[i] for i in ids])
    f = np.concatenate([[i] * len(E[i]) for i in ids])
    return X, f


def rodar(tr, te):
    X, f = mat(tr)
    y = np.array([tr[i] for i in f])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced"))
    clf.fit(X, y)
    Xt, ft = mat(te)
    pr = clf.predict_proba(Xt)
    d = pd.DataFrame(pr, columns=[f"p_{c}" for c in CLS]).assign(id=ft, voto=pr.argmax(1))
    linhas = []
    for i, g in d.groupby("id", sort=False):
        cont = np.bincount(g.voto, minlength=4) + 1e-3 * g[[f"p_{c}" for c in CLS]].mean().values
        linhas.append({"id": i, "pred": int(cont.argmax()), "real": te[i], "n_trechos": len(g),
                       **{f"voto_{c}": np.mean(g.voto == j) for j, c in enumerate(CLS)}})
    v = pd.DataFrame(linhas)
    return v, *sp_recalls(v.real.values, v.pred.values)


res, preds = [], {}
for k in range(10):
    us_tr = {OFF + int(p): yU[OFF + int(p)] for p in FU[(FU.fold == k) & (FU.Subset == "trn")].passagem if OFF + int(p) in yU}
    us_te = {OFF + int(p): yU[OFF + int(p)] for p in FU[(FU.fold == k) & (FU.Subset == "test")].passagem if OFF + int(p) in yU}
    ia_tr = {i: c for i, c in fold_files(FI, "split_navio", k, "trn").items() if i in yI}
    ia_te = {i: c for i, c in fold_files(FI, "split_navio", k, "test").items() if i in yI}
    for exp, tr, te in [("us_us", us_tr, us_te), ("us_iara", us_tr, yI), ("iara_iara", ia_tr, ia_te),
                        ("iara_us", ia_tr, yU), ("misto", {**ia_tr, **yU}, ia_te)]:
        v, sp, rec = rodar(tr, te)
        preds.setdefault(exp, []).append(v.assign(fold=k))
        res.append({"exp": exp, "fold": k, "SP": sp, **{f"R_{c}": r for c, r in zip(CLS, rec)}})
        print(f"{exp} fold {k}: SP {sp:.1f} (recalls {' / '.join(f'{r:.0f}' for r in rec)})", flush=True)
    pd.DataFrame(res).to_csv(f"{OUT}/beats_resumo.csv", index=False)
for exp, L in preds.items():
    pd.concat(L).to_parquet(f"{OUT}/beats_{exp}_pred.parquet", index=False)
R = pd.DataFrame(res)
print(R.groupby("exp")[["SP", "R_SMALL", "R_MEDIUM", "R_LARGE", "R_BACKGROUND"]].mean().round(1).to_string())
print("FIM")
