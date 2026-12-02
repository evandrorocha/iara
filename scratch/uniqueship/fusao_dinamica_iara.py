"""Fusão da MLP LOFAR com a dinâmica em torno do CPA (IARA, split por navio, os 10 folds oficiais).

MLP LOFAR: a mesma de fusao_iara.py / avaliar_lofar_iara.py (cache_lofar.pkl, NORM_L2, h32-16, semente = fold).
Dinâmica: data/iara_processed/dinamica_cpa.parquet (corcova_dinamica_cpa.py; 54 descritores por gravação, CPA
estimado pelo pico de banda larga, sem metadado).
Sistemas (regras fixadas antes de ver o teste):
  LOFAR (votos)                    referência, como em fusao_iara.py
  LOFAR (probabilidades)           argmax da probabilidade média por gravação
  tardia LOFAR + dinâmica          média simples das probabilidades da MLP e de uma logística só na dinâmica
  empilhamento LOFAR + dinâmica    logística em [log p da MLP, dinâmica]; as p da MLP no treino vêm de 3 dobras
                                   internas agrupadas por navio (fora da dobra), no teste da MLP treinada no treino todo
Saídas: reports/uniqueship/fusao_dinamica_iara_resumo.csv, fusao_dinamica_iara_pred.parquet
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/fusao_dinamica_iara.py
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import CLS, FOLDS_CSV, fold_files, sp_recalls, treinar  # noqa: E402
from fusao_iara import decidir, por_gravacao, probas  # noqa: E402

OUT = "reports/uniqueship"
FL = (np.arange(1024) + 1) * 7.8125
PC = [f"p_{c}" for c in CLS]


def mat(L, d):
    ids = [i for i in d if i in L]
    X = np.vstack([L[i] for i in ids])
    arq = np.concatenate([[i] * len(L[i]) for i in ids])
    return X, np.array([d[i] for i in arq]), arq


def mlp_probs(L, tr, te, k):
    Xtr, ytr, _ = mat(L, tr)
    Xte, _, ate = mat(L, te)
    return por_gravacao(ate, probas(treinar("mlp", Xtr, ytr, k), Xte))


def logist():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000, class_weight="balanced"))


def main():
    with open("data/iara_processed/cache_lofar.pkl", "rb") as f:
        L = {i: np.asarray(v, np.float32) for i, v in pickle.load(f).items() if len(v) > 0}
    DE = pd.read_parquet("data/iara_processed/dinamica_cpa.parquet")
    DE.index = DE.index.astype(int)
    Ln = pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl"); Ln.index = Ln.index.astype(int)  # noqa: E702
    com = (Ln.loc[:, (FL >= 31) & (FL < 86)].mean(axis=1) / Ln.mean(axis=1)) >= 1.3
    folds = pd.read_csv(FOLDS_CSV)
    navio = folds[folds.condicao == "split_navio"].drop_duplicates("File").set_index("File")["Ship ID"].astype(str)
    navio.index = navio.index.astype(int)
    res, preds = [], []
    for k in range(10):
        t0 = time.time()
        tr = {i: t for i, t in fold_files(folds, "split_navio", k, "trn").items() if i in L and i in DE.index}
        te = {i: t for i, t in fold_files(folds, "split_navio", k, "test").items() if i in L and i in DE.index}
        Pte = mlp_probs(L, tr, te, k)
        ids_tr = np.array(list(tr)); ytr = np.array([tr[i] for i in ids_tr])  # noqa: E702
        ids_te = Pte.index.values.astype(int); yte = np.array([te[i] for i in ids_te])  # noqa: E702
        # dinâmica sozinha
        dyn = logist().fit(DE.loc[ids_tr].values, ytr)
        Pd = dyn.predict_proba(DE.loc[ids_te].values)
        # p da MLP fora da dobra no treino (3 dobras internas por navio), para o empilhamento
        oof = []
        # fundo não tem navio (Ship ID "-"): cada gravação de fundo é um grupo, para o fundo se espalhar pelas 3 dobras
        g = navio.reindex(ids_tr).fillna("-").str.strip().values
        g = np.where(g == "-", np.char.add("bg_", ids_tr.astype(str)), g)
        for a, b in GroupKFold(3).split(ids_tr, ytr, g):
            oof.append(mlp_probs(L, {i: tr[i] for i in ids_tr[a]}, {i: tr[i] for i in ids_tr[b]}, 100 + k))
        Ptr = pd.concat(oof).loc[ids_tr]
        Z = lambda P, ids: np.hstack([np.log(np.clip(P, 1e-6, 1)), DE.loc[ids].values])  # noqa: E731
        stk = logist().fit(Z(Ptr[PC].values, ids_tr), ytr)
        S = {"LOFAR (votos)": decidir(Pte, "voto"),
             "LOFAR (probabilidades)": Pte[PC].values.argmax(1),
             "dinâmica sozinha": Pd.argmax(1),
             "tardia LOFAR + dinâmica": (Pte[PC].values + Pd).argmax(1),
             "empilhamento LOFAR + dinâmica": stk.predict(Z(Pte[PC].values, ids_te))}
        sc = com.reindex(ids_te).fillna(False).values & (yte == 0)
        for nome, pr in S.items():
            sp, rec = sp_recalls(yte, pr)
            res.append({"sistema": nome, "fold": k, "SP": sp, **{f"R_{c}": x for c, x in zip(CLS, rec)},
                        "R_SMALL com corcova": 100 * np.mean(pr[sc] == 0),
                        "SMALL com corcova → LARGE": 100 * np.mean(pr[sc] == 2)})
            preds.append(pd.DataFrame({"id": ids_te, "real": yte, "pred": pr, "fold": k, "sistema": nome}))
        pd.DataFrame(res).to_csv(f"{OUT}/fusao_dinamica_iara_resumo.csv", index=False)
        lin = pd.DataFrame(res); lin = lin[lin.fold == k].set_index("sistema").SP  # noqa: E702
        print(f"fold {k} ({time.time() - t0:.0f}s): " + " | ".join(f"{s} {v:.1f}" for s, v in lin.items()), flush=True)
    pd.concat(preds).to_parquet(f"{OUT}/fusao_dinamica_iara_pred.parquet", index=False)
    R = pd.DataFrame(res)
    print(R.groupby("sistema", sort=False)[["SP"] + [f"R_{c}" for c in CLS] + ["R_SMALL com corcova",
                                                                              "SMALL com corcova → LARGE"]].mean().round(1).to_string())
    print("FIM")


if __name__ == "__main__":
    main()
