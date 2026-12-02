"""Fusão LOFAR + HHT modificada e LOFAR + DEMON no IARA (split por navio, os mesmos 10 folds do 5x2cv).

Entradas por janela de 5,12 s (caches do IARA):
  lofar  cache_lofar.pkl (NORM_L2, 1024 faixas)
  hht    cache_hht_modificada_emd.pkl (HHT modificada, EMD, 256 faixas de 1 a 1000 Hz, ÷ máximo)
  demon  cache_fusion_mel_demon.pkl['demon'] (253 faixas de modulação, 0,39–25 Hz)
Modelo: a MLP de avaliar_lofar_iara.py (StandardScaler, h32-16, dropout 0,2, 35 épocas, peso por classe, semente = fold).

Sistemas (nenhum parâmetro escolhido olhando o teste):
  sozinhos         lofar, hht, demon
  fusão tardia     média, por gravação, das probabilidades médias de cada modelo (regra fixa, pesos iguais);
                   e média das frações de votos (a regra usada no teste rápido da UniqueShip)
  fusão precoce    janelas concatenadas (lofar+hht, lofar+demon, lofar+hht+demon) numa MLP só. As contagens de
                   janelas diferem em até 1 entre caches; usa as primeiras min(n) janelas de cada gravação.

Saídas: reports/uniqueship/fusao_iara_resumo.csv, fusao_iara_pred.parquet
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/fusao_iara.py
"""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import CLS, DEVICE, FOLDS_CSV, fold_files, sp_recalls, treinar  # noqa: E402
from eval_fusion_mel_demon_5x2cv import PyTorchFusionMLP  # noqa: E402

OUT = "reports/uniqueship"
D = "data/iara_processed"


def carregar():
    with open(f"{D}/cache_lofar.pkl", "rb") as f:
        L = pickle.load(f)
    with open(f"{D}/cache_hht_modificada_emd.pkl", "rb") as f:
        H = pickle.load(f)
    with open(f"{D}/cache_fusion_mel_demon.pkl", "rb") as f:
        M = pickle.load(f)["demon"]
    ids = [i for i in L if i in H and i in M and min(len(L[i]), len(H[i]), len(M[i])) > 0]
    n = {i: min(len(L[i]), len(H[i]), len(M[i])) for i in ids}
    return {"lofar": {i: np.asarray(L[i][:n[i]], np.float32) for i in ids},
            "hht": {i: np.asarray(H[i][:n[i]], np.float32) for i in ids},
            "demon": {i: np.asarray(M[i][:n[i]], np.float32) for i in ids}}


def mat(F, fontes, d):
    ids = [i for i in d if i in F[fontes[0]]]
    X = np.vstack([np.hstack([F[s][i] for s in fontes]) for i in ids])
    arq = np.concatenate([[i] * len(F[fontes[0]][i]) for i in ids])
    return X, np.array([d[i] for i in arq]), arq


def probas(f, X):
    o = f.objetos
    net = PyTorchFusionMLP(in_features=X.shape[1], num_classes=4, hidden=[32, 16], dropout=0.2).to(DEVICE)
    net.load_state_dict(o["state_dict"]); net.eval()  # noqa: E702
    out = []
    with torch.no_grad():
        for a in range(0, len(X), 8192):
            x = torch.tensor(o["scaler"].transform(X[a:a + 8192]), dtype=torch.float32, device=DEVICE)
            out.append(torch.softmax(net(x), 1).cpu().numpy())
    return np.concatenate(out)


def por_gravacao(arq, P):
    df = pd.DataFrame(P, columns=[f"p_{c}" for c in CLS]).assign(id=arq, v=P.argmax(1))
    g = df.groupby("id", sort=False)
    r = g[[f"p_{c}" for c in CLS]].mean()
    for j, c in enumerate(CLS):
        r[f"voto_{c}"] = g.v.apply(lambda s, j=j: np.mean(s == j))
    return r


def decidir(r, col):
    cols = [f"{col}_{c}" for c in CLS]
    if col == "voto":  # empate de votos -> maior probabilidade média
        return (r[cols].values + 1e-6 * r[[f"p_{c}" for c in CLS]].values).argmax(1)
    return r[cols].values.argmax(1)


def main():
    F = carregar()
    folds = pd.read_csv(FOLDS_CSV)
    print(f"{len(F['lofar'])} gravações", flush=True)
    SOZ = {"lofar": ["lofar"], "hht": ["hht"], "demon": ["demon"],
           "precoce lofar+hht": ["lofar", "hht"], "precoce lofar+demon": ["lofar", "demon"],
           "precoce lofar+hht+demon": ["lofar", "hht", "demon"]}
    TARD = {"tardia lofar+hht": ["lofar", "hht"], "tardia lofar+demon": ["lofar", "demon"],
            "tardia lofar+hht+demon": ["lofar", "hht", "demon"]}
    res, preds = [], []
    for k in range(10):
        t0 = time.time()
        tr, te = fold_files(folds, "split_navio", k, "trn"), fold_files(folds, "split_navio", k, "test")
        R = {}
        for nome, fontes in SOZ.items():
            Xtr, ytr, _ = mat(F, fontes, tr)
            Xte, _, ate = mat(F, fontes, te)
            R[nome] = por_gravacao(ate, probas(treinar("mlp", Xtr, ytr, k), Xte))
        for nome, fontes in TARD.items():
            R[nome] = sum(R[s] for s in fontes) / len(fontes)
        for nome, r in R.items():
            real = r.index.map(te).values
            for regra in (["p", "voto"] if nome.startswith("tardia") else ["voto"]):
                pred = decidir(r, regra)
                sp, rec = sp_recalls(real, pred)
                sis = nome + (" (probabilidades)" if regra == "p" else " (votos)") if nome.startswith("tardia") else nome
                res.append({"sistema": sis, "fold": k, "SP": sp, **{f"R_{c}": x for c, x in zip(CLS, rec)}})
                preds.append(pd.DataFrame({"id": r.index, "real": real, "pred": pred, "fold": k, "sistema": sis}))
        pd.DataFrame(res).to_csv(f"{OUT}/fusao_iara_resumo.csv", index=False)
        lin = pd.DataFrame(res)
        lin = lin[lin.fold == k].set_index("sistema").SP
        print(f"fold {k} ({time.time() - t0:.0f}s): " + " | ".join(f"{s} {v:.1f}" for s, v in lin.items()), flush=True)
    pd.concat(preds).to_parquet(f"{OUT}/fusao_iara_pred.parquet", index=False)
    R = pd.DataFrame(res)
    print(R.groupby("sistema")[["SP"] + [f"R_{c}" for c in CLS]].mean().round(1).to_string())
    print("FIM")


if __name__ == "__main__":
    main()
