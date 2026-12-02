"""Recuperar o SMALL que passou a virar fundo com o fundo novo: ajuste do limiar de decisão (peso no SMALL).

Mesmo protocolo de treinar_fundo_novo.py, condição "com fundo novo", split por navio (folds_uniqueship_navio.csv;
fundo novo dividido por dia). Em cada fold, o treino é dividido em 80% treino interno e 20% validação (por navio;
fundo por dia); o modelo é treinado nos 80%.
Decisão por passagem: probabilidade média (softmax) das janelas (MLP) ou sequências (BiGRU); classe = argmax(p · w),
w = (w_S, 1, 1, 1). w_S = 1 é o modelo sem ajuste. w_S é escolhido NA VALIDAÇÃO (maior SP) e aplicado ao teste.
A curva inteira (w_S × recall) no teste é salva só para mostrar a troca SMALL × fundo, não para escolher w_S.

Saídas: reports/uniqueship/limiar_small_resumo.csv (por fold: w escolhido, métricas no teste com w = 1 e com o w
escolhido), limiar_small_curva.csv (teste, grade de w), limiar_small_prob.parquet (probabilidades por passagem, teste e validação: permite
escolher w por outros critérios sem retreinar)
Rodar no container iara-dev, na raiz:  python scratch/uniqueship/limiar_small.py [--entradas lofar20,mel20]
"""
import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from avaliar_lofar_iara import (CLS, DEVICE, BiGRUAttention, PyTorchFusionMLP, matrices, prepare_sequences,  # noqa: E402
                                sp_recalls, treinar, treinar_bigru)
from treinar_fundo_novo import cache_novo  # noqa: E402
from treinar_hht_us import FONTES, centrais, corte  # noqa: E402

OUT = "reports/uniqueship"
D = "data/uniqueship_processed"
GRADE = np.round(np.exp(np.linspace(np.log(0.5), np.log(8), 25)), 3)


def probs_mlp(g, X):
    o = g.objetos
    m = PyTorchFusionMLP(in_features=X.shape[1], num_classes=4, hidden=[32, 16], dropout=0.2).to(DEVICE)
    m.load_state_dict(o["state_dict"]); m.eval()  # noqa: E702
    out = []
    with torch.no_grad():
        for i in range(0, len(X), 8192):
            out.append(torch.softmax(m(torch.tensor(o["scaler"].transform(X[i:i + 8192]), dtype=torch.float32,
                                                    device=DEVICE)), 1).cpu().numpy())
    return np.concatenate(out)


def probs_bigru(g, cache, files, dim):
    o = g.objetos
    m = BiGRUAttention(input_dim=dim, hidden_size=128, num_layers=2, num_classes=4, dropout=0.3).to(DEVICE)
    m.load_state_dict(o["state_dict"]); m.eval()  # noqa: E702
    ids, ps = [], []
    ch = list(files)
    for i in range(0, len(ch), 500):
        sub = {c: files[c] for c in ch[i:i + 500]}
        xs, _, fs, _ = prepare_sequences(cache, sub, seq_len=15, stride=5, scaler=o["scaler"], is_train=False)
        with torch.no_grad():
            for j in range(0, len(xs), 1024):
                ps.append(torch.softmax(m(torch.from_numpy(xs[j:j + 1024]).float().to(DEVICE)), 1).cpu().numpy())
        ids += list(fs)
    return np.asarray(ids), np.concatenate(ps)


def por_passagem(ids, P):
    df = pd.DataFrame(P, columns=CLS)
    df["id"] = ids
    return df.groupby("id")[CLS].mean()


def decidir(Pm, w):
    return np.argmax(Pm[CLS].values * np.array([w, 1, 1, 1]), 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entradas", default="lofar20,mel20")
    ap.add_argument("--models", default="mlp,bigru")
    a = ap.parse_args()
    P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
    PN = pd.read_csv("data/uniqueship/fundo_2018_2022/piloto_passagens.csv", index_col="passagem")
    PN = PN[PN.completa & PN.index.map(lambda p: os.path.exists(f"{D}/lofar/{p}.npy") and os.path.exists(f"{D}/mel/{p}.npy"))]
    F = pd.read_csv(f"{OUT}/folds_uniqueship_navio.csv")
    yU = {int(p): CLS.index(c) for p, c in P.classe.items() if c in CLS}
    yU.update({int(p): CLS.index("BACKGROUND") for p in PN.index})
    grupo = pd.concat([pd.Series(np.where(P.classe == "BACKGROUND", "dia_" + P.t0.str[:10], P.MMSI.astype(str)), index=P.index),
                       pd.Series("dia_" + PN.t0.str[:10], index=PN.index)])
    grupo.index = grupo.index.astype(int)
    ok = set(F.passagem.astype(int))
    for ent in a.entradas.split(","):
        ok &= {int(p) for p, v in pd.read_pickle(FONTES[ent][0]).items() if len(v) > 0}
    dias = pd.to_datetime(PN.t0).dt.date.astype(str)
    dias_u = np.array(sorted(dias.unique()))
    metade = {r: dias.isin(set(np.random.default_rng(r).choice(dias_u, len(dias_u) // 2, replace=False))).values
              for r in range(5)}

    res, curva, probs = [], [], []
    for ent in a.entradas.split(","):
        U = {int(p): corte(ent, centrais(v)) for p, v in pd.read_pickle(FONTES[ent][0]).items() if int(p) in ok}
        Nv = {p: corte(ent, centrais(v)) for p, v in cache_novo(ent, PN.index).items() if len(v) > 0}
        U.update(Nv)
        novos = np.array(sorted(Nv))
        dim = next(iter(U.values())).shape[1]
        for modelo in a.models.split(","):
            for k in range(10):
                t1 = time.time()
                r, troca = k // 2, k % 2
                emA = pd.Series(metade[r], index=PN.index.astype(int)).reindex(novos).values
                tr = [int(p) for p in F[(F.fold == k) & (F.Subset == "trn")].passagem if int(p) in U] + list(novos[emA != bool(troca)])
                te = [int(p) for p in F[(F.fold == k) & (F.Subset == "test")].passagem if int(p) in U] + list(novos[emA == bool(troca)])
                # validação: 20% dos grupos (navios; fundo por dia) do treino
                gs = np.unique(grupo.loc[tr].values)
                gv = set(np.random.default_rng(100 + k).choice(gs, len(gs) // 5, replace=False))
                va = [p for p in tr if grupo[p] in gv]
                ti = [p for p in tr if grupo[p] not in gv]
                tri = {p: yU[p] for p in ti}
                if modelo == "bigru":
                    g = treinar_bigru(U, tri, k)
                    Pv = por_passagem(*probs_bigru(g, U, {p: yU[p] for p in va}, dim))
                    Pt = por_passagem(*probs_bigru(g, U, {p: yU[p] for p in te}, dim))
                else:
                    Xtr, ytr, _ = matrices(U, tri)
                    g = treinar(modelo, Xtr, ytr, k)
                    Xv, _, fv = matrices(U, {p: yU[p] for p in va})
                    Xt, _, ft = matrices(U, {p: yU[p] for p in te})
                    Pv, Pt = por_passagem(fv, probs_mlp(g, Xv)), por_passagem(ft, probs_mlp(g, Xt))
                yv = Pv.index.map(yU).values
                yt = Pt.index.map(yU).values
                sp_v = [sp_recalls(yv, decidir(Pv, w))[0] for w in GRADE]
                w_esc = float(GRADE[int(np.argmax(sp_v))])
                novo = np.isin(Pt.index.values, novos)
                for w in GRADE:
                    pr = decidir(Pt, w)
                    sp, rec = sp_recalls(yt, pr)
                    curva.append({"entrada": ent, "modelo": modelo, "fold": k, "w_SMALL": w, "SP": sp,
                                  **{f"R_{c}": x for c, x in zip(CLS, rec)},
                                  "fundo novo → SMALL %": 100 * (pr[novo] == 0).mean(),
                                  "SMALL → fundo %": 100 * (pr[yt == 0] == 3).mean()})
                linha = {"entrada": ent, "modelo": modelo, "fold": k, "w escolhido": w_esc,
                         "n treino interno": len(ti), "n validação": len(va)}
                for nome, w in [("sem ajuste", 1.0), ("ajustado", w_esc)]:
                    pr = decidir(Pt, w)
                    sp, rec = sp_recalls(yt, pr)
                    linha.update({f"SP {nome}": sp, **{f"R_{c} {nome}": x for c, x in zip(CLS, rec)},
                                  f"SMALL → fundo % {nome}": 100 * (pr[yt == 0] == 3).mean(),
                                  f"fundo novo → SMALL % {nome}": 100 * (pr[novo] == 0).mean()})
                res.append(linha)
                probs.append(Pt.assign(real=yt, fundo_novo=novo, entrada=ent, modelo=modelo, fold=k, conjunto="teste").reset_index())
                probs.append(Pv.assign(real=yv, fundo_novo=np.isin(Pv.index.values, novos), entrada=ent, modelo=modelo, fold=k,
                                       conjunto="validação").reset_index())
                pd.DataFrame(res).to_csv(f"{OUT}/limiar_small_resumo.csv", index=False)
                pd.DataFrame(curva).to_csv(f"{OUT}/limiar_small_curva.csv", index=False)
                print(f"{ent} {modelo} fold {k}: w = {w_esc} | SP {linha['SP sem ajuste']:.1f} → {linha['SP ajustado']:.1f} | "
                      f"SMALL {linha['R_SMALL sem ajuste']:.1f} → {linha['R_SMALL ajustado']:.1f} | "
                      f"BG {linha['R_BACKGROUND sem ajuste']:.1f} → {linha['R_BACKGROUND ajustado']:.1f} em {time.time() - t1:.0f}s",
                      flush=True)
            pd.concat(probs).to_parquet(f"{OUT}/limiar_small_prob.parquet", index=False)
        del U
    R = pd.DataFrame(res)
    cols = [c for c in R.columns if c.startswith(("SP ", "R_", "SMALL →", "fundo novo")) or c == "w escolhido"]
    print(R.groupby(["entrada", "modelo"])[cols].mean().round(1).T.to_string())
    print("FIM")


if __name__ == "__main__":
    main()
