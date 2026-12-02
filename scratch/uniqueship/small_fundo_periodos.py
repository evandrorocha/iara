"""SMALL × fundo entre períodos: a separação vale fora do período em que o fundo foi visto no treino?

Fundo do piloto: 2016-17 (dez–fev) e 2023 (jun–out). Para cada repetição, cada período é dividido ao meio
(SMALL e LARGE por navio, fundo por dia). Um classificador treinado na metade de treino de cada período é testado
nas metades de teste dos DOIS períodos; assim, "dentro" e "fora" do período são medidos no mesmo conjunto de teste.
Navios que estão no treino de qualquer período saem dos dois testes. Controle: SMALL × LARGE com o mesmo esquema
(se só o SMALL × fundo cair fora do período, o fundo é que é estreito).

Entrada: espectro médio NORM_L2 da passagem (lofar_norml2_medio_passagem.pkl), log10, StandardScaler + regressão
logística (C = 0,1, classes balanceadas). Nota: AUC com peso igual por navio (SMALL/LARGE) e por dia (fundo).
Com --entrada mel6k: MEL só até 6 kHz, renormalizado por quadro nessas faixas (tira a borda do filtro de decimação).
Com --entrada mel: espectro MEL médio da passagem (média das janelas de cache_mel_5s.pkl, NORM_L2 por quadro).
Saída: reports/uniqueship/small_fundo_periodos.csv (LOFAR) ou small_fundo_periodos_mel.csv
Rodar na raiz:  python scratch/uniqueship/small_fundo_periodos.py [--entrada mel]
"""
import argparse
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REP = 20
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
_ap = argparse.ArgumentParser()
_ap.add_argument("--entrada", default="lofar", choices=["lofar", "mel", "mel6k"])
ENT = _ap.parse_args().entrada
if ENT == "mel":
    fp = "data/uniqueship_processed/mel_norml2_medio_passagem.pkl"
    if not os.path.exists(fp):
        C = pd.read_pickle("data/uniqueship_processed/cache_mel_5s.pkl")
        C = {p: v.mean(0) for p, v in C.items() if len(v) > 0}
        pd.DataFrame(np.stack(list(C.values())), index=list(C.keys())).to_pickle(fp)
    L = pd.read_pickle(fp)
elif ENT == "mel6k":  # MEL só até 6 kHz, NORM_L2 (min-max, depois L2) refeita por quadro sobre essas faixas
    fp = "data/uniqueship_processed/mel6k_norml2_medio_passagem.pkl"
    if not os.path.exists(fp):
        import librosa
        cut = librosa.mel_frequencies(n_mels=256, fmin=0.0, fmax=8000.0) <= 6000
        M = {}
        for f in os.listdir("data/uniqueship_processed/mel"):
            if f.endswith(".npy"):
                S = np.load(f"data/uniqueship_processed/mel/{f}").astype(np.float64)[:, cut]
                if len(S) >= 10:
                    S = (S - S.min(1, keepdims=True)) / (np.ptp(S, 1, keepdims=True) + 1e-12)
                    M[int(f[:-4])] = (S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12)).mean(0)
        pd.DataFrame(np.stack(list(M.values())), index=list(M.keys())).to_pickle(fp)
    L = pd.read_pickle(fp)
else:
    L = pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")
P = P[P.completa & P.classe.isin(["SMALL", "LARGE", "BACKGROUND"])]
P = P.loc[P.index.intersection(L.index)]
P["periodo"] = pd.to_datetime(P.t0).dt.year.map(lambda y: "2016-17" if y < 2020 else "2023")
P["grupo"] = np.where(P.classe == "BACKGROUND", "dia_" + pd.to_datetime(P.t0).dt.date.astype(str), P.MMSI.astype(str))
X = np.log10(L.loc[P.index].values + 1e-12)
PER = ["2016-17", "2023"]


def auc_peso(y, s, g):
    g = pd.Series(g)
    w = 1 / g.map(g.value_counts()).values
    return roc_auc_score(y, s, sample_weight=w)


linhas = []
for rep in range(N_REP):
    rng = np.random.default_rng(rep)
    tr = {}
    for per in PER:
        gs = P.loc[P.periodo == per, "grupo"].unique()
        tr[per] = set(rng.choice(gs, len(gs) // 2, replace=False))
    em_treino = tr[PER[0]] | tr[PER[1]]
    for outra in ("BACKGROUND", "LARGE"):
        sel = P.classe.isin(["SMALL", outra]).values
        modelos = {}
        for per in PER:
            m = sel & (P.periodo == per).values & P.grupo.isin(tr[per]).values
            modelos[per] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
                                         ).fit(X[m], (P.classe.values[m] == "SMALL"))
        for per_te in PER:
            m = sel & (P.periodo == per_te).values & ~P.grupo.isin(em_treino).values
            y = P.classe.values[m] == "SMALL"
            for per_tr, mod in modelos.items():
                linhas.append({"rep": rep, "par": f"SMALL × {outra}", "treino": per_tr, "teste": per_te,
                               "dentro": per_tr == per_te, "AUC": auc_peso(y, mod.decision_function(X[m]), P.grupo.values[m]),
                               "n_SMALL": int(y.sum()), "n_outra": int((~y).sum())})
R = pd.DataFrame(linhas)
R.to_csv("reports/uniqueship/small_fundo_periodos" + ("" if ENT == "lofar" else "_" + ENT) + ".csv", index=False)
print(R.groupby(["par", "teste", "treino"]).agg(AUC=("AUC", "mean"), dp=("AUC", "std"), n_SMALL=("n_SMALL", "mean"),
                                                n_outra=("n_outra", "mean")).round(3).to_string())
D = R.pivot_table(index=["rep", "par", "teste"], columns="dentro", values="AUC").reset_index()
D["queda fora do período"] = D[True] - D[False]
print(D.groupby(["par", "teste"])["queda fora do período"].agg(["mean", "std", lambda s: (s > 0).mean()]).round(3).to_string())
print("FIM")
