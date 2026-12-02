"""SMALL × fundo com um 3º período de fundo (2018–2022, 7 zips de background baixados depois do piloto).

Continuação de small_fundo_periodos.py. Os SMALL e LARGE só existem nos períodos do piloto (2016-17, 2023); o fundo
agora tem 3 períodos. Em cada repetição, cada período é dividido ao meio (navios por MMSI, fundo por dia).
Modelos (regressão logística C = 0,1 sobre log10 do espectro médio NORM_L2 da passagem, como antes):
  - "2016-17", "2023": SMALL e fundo da metade de treino de um período do piloto;
  - "2016-17+2023": as duas metades de treino do piloto juntas;
  - "+2018-22": o anterior mais a metade de treino do fundo 2018–22.
Teste: SMALL da metade de teste de um período do piloto × fundo da metade de teste de um dos 3 períodos
(grupos que estão em qualquer treino saem de todos os testes). AUC com peso igual por navio e por dia.
Entradas: lofar, mel, mel6k (mesmas receitas de small_fundo_periodos.py). Os espectros médios das passagens novas
são calculados aqui (mesma NORM_L2: min-max por quadro, depois L2) e conferidos contra os arquivos do piloto.
Saídas: data/uniqueship_processed/fundo1822_medios_<entrada>.pkl e reports/uniqueship/small_fundo_3periodos.csv
Rodar na raiz:  python scratch/uniqueship/small_fundo_3periodos.py
"""
import os

import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REP = 20
D = "data/uniqueship_processed"
CUT6K = librosa.mel_frequencies(n_mels=256, fmin=0.0, fmax=8000.0) <= 6000


def norm_l2(S):
    S = (S - S.min(1, keepdims=True)) / (np.ptp(S, 1, keepdims=True) + 1e-12)
    return np.nan_to_num(S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12))


def medio(p, ent):
    """Espectro médio da passagem. lofar/mel: blocos de 10 quadros inteiros (como cache_*_5s); mel6k: todos os quadros."""
    S = np.load(f"{D}/{'lofar' if ent == 'lofar' else 'mel'}/{p}.npy").astype(np.float64)
    if ent == "mel6k":
        return norm_l2(S[:, CUT6K]).mean(0) if len(S) >= 10 else None
    n = len(S) // 10
    return norm_l2(S[:n * 10]).mean(0) if n > 0 else None


ANT = {"lofar": f"{D}/lofar_norml2_medio_passagem.pkl", "mel": f"{D}/mel_norml2_medio_passagem.pkl",
       "mel6k": f"{D}/mel6k_norml2_medio_passagem.pkl"}
PN = pd.read_csv("data/uniqueship/fundo_2018_2022/piloto_passagens.csv", index_col="passagem")
PN = PN[PN.completa & PN.index.map(lambda p: os.path.exists(f"{D}/lofar/{p}.npy"))]
L = {}
for ent, fp in ANT.items():
    A = pd.read_pickle(fp)
    chk = A.index[:5]
    dif = max(np.abs(medio(p, ent) - A.loc[p].values).max() for p in chk)
    print(f"{ent}: conferência com o arquivo do piloto, diferença máxima {dif:.2e} em {len(chk)} passagens")
    fn = f"{D}/fundo1822_medios_{ent}.pkl"
    if not os.path.exists(fn):
        M = {p: medio(p, ent) for p in PN.index}
        pd.DataFrame({p: v for p, v in M.items() if v is not None}).T.to_pickle(fn)
    N = pd.read_pickle(fn)
    N.columns = A.columns
    L[ent] = pd.concat([A, N])

P0 = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
P0 = P0[P0.completa & P0.classe.isin(["SMALL", "BACKGROUND"])]
P0["periodo"] = pd.to_datetime(P0.t0).dt.year.map(lambda y: "2016-17" if y < 2020 else "2023")
PN["periodo"] = "2018-22"
P = pd.concat([P0, PN[P0.columns]])
P["grupo"] = np.where(P.classe == "BACKGROUND", "dia_" + pd.to_datetime(P.t0).dt.date.astype(str), P.MMSI.astype(str))
PIL, PER = ["2016-17", "2023"], ["2016-17", "2023", "2018-22"]
TREINOS = {"2016-17": ["2016-17"], "2023": ["2023"], "2016-17+2023": PIL, "+2018-22": PER}


def auc_peso(y, s, g):
    g = pd.Series(g)
    return roc_auc_score(y, s, sample_weight=1 / g.map(g.value_counts()).values)


linhas = []
for ent, LL in L.items():
    Pe = P.loc[P.index.intersection(LL.index)]
    X = np.log10(LL.loc[Pe.index].values + 1e-12)
    per, cls, grp = Pe.periodo.values, Pe.classe.values, Pe.grupo.values
    for rep in range(N_REP):
        rng = np.random.default_rng(rep)
        tr = set()
        for pr in PER:
            gs = np.unique(grp[per == pr])
            tr |= set(rng.choice(gs, len(gs) // 2, replace=False))
        em_tr = np.isin(grp, list(tr))
        mods = {}
        for nome, ps in TREINOS.items():
            m = em_tr & np.isin(per, ps)
            mods[nome] = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
                                       ).fit(X[m], cls[m] == "SMALL")
        for ps in PIL:
            for pb in PER:
                m = ~em_tr & (((cls == "SMALL") & (per == ps)) | ((cls == "BACKGROUND") & (per == pb)))
                y = cls[m] == "SMALL"
                for nome, mod in mods.items():
                    linhas.append({"entrada": ent, "rep": rep, "treino": nome, "SMALL_teste": ps, "fundo_teste": pb,
                                   "AUC": auc_peso(y, mod.decision_function(X[m]), grp[m]),
                                   "n_SMALL": int(y.sum()), "n_fundo": int((~y).sum())})
    print(ent, "pronto")
R = pd.DataFrame(linhas)
R.to_csv("reports/uniqueship/small_fundo_3periodos.csv", index=False)
print("\nfundo novo: passagens", int((P.periodo == "2018-22").sum()), "dias", P[P.periodo == "2018-22"].grupo.nunique(),
      "| fundo piloto: dias por período", P[P.classe == "BACKGROUND"].groupby("periodo").grupo.nunique().to_dict())
pd.set_option("display.width", 200)
for ent in L:
    T = R[R.entrada == ent].pivot_table(index=["SMALL_teste", "fundo_teste"], columns="treino", values="AUC")
    print(f"\n=== {ent}: AUC média de {N_REP} repetições (linhas = teste, colunas = treino)")
    print(T[list(TREINOS)].round(3).to_string())
print("FIM")
