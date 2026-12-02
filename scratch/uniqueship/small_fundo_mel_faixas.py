"""Quais faixas de MEL separam SMALL de fundo quando o modelo é treinado em 2016-17 e testado em 2023?
Mesmo esquema de small_fundo_periodos.py (--entrada mel): 20 repetições, metade de treino de 2016-17 (navio/dia),
teste na metade de teste de 2023 (sem navios vistos no treino). Três medidas:
  1. AUC 2016-17 → 2023 usando SÓ uma banda de frequência (regressão logística refeita só com as faixas da banda);
  2. AUC 2016-17 → 2023 tirando a banda (o que se perde sem ela);
  3. por faixa: coeficiente padronizado médio do modelo completo e AUC de uma faixa sozinha em cada período
     (sinal: > 0,5 = SMALL mais alto que o fundo naquela faixa).
Saídas: reports/uniqueship/small_fundo_mel_bandas.csv, small_fundo_mel_faixas.csv
Com --entrada mel6k: o MEL só até 6 kHz (small_fundo_periodos.py --entrada mel6k cria a entrada); saídas com _mel6k.
Rodar na raiz:  python scratch/uniqueship/small_fundo_mel_faixas.py [--entrada mel6k]
"""
import argparse
import librosa
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REP = 20
FM = librosa.mel_frequencies(n_mels=256, fmin=0.0, fmax=8000.0)  # como em iara.processing.analysis
BANDAS = [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8001)]
_ap = argparse.ArgumentParser()
_ap.add_argument("--entrada", default="mel", choices=["mel", "mel6k"])
ENT = _ap.parse_args().entrada
SUF = "" if ENT == "mel" else "_" + ENT
if ENT == "mel6k":
    FM = FM[FM <= 6000]
    BANDAS = [(0, 100), (100, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 5000), (5000, 6001)]
NF = len(FM)
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
L = pd.read_pickle(f"data/uniqueship_processed/{ENT}_norml2_medio_passagem.pkl")
P = P[P.completa & P.classe.isin(["SMALL", "BACKGROUND"])]
P = P.loc[P.index.intersection(L.index)]
P["periodo"] = pd.to_datetime(P.t0).dt.year.map(lambda y: "2016-17" if y < 2020 else "2023")
P["grupo"] = np.where(P.classe == "BACKGROUND", "dia_" + pd.to_datetime(P.t0).dt.date.astype(str), P.MMSI.astype(str))
X = np.log10(L.loc[P.index].values + 1e-12)
y_all = (P.classe.values == "SMALL")


def auc_peso(y, s, g):
    g = pd.Series(g)
    return roc_auc_score(y, s, sample_weight=1 / g.map(g.value_counts()).values)


def modelo():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000))


lin_b, coefs, uni = [], [], []
for rep in range(N_REP):
    rng = np.random.default_rng(rep)  # mesmos sorteios de small_fundo_periodos.py
    tr = {}
    for per in ["2016-17", "2023"]:
        gs = P.loc[P.periodo == per, "grupo"].unique()
        tr[per] = set(rng.choice(gs, len(gs) // 2, replace=False))
    em_treino = tr["2016-17"] | tr["2023"]
    mtr = (P.periodo == "2016-17").values & P.grupo.isin(tr["2016-17"]).values
    mte = (P.periodo == "2023").values & ~P.grupo.isin(em_treino).values
    mte16 = (P.periodo == "2016-17").values & ~P.grupo.isin(em_treino).values
    g = P.grupo.values
    m = modelo().fit(X[mtr], y_all[mtr])
    base = auc_peso(y_all[mte], m.decision_function(X[mte]), g[mte])
    coefs.append(m[-1].coef_[0])
    for a, b in BANDAS:
        s = (FM >= a) & (FM < b)
        so = modelo().fit(X[mtr][:, s], y_all[mtr])
        sem = modelo().fit(X[mtr][:, ~s], y_all[mtr])
        lin_b.append({"rep": rep, "banda": f"{a}-{b - (b % 1000 == 1)} Hz", "n_faixas": int(s.sum()), "AUC completo": base,
                      "AUC só a banda": auc_peso(y_all[mte], so.decision_function(X[mte][:, s]), g[mte]),
                      "AUC só a banda (2016-17, dentro)": auc_peso(y_all[mte16], so.decision_function(X[mte16][:, s]), g[mte16]),
                      "AUC sem a banda": auc_peso(y_all[mte], sem.decision_function(X[mte][:, ~s]), g[mte])})
    for nome, mm in [("2016-17", mte16), ("2023", mte)]:
        uni.append([auc_peso(y_all[mm], X[mm][:, j], g[mm]) for j in range(NF)] + [nome])
B = pd.DataFrame(lin_b)
B.to_csv(f"reports/uniqueship/small_fundo_mel_bandas{SUF}.csv", index=False)
print(B.groupby("banda", sort=False).mean(numeric_only=True).drop(columns="rep").round(3).to_string())
U = pd.DataFrame(uni)
F = pd.DataFrame({"f_Hz": FM, "coef_medio": np.mean(coefs, 0), "coef_dp": np.std(coefs, 0),
                  "AUC_faixa_2016-17": U[U[NF] == "2016-17"].iloc[:, :NF].mean().values,
                  "AUC_faixa_2023": U[U[NF] == "2023"].iloc[:, :NF].mean().values})
F.to_csv(f"reports/uniqueship/small_fundo_mel_faixas{SUF}.csv", index=False)
F["banda"] = pd.cut(F.f_Hz, [a for a, _ in BANDAS] + [BANDAS[-1][1]], right=False)
print(F.groupby("banda", observed=True).agg(coef=("coef_medio", "mean"), coef_abs=("coef_medio", lambda s: s.abs().mean()),
                                            AUC16=("AUC_faixa_2016-17", "mean"), AUC23=("AUC_faixa_2023", "mean")).round(3).to_string())
print(F.reindex(F.coef_medio.abs().sort_values(ascending=False).index).head(12).round(3).to_string())
print("FIM")
