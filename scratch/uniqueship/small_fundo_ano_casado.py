"""SMALL × fundo com SMALL e fundo do MESMO ano no teste, e esse ano inteiro fora do treino.

Por que: os SMALL do piloto cobrem 2016–2023, mas o fundo do piloto só 2016-17 e 2023 (o fundo 2018–22 veio depois).
Em small_fundo_ano_fora.py o SMALL de teste vinha de todos os anos e o fundo de um ano só; aqui os dois vêm do ano Y.
Para cada ano Y (2016, 2017, 2018, 2019, 2021, 2022, 2023) e cada repetição:
  - navios SMALL sorteados ao meio (MMSI); treino = navios de treino em anos ≠ Y; teste = navios de teste no ano Y
    (navios de teste nunca entram no treino, em nenhum ano);
  - fundo de teste = todos os dias de fundo do ano Y; fundo de treino, em 2 versões:
      "fundo do piloto": dias de 2016, 2017 e 2023 (exceto Y);
      "fundo de todos os anos": piloto + 2018–22 (exceto Y).
  - "SMALL só dos anos do fundo do piloto": treino com SMALL só de 2016, 2017 e 2023 e fundo do piloto (controle do
    confundimento de ano: SMALL e fundo de treino vêm dos mesmos anos).
Regressão logística (C = 0,1) sobre log10 do espectro médio NORM_L2 da passagem; AUC com peso igual por navio e por dia.
Entradas: lofar, mel, mel6k (espectros médios de small_fundo_3periodos.py, que precisa ter rodado antes).
Saída: reports/uniqueship/small_fundo_ano_casado.csv
Rodar na raiz:  python scratch/uniqueship/small_fundo_ano_casado.py
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

N_REP = 20
D = "data/uniqueship_processed"
ANT = {"lofar": f"{D}/lofar_norml2_medio_passagem.pkl", "mel": f"{D}/mel_norml2_medio_passagem.pkl",
       "mel6k": f"{D}/mel6k_norml2_medio_passagem.pkl"}
P0 = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
P0 = P0[P0.completa & P0.classe.isin(["SMALL", "BACKGROUND"])]
PN = pd.read_csv("data/uniqueship/fundo_2018_2022/piloto_passagens.csv", index_col="passagem")
P = pd.concat([P0, PN[P0.columns]])
P["ano"] = pd.to_datetime(P.t0).dt.year
P["grupo"] = np.where(P.classe == "BACKGROUND", "dia_" + pd.to_datetime(P.t0).dt.date.astype(str), P.MMSI.astype(str))
ANOS_PIL = [2016, 2017, 2023]
ANOS = sorted(P.ano.unique())


def auc_peso(y, s, g):
    g = pd.Series(g)
    return roc_auc_score(y, s, sample_weight=1 / g.map(g.value_counts()).values)


linhas = []
for ent, fp in ANT.items():
    A, N = pd.read_pickle(fp), pd.read_pickle(f"{D}/fundo1822_medios_{ent}.pkl")
    N.columns = A.columns
    LL = pd.concat([A, N])
    Pe = P.loc[P.index.intersection(LL.index)]
    X = np.log10(LL.loc[Pe.index].values + 1e-12)
    ano, grp = Pe.ano.values, Pe.grupo.values
    sm, bg = (Pe.classe == "SMALL").values, (Pe.classe == "BACKGROUND").values
    navios = np.unique(grp[sm])
    for rep in range(N_REP):
        rng = np.random.default_rng(rep)
        nav_tr = np.isin(grp, rng.choice(navios, len(navios) // 2, replace=False))
        for Y in ANOS:
            m_te = (sm & ~nav_tr & (ano == Y)) | (bg & (ano == Y))
            y = sm[m_te]
            if y.sum() == 0 or (~y).sum() == 0:
                continue
            treinos = {
                "fundo do piloto": (sm & nav_tr & (ano != Y)) | (bg & np.isin(ano, ANOS_PIL) & (ano != Y)),
                "fundo de todos os anos": (sm & nav_tr & (ano != Y)) | (bg & (ano != Y)),
                "SMALL só dos anos do fundo do piloto": (sm & nav_tr & np.isin(ano, ANOS_PIL) & (ano != Y))
                                                        | (bg & np.isin(ano, ANOS_PIL) & (ano != Y)),
            }
            for nome, m_tr in treinos.items():
                mod = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
                                    ).fit(X[m_tr], sm[m_tr])
                linhas.append({"entrada": ent, "rep": rep, "ano_teste": Y, "treino": nome,
                               "AUC": auc_peso(y, mod.decision_function(X[m_te]), grp[m_te]),
                               "navios_SMALL_teste": len(np.unique(grp[m_te & sm])),
                               "dias_fundo_teste": len(np.unique(grp[m_te & bg]))})
    print(ent, "pronto", flush=True)
R = pd.DataFrame(linhas)
R.to_csv("reports/uniqueship/small_fundo_ano_casado.csv", index=False)
pd.set_option("display.width", 220)
T = R.pivot_table(index=["entrada", "ano_teste"], columns="treino", values="AUC").round(3)
T["navios SMALL teste"] = R.groupby(["entrada", "ano_teste"]).navios_SMALL_teste.mean().round(0)
T["dias fundo teste"] = R.groupby(["entrada", "ano_teste"]).dias_fundo_teste.first()
print(T.to_string())
R["grupo_anos"] = np.where(R.ano_teste.isin(ANOS_PIL), "anos do fundo do piloto", "2018–22")
print(R.groupby(["entrada", "grupo_anos", "treino"]).AUC.mean().unstack().round(3).to_string())
print("FIM")
