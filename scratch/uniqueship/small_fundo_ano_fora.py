"""SMALL × fundo deixando um ano de fundo inteiro fora do treino (complemento de small_fundo_3periodos.py).

No small_fundo_3periodos.py o modelo "+2018-22" vê metade dos dias de todos os anos de 2018–22; aqui cada ano
(2018, 2019, 2021, 2022) sai inteiro do treino e vira teste, e os demais anos entram (todos os dias).
Pergunta: com fundo de mais épocas no treino, o modelo separa SMALL de um fundo de época nunca vista?
Treinos: "piloto" (SMALL + fundo da metade de treino de 2016-17 e 2023) e "piloto + outros anos" (o mesmo, mais todo
o fundo 2018–22 exceto o ano de teste). Teste: SMALL da metade de teste do piloto (os 2 períodos juntos) × fundo do
ano deixado de fora. 20 repetições do split do piloto; AUC com peso igual por navio e por dia.
Entradas: lofar, mel, mel6k (espectros médios de small_fundo_3periodos.py, que precisa ter rodado antes).
Saída: reports/uniqueship/small_fundo_ano_fora.csv
Rodar na raiz:  python scratch/uniqueship/small_fundo_ano_fora.py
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
P0["ano"] = "piloto"
PN = pd.read_csv("data/uniqueship/fundo_2018_2022/piloto_passagens.csv", index_col="passagem")
PN["ano"] = pd.to_datetime(PN.t0).dt.year.astype(str)
P = pd.concat([P0, PN[P0.columns]])
P["grupo"] = np.where(P.classe == "BACKGROUND", "dia_" + pd.to_datetime(P.t0).dt.date.astype(str), P.MMSI.astype(str))
ANOS = ["2018", "2019", "2021", "2022"]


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
    ano, cls, grp = Pe.ano.values, Pe.classe.values, Pe.grupo.values
    pil = ano == "piloto"
    for rep in range(N_REP):
        rng = np.random.default_rng(rep)
        gs = np.unique(grp[pil])
        tr_pil = pil & np.isin(grp, rng.choice(gs, len(gs) // 2, replace=False))
        te_small = pil & ~tr_pil & (cls == "SMALL")
        for a in ANOS:
            m_te = te_small | (ano == a)
            y = cls[m_te] == "SMALL"
            for nome, m_tr in {"piloto": tr_pil, "piloto + outros anos": tr_pil | (~pil & (ano != a))}.items():
                mod = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=3000)
                                    ).fit(X[m_tr], cls[m_tr] == "SMALL")
                linhas.append({"entrada": ent, "rep": rep, "ano_fora": a, "treino": nome,
                               "AUC": auc_peso(y, mod.decision_function(X[m_te]), grp[m_te]),
                               "dias_fundo_treino": len(np.unique(grp[m_tr & (cls == "BACKGROUND")])),
                               "dias_teste": len(np.unique(grp[m_te & (cls == "BACKGROUND")]))})
R = pd.DataFrame(linhas)
R.to_csv("reports/uniqueship/small_fundo_ano_fora.csv", index=False)
pd.set_option("display.width", 200)
T = R.pivot_table(index=["entrada", "ano_fora"], columns="treino", values="AUC").round(3)
T["dias teste"] = R.groupby(["entrada", "ano_fora"]).dias_teste.first()
print(T.to_string())
print(R.groupby(["entrada", "treino"]).AUC.mean().unstack().round(3).to_string())
print("FIM")
