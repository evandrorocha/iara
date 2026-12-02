"""O recall de SMALL da UniqueShip (~83%) ser quase o dobro do IARA (~50%) é explicado pela corcova de 31–86 Hz?

Mesmo modelo nas duas bases: MLP LOFAR NORM_L2, split por navio, 5x2cv (10 folds), voto por passagem/gravação.
  UniqueShip: reports/uniqueship/hht_us_lofar20_mlp_pred.parquet (base "UniqueShip (teste)")
  IARA:       reports/uniqueship/lofar_iara_iara_mlp_pred.parquet
Corcova = energia média em 31–86 Hz ÷ média do espectro (espectro médio NORM_L2 da passagem/gravação), como no NB48.
1) Recall de SMALL (e para onde vão os erros) por faixa de corcova, em cada base.
2) Padronização direta: recall que cada base teria com a distribuição de corcova da outra (recall por faixa da base ×
   proporção de SMALL em cada faixa na outra base). Se a corcova explica a diferença, o recall da UniqueShip com a
   distribuição do IARA cai para perto do IARA.
Saída: reports/uniqueship/small_corcova_recall.csv
Rodar na raiz:  python scratch/uniqueship/small_corcova_recall.py
"""
import numpy as np
import pandas as pd

CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
FL = (np.arange(1024) + 1) * 7.8125
FAIXAS = [0, 1.0, 1.3, 2.0, 3.0, np.inf]
ROT = ["< 1,0", "1,0–1,3", "1,3–2,0", "2,0–3,0", "≥ 3,0"]


def corcova(M):
    return M.loc[:, (FL >= 31) & (FL < 86)].mean(1) / M.mean(1)


U = pd.read_parquet("reports/uniqueship/hht_us_lofar20_mlp_pred.parquet")
U = U[U.base == "UniqueShip (teste)"]
cu = corcova(pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl"))
I = pd.read_parquet("reports/uniqueship/lofar_iara_iara_mlp_pred.parquet")
ci = corcova(pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl"))
D = pd.concat([U.assign(base="UniqueShip", corcova=U.id.map(cu).values),
               I.assign(base="IARA", corcova=I.id.map(ci).values)], ignore_index=True)
D = D[D.real == 0].dropna(subset=["corcova"])
D["faixa"] = pd.cut(D.corcova, FAIXAS, labels=ROT, right=False)
for i, c in enumerate(CLS):
    D[f"→ {c}"] = (D.pred == i) * 100.0

T = D.groupby(["base", "faixa"], observed=False).agg(n=("id", "size"), **{f"→ {c}": (f"→ {c}", "mean") for c in CLS})
T["% dos SMALL"] = T.n / T.groupby("base").n.transform("sum") * 100
print("SMALL por faixa de corcova (previsões dos 10 folds; % por linha):")
print(T.round(1).to_string())
tot = D.groupby("base").agg(recall=("→ SMALL", "mean"), com_corcova=("corcova", lambda s: 100 * (s >= 1.3).mean()))
print("\nrecall SMALL e % com corcova ≥ 1,3:\n", tot.round(1).to_string())

rec = T["→ SMALL"].unstack(0)
dist = T["% dos SMALL"].unstack(0) / 100
pad = pd.DataFrame({"recall observado": tot.recall,
                    "recall com a corcova da outra base": [(rec["IARA"] * dist["UniqueShip"]).sum(),
                                                           (rec["UniqueShip"] * dist["IARA"]).sum()]},
                   index=["IARA", "UniqueShip"])
print("\npadronização direta:\n", pad.round(1).to_string())
T.reset_index().to_csv("reports/uniqueship/small_corcova_recall.csv", index=False)
print("FIM")
