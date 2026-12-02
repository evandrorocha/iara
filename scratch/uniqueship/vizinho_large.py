"""Para cada passagem SMALL, MEDIUM e BACKGROUND do piloto: quanto tempo até o trecho mais próximo de um navio LARGE
(>= 100 m) no mesmo hidrofone, usando a base UniqueShip INTEIRA (metadata_5s.csv, todos os zips, não só o piloto).

A UniqueShip só guarda trechos com um único navio dentro do raio; um navio grande que acabou de sair (ou ainda vai
entrar) do raio continua audível, sobretudo em baixa frequência. Se as passagens SMALL chamadas de LARGE tiverem um
LARGE mais perto no tempo, a corcova delas pode ser do navio vizinho.

Saída: reports/uniqueship/vizinho_large.csv  (passagem, min_ate_large, dist_large_m, length_large)
Rodar na raiz:  python scratch/uniqueship/vizinho_large.py
"""
import numpy as np
import pandas as pd

d = pd.read_csv("data/uniqueship/ONC_segments_5s/metadata_5s.csv",
                usecols=["path", "MMSI", "length", "hydrophone", "mean_distance"], low_memory=False,
                dtype={"hydrophone": str}).drop_duplicates("path")
d = d[d.MMSI > 0]
comp = d.groupby("MMSI").length.median()
d = d[d.MMSI.map(comp) >= 100].copy()
t = d.path.str.extract(r"(\d{8}T\d{6}\.\d{3}Z)_(\d{8}T\d{6}\.\d{3}Z)")
d["t0"] = pd.to_datetime(t[0], format="%Y%m%dT%H%M%S.%fZ")
d["t1"] = pd.to_datetime(t[1], format="%Y%m%dT%H%M%S.%fZ")
d["comp"] = d.MMSI.map(comp)
print("trechos LARGE na base inteira:", len(d), flush=True)

P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem", parse_dates=["t0", "t1"])
P = P[P.classe.isin(["SMALL", "MEDIUM", "BACKGROUND"])]
lin = []
for h, g in P.groupby("hydrophone"):
    D = d[d.hydrophone == h] if h != "-" else d
    A = D.sort_values("t0"); B = D.sort_values("t1")
    t0s, t1s = A.t0.values, B.t1.values
    a, b = g.t0.values.astype("datetime64[ns]"), g.t1.values.astype("datetime64[ns]")
    n_ini = np.searchsorted(t0s, b, side="left")      # trechos que começam antes do fim da passagem
    n_fim = np.searchsorted(t1s, a, side="right")     # trechos que terminam antes do início da passagem
    sobrepoe = n_ini > n_fim
    i_dep = np.minimum(n_ini, len(t0s) - 1)           # primeiro trecho que começa depois do fim
    i_ant = np.maximum(n_fim - 1, 0)                  # último trecho que termina antes do início
    gap_dep = (t0s[i_dep] - b).astype("timedelta64[s]").astype(float)
    gap_ant = (a - t1s[i_ant]).astype("timedelta64[s]").astype(float)
    gap_dep[n_ini >= len(t0s)] = np.inf; gap_ant[n_fim == 0] = np.inf
    usa_dep = gap_dep < gap_ant
    gap = np.where(sobrepoe, 0, np.where(usa_dep, gap_dep, gap_ant))
    dist = np.where(usa_dep, A.mean_distance.values[i_dep], B.mean_distance.values[i_ant])
    cp = np.where(usa_dep, A.comp.values[i_dep], B.comp.values[i_ant])
    lin.append(pd.DataFrame({"min_ate_large": gap / 60, "dist_large_m": np.where(sobrepoe, np.nan, dist),
                             "length_large": np.where(sobrepoe, np.nan, cp), "sobrepoe": sobrepoe}, index=g.index))
V = pd.concat(lin).sort_index()
V.to_csv("reports/uniqueship/vizinho_large.csv")
print(V.join(P.classe).groupby("classe").min_ate_large.describe().round(1).to_string())
