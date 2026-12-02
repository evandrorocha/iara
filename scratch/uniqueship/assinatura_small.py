"""SMALL tem assinatura própria no LOFAR ou é a classe "sobra" (não-LARGE)?

Entrada: cache_lofar_5s.pkl (o que os modelos veem: LOFAR NORM_L2, janelas de 5,12 s, 1024 faixas de 7,8125 Hz).
1) Espectro médio por classe, agregado por navio (média das passagens de cada MMSI; BG por dia) e Cohen's d por faixa
   para SMALL x LARGE, SMALL x BG, SMALL x MEDIUM.
2) Nas passagens LARGE reais (MLP, split navio, teste UniqueShip): as confundidas com SMALL têm corcova 31–86 Hz mais fraca
   e estão mais longe? Mesmo para BG→SMALL.
Saídas: reports/uniqueship/assinatura_small_*.csv e data/uniqueship_processed/lofar_norml2_medio_passagem.pkl
(média das janelas NORM_L2 de cada passagem, 1024 faixas; usada no notebook 45)
"""
import pickle

import numpy as np
import pandas as pd

CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
F = (np.arange(1024) + 1) * 7.8125
OUT = "reports/uniqueship"

P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
with open("data/uniqueship_processed/cache_lofar_5s.pkl", "rb") as fh:
    U = pickle.load(fh)
P = P[P.index.isin([p for p, x in U.items() if len(x) > 0]) & P.classe.isin(CLS)]
M = np.stack([np.asarray(U[p], dtype=np.float32).mean(0) for p in P.index])
pd.DataFrame(M, index=P.index).to_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")  # para o NB45
P["grupo"] = np.where(P.MMSI > 0, P.MMSI.astype(str), "bg_" + P.t0.str[:10])

# 1) por navio
G = pd.DataFrame(M, index=P.index).groupby(P.grupo.values).mean()
cg = P.groupby("grupo").classe.first().loc[G.index]
print("navios/grupos por classe:", cg.value_counts().to_dict())
med = {c: G[cg.values == c].values for c in CLS}


def cohen(a, b):
    s = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean(0) - b.mean(0)) / s


bandas = [(0, 31), (31, 86), (86, 200), (200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000)]
linhas = []
for lo, hi in bandas:
    sel = (F >= lo) & (F < hi)
    r = {"banda_Hz": f"{lo}-{hi}"}
    for c in CLS:
        r[f"media_{c}"] = med[c][:, sel].mean(1).mean() * 1e3
    for o in ["LARGE", "BACKGROUND", "MEDIUM"]:
        a, b = med["SMALL"][:, sel].mean(1), med[o][:, sel].mean(1)
        r[f"d_SMALL_vs_{o}"] = cohen(a[:, None], b[:, None])[0]
    linhas.append(r)
T = pd.DataFrame(linhas).round(2)
T.to_csv(f"{OUT}/assinatura_small_bandas.csv", index=False)
print("\nmédia por banda (x1e3, NORM_L2) e Cohen's d por navio:")
print(T.to_string(index=False))

d = pd.DataFrame({"f_Hz": F, **{f"d_SMALL_vs_{o}": cohen(med["SMALL"], med[o]) for o in ["LARGE", "BACKGROUND", "MEDIUM"]},
                  "d_LARGE_vs_BACKGROUND": cohen(med["LARGE"], med["BACKGROUND"])})
d.to_csv(f"{OUT}/assinatura_small_d_por_faixa.csv", index=False)
for col in d.columns[1:]:
    top = d.loc[d[col].abs().nlargest(200).index].sort_values("f_Hz")
    pos, neg = top[top[col] > 0], top[top[col] < 0]
    print(f"\n{col}: |d| máx {d[col].abs().max():.2f}; faixas com |d|>0.8: {(d[col].abs() > 0.8).sum()}, "
          f"|d|>0.5: {(d[col].abs() > 0.5).sum()}")
    for nome, t in [("positivo (1º maior)", pos), ("negativo (1º menor)", neg)]:
        if len(t):
            print(f"  {nome}: {len(t)} das 200 maiores, {t.f_Hz.min():.0f}-{t.f_Hz.max():.0f} Hz, "
                  f"mediana {t.f_Hz.median():.0f} Hz, d médio {t[col].mean():.2f}")

# 2) erros da MLP
corc = (F >= 31) & (F < 86)
P["corcova"] = M[:, corc].mean(1) / M.mean(1)
P["alta_1_8k"] = M[:, F >= 1000].mean(1) / M.mean(1)
pr = pd.read_parquet(f"{OUT}/treino_us_navio_mlp_pred.parquet")
pr = pr[pr.base == "UniqueShip (teste)"]
pr["pred_c"] = pr.pred.map(dict(enumerate(CLS)))
pr["real_c"] = pr.real.map(dict(enumerate(CLS)))
pr = pr.join(P[["corcova", "alta_1_8k", "dist_min", "sog_med", "length"]], on="id")
E = (pr.groupby(["real_c", "pred_c"])
       .agg(n=("id", "size"), corcova=("corcova", "median"), alta_1_8k=("alta_1_8k", "median"),
            dist_min_m=("dist_min", "median"), sog=("sog_med", "median"), comprimento=("length", "median"))
       .round(2))
E.to_csv(f"{OUT}/assinatura_small_erros_mlp.csv")
print("\nMLP split navio (teste UniqueShip, 10 folds), medianas por real x previsto:")
print(E.to_string())
