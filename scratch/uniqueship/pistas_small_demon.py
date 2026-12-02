"""Há pista POSITIVA de SMALL no DEMON da UniqueShip?

DEMON (scratch/uniqueship/extrair_demon.py, parâmetros do IARA): janelas de 10,24 s, 253 frequências de modulação
de 0,4 a 25 Hz, banda de cavitação 1–2 kHz. Para cada passagem: média das janelas, cada janela dividida pela própria
média (forma do espectro de modulação, sem o nível; mesma ideia do NORM_L2 no LOFAR).

1) Perfil por navio e d de Cohen (SMALL x LARGE, LARGE sem corcova, MEDIUM, BACKGROUND), como na seção 8 do NB45.
2) Descritores de linha (não dependem da posição exata da linha, que muda de navio para navio):
   proeminência do pico mais forte (máximo / mediana), frequência desse pico, nº de picos com proeminência > 3 dB.
3) AUC por navio (regressão logística, StratifiedGroupKFold por navio, background por dia, 5 folds), como em pistas_small.py:
   DEMON inteiro, por banda de modulação, só descritores, e LOFAR + DEMON contra o LARGE sem corcova.
Saídas: data/uniqueship_processed/demon_medio_passagem.pkl, reports/uniqueship/pistas_small_demon*.csv
"""
import glob
import os

import numpy as np
import pandas as pd
import scipy.signal as ss
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
FD = (np.arange(253) + 4) * 50 / 512  # frequências de modulação (4 bins DC descartados): 0,39 a 25 Hz
FL = (np.arange(1024) + 1) * 7.8125
OUT = "reports/uniqueship"

cache = "data/uniqueship_processed/demon_medio_passagem.pkl"
if os.path.exists(cache):
    D = pd.read_pickle(cache)
else:
    med = {}
    for f in glob.glob("data/uniqueship_processed/demon/*.npy"):
        if f.endswith(".tmp.npy"):
            continue
        W = np.load(f).astype(np.float64)
        if len(W) == 0:
            continue
        W = W / W.mean(1, keepdims=True)
        med[int(os.path.basename(f)[:-4])] = W.mean(0)
    D = pd.DataFrame.from_dict(med, orient="index").sort_index()
    D.to_pickle(cache)
L = pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
ids = D.index.intersection(L.index)
D, L, P = D.loc[ids], L.loc[ids], P.loc[ids]
P = P[P.classe.isin(CLS)]
D, L = D.loc[P.index], L.loc[P.index]
P["corcova"] = L.loc[:, (FL >= 31) & (FL < 86)].mean(1).values / L.mean(1).values
P["grupo"] = np.where(P.MMSI > 0, P.MMSI.astype(str), "bg_" + P.t0.str[:10])
print("passagens por classe:", P.classe.value_counts().to_dict(), flush=True)

# 2) descritores de linha, por passagem
dB = 10 * np.log10(D.values)
base = ss.medfilt(dB, [1, 31])  # fundo do espectro de modulação (mediana móvel de ~3 Hz)
res = dB - base
P["prom_max_dB"] = res.max(1)
P["f_pico_Hz"] = FD[res.argmax(1)]
P["n_picos_3dB"] = [len(ss.find_peaks(r, height=3)[0]) for r in res]

# 1) perfil e d de Cohen por navio
G = pd.DataFrame(dB, index=P.index).groupby(P.grupo.values).mean()
cg = P.groupby("grupo").classe.first().loc[G.index]
Lsem_g = P[(P.classe == "LARGE") & (P.corcova < 1.3)].grupo.unique()


def cohen(a, b):
    s = np.sqrt(((len(a) - 1) * a.var(0, ddof=1) + (len(b) - 1) * b.var(0, ddof=1)) / (len(a) + len(b) - 2))
    return (a.mean(0) - b.mean(0)) / s


S = G[cg.values == "SMALL"].values
outros = {"LARGE": G[cg.values == "LARGE"].values, "LARGE sem corcova": G.loc[Lsem_g].values,
          "MEDIUM": G[cg.values == "MEDIUM"].values, "BACKGROUND": G[cg.values == "BACKGROUND"].values}
dd = pd.DataFrame({f"d SMALL x {o}": cohen(S, X) for o, X in outros.items()}, index=FD)
dd.index.name = "f_mod_Hz"
dd.to_csv(f"{OUT}/pistas_small_demon_d.csv")
perfil = pd.DataFrame({c: G[cg.values == c].mean() .values for c in CLS}, index=FD)
perfil["LARGE sem corcova"] = G.loc[Lsem_g].mean().values
perfil.index.name = "f_mod_Hz"
perfil.to_csv(f"{OUT}/pistas_small_demon_perfil.csv")
for c in dd.columns:
    print(f"{c}: |d| máx {dd[c].abs().max():.2f} em {dd[c].abs().idxmax():.1f} Hz; faixas com |d|>0,5: "
          f"{(dd[c].abs() > 0.5).sum()}, >0,8: {(dd[c].abs() > 0.8).sum()}", flush=True)
desc = P.groupby(np.where((P.classe == "LARGE") & (P.corcova < 1.3), "LARGE sem corcova", P.classe))[
    ["prom_max_dB", "f_pico_Hz", "n_picos_3dB"]].median()
print("\nmedianas dos descritores por passagem:\n", desc.round(2).to_string(), flush=True)
desc.to_csv(f"{OUT}/pistas_small_demon_descritores.csv")


# 3) AUC por navio
def auc(a, b, X):
    sel = (a | b).values
    X, y, g = X[sel], a[sel].astype(int).values, P.grupo.values[sel]  # navio; background por dia
    pr = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000, class_weight="balanced"))
        pr[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return roc_auc_score(y, pr)


Sm = P.classe == "SMALL"
Lsem = (P.classe == "LARGE") & (P.corcova < 1.3)
Lcom = (P.classe == "LARGE") & (P.corcova >= 1.3)
M = P.classe == "MEDIUM"
BG = P.classe == "BACKGROUND"
Xd, Xl = dB, L.values
Xdesc = P[["prom_max_dB", "f_pico_Hz", "n_picos_3dB"]].values
lin = []
for nome, b in [("LARGE com corcova", Lcom), ("LARGE sem corcova", Lsem), ("MEDIUM", M), ("BACKGROUND", BG)]:
    for rep, X in [("DEMON inteiro", Xd), ("descritores de linha", Xdesc), ("LOFAR", Xl),
                   ("LOFAR + DEMON", np.hstack([Xl, Xd]))]:
        if rep.startswith("LOFAR") and nome in ("LARGE com corcova", "BACKGROUND"):
            continue
        lin.append({"SMALL contra": nome, "entrada": rep, "AUC": auc(Sm, b, X)})
        print(lin[-1], flush=True)
    for lo, hi in [(0.4, 2), (2, 5), (5, 10), (10, 15), (15, 25)]:
        sel = (FD >= lo) & (FD < hi)
        lin.append({"SMALL contra": nome, "entrada": f"DEMON {lo}–{hi} Hz", "AUC": auc(Sm, b, Xd[:, sel])})
pd.DataFrame(lin).round(3).to_csv(f"{OUT}/pistas_small_demon_auc.csv", index=False)
print(pd.DataFrame(lin).pivot(index="entrada", columns="SMALL contra", values="AUC").round(3).to_string())
