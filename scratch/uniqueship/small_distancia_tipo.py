"""(A) Os SMALL que viram fundo depois do retreino com o fundo novo são os mais distantes?
(B) A corcova de 31–86 Hz nos SMALL segue um padrão: tipo de barco, comprimento, velocidade, distância, navio?

(A) reports/uniqueship/fundo_novo_pred.parquet (split por navio; teste do piloto, SMALL reais), metadados de
    data/uniqueship/piloto_passagens.csv (dist_min = menor distância ao hidrofone na passagem, m; sog_med, nós).
    Cada passagem aparece em 5 folds de teste (5x2cv); conta-se cada (fold, passagem).
(B) Corcova = energia em 31–86 Hz ÷ média do espectro NORM_L2 médio (≥ 1,3 = "com corcova"), como no NB48.
    UniqueShip: por tipo (label AIS), comprimento, velocidade, distância; IARA: por SHIPTYPE / DETAILED TYPE e comprimento.
    Consistência por navio: entre navios com ≥ 3 passagens/gravações, quantos têm sempre, nunca ou às vezes corcova.
Saídas: reports/uniqueship/small_distancia_*.csv e small_corcova_tipo_*.csv
Rodar na raiz:  python scratch/uniqueship/small_distancia_tipo.py
"""
import sys

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

sys.path.insert(0, "scratch")
from eval_ship_split_5x2cv import metadata  # noqa: E402

OUT = "reports/uniqueship"
CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
FL = (np.arange(1024) + 1) * 7.8125
pd.set_option("display.width", 220)


def corcova(M):
    return M.loc[:, (FL >= 31) & (FL < 86)].mean(1) / M.mean(1)


P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
cu = corcova(pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl"))
P["corcova"] = cu.reindex(P.index)

# ---------------- (A) distância dos SMALL que viram fundo ----------------
print("=" * 30, "(A) SMALL que viram fundo × distância", "=" * 30)
X = pd.read_parquet(f"{OUT}/fundo_novo_pred.parquet")
X = X[(X.base == "piloto (teste)") & (X.real == 0)].copy()
X["saida"] = X.pred.map(dict(enumerate(CLS)))
for c in ["dist_min", "dist_ini", "sog_med", "dur_s", "length", "corcova", "cpa_dentro"]:
    X[c] = X.id.map(P[c]).values
lin = []
for (e, m, cond), g in X.groupby(["entrada", "modelo", "condicao"]):
    for s, h in g.groupby("saida"):
        lin.append({"entrada": e, "modelo": m, "condicao": cond, "saida": s, "n": len(h), "% dos SMALL": 100 * len(h) / len(g),
                    "dist_min mediana (m)": h.dist_min.median(), "% CPA dentro": 100 * h.cpa_dentro.mean(),
                    "sog mediana (nós)": h.sog_med.median(), "comprimento mediano (m)": h.length.median(),
                    "corcova mediana": h.corcova.median()})
A = pd.DataFrame(lin)
A.to_csv(f"{OUT}/small_distancia_saida.csv", index=False)
print(A[A.saida.isin(["SMALL", "BACKGROUND", "LARGE"])].round(1).to_string(index=False))

# recall e → fundo por faixa de distância mínima
X["faixa_dist"] = pd.cut(X.dist_min, [0, 500, 1000, 1500, 2000], labels=["0–500 m", "500–1000 m", "1000–1500 m", "1500–2000 m"])
B = (X.assign(acerto=X.saida == "SMALL", fundo=X.saida == "BACKGROUND", large=X.saida == "LARGE")
     .groupby(["entrada", "modelo", "condicao", "faixa_dist"], observed=True)
     .agg(n=("id", "size"), **{"→ SMALL %": ("acerto", "mean"), "→ fundo %": ("fundo", "mean"), "→ LARGE %": ("large", "mean")}))
B[["→ SMALL %", "→ fundo %", "→ LARGE %"]] *= 100
B.reset_index().to_csv(f"{OUT}/small_distancia_faixas.csv", index=False)
print("\npor faixa de distância mínima (MLP):")
print(B.xs("mlp", level="modelo").round(1).to_string())

# quem passou a virar fundo com o retreino: SMALL→SMALL sem fundo novo e SMALL→fundo com fundo novo (mesmo fold)
print("\nSMALL que passaram a virar fundo com o retreino × os que continuaram SMALL:")
for (e, m), g in X.groupby(["entrada", "modelo"]):
    w = g.pivot_table(index=["fold", "id"], columns="condicao", values="saida", aggfunc="first").dropna()
    novo = w[(w["sem fundo novo"] == "SMALL") & (w["com fundo novo"] == "BACKGROUND")].index.get_level_values("id")
    fica = w[(w["sem fundo novo"] == "SMALL") & (w["com fundo novo"] == "SMALL")].index.get_level_values("id")
    dn, df = P.loc[novo, "dist_min"], P.loc[fica, "dist_min"]
    cn, cf = P.loc[novo, "corcova"], P.loc[fica, "corcova"]
    print(f"  {e} {m}: {len(novo)} passaram a fundo, dist_min mediana {dn.median():.0f} m × {df.median():.0f} m "
          f"(p = {mannwhitneyu(dn, df).pvalue:.1g}); corcova {cn.median():.2f} × {cf.median():.2f}; "
          f"sog {P.loc[novo, 'sog_med'].median():.1f} × {P.loc[fica, 'sog_med'].median():.1f} nós; "
          f"comprimento {P.loc[novo, 'length'].median():.0f} × {P.loc[fica, 'length'].median():.0f} m")

# ---------------- (B) corcova × tipo, tamanho, velocidade, distância, navio ----------------
print("\n" + "=" * 30, "(B) corcova nos SMALL", "=" * 30)
S = P[(P.classe == "SMALL") & P.completa].dropna(subset=["corcova"]).copy()
S["com_corcova"] = S.corcova >= 1.3


def por(df, col, navio):
    t = df.groupby(col, observed=True).agg(passagens=("corcova", "size"), navios=(navio, "nunique"),
                                           **{"% com corcova": ("com_corcova", "mean")}, corcova_mediana=("corcova", "median"))
    t["% com corcova"] *= 100
    # média por navio (um navio com muitas passagens não pesa mais)
    t["% com corcova (média por navio)"] = df.groupby([col, navio], observed=True).com_corcova.mean().groupby(level=0).mean() * 100
    return t.sort_values("passagens", ascending=False)


tU = por(S, "label", "MMSI")
print("UniqueShip, por tipo AIS:\n", tU.round(1).to_string())
S["faixa_comp"] = pd.cut(S.length, [0, 10, 20, 30, 40, 50], right=False)
S["faixa_sog"] = pd.cut(S.sog_med, [0, 5, 8, 11, 15, 50], right=False)
S["faixa_dist"] = pd.cut(S.dist_min, [0, 500, 1000, 1500, 2000])
for c, nome in [("faixa_comp", "comprimento (m)"), ("faixa_sog", "velocidade (nós)"), ("faixa_dist", "distância mínima (m)")]:
    print(f"\nUniqueShip, por {nome}:\n", por(S, c, "MMSI").sort_index().round(1).to_string())
print("\nSpearman da corcova com: " + ", ".join(
    f"{c} {spearmanr(S.corcova, S[c], nan_policy='omit')[0]:+.2f}" for c in ["length", "sog_med", "dist_min", "dur_s"]))
# rebocador: o tipo mais comum; a corcova depende da velocidade dentro dele?
tug = S[S.label == "tug"]
print("tug: Spearman corcova × sog", f"{spearmanr(tug.corcova, tug.sog_med)[0]:+.2f}", "| × comprimento",
      f"{spearmanr(tug.corcova, tug.length)[0]:+.2f}")

m = metadata()
m["corcova"] = corcova(pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl")).reindex(m.index)
SI = m[m.Target == 0].dropna(subset=["corcova"]).copy()
SI["com_corcova"] = SI.corcova >= 1.3
SI["Length"] = pd.to_numeric(SI.Length, errors="coerce")
tI = por(SI, "DETAILED TYPE", "Ship ID")
print("\nIARA, por DETAILED TYPE:\n", tI.round(1).to_string())
print("\nIARA, por SHIPTYPE:\n", por(SI, "SHIPTYPE", "Ship ID").round(1).to_string())
SI["faixa_comp"] = pd.cut(SI.Length, [0, 10, 20, 30, 40, 50], right=False)
print("\nIARA, por comprimento (m):\n", por(SI, "faixa_comp", "Ship ID").sort_index().round(1).to_string())
print("IARA Spearman corcova × comprimento", f"{spearmanr(SI.corcova, SI.Length, nan_policy='omit')[0]:+.2f}")
tU.reset_index().to_csv(f"{OUT}/small_corcova_tipo_uniqueship.csv", index=False)
tI.reset_index().to_csv(f"{OUT}/small_corcova_tipo_iara.csv", index=False)

# consistência por navio
print("\nconsistência por navio (navios com ≥ 3 passagens/gravações SMALL):")
for base, df, nav in [("UniqueShip", S, "MMSI"), ("IARA", SI, "Ship ID")]:
    g = df.groupby(nav).com_corcova.agg(["mean", "size"])
    g = g[g["size"] >= 3]
    print(f"  {base}: {len(g)} navios | sempre com corcova {100 * (g['mean'] == 1).mean():.0f}% | nunca "
          f"{100 * (g['mean'] == 0).mean():.0f}% | às vezes {100 * ((g['mean'] > 0) & (g['mean'] < 1)).mean():.0f}%")
    # quanto da variação da corcova é entre navios (e não entre passagens do mesmo navio)
    d = df[df[nav].isin(g.index)]
    tot = d.corcova.var()
    dentro = d.groupby(nav).corcova.var().mean()
    print(f"     variância da corcova: total {tot:.2f}, média dentro do navio {dentro:.2f} "
          f"(≈ {100 * (1 - dentro / tot):.0f}% entre navios)")
print("FIM")
