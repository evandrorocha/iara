import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
pd.set_option("display.width", 220)
S = pd.read_pickle("data/uniqueship_processed/psd16k_medio_passagem.pkl")
F = S.columns.values.astype(float)
FL = (np.arange(1024) + 1) * 7.8125
Ln = pd.read_pickle("data/uniqueship_processed/lofar_norml2_medio_passagem.pkl")
P = pd.read_csv("data/uniqueship/piloto_passagens.csv", index_col="passagem")
P = P[P.completa & P.index.isin(S.index) & P.index.isin(Ln.index)]
P["corcova"] = (Ln.loc[P.index, (FL >= 31) & (FL < 86)].mean(axis=1) / Ln.loc[P.index].mean(axis=1))
P["com"] = P.corcova >= 1.3
db = lambda lo, hi: 10 * np.log10(S.loc[P.index, (F >= lo) & (F < hi)].mean(axis=1))
P["L_31_86"] = db(31, 86); P["L_100_500"] = db(100, 500); P["L_1k_8k"] = db(1000, 8000)
P["mes"] = P.t0.str[:7]
# 1) meses com fundo: SMALL x fundo, com e sem corcova
meses = set(P[P.classe == "BACKGROUND"].mes)
Q = P[P.mes.isin(meses) & P.classe.isin(["SMALL", "BACKGROUND", "LARGE"])]
T = Q.groupby(["classe", "com"])[["L_31_86", "L_100_500", "L_1k_8k"]].median().round(1)
T["n"] = Q.groupby(["classe", "com"]).size()
print("Meses com fundo do piloto (", sorted(meses), ")\n", T.to_string())
# por mes: diferenca SMALL com corcova - fundo com corcova, no 31-86
lin = []
for m, g in Q.groupby("mes"):
    for c in ["SMALL", "LARGE"]:
        a = g[(g.classe == c) & g.com].L_31_86; b = g[(g.classe == "BACKGROUND")].L_31_86; s = g[(g.classe == c) & ~g.com].L_31_86
        if len(a) >= 5 and len(b) >= 3:
            lin.append({"mes": m, "classe": c, "n_com": len(a), "n_fundo": len(b), "com - fundo (dB)": a.median() - b.median(),
                        "sem - fundo (dB)": s.median() - b.median() if len(s) >= 5 else np.nan})
print(pd.DataFrame(lin).round(1).to_string(index=False))
# 2) SMALL: o que distingue com x sem corcova (todos os anos, por hidrofone)
print("\nSMALL com x sem corcova (todos os anos):")
for h, g in P[P.classe == "SMALL"].groupby("hydrophone"):
    for col in ["L_31_86", "L_100_500", "L_1k_8k"]:
        a, b = g[g.com][col], g[~g.com][col]
        print(f"  {h} {col}: com {a.median():.1f} sem {b.median():.1f} dif {a.median() - b.median():+.1f} dB (p={mannwhitneyu(a, b).pvalue:.1g})")
    print(f"  {h} dist_min mediana: com {g[g.com].dist_min.median():.0f} sem {g[~g.com].dist_min.median():.0f}")
# 3) dependencia com distancia dentro dos SMALL com corcova
for c in ["SMALL", "LARGE"]:
    for com in [True, False]:
        g = P[(P.classe == c) & (P.com == com)]
        r = {col: round(spearmanr(g.dist_min, g[col], nan_policy="omit").statistic, 2) for col in ["L_31_86", "L_1k_8k"]}
        sl = {col: round(np.polyfit(np.log10(g.dist_min.clip(50)), g[col], 1)[0], 1) for col in ["L_31_86", "L_1k_8k"]}
        print(f"{c} {'com' if com else 'sem'} corcova n={len(g)} rho dist: {r}  inclinacao dB/decada: {sl}")
P.to_csv("reports/uniqueship/corcova_nivel_abs_us.csv")
