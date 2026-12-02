import sys, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
sys.path.insert(0, "scratch")
from eval_ship_split_5x2cv import metadata
pd.set_option("display.width", 220)
CLS = ["SMALL", "MEDIUM", "LARGE", "BACKGROUND"]
FL = (np.arange(1024) + 1) * 7.8125
Ln = pd.read_pickle("data/iara_processed/lofar_norml2_medio_gravacao.pkl")
R = pd.read_pickle("data/iara_processed/cache_psd24k_resumo.pkl"); S = R["psd_db"]; F = np.asarray(R["freqs"])
S.index = S.index.astype(int)
m = metadata(); m.index = m.index.astype(int)
m = m[m.index.isin(S.index) & m.index.isin(Ln.index)].copy()
m["classe"] = m.Target.map(dict(enumerate(CLS)))
m["corcova"] = Ln.loc[m.index, (FL >= 31) & (FL < 86)].mean(axis=1) / Ln.loc[m.index].mean(axis=1)
m["com"] = m.corcova >= 1.3
lin = lambda lo, hi: 10 * np.log10((10 ** (S.loc[m.index, (F >= lo) & (F < hi)] / 10)).mean(axis=1))
m["L_31_86"] = lin(31, 86); m["L_100_500"] = lin(100, 500); m["L_1k_8k"] = lin(1000, 8000)
print(m.groupby(["Dataset", "classe"]).size().unstack())
T = m.groupby(["Dataset", "classe", "com"])[["L_31_86", "L_100_500", "L_1k_8k"]].median().round(1)
T["n"] = m.groupby(["Dataset", "classe", "com"]).size()
print(T.to_string())
lin_ = []
for d, g in m.groupby("Dataset"):
    b = g[g.classe == "BACKGROUND"]
    if len(b) < 3: continue
    for c in ["SMALL", "MEDIUM", "LARGE"]:
        for com in [True, False]:
            a = g[(g.classe == c) & (g.com == com)]
            if len(a) < 5: continue
            lin_.append({"Dataset": d, "classe": c, "corcova": "com" if com else "sem", "n": len(a), "n_fundo": len(b),
                         **{f"{k} - fundo": a[k].median() - b[k].median() for k in ["L_31_86", "L_100_500", "L_1k_8k"]}})
print(pd.DataFrame(lin_).round(1).to_string(index=False))
print("\nSMALL com x sem corcova, por campanha (dif mediana dB):")
for d, g in m[m.classe == "SMALL"].groupby("Dataset"):
    a, b = g[g.com], g[~g.com]
    if len(a) >= 5 and len(b) >= 5:
        print(d, len(a), len(b), {k: round(a[k].median() - b[k].median(), 1) for k in ["L_31_86", "L_100_500", "L_1k_8k"]})
m.to_csv("reports/uniqueship/corcova_nivel_abs_iara.csv")
